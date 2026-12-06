"""Fused Triton forward and backward kernels for Nemotron-H's grouped gated RMSNorm. One program handles one
(token, group) in forward and a deterministic strided stripe of tokens per group in backward, accumulating weight
gradients in registers without atomics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Fits Nemotron-H's group sizes (512 on Lightning, 1024 on Super VL) in a single register load.
_MAX_SINGLE_PASS_GROUP = 2048
# Scale backward row stripes with token count so large batches saturate Blackwell's 148 SMs (~8192 CTAs at 8 groups)
# while keeping small batches at >=32 rows per stripe to avoid reduction overhead.
_BWD_MAX_ROW_STRIPES = 1024
_BWD_MIN_ROWS_PER_STRIPE = 32


@triton.jit(do_not_specialize=["n_rows", "n_groups", "group_size", "stride_xr", "stride_gr", "stride_or"])
def _grouped_rms_norm_gated_fwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    n_groups,
    group_size,
    stride_xr,
    stride_gr,
    stride_or,
    eps,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // n_groups
    group = pid % n_groups
    cols = tl.arange(0, BLOCK_G)
    mask = cols < group_size
    col_offset = group * group_size + cols

    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty

    x = tl.load(x_ptr + row * stride_xr + col_offset, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        g = tl.load(gate_ptr + row * stride_gr + col_offset, mask=mask, other=0.0).to(tl.float32)
        z = x * (g * tl.sigmoid(g))
    else:
        z = x

    var = tl.sum(z * z, axis=0) / group_size
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + pid, rstd)

    # Match upstream ``self.weight * hidden_states.to(input_dtype)`` rounding before the weight multiply.
    normed = (z * rstd).to(x_dtype).to(tl.float32)
    w = tl.load(w_ptr + col_offset, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_or + col_offset, (w * normed).to(out_dtype), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "n_groups",
        "group_size",
        "n_stripes",
        "stride_dyr",
        "stride_xr",
        "stride_gr",
        "stride_dxr",
        "stride_dgr",
    ]
)
def _grouped_rms_norm_gated_bwd_kernel(
    dy_ptr,
    x_ptr,
    gate_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dw_part_ptr,
    n_rows,
    n_groups,
    group_size,
    n_stripes,
    stride_dyr,
    stride_xr,
    stride_gr,
    stride_dxr,
    stride_dgr,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    stripe = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_G)
    mask = cols < group_size
    col_offset = group * group_size + cols

    x_dtype = x_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty
    w = tl.load(w_ptr + col_offset, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

    rows_per_stripe = (n_rows + n_stripes - 1) // n_stripes
    row_start = stripe * rows_per_stripe
    row_end = tl.minimum(row_start + rows_per_stripe, n_rows)

    for row in range(row_start, row_end):
        dy = tl.load(dy_ptr + row * stride_dyr + col_offset, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_xr + col_offset, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * n_groups + group)

        if HAS_GATE:
            g = tl.load(gate_ptr + row * stride_gr + col_offset, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            silu = g * sig
            z = x * silu
        else:
            z = x

        normed = (z * rstd).to(x_dtype).to(tl.float32)
        dw_acc += dy * normed

        d_normed = dy * w
        dot = tl.sum(d_normed * z, axis=0) / group_size
        dz = rstd * (d_normed - z * (rstd * rstd * dot))

        if HAS_GATE:
            dx = dz * silu
            dg = dz * x * sig * (1.0 + g * (1.0 - sig))
            tl.store(dx_ptr + row * stride_dxr + col_offset, dx.to(dx_dtype), mask=mask)
            tl.store(dgate_ptr + row * stride_dgr + col_offset, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dx_ptr + row * stride_dxr + col_offset, dz.to(dx_dtype), mask=mask)

    hidden_size = n_groups * group_size
    tl.store(dw_part_ptr + stripe * hidden_size + col_offset, dw_acc, mask=mask)


def _reference_grouped_rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    gate: torch.Tensor | None,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_fp32 = hidden_states.to(torch.float32)
    if gate is not None:
        hidden_fp32 = hidden_fp32 * torch.nn.functional.silu(gate.to(torch.float32))
    *prefix_dims, last_dim = hidden_fp32.shape
    group_count = last_dim // group_size
    grouped = hidden_fp32.view(*prefix_dims, group_count, group_size)
    variance = grouped.pow(2).mean(-1, keepdim=True)
    grouped = grouped * torch.rsqrt(variance + eps)
    return weight * grouped.view(*prefix_dims, last_dim).to(input_dtype)


class _GroupedRMSNormGatedFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_size = orig_shape[-1]
        n_rows = hidden_states.numel() // hidden_size
        n_groups = hidden_size // group_size

        x_2d = hidden_states.reshape(n_rows, hidden_size)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        weight_c = weight.contiguous()

        has_gate = gate is not None
        if has_gate:
            gate_2d = gate.reshape(n_rows, hidden_size)
            if gate_2d.stride(-1) != 1:
                gate_2d = gate_2d.contiguous()
        else:
            gate_2d = x_2d

        out_dtype = torch.promote_types(weight_c.dtype, x_2d.dtype)
        out = torch.empty((n_rows, hidden_size), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x_2d.device, dtype=torch.float32)

        block_g = triton.next_power_of_2(group_size)
        num_warps = 4 if block_g <= 512 else 8
        _grouped_rms_norm_gated_fwd_kernel[(n_rows * n_groups,)](
            x_2d,
            gate_2d,
            weight_c,
            out,
            rstd,
            n_rows,
            n_groups,
            group_size,
            x_2d.stride(0),
            gate_2d.stride(0),
            out.stride(0),
            eps,
            HAS_GATE=has_gate,
            BLOCK_G=block_g,
            num_warps=num_warps,
        )

        ctx.group_size = group_size
        ctx.has_gate = has_gate
        ctx.orig_shape = orig_shape
        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(x_2d, weight_c, rstd, gate_2d if has_gate else None)
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight_c, rstd, gate_saved = ctx.saved_tensors
        n_rows, hidden_size = x_2d.shape
        group_size = ctx.group_size
        n_groups = hidden_size // group_size
        has_gate = ctx.has_gate

        dy_2d = grad_output.reshape(n_rows, hidden_size)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        dx = torch.empty_like(x_2d)
        if has_gate:
            gate_2d = gate_saved
            dgate = torch.empty_like(gate_2d)
        else:
            gate_2d = x_2d
            dgate = dx

        n_stripes = min(n_rows, _BWD_MAX_ROW_STRIPES, max(1, n_rows // _BWD_MIN_ROWS_PER_STRIPE))
        dw_part = torch.empty((n_stripes, hidden_size), device=x_2d.device, dtype=torch.float32)

        block_g = triton.next_power_of_2(group_size)
        num_warps = 4 if block_g <= 512 else 8
        _grouped_rms_norm_gated_bwd_kernel[(n_stripes, n_groups)](
            dy_2d,
            x_2d,
            gate_2d,
            weight_c,
            rstd,
            dx,
            dgate,
            dw_part,
            n_rows,
            n_groups,
            group_size,
            n_stripes,
            dy_2d.stride(0),
            x_2d.stride(0),
            gate_2d.stride(0),
            dx.stride(0),
            dgate.stride(0),
            HAS_GATE=has_gate,
            BLOCK_G=block_g,
            num_warps=num_warps,
        )

        dw = dw_part.sum(dim=0).to(ctx.weight_dtype)
        return dx.view(ctx.orig_shape), dw, (dgate.view(ctx.orig_shape) if has_gate else None), None, None


def grouped_rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply gate (SiLU) then per-group RMSNorm and weight scale, matching ``NemotronHRMSNormGated``."""
    hidden_size = hidden_states.shape[-1]
    if group_size < 1 or hidden_size % group_size != 0:
        raise ValueError(f"hidden_size={hidden_size} is not divisible by group_size={group_size}")
    if (
        not hidden_states.is_cuda
        or hidden_states.numel() == 0
        or group_size > _MAX_SINGLE_PASS_GROUP
        or weight.ndim != 1
        or weight.shape[0] != hidden_size
    ):
        return _reference_grouped_rms_norm_gated(hidden_states, weight, group_size, eps, gate)
    return _GroupedRMSNormGatedFunction.apply(hidden_states, weight, gate, group_size, eps)
