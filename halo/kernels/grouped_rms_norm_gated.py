"""Fused Triton forward and backward kernels for Nemotron-H's grouped gated RMSNorm with 16-byte aligned strided
row access and optional pre-allocated ``dx_out``/``dgate_out`` views."""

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
    EXACT_G: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
    ALIGNED_X: tl.constexpr,
    ALIGNED_G: tl.constexpr,
    ALIGNED_OUT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // n_groups
    group = pid % n_groups
    cols = tl.arange(0, BLOCK_G)
    if EXACT_G:
        col_offset = group * BLOCK_G + cols
    else:
        mask = cols < group_size
        gs = (
            ((group_size.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS)
            if (ALIGN_ELEMS > 1 and (ALIGNED_X or ALIGNED_G or ALIGNED_OUT))
            else group_size.to(tl.int64)
        )
        col_offset = group * gs + cols

    sx = ((stride_xr.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_X else stride_xr.to(tl.int64)
    sg = ((stride_gr.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_G else stride_gr.to(tl.int64)
    so = ((stride_or.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_OUT else stride_or.to(tl.int64)

    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty

    if EXACT_G:
        x = tl.load(x_ptr + row * sx + col_offset).to(tl.float32)
    else:
        x = tl.load(x_ptr + row * sx + col_offset, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        if EXACT_G:
            g = tl.load(gate_ptr + row * sg + col_offset).to(tl.float32)
        else:
            g = tl.load(gate_ptr + row * sg + col_offset, mask=mask, other=0.0).to(tl.float32)
        z = x * (g * tl.sigmoid(g))
    else:
        z = x

    var = tl.sum(z * z, axis=0) / group_size
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + pid, rstd)

    # Match upstream ``self.weight * hidden_states.to(input_dtype)`` rounding before the weight multiply.
    normed = (z * rstd).to(x_dtype).to(tl.float32)
    if EXACT_G:
        w = tl.load(w_ptr + col_offset).to(tl.float32)
        tl.store(out_ptr + row * so + col_offset, (w * normed).to(out_dtype))
    else:
        w = tl.load(w_ptr + col_offset, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * so + col_offset, (w * normed).to(out_dtype), mask=mask)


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
    EXACT_G: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
    ALIGNED_DY: tl.constexpr,
    ALIGNED_X: tl.constexpr,
    ALIGNED_G: tl.constexpr,
    ALIGNED_DX: tl.constexpr,
    ALIGNED_DG: tl.constexpr,
):
    stripe = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_G)
    if EXACT_G:
        col_offset = group * BLOCK_G + cols
    else:
        mask = cols < group_size
        gs = (
            ((group_size.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS)
            if (ALIGN_ELEMS > 1 and (ALIGNED_DY or ALIGNED_X or ALIGNED_G or ALIGNED_DX or ALIGNED_DG))
            else group_size.to(tl.int64)
        )
        col_offset = group * gs + cols

    # Re-express 16-byte aligned row strides as (* ALIGN_ELEMS) so Triton AxisInfo emits LDG/STG.E.128.
    sdy = ((stride_dyr.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_DY else stride_dyr.to(tl.int64)
    sx = ((stride_xr.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_X else stride_xr.to(tl.int64)
    sg = ((stride_gr.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_G else stride_gr.to(tl.int64)
    sdx = ((stride_dxr.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_DX else stride_dxr.to(tl.int64)
    sdg = ((stride_dgr.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_DG else stride_dgr.to(tl.int64)

    x_dtype = x_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty
    dg_dtype = dgate_ptr.dtype.element_ty
    if EXACT_G:
        w = tl.load(w_ptr + col_offset).to(tl.float32)
    else:
        w = tl.load(w_ptr + col_offset, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

    rows_per_stripe = (n_rows + n_stripes - 1) // n_stripes
    row_start = stripe * rows_per_stripe
    row_end = tl.minimum(row_start + rows_per_stripe, n_rows)

    for row in range(row_start, row_end):
        if EXACT_G:
            dy = tl.load(dy_ptr + row * sdy + col_offset, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptr + row * sx + col_offset, eviction_policy="evict_first").to(tl.float32)
        else:
            dy = tl.load(
                dy_ptr + row * sdy + col_offset, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            x = tl.load(
                x_ptr + row * sx + col_offset, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * n_groups + group)

        if HAS_GATE:
            if EXACT_G:
                g = tl.load(gate_ptr + row * sg + col_offset, eviction_policy="evict_first").to(tl.float32)
            else:
                g = tl.load(
                    gate_ptr + row * sg + col_offset, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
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
            if EXACT_G:
                tl.store(dx_ptr + row * sdx + col_offset, dx.to(dx_dtype), eviction_policy="evict_first")
                tl.store(dgate_ptr + row * sdg + col_offset, dg.to(dg_dtype), eviction_policy="evict_first")
            else:
                tl.store(dx_ptr + row * sdx + col_offset, dx.to(dx_dtype), mask=mask, eviction_policy="evict_first")
                tl.store(dgate_ptr + row * sdg + col_offset, dg.to(dg_dtype), mask=mask, eviction_policy="evict_first")
        else:
            if EXACT_G:
                tl.store(dx_ptr + row * sdx + col_offset, dz.to(dx_dtype), eviction_policy="evict_first")
            else:
                tl.store(dx_ptr + row * sdx + col_offset, dz.to(dx_dtype), mask=mask, eviction_policy="evict_first")

    hidden_size = n_groups * group_size
    if EXACT_G:
        tl.store(dw_part_ptr + stripe * hidden_size + col_offset, dw_acc)
    else:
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


def _as_2d_unit_last_stride(tensor: torch.Tensor, n_rows: int, hidden_size: int) -> torch.Tensor:
    """Return a 2D ``(n_rows, hidden_size)`` tensor with unit last stride, zero-copy for row-strided slices."""
    if tensor.stride(-1) == 1:
        try:
            view_2d = tensor.view(n_rows, hidden_size)
        except RuntimeError:
            view_2d = None
        if view_2d is not None and view_2d.stride(1) == 1:
            return view_2d
    out = tensor.reshape(n_rows, hidden_size)
    return out if out.stride(1) == 1 else out.contiguous()


def _try_view_2d_writable(
    tensor: torch.Tensor,
    n_rows: int,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Return a zero-copy 2D ``(n_rows, hidden_size)`` view with unit last stride if ``tensor`` can be written directly."""
    if tensor.device != device or tensor.dtype != dtype or tensor.stride(-1) != 1 or tensor.numel() != n_rows * hidden_size:
        return None
    try:
        view_2d = tensor.view(n_rows, hidden_size)
    except RuntimeError:
        return None
    return view_2d if view_2d.stride(1) == 1 else None


def _is_row_aligned_16b(tensor_2d: torch.Tensor, align_elems: int, group_aligned: bool) -> bool:
    return (
        align_elems > 1
        and group_aligned
        and (tensor_2d.data_ptr() & 15) == 0
        and (tensor_2d.stride(0) % align_elems) == 0
    )


def supports_grouped_rms_norm_gated_spec(hidden_size: int, weight: torch.Tensor, group_size: int) -> bool:
    """Whether the single-pass Triton grouped gated RMSNorm kernel supports ``(hidden_size, weight, group_size)``."""
    return (
        group_size >= 1
        and group_size <= _MAX_SINGLE_PASS_GROUP
        and hidden_size % group_size == 0
        and weight.is_cuda
        and weight.ndim == 1
        and weight.shape[0] == hidden_size
    )


def supports_grouped_rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
) -> bool:
    """Whether the single-pass Triton grouped gated RMSNorm kernel applies to these tensors."""
    return (
        hidden_states.is_cuda
        and hidden_states.numel() > 0
        and supports_grouped_rms_norm_gated_spec(hidden_states.shape[-1], weight, group_size)
    )


def grouped_rms_norm_gated_fwd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fused grouped gated RMSNorm forward, returning ``(out, x_2d, weight_c, rstd, gate_2d)``."""
    orig_shape = hidden_states.shape
    hidden_size = orig_shape[-1]
    n_rows = hidden_states.numel() // hidden_size
    n_groups = hidden_size // group_size

    x_2d = _as_2d_unit_last_stride(hidden_states, n_rows, hidden_size)
    weight_c = weight if weight.is_contiguous() else weight.contiguous()

    has_gate = gate is not None
    gate_2d = _as_2d_unit_last_stride(gate, n_rows, hidden_size) if has_gate else x_2d

    out_dtype = weight_c.dtype if weight_c.dtype == x_2d.dtype else torch.promote_types(weight_c.dtype, x_2d.dtype)
    out = torch.empty((n_rows, hidden_size), device=x_2d.device, dtype=out_dtype)
    rstd = torch.empty((n_rows, n_groups), device=x_2d.device, dtype=torch.float32)

    block_g = triton.next_power_of_2(group_size)
    exact_g = group_size == block_g
    num_warps = 4 if block_g <= 512 else 8
    align_elems = max(1, 16 // max(x_2d.element_size(), out.element_size()))
    group_aligned = (group_size % align_elems) == 0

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
        EXACT_G=exact_g,
        ALIGN_ELEMS=align_elems,
        ALIGNED_X=_is_row_aligned_16b(x_2d, align_elems, group_aligned),
        ALIGNED_G=_is_row_aligned_16b(gate_2d, align_elems, group_aligned) if has_gate else False,
        ALIGNED_OUT=_is_row_aligned_16b(out, align_elems, group_aligned),
        num_warps=num_warps,
    )
    return out.view(orig_shape), x_2d, weight_c, rstd, (gate_2d if has_gate else None)


def grouped_rms_norm_gated_bwd(
    grad_output: torch.Tensor,
    x_2d: torch.Tensor,
    weight_c: torch.Tensor,
    rstd: torch.Tensor,
    gate_saved: torch.Tensor | None,
    group_size: int,
    orig_shape: tuple[int, ...],
    weight_dtype: torch.dtype,
    *,
    dx_out: torch.Tensor | None = None,
    dgate_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fused grouped gated RMSNorm backward, optionally writing directly into ``dx_out`` and ``dgate_out`` views."""
    n_rows, hidden_size = x_2d.shape
    n_groups = hidden_size // group_size
    has_gate = gate_saved is not None

    dy_2d = _as_2d_unit_last_stride(grad_output, n_rows, hidden_size)

    dx_direct = (
        _try_view_2d_writable(dx_out, n_rows, hidden_size, x_2d.device, x_2d.dtype) if dx_out is not None else None
    )
    dx_2d = dx_direct if dx_direct is not None else torch.empty((n_rows, hidden_size), device=x_2d.device, dtype=x_2d.dtype)

    if has_gate:
        gate_2d = gate_saved
        dg_direct = (
            _try_view_2d_writable(dgate_out, n_rows, hidden_size, gate_2d.device, gate_2d.dtype)
            if dgate_out is not None
            else None
        )
        dgate_2d = (
            dg_direct
            if dg_direct is not None
            else torch.empty((n_rows, hidden_size), device=gate_2d.device, dtype=gate_2d.dtype)
        )
    else:
        gate_2d = x_2d
        dg_direct = None
        dgate_2d = dx_2d

    n_stripes = min(n_rows, _BWD_MAX_ROW_STRIPES, max(1, n_rows // _BWD_MIN_ROWS_PER_STRIPE))
    dw_part = torch.empty((n_stripes, hidden_size), device=x_2d.device, dtype=torch.float32)

    block_g = triton.next_power_of_2(group_size)
    exact_g = group_size == block_g
    num_warps = 4 if block_g <= 512 else 8
    max_esize = max(dy_2d.element_size(), x_2d.element_size(), dgate_2d.element_size())
    align_elems = max(1, 16 // max_esize)
    group_aligned = (group_size % align_elems) == 0

    _grouped_rms_norm_gated_bwd_kernel[(n_stripes, n_groups)](
        dy_2d,
        x_2d,
        gate_2d,
        weight_c,
        rstd,
        dx_2d,
        dgate_2d,
        dw_part,
        n_rows,
        n_groups,
        group_size,
        n_stripes,
        dy_2d.stride(0),
        x_2d.stride(0),
        gate_2d.stride(0),
        dx_2d.stride(0),
        dgate_2d.stride(0),
        HAS_GATE=has_gate,
        BLOCK_G=block_g,
        EXACT_G=exact_g,
        ALIGN_ELEMS=align_elems,
        ALIGNED_DY=_is_row_aligned_16b(dy_2d, align_elems, group_aligned),
        ALIGNED_X=_is_row_aligned_16b(x_2d, align_elems, group_aligned),
        ALIGNED_G=_is_row_aligned_16b(gate_2d, align_elems, group_aligned) if has_gate else False,
        ALIGNED_DX=_is_row_aligned_16b(dx_2d, align_elems, group_aligned),
        ALIGNED_DG=_is_row_aligned_16b(dgate_2d, align_elems, group_aligned) if has_gate else False,
        num_warps=num_warps,
    )

    dw_fp32 = dw_part.squeeze(0) if n_stripes == 1 else dw_part.sum(dim=0)
    dw = dw_fp32 if weight_dtype == torch.float32 else dw_fp32.to(weight_dtype)

    if dx_out is not None and dx_direct is None:
        dx_out.copy_(dx_2d.view(orig_shape))
        dx_ret = dx_out
    else:
        dx_ret = dx_out if dx_out is not None else dx_2d.view(orig_shape)

    if not has_gate:
        dgate_ret = None
    elif dgate_out is not None and dg_direct is None:
        dgate_out.copy_(dgate_2d.view(orig_shape))
        dgate_ret = dgate_out
    else:
        dgate_ret = dgate_out if dgate_out is not None else dgate_2d.view(orig_shape)

    return dx_ret, dw, dgate_ret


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
        out, x_2d, weight_c, rstd, gate_2d = grouped_rms_norm_gated_fwd(
            hidden_states, weight, group_size, eps, gate
        )
        ctx.group_size = group_size
        ctx.orig_shape = hidden_states.shape
        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(x_2d, weight_c, rstd, gate_2d)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight_c, rstd, gate_saved = ctx.saved_tensors
        dx, dw, dgate = grouped_rms_norm_gated_bwd(
            grad_output, x_2d, weight_c, rstd, gate_saved, ctx.group_size, ctx.orig_shape, ctx.weight_dtype
        )
        return dx, dw, dgate, None, None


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
    if not supports_grouped_rms_norm_gated(hidden_states, weight, group_size):
        return _reference_grouped_rms_norm_gated(hidden_states, weight, group_size, eps, gate)
    return _GroupedRMSNormGatedFunction.apply(hidden_states, weight, gate, group_size, eps)
