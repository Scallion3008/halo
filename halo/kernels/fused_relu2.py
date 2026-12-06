"""Fused ``relu2`` (``max(x, 0)^2``) Triton kernels for gateless MoE experts and shared MLPs: standalone elementwise
forward/backward plus the linear-adjoint weighted backward fused with routing-weight gradients."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

logger = logging.getLogger(__name__)

# ``HALO_FUSED_RELU2=0`` runs relu2 and gateless Nemotron expert compute eagerly on CUDA too.
_FUSED_RELU2_ENABLED = env_flag("HALO_FUSED_RELU2", True)

# Both saturating tails, both signs, zero and near-zero; separates relu2 from every other registered ACT2FN.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)

_RELU2_BLOCK_SIZE = 4096
_RELU2_NUM_WARPS = 8
_BWD_WEIGHTED_MIN_BLOCK_M = 256
_BWD_WEIGHTED_MAX_BLOCK_M = 4096


def fused_relu2_enabled() -> bool:
    return _FUSED_RELU2_ENABLED


def relu2_eager(x: torch.Tensor) -> torch.Tensor:
    """Eager ``max(x, 0)^2`` keeping ``x.dtype`` under CUDA autocast (``pow(2)`` otherwise promotes bf16 to fp32)."""
    with torch.amp.autocast("cuda", enabled=False):
        return torch.pow(F.relu(x), 2)


def is_relu2_activation(act_fn: object) -> bool:
    """Bit-for-bit probe over ``_ACTIVATION_PROBE_INPUT``; behavioural, as ``ACT2FN['relu2']`` is an ``nn.Module``."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = torch.pow(F.relu(probe), 2)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against relu2; treating it as non-relu2.")
        return False


# ``n_elements`` changes every step and differs between routed and shared MLPs; unspecialized, one binary serves all.
@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Scalar int64 base + unmasked full-tile fast path keeps 128-bit vector loads/stores while supporting >2**31 elems.
    n_el = n_elements.to(tl.int64)
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    if base + BLOCK_SIZE <= n_el:
        x = tl.load((x_ptr + base) + offs).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store((out_ptr + base) + offs, r * r)
    else:
        mask = offs < (n_el - base)
        x = tl.load((x_ptr + base) + offs, mask=mask).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store((out_ptr + base) + offs, r * r, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(x_ptr, dout_ptr, dx_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    n_el = n_elements.to(tl.int64)
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    if base + BLOCK_SIZE <= n_el:
        x = tl.load((x_ptr + base) + offs).to(tl.float32)
        dout = tl.load((dout_ptr + base) + offs).to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dout, 0.0)
        tl.store((dx_ptr + base) + offs, dx)
    else:
        mask = offs < (n_el - base)
        x = tl.load((x_ptr + base) + offs, mask=mask).to(tl.float32)
        dout = tl.load((dout_ptr + base) + offs, mask=mask).to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dout, 0.0)
        tl.store((dx_ptr + base) + offs, dx, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_recompute_kernel(x_ptr, dout_ptr, dx_ptr, act_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    n_el = n_elements.to(tl.int64)
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    if base + BLOCK_SIZE <= n_el:
        x = tl.load((x_ptr + base) + offs, eviction_policy="evict_first").to(tl.float32)
        dout = tl.load((dout_ptr + base) + offs).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store((act_ptr + base) + offs, r * r)
        tl.store((dx_ptr + base) + offs, tl.where(x > 0.0, 2.0 * x * dout, 0.0))
    else:
        mask = offs < (n_el - base)
        x = tl.load((x_ptr + base) + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
        dout = tl.load((dout_ptr + base) + offs, mask=mask).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store((act_ptr + base) + offs, r * r, mask=mask)
        tl.store((dx_ptr + base) + offs, tl.where(x > 0.0, 2.0 * x * dout, 0.0), mask=mask)


# Runtime flags stay unspecialized so the one binary warmed before dispatch serves every grad combination and row count.
@triton.jit(do_not_specialize=["write_up_grad", "weight_grad", "write_h_weighted"])
def _relu2_bwd_weighted_kernel(
    up_ptr,
    u_ptr,
    weight_ptr,
    dup_ptr,
    h_weighted_ptr,
    grad_weight_ptr,
    width,
    stride_up,
    stride_u,
    stride_dup,
    write_up_grad,
    weight_grad,
    write_h_weighted,
    BLOCK_M: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    # One program per sorted row j: u[j] = g_raw[j] @ down_w.T; recomputes h[j] = relu(up[j])^2 in registers for
    # grad_w[j] = <u[j], h[j]>, dup[j] under dout = w[j] * u[j], and optionally h_weighted[j] = w[j] * h[j].
    row = tl.program_id(0).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    up_row = up_ptr + row * stride_up
    u_row = u_ptr + row * stride_u
    dup_row = dup_ptr + row * stride_dup
    hw_row = h_weighted_ptr + row * width
    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_M)
        mask = cols < width
        up = tl.load(up_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(u_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        r = tl.maximum(up, 0.0)
        h = r * r
        if write_up_grad:
            dup = tl.where(up > 0.0, 2.0 * up * (weight * u), 0.0)
            tl.store(dup_row + cols, dup, mask=mask)
        if write_h_weighted:
            tl.store(hw_row + cols, weight * h, mask=mask)
        if weight_grad:
            tl.store(grad_weight_ptr + row, tl.sum(tl.where(mask, u * h, 0.0), axis=0))
    else:
        dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in range(0, width, BLOCK_M):
            cols = start + tl.arange(0, BLOCK_M)
            mask = cols < width
            up = tl.load(up_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            u = tl.load(u_row + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r = tl.maximum(up, 0.0)
            h = r * r
            if write_up_grad:
                dup = tl.where(up > 0.0, 2.0 * up * (weight * u), 0.0)
                tl.store(dup_row + cols, dup, mask=mask)
            if write_h_weighted:
                tl.store(hw_row + cols, weight * h, mask=mask)
            if weight_grad:
                dot += tl.where(mask, u * h, 0.0)
        if weight_grad:
            tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def _relu2_forward_cuda(x: torch.Tensor) -> torch.Tensor:
    x_contig = x.contiguous()
    out = torch.empty_like(x_contig)
    n_elements = x_contig.numel()
    if n_elements > 0:
        grid = (triton.cdiv(n_elements, _RELU2_BLOCK_SIZE),)
        _relu2_fwd_kernel[grid](x_contig, out, n_elements, BLOCK_SIZE=_RELU2_BLOCK_SIZE, num_warps=_RELU2_NUM_WARPS)
    return out


def _relu2_bwd_recompute_cuda(
    x_contig: torch.Tensor, grad_act_contig: torch.Tensor, *, inplace_dx: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    act = torch.empty_like(x_contig)
    dx = grad_act_contig if inplace_dx else torch.empty_like(x_contig)
    n_elements = x_contig.numel()
    if n_elements > 0:
        grid = (triton.cdiv(n_elements, _RELU2_BLOCK_SIZE),)
        _relu2_bwd_recompute_kernel[grid](
            x_contig,
            grad_act_contig,
            dx,
            act,
            n_elements,
            BLOCK_SIZE=_RELU2_BLOCK_SIZE,
            num_warps=_RELU2_NUM_WARPS,
        )
    return dx, act


class _FusedRelu2Linear(torch.autograd.Function):
    """Fused ``F.linear(relu2(up_out), down_weight, down_bias)``: drops ``relu2(up_out)`` from saved activations and
    recomputes it alongside ``grad_up_out`` in one Triton pass during backward."""

    @staticmethod
    def forward(
        ctx,
        up_out: torch.Tensor,
        down_weight: torch.Tensor,
        down_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if torch.is_autocast_enabled("cuda"):
            compute_dtype = torch.get_autocast_dtype("cuda")
            up_c = up_out.to(compute_dtype)
            w_c = down_weight.to(compute_dtype)
            b_c = down_bias.to(compute_dtype) if down_bias is not None else None
        else:
            compute_dtype = up_out.dtype
            up_c = up_out
            w_c = down_weight
            b_c = down_bias

        act = _relu2_forward_cuda(up_c)
        out = F.linear(act, w_c, b_c)

        needs_up, needs_w, _ = ctx.needs_input_grad
        ctx.save_for_backward(
            up_out if (needs_up or needs_w) else None,
            down_weight if needs_up else None,
        )
        ctx.compute_dtype = compute_dtype
        ctx.up_shape = up_out.shape
        ctx.up_dtype = up_out.dtype
        ctx.weight_shape = down_weight.shape
        ctx.weight_dtype = down_weight.dtype
        ctx.has_bias = down_bias is not None
        ctx.bias_dtype = down_bias.dtype if down_bias is not None else None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        up_out, down_weight = ctx.saved_tensors
        needs_up, needs_w, needs_b = ctx.needs_input_grad
        out_features = ctx.weight_shape[0]

        g_2d = grad_out.to(ctx.compute_dtype).reshape(-1, out_features)
        n_rows = g_2d.shape[0]
        grad_bias = g_2d.sum(dim=0).to(ctx.bias_dtype) if (needs_b and ctx.has_bias) else None

        if n_rows == 0:
            grad_up = torch.empty(ctx.up_shape, device=grad_out.device, dtype=ctx.up_dtype) if needs_up else None
            grad_w = (
                torch.zeros(ctx.weight_shape, device=grad_out.device, dtype=ctx.weight_dtype) if needs_w else None
            )
            return grad_up, grad_w, grad_bias

        grad_up = None
        grad_w = None
        if needs_up or needs_w:
            up_2d = up_out.to(ctx.compute_dtype).reshape(n_rows, ctx.weight_shape[1]).contiguous()
            if needs_up and needs_w:
                grad_act = g_2d @ down_weight.to(ctx.compute_dtype)
                if not grad_act.is_contiguous():
                    grad_act = grad_act.contiguous()
                dx_2d, act_2d = _relu2_bwd_recompute_cuda(up_2d, grad_act, inplace_dx=True)
                grad_w = (g_2d.t() @ act_2d).to(ctx.weight_dtype)
                del act_2d
                grad_up = dx_2d.to(ctx.up_dtype).view(ctx.up_shape)
            elif needs_up:
                grad_act = g_2d @ down_weight.to(ctx.compute_dtype)
                if not grad_act.is_contiguous():
                    grad_act = grad_act.contiguous()
                n_elements = up_2d.numel()
                if n_elements > 0:
                    grid = (triton.cdiv(n_elements, _RELU2_BLOCK_SIZE),)
                    _relu2_bwd_kernel[grid](
                        up_2d,
                        grad_act,
                        grad_act,
                        n_elements,
                        BLOCK_SIZE=_RELU2_BLOCK_SIZE,
                        num_warps=_RELU2_NUM_WARPS,
                    )
                grad_up = grad_act.to(ctx.up_dtype).view(ctx.up_shape)
            else:
                act_2d = _relu2_forward_cuda(up_2d)
                grad_w = (g_2d.t() @ act_2d).to(ctx.weight_dtype)
                del act_2d

        return grad_up, grad_w, grad_bias


class _FusedRelu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_contig = x.contiguous()
        ctx.save_for_backward(x_contig)
        return _relu2_forward_cuda(x_contig)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_contig,) = ctx.saved_tensors
        dx = torch.empty_like(x_contig)
        n_elements = x_contig.numel()
        if n_elements > 0:
            grad_contig = grad_out.contiguous()
            grid = (triton.cdiv(n_elements, _RELU2_BLOCK_SIZE),)
            _relu2_bwd_kernel[grid](
                x_contig, grad_contig, dx, n_elements, BLOCK_SIZE=_RELU2_BLOCK_SIZE, num_warps=_RELU2_NUM_WARPS
            )
        return dx


def relu2_forward(x: torch.Tensor) -> torch.Tensor:
    """Raw ``relu2`` forward without an autograd node, for callers that own the fused backward."""
    if x.is_cuda and fused_relu2_enabled():
        return _relu2_forward_cuda(x)
    return relu2_eager(x)


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    """Autograd-enabled ``relu2``: one Triton kernel each way on CUDA, eager fallback off CUDA or when disabled."""
    if x.is_cuda and fused_relu2_enabled():
        return _FusedRelu2.apply(x)
    return relu2_eager(x)


def fused_relu2_linear(
    up_out: torch.Tensor, down_weight: torch.Tensor, down_bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Fused ``F.linear(relu2(up_out), down_weight, down_bias)`` dropping ``relu2(up_out)`` from saved activations on
    CUDA; eager fallback off CUDA or when ``HALO_FUSED_RELU2=0``."""
    if up_out.is_cuda and fused_relu2_enabled():
        return _FusedRelu2Linear.apply(up_out, down_weight, down_bias)
    return F.linear(relu2_eager(up_out), down_weight, down_bias)


class FusedRelu2(nn.Module):
    """Stateless ``nn.Module`` wrapper around :func:`fused_relu2` for replacing a module's ``act_fn`` child."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_relu2(x)


def relu2_bwd_weighted(
    up: torch.Tensor,
    u: torch.Tensor,
    weights: torch.Tensor,
    dup: torch.Tensor | None,
    *,
    write_up_grad: bool = True,
    weight_grad: bool = True,
    needs_h_weighted: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fused linear-adjoint ``relu2`` backward from ``u = g_raw @ down_w.T`` and routing ``weights``.
    Writes ``dup`` in place when ``write_up_grad`` is True and returns ``(grad_weights, h_weighted)``."""
    n_rows, width = up.shape
    if n_rows == 0:
        grad_w = torch.empty(0, device=up.device, dtype=weights.dtype) if weight_grad else None
        h_w = torch.empty((0, width), device=up.device, dtype=up.dtype) if needs_h_weighted else None
        return grad_w, h_w
    if not up.is_cuda:
        with torch.enable_grad():
            p = up.detach().requires_grad_(write_up_grad)
            h = relu2_eager(p)
            grad_p = torch.autograd.grad(h, (p,), u * weights.unsqueeze(-1).to(u.dtype))[0] if write_up_grad else None
        accumulate = torch.promote_types(u.dtype, torch.float32)
        grad_w = (u.to(accumulate) * h.detach().to(accumulate)).sum(-1).to(weights.dtype) if weight_grad else None
        h_w = (h.detach() * weights.unsqueeze(-1).to(h.dtype)).to(up.dtype) if needs_h_weighted else None
        if write_up_grad:
            assert dup is not None and grad_p is not None
            dup.copy_(grad_p)
        return grad_w, h_w

    if up.stride(-1) != 1:
        up = up.contiguous()
    u = u.contiguous()
    weights = weights.contiguous()
    h_weighted = torch.empty((n_rows, width), device=up.device, dtype=up.dtype) if needs_h_weighted else None
    grad_weights = torch.empty(n_rows if weight_grad else 0, device=up.device, dtype=torch.float32)
    # Typed, aligned dummy pointers when a branch is off keep pointer dtype/alignment identical to the warmed binary.
    dup_buf = dup if write_up_grad and dup is not None else up
    block_m = min(_BWD_WEIGHTED_MAX_BLOCK_M, max(_BWD_WEIGHTED_MIN_BLOCK_M, triton.next_power_of_2(width)))
    _relu2_bwd_weighted_kernel[(n_rows,)](
        up,
        u,
        weights,
        dup_buf,
        h_weighted if needs_h_weighted else u,
        grad_weights,
        width,
        up.stride(0),
        u.stride(0),
        dup_buf.stride(0),
        write_up_grad=int(write_up_grad),
        weight_grad=int(weight_grad),
        write_h_weighted=int(needs_h_weighted),
        BLOCK_M=block_m,
        SINGLE_TILE=width <= block_m,
        num_warps=8 if block_m >= 2048 else 4,
    )
    return grad_weights.to(weights.dtype) if weight_grad else None, h_weighted


def warm_relu2_bwd_weighted(num_rows: int, width: int, *, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile :func:`_relu2_bwd_weighted_kernel` on zero operands in the layer's exact stride layout."""
    up = torch.zeros((num_rows, width), device=device, dtype=dtype)
    dup = torch.empty_like(up)
    u = torch.zeros((num_rows, width), device=device, dtype=dtype)
    weights = torch.zeros((num_rows,), device=device, dtype=dtype)
    relu2_bwd_weighted(up, u, weights, dup)


def warm_relu2_linear(*, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile :func:`_relu2_bwd_recompute_kernel` (shape-agnostic) ahead of the first EP dispatch."""
    if device.type != "cuda" or not fused_relu2_enabled():
        return
    x = torch.zeros((16,), device=device, dtype=dtype)
    dout = torch.zeros((16,), device=device, dtype=dtype)
    _relu2_bwd_recompute_cuda(x, dout, inplace_dx=True)
