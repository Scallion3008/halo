"""Vectorized fused ``(residual + hidden_states) * scalar`` for a 1-element device scalar such as Gemma-4's
``layer_scalar``, replacing PyTorch's non-vectorized broadcast multiply."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_ELEMENTS = 2048
_NUM_WARPS = 4
# Below this element count PyTorch's small-launch eager path is at least as fast as a Triton launch.
_SCALAR_MUL_MIN_ELEMENTS = 4 * 1024 * 1024


@triton.jit(do_not_specialize=["n_elements"])
def _add_scalar_mul_fwd_kernel(
    a_ptr,
    b_ptr,
    scalar_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), 8), 8)
    s = tl.load(scalar_ptr).to(tl.float32)
    if EVEN:
        a = tl.load(a_ptr + base + offs, eviction_policy="evict_first")
        b = tl.load(b_ptr + base + offs, eviction_policy="evict_first")
        out = ((a + b).to(tl.float32) * s).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + base + offs, out, eviction_policy="evict_first")
    else:
        mask = (base + offs) < n_elements
        a = tl.load(a_ptr + base + offs, mask=mask, eviction_policy="evict_first")
        b = tl.load(b_ptr + base + offs, mask=mask, eviction_policy="evict_first")
        out = ((a + b).to(tl.float32) * s).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + base + offs, out, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _scalar_mul_bwd_kernel(
    dy_ptr,
    scalar_ptr,
    dx_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), 8), 8)
    s = tl.load(scalar_ptr).to(tl.float32)
    if EVEN:
        dy = tl.load(dy_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
        dx = (dy * s).to(dx_ptr.dtype.element_ty)
        tl.store(dx_ptr + base + offs, dx, eviction_policy="evict_first")
    else:
        mask = (base + offs) < n_elements
        dy = tl.load(dy_ptr + base + offs, mask=mask, eviction_policy="evict_first").to(tl.float32)
        dx = (dy * s).to(dx_ptr.dtype.element_ty)
        tl.store(dx_ptr + base + offs, dx, mask=mask, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_elements"])
def _add_scalar_mul_bwd_with_scalar_grad_kernel(
    dy_ptr,
    a_ptr,
    b_ptr,
    scalar_ptr,
    dx_ptr,
    partial_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    WRITE_DX: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), 8), 8)
    s = tl.load(scalar_ptr).to(tl.float32)
    if EVEN:
        dy = tl.load(dy_ptr + base + offs, eviction_policy="evict_first").to(tl.float32)
        a = tl.load(a_ptr + base + offs, eviction_policy="evict_first")
        b = tl.load(b_ptr + base + offs, eviction_policy="evict_first")
        ab = (a + b).to(tl.float32)
        if WRITE_DX:
            tl.store(dx_ptr + base + offs, (dy * s).to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
        tl.store(partial_ptr + pid, tl.sum(dy * ab, axis=0))
    else:
        mask = (base + offs) < n_elements
        dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        a = tl.load(a_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first")
        b = tl.load(b_ptr + base + offs, mask=mask, other=0.0, eviction_policy="evict_first")
        ab = (a + b).to(tl.float32)
        if WRITE_DX:
            tl.store(
                dx_ptr + base + offs, (dy * s).to(dx_ptr.dtype.element_ty), mask=mask, eviction_policy="evict_first"
            )
        tl.store(partial_ptr + pid, tl.sum(dy * ab, axis=0))


class _FusedResidualAddScalarMul(torch.autograd.Function):
    """Fused ``(a + b) * scalar`` (cast to ``a.dtype``) for a 1-element scalar tensor. Saves only ``scalar`` when
    ``scalar`` requires no gradient."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, scalar: torch.Tensor) -> torch.Tensor:
        a = a.contiguous()
        b = b.contiguous()
        scalar = scalar.contiguous()
        n = a.numel()
        out = torch.empty_like(a)
        if n > 0:
            grid = (triton.cdiv(n, _BLOCK_ELEMENTS),)
            _add_scalar_mul_fwd_kernel[grid](
                a,
                b,
                scalar,
                out,
                n,
                BLOCK=_BLOCK_ELEMENTS,
                EVEN=(n % _BLOCK_ELEMENTS == 0),
                num_warps=_NUM_WARPS,
            )
        needs_scalar_grad = ctx.needs_input_grad[2]
        ctx.save_for_backward(
            a if needs_scalar_grad else None,
            b if needs_scalar_grad else None,
            scalar,
        )
        ctx.scalar_shape = scalar.shape
        ctx.scalar_dtype = scalar.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b, scalar = ctx.saved_tensors
        needs_a, needs_b, needs_scalar = ctx.needs_input_grad
        needs_ab = needs_a or needs_b
        if not (needs_ab or needs_scalar):
            return None, None, None
        grad_out = grad_out.contiguous()
        n = grad_out.numel()
        if n == 0:
            dx = torch.empty_like(grad_out) if needs_ab else None
            ds = torch.zeros(ctx.scalar_shape, device=grad_out.device, dtype=ctx.scalar_dtype) if needs_scalar else None
            return dx if needs_a else None, dx if needs_b else None, ds

        grid_size = triton.cdiv(n, _BLOCK_ELEMENTS)
        even = n % _BLOCK_ELEMENTS == 0
        dx = torch.empty_like(grad_out) if needs_ab else None
        ds = None
        if needs_scalar:
            partials = torch.empty(grid_size, device=grad_out.device, dtype=torch.float32)
            _add_scalar_mul_bwd_with_scalar_grad_kernel[(grid_size,)](
                grad_out,
                a,
                b,
                scalar,
                dx if needs_ab else grad_out,
                partials,
                n,
                BLOCK=_BLOCK_ELEMENTS,
                EVEN=even,
                WRITE_DX=needs_ab,
                num_warps=_NUM_WARPS,
            )
            ds = partials.sum().to(ctx.scalar_dtype).view(ctx.scalar_shape)
        else:
            _scalar_mul_bwd_kernel[(grid_size,)](
                grad_out,
                scalar,
                dx,
                n,
                BLOCK=_BLOCK_ELEMENTS,
                EVEN=even,
                num_warps=_NUM_WARPS,
            )
        return dx if needs_a else None, dx if needs_b else None, ds


def fused_residual_add_scalar_mul(
    residual: torch.Tensor, hidden_states: torch.Tensor, scalar: torch.Tensor
) -> torch.Tensor:
    """Compute ``(residual + hidden_states) * scalar`` (in ``hidden_states.dtype``, matching ``*= scalar``) through
    a vectorized Triton kernel on CUDA for large tensors and a 1-element scalar, falling back to eager otherwise."""
    if (
        residual.is_cuda
        and hidden_states.is_cuda
        and scalar.is_cuda
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and scalar.numel() == 1
        and residual.numel() >= _SCALAR_MUL_MIN_ELEMENTS
        and not torch.compiler.is_compiling()
    ):
        return _FusedResidualAddScalarMul.apply(residual, hidden_states, scalar)
    out = residual + hidden_states
    if scalar.requires_grad:
        return (out * scalar).to(out.dtype)
    out *= scalar
    return out


def warm_scalar_mul_kernels(
    device: torch.device, dtype: torch.dtype, scalar_dtype: torch.dtype | None = None
) -> None:
    """Precompile the aligned and unaligned forward/backward binaries ahead of DeepEP dispatch."""
    if device.type != "cuda":
        return
    s_dtype = dtype if scalar_dtype is None else scalar_dtype
    scalar = torch.ones((1,), device=device, dtype=s_dtype)
    for n in (_BLOCK_ELEMENTS, _BLOCK_ELEMENTS + 8):
        a = torch.zeros(n, device=device, dtype=dtype, requires_grad=True)
        b = torch.zeros(n, device=device, dtype=dtype, requires_grad=True)
        out = _FusedResidualAddScalarMul.apply(a, b, scalar)
        torch.autograd.grad(out.sum(), (a, b))
