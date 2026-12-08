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
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_fwd_cache: dict[tuple, tuple] = {}
_bwd_cache: dict[tuple, tuple] = {}
_bwd_sg_cache: dict[tuple, tuple] = {}
_partials_scratch: dict[tuple[int, int], torch.Tensor] = {}


def _cuda_stream_ptr(device: torch.device, dev_idx: int) -> int:
    if _get_raw_stream is not None:
        return _get_raw_stream(dev_idx)
    return torch.cuda.current_stream(device).cuda_stream


def _lookup_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple) -> tuple | None:
    entry = cache.get(key)
    if entry is not None:
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None and dev_entry[0] is entry[0] and dev_entry[0]:
                return entry
    return None


def _store_compiled(kernel, dev_idx: int, cache: dict[tuple, tuple], key: tuple, ck) -> None:
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        dev_caches = getattr(kernel, "device_caches", None)
        if dev_caches is not None:
            dev_entry = dev_caches.get(dev_idx)
            if dev_entry is not None:
                cache[key] = (dev_entry[0], ck.run, ck.function, ck.packed_metadata)


def _stream_partials(device: torch.device, dev_idx: int, stream_ptr: int, grid_size: int) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(grid_size, device=device, dtype=torch.float32)
    key = (dev_idx, stream_ptr)
    buf = _partials_scratch.get(key)
    if buf is None or buf.numel() < grid_size:
        buf = torch.empty(grid_size, device=device, dtype=torch.float32)
        _partials_scratch[key] = buf
    return buf[:grid_size]


@triton.jit(do_not_specialize=["n_elements"], do_not_specialize_on_alignment=["scalar_ptr"])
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


@triton.jit(do_not_specialize=["n_elements"], do_not_specialize_on_alignment=["scalar_ptr"])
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


@triton.jit(do_not_specialize=["n_elements"], do_not_specialize_on_alignment=["scalar_ptr"])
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
        if not a.is_contiguous():
            a = a.contiguous()
        if not b.is_contiguous():
            b = b.contiguous()
        if not scalar.is_contiguous():
            scalar = scalar.contiguous()
        n = a.numel()
        out = torch.empty_like(a)
        if n > 0:
            grid_size = (n + _BLOCK_ELEMENTS - 1) // _BLOCK_ELEMENTS
            even = (n & (_BLOCK_ELEMENTS - 1)) == 0
            can_direct = (
                ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0
                and n <= _INT32_MAX
                and not torch.compiler.is_compiling()
            )
            launched = False
            if can_direct:
                dev_idx = a.get_device()
                key = (dev_idx, a.dtype, scalar.dtype, _BLOCK_ELEMENTS, even, _NUM_WARPS)
                entry = _lookup_compiled(_add_scalar_mul_fwd_kernel, dev_idx, _fwd_cache, key)
                if entry is not None:
                    st = _cuda_stream_ptr(a.device, dev_idx)
                    entry[1](
                        grid_size, 1, 1, st, entry[2], entry[3], None, None, None,
                        a, b, scalar, out, n,
                    )  # fmt: skip
                    launched = True
            if not launched:
                ck = _add_scalar_mul_fwd_kernel[(grid_size,)](
                    a,
                    b,
                    scalar,
                    out,
                    n,
                    BLOCK=_BLOCK_ELEMENTS,
                    EVEN=even,
                    num_warps=_NUM_WARPS,
                )
                if can_direct:
                    _store_compiled(_add_scalar_mul_fwd_kernel, dev_idx, _fwd_cache, key, ck)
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
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        n = grad_out.numel()
        if n == 0:
            dx = torch.empty_like(grad_out) if needs_ab else None
            ds = torch.zeros(ctx.scalar_shape, device=grad_out.device, dtype=ctx.scalar_dtype) if needs_scalar else None
            return dx if needs_a else None, dx if needs_b else None, ds

        grid_size = (n + _BLOCK_ELEMENTS - 1) // _BLOCK_ELEMENTS
        even = (n & (_BLOCK_ELEMENTS - 1)) == 0
        dx = torch.empty_like(grad_out) if needs_ab else None
        ds = None
        dev = grad_out.device
        dev_idx = grad_out.get_device()
        st = _cuda_stream_ptr(dev, dev_idx)
        if needs_scalar:
            partials = _stream_partials(dev, dev_idx, st, grid_size)
            dx_arg = dx if needs_ab else grad_out
            can_direct = (
                ((grad_out.data_ptr() | a.data_ptr() | b.data_ptr() | dx_arg.data_ptr() | partials.data_ptr()) & 15)
                == 0
                and n <= _INT32_MAX
                and not torch.compiler.is_compiling()
            )
            launched = False
            if can_direct:
                key = (dev_idx, grad_out.dtype, scalar.dtype, _BLOCK_ELEMENTS, even, needs_ab, _NUM_WARPS)
                entry = _lookup_compiled(_add_scalar_mul_bwd_with_scalar_grad_kernel, dev_idx, _bwd_sg_cache, key)
                if entry is not None:
                    entry[1](
                        grid_size, 1, 1, st, entry[2], entry[3], None, None, None,
                        grad_out, a, b, scalar, dx_arg, partials, n,
                    )  # fmt: skip
                    launched = True
            if not launched:
                ck = _add_scalar_mul_bwd_with_scalar_grad_kernel[(grid_size,)](
                    grad_out,
                    a,
                    b,
                    scalar,
                    dx_arg,
                    partials,
                    n,
                    BLOCK=_BLOCK_ELEMENTS,
                    EVEN=even,
                    WRITE_DX=needs_ab,
                    num_warps=_NUM_WARPS,
                )
                if can_direct:
                    _store_compiled(_add_scalar_mul_bwd_with_scalar_grad_kernel, dev_idx, _bwd_sg_cache, key, ck)
            ds = partials.sum().to(ctx.scalar_dtype).view(ctx.scalar_shape)
        else:
            can_direct = (
                ((grad_out.data_ptr() | dx.data_ptr()) & 15) == 0
                and n <= _INT32_MAX
                and not torch.compiler.is_compiling()
            )
            launched = False
            if can_direct:
                key = (dev_idx, grad_out.dtype, scalar.dtype, _BLOCK_ELEMENTS, even, _NUM_WARPS)
                entry = _lookup_compiled(_scalar_mul_bwd_kernel, dev_idx, _bwd_cache, key)
                if entry is not None:
                    entry[1](
                        grid_size, 1, 1, st, entry[2], entry[3], None, None, None,
                        grad_out, scalar, dx, n,
                    )  # fmt: skip
                    launched = True
            if not launched:
                ck = _scalar_mul_bwd_kernel[(grid_size,)](
                    grad_out,
                    scalar,
                    dx,
                    n,
                    BLOCK=_BLOCK_ELEMENTS,
                    EVEN=even,
                    num_warps=_NUM_WARPS,
                )
                if can_direct:
                    _store_compiled(_scalar_mul_bwd_kernel, dev_idx, _bwd_cache, key, ck)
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
