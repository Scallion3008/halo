"""Deterministic 1D indexed scale lookup ``scale[idx]`` with a single-launch Triton gather-reduce backward, avoiding
PyTorch's ``cub::DeviceRadixSort``-backed ``index_put_`` backward on router per-expert scales."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_N = 2048
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_bwd_cache: dict[tuple, tuple] = {}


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


# ``n_elements`` varies with batch size and sequence length; leaving it unspecialized compiles one binary for all E/N.
@triton.jit(do_not_specialize=["n_elements"])
def _indexed_scale_bwd_kernel(
    idx_ptr,
    grad_ptr,
    out_ptr,
    n_elements,
    BLOCK_N: tl.constexpr,
):
    # One program per expert scans L2-resident (idx, grad) in vectorized BLOCK_N chunks and reduces once at the end.
    expert = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, n_elements, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elements
        idx = tl.load(idx_ptr + offs, mask=mask, other=-1)
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.where(idx == expert, g, 0.0)
    tl.store(out_ptr + expert, tl.sum(acc, axis=0).to(out_ptr.dtype.element_ty))


def _indexed_scale_bwd_cuda(
    grad_out: torch.Tensor, idx: torch.Tensor, num_experts: int, scale_dtype: torch.dtype
) -> torch.Tensor:
    n_elements = idx.numel()
    if n_elements == 0 or num_experts == 0:
        return torch.zeros(num_experts, device=grad_out.device, dtype=scale_dtype)
    idx_flat = idx.view(-1) if idx.is_contiguous() else idx.reshape(-1).contiguous()
    grad_flat = grad_out.view(-1) if grad_out.is_contiguous() else grad_out.reshape(-1).contiguous()
    out = torch.empty(num_experts, device=grad_out.device, dtype=scale_dtype)
    can_direct = (
        ((idx_flat.data_ptr() | grad_flat.data_ptr() | out.data_ptr()) & 15) == 0
        and n_elements <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = grad_flat.get_device()
        key = (dev_idx, idx_flat.dtype, grad_flat.dtype, out.dtype, _BLOCK_N)
        entry = _lookup_compiled(_indexed_scale_bwd_kernel, dev_idx, _bwd_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(grad_flat.device, dev_idx)
            entry[1](
                num_experts, 1, 1, st, entry[2], entry[3], None, None, None,
                idx_flat, grad_flat, out, n_elements,
            )  # fmt: skip
            return out
    ck = _indexed_scale_bwd_kernel[(num_experts,)](
        idx_flat,
        grad_flat,
        out,
        n_elements,
        BLOCK_N=_BLOCK_N,
        num_warps=8,
    )
    if can_direct:
        _store_compiled(_indexed_scale_bwd_kernel, dev_idx, _bwd_cache, key, ck)
    return out


class _IndexedScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        ctx.num_experts = scale.shape[0]
        ctx.scale_dtype = scale.dtype
        ctx.save_for_backward(idx if ctx.needs_input_grad[0] else None)
        return scale.index_select(0, idx.reshape(-1)).view(idx.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (idx,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        if grad_out.is_cuda:
            return _indexed_scale_bwd_cuda(grad_out, idx, ctx.num_experts, ctx.scale_dtype), None
        accumulate = torch.promote_types(ctx.scale_dtype, torch.float32)
        grad_scale = torch.zeros(ctx.num_experts, device=grad_out.device, dtype=accumulate)
        if idx.numel():
            grad_scale.index_add_(0, idx.reshape(-1), grad_out.reshape(-1).to(accumulate))
        return grad_scale.to(ctx.scale_dtype), None


def indexed_scale(scale: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather 1D ``scale[idx]`` with an atomic-free, radix-sort-free fp32 gather-reduce backward."""
    return _IndexedScale.apply(scale, idx)


def warm_indexed_scale_kernel(num_experts: int, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile :func:`_indexed_scale_bwd_kernel` for ``dtype`` on zero operands."""
    if device.type != "cuda":
        return
    idx = torch.zeros((16,), dtype=torch.long, device=device)
    grad = torch.zeros((16,), dtype=dtype, device=device)
    _indexed_scale_bwd_cuda(grad, idx, max(1, num_experts), dtype)
