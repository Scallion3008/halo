"""Deterministic 1D indexed scale lookup ``scale[idx]`` with an O(N) two-pass atomic-free Triton chunked
histogram-reduce backward, avoiding both PyTorch's ``cub::DeviceRadixSort``-backed ``index_put_`` backward and the
O(E * N) scan amplification of one-program-per-expert reductions."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

_BLOCK_N = 256
_BLOCK_E = 16
_REDUCE_BLOCK_C = 64
_REDUCE_BLOCK_E = 32
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_bwd_cache: dict[tuple, tuple] = {}
_reduce_cache: dict[tuple, tuple] = {}
# Stream-local reusable fp32 partials scratchpad keyed by ``(dev_idx, cuda_stream_ptr)``.
_bwd_partials_scratch: dict[tuple[int, int], torch.Tensor] = {}


@functools.cache
def _sm_count(dev_idx: int) -> int:
    return torch.cuda.get_device_properties(dev_idx).multi_processor_count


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


def _stream_partials(
    device: torch.device, dev_idx: int, stream_ptr: int, n_chunks: int, num_experts: int
) -> torch.Tensor:
    needed = n_chunks * num_experts
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((n_chunks, num_experts), dtype=torch.float32, device=device)
    key = (dev_idx, stream_ptr)
    buf = _bwd_partials_scratch.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.float32, device=device)
        _bwd_partials_scratch[key] = buf
    return buf[:needed].view(n_chunks, num_experts)


def _num_chunks(n_elements: int, dev_idx: int) -> int:
    max_chunks = max(1, _sm_count(dev_idx) // 2)
    return min(max_chunks, max(1, (n_elements + _BLOCK_N - 1) // _BLOCK_N))


# ``n_elements`` and ``num_experts`` vary across batches, sequence lengths, and models; leaving both unspecialized
# compiles one binary for all shapes.
@triton.jit(do_not_specialize=["n_elements", "num_experts"])
def _indexed_scale_bwd_kernel(
    idx_ptr,
    grad_ptr,
    part_ptr,
    n_elements,
    num_experts,
    BLOCK_N: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    # Pass 1: chunked 2D mask-accumulate into disjoint fp32 partials[chunk, expert] with zero atomics.
    pid_c = tl.program_id(0).to(tl.int64)
    n_chunks = tl.num_programs(0).to(tl.int64)
    pid_e = tl.program_id(1).to(tl.int64)
    chunk_size = (n_elements + n_chunks - 1) // n_chunks
    start = pid_c * chunk_size
    end = tl.minimum(start + chunk_size, n_elements)
    e_offs = (pid_e * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int32)
    e_mask = e_offs < num_experts
    acc = tl.zeros((BLOCK_N, BLOCK_E), dtype=tl.float32)
    for off in range(start, end, BLOCK_N):
        offs = off + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < end
        idx = tl.load(idx_ptr + offs, mask=mask, other=-1).to(tl.int32)
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.where(idx[:, None] == e_offs[None, :], g[:, None], 0.0)
    tl.store(part_ptr + pid_c * num_experts + e_offs.to(tl.int64), tl.sum(acc, axis=0), mask=e_mask)


@triton.jit(do_not_specialize=["n_chunks", "num_experts"])
def _indexed_scale_bwd_reduce_kernel(
    part_ptr,
    out_ptr,
    n_chunks,
    num_experts,
    BLOCK_C: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    # Pass 2: fixed-order deterministic fp32 reduction of partials[0..n_chunks-1, expert] -> out[expert].
    e_offs = tl.program_id(0).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < num_experts
    acc = tl.zeros((BLOCK_C, BLOCK_E), dtype=tl.float32)
    for c0 in range(0, n_chunks, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = (c < n_chunks)[:, None] & e_mask[None, :]
        acc += tl.load(part_ptr + c[:, None] * num_experts + e_offs[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + e_offs, tl.sum(acc, axis=0).to(out_ptr.dtype.element_ty), mask=e_mask)


def _indexed_scale_bwd_cuda(
    grad_out: torch.Tensor, idx: torch.Tensor, num_experts: int, scale_dtype: torch.dtype
) -> torch.Tensor:
    n_elements = idx.numel()
    if n_elements == 0 or num_experts == 0:
        return torch.zeros(num_experts, device=grad_out.device, dtype=scale_dtype)
    idx_flat = idx.view(-1) if idx.is_contiguous() else idx.reshape(-1).contiguous()
    grad_flat = grad_out.view(-1) if grad_out.is_contiguous() else grad_out.reshape(-1).contiguous()
    device = grad_flat.device
    dev_idx = grad_flat.get_device()
    n_chunks = _num_chunks(n_elements, dev_idx)
    grid_e = (num_experts + _BLOCK_E - 1) // _BLOCK_E
    red_blocks = (num_experts + _REDUCE_BLOCK_E - 1) // _REDUCE_BLOCK_E
    out = torch.empty(num_experts, device=device, dtype=scale_dtype)

    if not torch.compiler.is_compiling():
        st = _cuda_stream_ptr(device, dev_idx)
        partials = _stream_partials(device, dev_idx, st, n_chunks, num_experts)
        p1_direct = (
            ((idx_flat.data_ptr() | grad_flat.data_ptr() | partials.data_ptr()) & 15) == 0
            and n_elements <= _INT32_MAX
            and num_experts <= _INT32_MAX
        )
        p1_key = (dev_idx, idx_flat.dtype, grad_flat.dtype, _BLOCK_N, _BLOCK_E)
        p1_entry = _lookup_compiled(_indexed_scale_bwd_kernel, dev_idx, _bwd_cache, p1_key) if p1_direct else None
        if p1_entry is not None:
            p1_entry[1](
                n_chunks, grid_e, 1, st, p1_entry[2], p1_entry[3], None, None, None,
                idx_flat, grad_flat, partials, n_elements, num_experts,
            )  # fmt: skip
        else:
            ck1 = _indexed_scale_bwd_kernel[(n_chunks, grid_e)](
                idx_flat,
                grad_flat,
                partials,
                n_elements,
                num_experts,
                BLOCK_N=_BLOCK_N,
                BLOCK_E=_BLOCK_E,
                num_warps=4,
            )
            if p1_direct:
                _store_compiled(_indexed_scale_bwd_kernel, dev_idx, _bwd_cache, p1_key, ck1)

        p2_direct = (
            ((partials.data_ptr() | out.data_ptr()) & 15) == 0 and n_chunks <= _INT32_MAX and num_experts <= _INT32_MAX
        )
        p2_key = (dev_idx, out.dtype, _REDUCE_BLOCK_C, _REDUCE_BLOCK_E)
        p2_entry = (
            _lookup_compiled(_indexed_scale_bwd_reduce_kernel, dev_idx, _reduce_cache, p2_key) if p2_direct else None
        )
        if p2_entry is not None:
            p2_entry[1](
                red_blocks, 1, 1, st, p2_entry[2], p2_entry[3], None, None, None,
                partials, out, n_chunks, num_experts,
            )  # fmt: skip
        else:
            ck2 = _indexed_scale_bwd_reduce_kernel[(red_blocks,)](
                partials,
                out,
                n_chunks,
                num_experts,
                BLOCK_C=_REDUCE_BLOCK_C,
                BLOCK_E=_REDUCE_BLOCK_E,
                num_warps=4,
            )
            if p2_direct:
                _store_compiled(_indexed_scale_bwd_reduce_kernel, dev_idx, _reduce_cache, p2_key, ck2)
        return out

    partials = torch.empty((n_chunks, num_experts), dtype=torch.float32, device=device)
    _indexed_scale_bwd_kernel[(n_chunks, grid_e)](
        idx_flat,
        grad_flat,
        partials,
        n_elements,
        num_experts,
        BLOCK_N=_BLOCK_N,
        BLOCK_E=_BLOCK_E,
        num_warps=4,
    )
    _indexed_scale_bwd_reduce_kernel[(red_blocks,)](
        partials,
        out,
        n_chunks,
        num_experts,
        BLOCK_C=_REDUCE_BLOCK_C,
        BLOCK_E=_REDUCE_BLOCK_E,
        num_warps=4,
    )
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
    """Precompile :func:`_indexed_scale_bwd_kernel` and :func:`_indexed_scale_bwd_reduce_kernel` for ``dtype``."""
    if device.type != "cuda":
        return
    idx = torch.zeros((16,), dtype=torch.long, device=device)
    grad = torch.zeros((16,), dtype=dtype, device=device)
    _indexed_scale_bwd_cuda(grad, idx, max(1, num_experts), dtype)
