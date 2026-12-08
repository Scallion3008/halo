"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

_GATHER_MIN_BLOCK_H = 256
_GATHER_MAX_BLOCK_H = 1024
_BWD_MIN_BLOCK_H = 1024
_BWD_MAX_BLOCK_H = 4096
# Multi-row Triton gather tile: 8 rows x 512 cols x 2 warps issues 128-bit vector loads/stores and keeps src in L2.
_ROW_GATHER_ROWS = 8
_ROW_GATHER_BLOCK_H = 512
_ROW_GATHER_NUM_WARPS = 2
# Below this output element count ATen index_select's lower launch latency matches or beats Triton.
_TRITON_GATHER_MIN_ELEMENTS = 32_000_000
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_gather_rows_cache: dict[tuple, tuple] = {}
_gather_reduce_cache: dict[tuple, tuple] = {}
_weighted_unpermute_bwd_cache: dict[tuple, tuple] = {}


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


# ``n_out`` and ``src_row_stride`` vary per dispatch / wire padding; one binary per alignment class serves all.
@triton.jit(do_not_specialize=["n_out", "src_row_stride"])
def _gather_rows_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    n_out,
    hidden,
    src_row_stride,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED_8: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    col0 = tl.program_id(1) * BLOCK_H
    if ALIGNED_8:
        cols = tl.max_contiguous(tl.multiple_of(col0 + tl.arange(0, BLOCK_H), 8), 8)
    else:
        cols = col0 + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    for r in tl.static_range(ROWS):
        row = row0 + r
        if row < n_out:
            src_row = tl.load(idx_ptr + row).to(tl.int64)
            if ALIGNED_8:
                src_base = src_ptr + tl.multiple_of(src_row * src_row_stride, 8)
                out_base = out_ptr + tl.multiple_of(row * hidden, 8)
            else:
                src_base = src_ptr + src_row * src_row_stride
                out_base = out_ptr + row * hidden
            vals = tl.load(src_base + cols, mask=col_mask, eviction_policy="evict_last")
            tl.store(out_base + cols, vals, mask=col_mask, eviction_policy="evict_first")


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ALIGNED_8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    out_base = out_ptr + (tl.multiple_of(row * hidden, 8) if ALIGNED_8 else row * hidden)
    for col0 in range(0, hidden, BLOCK_H):
        if ALIGNED_8:
            cols = tl.max_contiguous(tl.multiple_of(col0 + tl.arange(0, BLOCK_H), 8), 8)
        else:
            cols = col0 + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        # Unroll pairs to keep two source rows in flight while preserving sequential fp32 accumulation order.
        for k in tl.static_range(0, TOP_K - 1, 2):
            r0 = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
            r1 = tl.load(inv_map_ptr + row * TOP_K + k + 1).to(tl.int64)
            v0_valid = r0 < n_src
            v1_valid = r1 < n_src
            if v0_valid and v1_valid:
                b0 = src_ptr + (tl.multiple_of(r0 * hidden, 8) if ALIGNED_8 else r0 * hidden)
                b1 = src_ptr + (tl.multiple_of(r1 * hidden, 8) if ALIGNED_8 else r1 * hidden)
                v0 = tl.load(b0 + cols, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                v1 = tl.load(b1 + cols, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_WEIGHT:
                    w0 = tl.load(weight_ptr + r0).to(tl.float32)
                    w1 = tl.load(weight_ptr + r1).to(tl.float32)
                    acc += v0 * w0
                    acc += v1 * w1
                else:
                    acc += v0
                    acc += v1
            else:
                if v0_valid:
                    b0 = src_ptr + (tl.multiple_of(r0 * hidden, 8) if ALIGNED_8 else r0 * hidden)
                    v0 = tl.load(b0 + cols, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    if HAS_WEIGHT:
                        v0 = v0 * tl.load(weight_ptr + r0).to(tl.float32)
                    acc += v0
                if v1_valid:
                    b1 = src_ptr + (tl.multiple_of(r1 * hidden, 8) if ALIGNED_8 else r1 * hidden)
                    v1 = tl.load(b1 + cols, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                    if HAS_WEIGHT:
                        v1 = v1 * tl.load(weight_ptr + r1).to(tl.float32)
                    acc += v1
        if TOP_K % 2 == 1:
            rl = tl.load(inv_map_ptr + row * TOP_K + (TOP_K - 1)).to(tl.int64)
            if rl < n_src:
                bl = src_ptr + (tl.multiple_of(rl * hidden, 8) if ALIGNED_8 else rl * hidden)
                vl = tl.load(bl + cols, mask=col_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_WEIGHT:
                    vl = vl * tl.load(weight_ptr + rl).to(tl.float32)
                acc += vl
        tl.store(out_base + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(
                expert_out_ptr + row * hidden + cols,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            tl.store(grad_weight_ptr + row, tl.sum(grad * y, axis=0))
    else:
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
            if weight_grad:
                y = tl.load(
                    expert_out_ptr + row * hidden + cols,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dot += grad * y
        if weight_grad:
            tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_rows_triton(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather rows ``src[idx]`` with the multi-row Triton kernel; handles row-strided ``src`` in place."""
    n_out = idx.shape[0]
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0 or hidden == 0:
        return out
    if src.stride(-1) != 1:
        src = src.contiguous()
    if not idx.is_contiguous():
        idx = idx.contiguous()
    src_row_stride = src.stride(0)
    gx = (n_out + _ROW_GATHER_ROWS - 1) // _ROW_GATHER_ROWS
    gy = (hidden + _ROW_GATHER_BLOCK_H - 1) // _ROW_GATHER_BLOCK_H
    aligned_8 = (hidden & 7) == 0 and (src_row_stride & 7) == 0
    can_direct = (
        ((src.data_ptr() | idx.data_ptr() | out.data_ptr()) & 15) == 0
        and hidden != 1
        and n_out <= _INT32_MAX
        and 0 <= src_row_stride <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = src.get_device()
        key = (
            dev_idx,
            src.dtype,
            idx.dtype,
            (hidden & 15) == 0,
            _ROW_GATHER_ROWS,
            _ROW_GATHER_BLOCK_H,
            aligned_8,
            _ROW_GATHER_NUM_WARPS,
        )
        entry = _lookup_compiled(_gather_rows_kernel, dev_idx, _gather_rows_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(src.device, dev_idx)
            entry[1](
                gx, gy, 1, st, entry[2], entry[3], None, None, None,
                src, idx, out, n_out, hidden, src_row_stride,
            )  # fmt: skip
            return out
    ck = _gather_rows_kernel[(gx, gy)](
        src,
        idx,
        out,
        n_out,
        hidden,
        src_row_stride,
        ROWS=_ROW_GATHER_ROWS,
        BLOCK_H=_ROW_GATHER_BLOCK_H,
        ALIGNED_8=aligned_8,
        num_warps=_ROW_GATHER_NUM_WARPS,
    )
    if can_direct:
        _store_compiled(_gather_rows_kernel, dev_idx, _gather_rows_cache, key, ck)
    return out


def gather_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``src.index_select(0, idx)`` through the multi-row Triton gather on large CUDA shapes (avoiding a contiguous
    copy on DeepEP's row-strided transport buffer), falling back to ``index_select`` off CUDA or on small shapes."""
    if (
        src.is_cuda
        and src.ndim == 2
        and src.stride(-1) == 1
        and idx.shape[0] * src.shape[-1] >= _TRITON_GATHER_MIN_ELEMENTS
        and not torch.compiler.is_compiling()
    ):
        return _gather_rows_triton(src, idx)
    return src.index_select(0, idx)


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0 or hidden == 0:
        return out
    if not src.is_contiguous():
        src = src.contiguous()
    if not inv_map.is_contiguous():
        inv_map = inv_map.contiguous()
    has_weight = weight is not None
    weight_arg = src if not has_weight else (weight if weight.is_contiguous() else weight.contiguous())
    block_h = min(_GATHER_MAX_BLOCK_H, max(_GATHER_MIN_BLOCK_H, triton.next_power_of_2(hidden)))
    num_warps = 4 if block_h >= 1024 else 2
    aligned_8 = (hidden & 7) == 0
    n_src = src.shape[0]
    can_direct = (
        ((src.data_ptr() | weight_arg.data_ptr() | inv_map.data_ptr() | out.data_ptr()) & 15) == 0
        and hidden != 1
        and n_src <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        dev_idx = src.get_device()
        key = (
            dev_idx,
            src.dtype,
            weight_arg.dtype,
            inv_map.dtype,
            (hidden & 15) == 0,
            top_k,
            has_weight,
            block_h,
            aligned_8,
            num_warps,
        )
        entry = _lookup_compiled(_gather_reduce_kernel, dev_idx, _gather_reduce_cache, key)
        if entry is not None:
            st = _cuda_stream_ptr(src.device, dev_idx)
            entry[1](
                n_out, 1, 1, st, entry[2], entry[3], None, None, None,
                src, weight_arg, inv_map, out, n_src, hidden,
            )  # fmt: skip
            return out
    ck = _gather_reduce_kernel[(n_out,)](
        src,
        weight_arg,
        inv_map,
        out,
        n_src,
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=has_weight,
        BLOCK_H=block_h,
        ALIGNED_8=aligned_8,
        num_warps=num_warps,
    )
    if can_direct:
        _store_compiled(_gather_reduce_kernel, dev_idx, _gather_reduce_cache, key, ck)
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return gather_rows(tokens, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted and hidden:
            block_h = min(_BWD_MAX_BLOCK_H, max(_BWD_MIN_BLOCK_H, triton.next_power_of_2(hidden)))
            single_tile = hidden <= block_h
            # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
            expert_arg = expert_out if ctx.weight_grad else grad_expert
            grad_out_stride = grad_out.stride(0)
            wg_int = 1 if ctx.weight_grad else 0
            ptr_or = (
                grad_out.data_ptr()
                | expert_arg.data_ptr()
                | weights.data_ptr()
                | sorted_token_idx.data_ptr()
                | grad_expert.data_ptr()
                | grad_weights.data_ptr()
            )
            can_direct = (
                (ptr_or & 15) == 0
                and hidden != 1
                and 0 <= grad_out_stride <= _INT32_MAX
                and not torch.compiler.is_compiling()
            )
            launched = False
            if can_direct:
                dev_idx = grad_out.get_device()
                key = (
                    dev_idx,
                    grad_out.dtype,
                    weights.dtype,
                    sorted_token_idx.dtype,
                    (hidden & 15) == 0,
                    block_h,
                    single_tile,
                )
                entry = _lookup_compiled(
                    _weighted_unpermute_bwd_kernel, dev_idx, _weighted_unpermute_bwd_cache, key
                )
                if entry is not None:
                    st = _cuda_stream_ptr(grad_out.device, dev_idx)
                    entry[1](
                        n_sorted, 1, 1, st, entry[2], entry[3], None, None, None,
                        grad_out, expert_arg, weights, sorted_token_idx, grad_expert, grad_weights,
                        hidden, grad_out_stride, wg_int,
                    )  # fmt: skip
                    launched = True
            if not launched:
                ck = _weighted_unpermute_bwd_kernel[(n_sorted,)](
                    grad_out,
                    expert_arg,
                    weights,
                    sorted_token_idx,
                    grad_expert,
                    grad_weights,
                    hidden,
                    grad_out_stride,
                    wg_int,
                    BLOCK_H=block_h,
                    SINGLE_TILE=single_tile,
                    num_warps=8,
                )
                if can_direct:
                    _store_compiled(
                        _weighted_unpermute_bwd_kernel, dev_idx, _weighted_unpermute_bwd_cache, key, ck
                    )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    if device.type == "cuda":
        _gather_rows_triton(tokens.detach(), sorted_token_idx)
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
