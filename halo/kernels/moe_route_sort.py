"""Expert-sorted routing for the grouped-GEMM MoE compute. On CUDA a counting sort in three Triton launches, sized by
the dispatch's host-side receive counts or, at ``ep_size`` 1, by every slot; off CUDA the torch construction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map

# Whole rows of the padded top_k, so every slot of a row lands in the one program that builds its ``inv_map``.
_BLOCK_SLOTS = 512
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
# Elements of one scan tile, blocks x padded local experts.
_SCAN_TILE = 2048
RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)
_INT32_MAX = 0x7FFFFFFF

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_hist_cache: dict[tuple, tuple] = {}
_scan_cache: dict[tuple, tuple] = {}
_place_cache: dict[tuple, tuple] = {}
# Stream-local int32 scratch holding 16-byte-aligned (hist, shift, ok) slices to avoid 3 tiny allocations per layer.
_sort_scratch: dict[tuple[int, int], torch.Tensor] = {}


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


def _stream_sort_scratch(
    device: torch.device, dev_idx: int, stream_ptr: int, n_blocks: int, e_pad: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if torch.cuda.is_current_stream_capturing():
        hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
        return hist, torch.empty_like(hist), torch.empty(1, dtype=torch.int32, device=device)
    hist_elems = n_blocks * e_pad
    aligned_hist = (hist_elems + 3) & ~3
    needed = 2 * aligned_hist + 4
    key = (dev_idx, stream_ptr)
    buf = _sort_scratch.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty(needed, dtype=torch.int32, device=device)
        _sort_scratch[key] = buf
    hist = buf[:hist_elems].view(n_blocks, e_pad)
    shift = buf[aligned_hist : aligned_hist + hist_elems].view(n_blocks, e_pad)
    ok = buf[2 * aligned_hist : 2 * aligned_hist + 1]
    return hist, shift, ok


@triton.jit
def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    # This program's ROWS rows as ROWS * K_PAD lanes in slot order; lanes past TOP_K or the last row hold no slot.
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


# The row, block and slot counts change every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    # hist[b, e] = the local slots of block b routed to expert e.
    _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _scan_kernel(
    hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD: tl.constexpr, CHUNK: tl.constexpr
):
    # offs[e] = the end of expert e's group, its slots and every lower expert's summed over the blocks.
    # shift[b, e] = where block b's first expert-e slot lands, minus that slot's position in the block's sorted order.
    # ok = the local slots number n_valid, the host count that sized the outputs.
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)
    tl.store(ok_ptr, (tl.sum(totals, axis=0) == n_valid).to(tl.int32))


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _place_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    # The block's slots by expert, in slot order within one: (expert, lane) packed in int32 (n_local << 2^(31-LANE_BITS))
    # and sorted, the non-local slots keyed past every expert. A sorted lane's position is its index ``lane``.
    key = tl.where(local, expert, n_local).to(tl.int32)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int32))
    s_key = (packed >> LANE_BITS).to(tl.int64)
    s_lane = (packed & ((1 << LANE_BITS) - 1)).to(tl.int64)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    # Back in slot order by a sort on the lane (every lane distinct), then each row's sorted positions ascending, its
    # non-local slots last as the sentinel n_valid.
    dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


class _CountingSort(torch.autograd.Function):
    """Only the gate weights carry a gradient, each slot's read back at its sorted position."""

    @staticmethod
    def forward(
        ctx, weights: torch.Tensor, experts: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
    ):
        n_rows, top_k = experts.shape
        device = experts.device
        k_pad = triton.next_power_of_2(top_k)
        rows = _BLOCK_SLOTS // k_pad
        e_pad = triton.next_power_of_2(num_local_experts)
        n_blocks = (n_rows + rows - 1) // rows if n_rows > 0 else 0
        n_valid = n_rows * top_k if counts is None else sum(counts)
        if not experts.is_contiguous():
            experts = experts.contiguous()
        if not weights.is_contiguous():
            weights = weights.contiguous()
        offs = torch.empty(num_local_experts, dtype=torch.int32, device=device)
        dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
        sorted_token_idx = torch.empty(n_valid, dtype=torch.long, device=device)
        sorted_weights = torch.empty(n_valid, dtype=weights.dtype, device=device)
        sorted_expert_ids = torch.empty(n_valid, dtype=experts.dtype, device=device)
        inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
        chunk = max(1, _SCAN_TILE // e_pad)

        if device.type == "cuda" and not torch.compiler.is_compiling():
            dev_idx = experts.get_device()
            st = _cuda_stream_ptr(device, dev_idx)
            hist, shift, ok = _stream_sort_scratch(device, dev_idx, st, n_blocks, e_pad)
            n_local_div16 = (num_local_experts & 15) == 0
            n_local_ok = num_local_experts != 1
            if n_blocks > 0:
                hist_direct = n_local_ok and ((experts.data_ptr() | hist.data_ptr()) & 15) == 0 and n_rows <= _INT32_MAX
                hist_key = (dev_idx, experts.dtype, n_local_div16, top_k, k_pad, rows, e_pad)
                hist_entry = (
                    _lookup_compiled(_histogram_kernel, dev_idx, _hist_cache, hist_key) if hist_direct else None
                )
                if hist_entry is not None:
                    hist_entry[1](
                        n_blocks, 1, 1, st, hist_entry[2], hist_entry[3], None, None, None,
                        experts, hist, n_rows, num_local_experts,
                    )  # fmt: skip
                else:
                    ck_h = _histogram_kernel[(n_blocks,)](
                        experts, hist, n_rows, num_local_experts, TOP_K=top_k, K_PAD=k_pad, ROWS=rows, E_PAD=e_pad
                    )
                    if hist_direct:
                        _store_compiled(_histogram_kernel, dev_idx, _hist_cache, hist_key, ck_h)

            scan_direct = (
                n_local_ok
                and ((hist.data_ptr() | offs.data_ptr() | shift.data_ptr() | ok.data_ptr()) & 15) == 0
                and n_blocks <= _INT32_MAX
                and n_valid <= _INT32_MAX
            )
            scan_key = (dev_idx, n_local_div16, e_pad, chunk)
            scan_entry = _lookup_compiled(_scan_kernel, dev_idx, _scan_cache, scan_key) if scan_direct else None
            if scan_entry is not None:
                scan_entry[1](
                    1, 1, 1, st, scan_entry[2], scan_entry[3], None, None, None,
                    hist, offs, shift, ok, n_blocks, num_local_experts, n_valid,
                )  # fmt: skip
            else:
                ck_s = _scan_kernel[(1,)](
                    hist, offs, shift, ok, n_blocks, num_local_experts, n_valid, E_PAD=e_pad, CHUNK=chunk
                )
                if scan_direct:
                    _store_compiled(_scan_kernel, dev_idx, _scan_cache, scan_key, ck_s)

            # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
            torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)

            if n_blocks > 0:
                place_ptr_or = (
                    experts.data_ptr()
                    | weights.data_ptr()
                    | shift.data_ptr()
                    | dest.data_ptr()
                    | sorted_token_idx.data_ptr()
                    | sorted_weights.data_ptr()
                    | sorted_expert_ids.data_ptr()
                    | inv_map.data_ptr()
                )
                place_direct = (
                    n_local_ok and (place_ptr_or & 15) == 0 and n_rows <= _INT32_MAX and n_valid <= _INT32_MAX
                )
                place_key = (
                    dev_idx,
                    experts.dtype,
                    weights.dtype,
                    n_local_div16,
                    top_k,
                    k_pad,
                    rows,
                    e_pad,
                    _LANE_BITS,
                )
                place_entry = (
                    _lookup_compiled(_place_kernel, dev_idx, _place_cache, place_key) if place_direct else None
                )
                if place_entry is not None:
                    place_entry[1](
                        n_blocks, 1, 1, st, place_entry[2], place_entry[3], None, None, None,
                        experts, weights, shift, dest, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map,
                        n_rows, num_local_experts, n_valid,
                    )  # fmt: skip
                else:
                    ck_p = _place_kernel[(n_blocks,)](
                        experts,
                        weights,
                        shift,
                        dest,
                        sorted_token_idx,
                        sorted_weights,
                        sorted_expert_ids,
                        inv_map,
                        n_rows,
                        num_local_experts,
                        n_valid,
                        LANE_BITS=_LANE_BITS,
                        TOP_K=top_k,
                        K_PAD=k_pad,
                        ROWS=rows,
                        E_PAD=e_pad,
                    )
                    if place_direct:
                        _store_compiled(_place_kernel, dev_idx, _place_cache, place_key, ck_p)
        else:
            hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
            shift = torch.empty_like(hist)
            ok = torch.empty(1, dtype=torch.int32, device=device)
            block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
            _histogram_kernel[(n_blocks,)](experts, hist, n_rows, num_local_experts, **block)
            _scan_kernel[(1,)](
                hist, offs, shift, ok, n_blocks, num_local_experts, n_valid, E_PAD=e_pad, CHUNK=chunk
            )
            # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
            torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
            _place_kernel[(n_blocks,)](
                experts,
                weights,
                shift,
                dest,
                sorted_token_idx,
                sorted_weights,
                sorted_expert_ids,
                inv_map,
                n_rows,
                num_local_experts,
                n_valid,
                LANE_BITS=_LANE_BITS,
                **block,
            )

        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None
        (dest,) = ctx.saved_tensors
        # The zero padded on at n_valid is every non-local slot's gradient. gather, as index_select takes a separate
        # kernel for an index of up to 16 rows: one kernel at every receive size, loaded by the warm-up.
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest)
        return grad.view(ctx.weights_shape), None, None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    return _CountingSort.apply(weights, experts, num_local_experts, counts)


def _argsort_routing(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
):
    """``counts`` sizes the compaction, None when every id is local."""
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        # An id outside the range would be sorted in as an expert of its own, misaligning the groups.
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    else:
        num_valid = sum(counts)
        # A count that disagrees with the received ids would silently truncate or -1-pad the compaction.
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    # unique_consecutive(return_counts=True) would size its output from the run count.
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    return sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map


def sort_routing_by_expert(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local; a size that disagrees with the ids trips a device-side assert. On CUDA nothing is read back and the kernels
    take only unspecialized launch scalars, so one compile serves every receive, where the torch argsort picks kernels
    by slot count. A per-sort copy of the counts would stage through a pinned host block and grow the pinned pool. Both
    paths return the same integers in the same order."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if experts.is_cuda:
        return _counting_sort(experts, weights, num_local_experts, counts)
    return _argsort_routing(experts, weights, num_local_experts, counts)


def warm_route_sort_kernels(top_k: int, num_local_experts: int, device: torch.device) -> None:
    """Sort one synthetic receive forward and backward with grad enabled; one call covers every receive size, with
    counts or without. The ids and weights carry the dtypes the expert compute is handed: int64 (DeepEP's
    ``topk_idx_t``, the routers' top-k) and fp32 (DeepEP's, and every family's routing casts to it)."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)
