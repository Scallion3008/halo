"""Fused multi-tensor L2 norm-squared Triton kernel for gradient clipping across hundreds of shards.
Groups contiguous 16-byte-aligned CUDA shards by dtype into one persistent launch plus a single-CTA deterministic
reduction, avoiding PyTorch's per-chunk ``multi_tensor_apply_kernel`` launch overhead while keeping fp32 precision."""

from __future__ import annotations

import array
import functools
from collections import defaultdict, deque
from collections.abc import Sequence

import torch
import triton
import triton.language as tl

_ALIGN_BYTES = 16
_ALIGN_MASK = _ALIGN_BYTES - 1
_BLOCK_SIZE = 1024
_NUM_WARPS = 2
_CTAS_PER_SM = 16
_MAX_CTAS = 4096
_FLUSH_INTERVAL = 64
_MIN_SLOT_ELEMS = 1024
_MAX_STAGING_BYTES = 2 * 1024 * 1024
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})


class _StagingSlot:
    """Reusable pinned host table gated by the CUDA event of its last async H2D copy."""

    __slots__ = ("host_buf", "host_mv", "copy_event")

    def __init__(self, num_i64: int) -> None:
        self.host_buf = torch.empty(num_i64, dtype=torch.int64, pin_memory=True)
        self.host_mv = memoryview(self.host_buf.view(torch.uint8).numpy()).cast("q")
        self.copy_event = torch.cuda.Event()


class _StagingPool:
    """Per-device FIFO pool of pinned int64 metadata tables for single-copy async H2D staging."""

    def __init__(self) -> None:
        self._slots: dict[tuple[torch.device, int], deque[_StagingSlot]] = {}

    def stage(
        self,
        offsets: array.array,
        numels: array.array,
        prefix_tiles: array.array,
        device: torch.device,
    ) -> torch.Tensor:
        count = len(offsets)
        total_i64 = 3 * count + 1
        capacity = max(_MIN_SLOT_ELEMS, 1 << (total_i64 - 1).bit_length())
        slot_bytes = capacity * 8
        key = (device, capacity)
        pool = self._slots.get(key)
        if pool is None:
            pool = deque()
            self._slots[key] = pool

        slot: _StagingSlot | None = None
        if pool and pool[0].copy_event.query():
            slot = pool.popleft()
        elif len(pool) < max(1, _MAX_STAGING_BYTES // slot_bytes):
            slot = _StagingSlot(capacity)

        dev_table = torch.empty(total_i64, dtype=torch.int64, device=device)
        if slot is not None:
            mv = slot.host_mv
            mv[0:count] = offsets
            mv[count : 2 * count] = numels
            mv[2 * count : total_i64] = prefix_tiles
            dev_table.copy_(slot.host_buf[:total_i64], non_blocking=True)
            slot.copy_event.record(torch.cuda.current_stream(device))
            pool.append(slot)
        else:
            host_buf = torch.empty(total_i64, dtype=torch.int64, pin_memory=True)
            mv = memoryview(host_buf.view(torch.uint8).numpy()).cast("q")
            mv[0:count] = offsets
            mv[count : 2 * count] = numels
            mv[2 * count : total_i64] = prefix_tiles
            dev_table.copy_(host_buf, non_blocking=True)
        return dev_table


_staging_pool = _StagingPool()


@functools.cache
def _max_ctas_for_device(device_index: int) -> int:
    num_sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    return min(num_sms * _CTAS_PER_SM, _MAX_CTAS)


@triton.jit(do_not_specialize=["num_tensors", "total_tiles", "num_ctas"])
def _multi_tensor_l2_norm_sq_kernel(
    base_ptr,
    offsets_ptr,
    numels_ptr,
    prefix_tiles_ptr,
    partials_ptr,
    num_tensors,
    total_tiles,
    num_ctas,
    ALIGN_ELEMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FLUSH_INTERVAL: tl.constexpr,
):
    """Persistent multi-tensor L2 norm-squared reduction with deterministic per-CTA tile partitioning."""
    pid = tl.program_id(0).to(tl.int64)
    total_tiles_i64 = total_tiles.to(tl.int64)
    num_ctas_i64 = num_ctas.to(tl.int64)
    tiles_per_cta = tl.cdiv(total_tiles_i64, num_ctas_i64)
    tile_start = pid * tiles_per_cta
    tile_end = tl.minimum(tile_start + tiles_per_cta, total_tiles_i64)

    if tile_start >= tile_end:
        tl.store(partials_ptr + pid, 0.0)
        return

    # Binary search prefix_tiles[0..num_tensors] for the tensor owning tile_start.
    lo = 0
    hi = num_tensors
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(prefix_tiles_ptr + mid) <= tile_start:
            lo = mid
        else:
            hi = mid
    t = lo

    t_prefix = tl.load(prefix_tiles_ptr + t)
    t_next = tl.load(prefix_tiles_ptr + t + 1)
    t_off = tl.multiple_of(tl.load(offsets_ptr + t), ALIGN_ELEMS)
    t_numel = tl.load(numels_ptr + t)
    t_ptr = base_ptr + t_off

    # Two-level fp32 accumulator keeps relative error ~1e-7 across billions of elements.
    acc_hi = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    offs_block = tl.arange(0, BLOCK_SIZE)

    tile = tile_start
    while tile < tile_end:
        while tile >= t_next:
            t += 1
            t_prefix = t_next
            t_next = tl.load(prefix_tiles_ptr + t + 1)
            t_off = tl.multiple_of(tl.load(offsets_ptr + t), ALIGN_ELEMS)
            t_numel = tl.load(numels_ptr + t)
            t_ptr = base_ptr + t_off

        # Interior tiles of tensor t are guaranteed full and 16-byte aligned.
        full_end = tl.minimum(tile_end, t_next - 1)
        if tile < full_end:
            ptr = t_ptr + (tile - t_prefix) * BLOCK_SIZE
            inner_cnt = 0
            while tile < full_end:
                x = tl.load(ptr + offs_block, eviction_policy="evict_first").to(tl.float32)
                acc = tl.fma(x, x, acc)
                ptr += BLOCK_SIZE
                tile += 1
                inner_cnt += 1
                if inner_cnt == FLUSH_INTERVAL:
                    acc_hi += acc
                    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
                    inner_cnt = 0

        if tile < tile_end and tile == t_next - 1:
            elem_start = (tile - t_prefix) * BLOCK_SIZE
            ptr = t_ptr + elem_start
            if elem_start + BLOCK_SIZE <= t_numel:
                x = tl.load(ptr + offs_block, eviction_policy="evict_first").to(tl.float32)
            else:
                rem = (t_numel - elem_start).to(tl.int32)
                x = tl.load(ptr + offs_block, mask=offs_block < rem, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
            acc = tl.fma(x, x, acc)
            tile += 1

    acc_hi += acc
    tl.store(partials_ptr + pid, tl.sum(acc_hi, axis=0))


@triton.jit(do_not_specialize=["n"])
def _reduce_partials_kernel(partials_ptr, out_ptr, n, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    val = tl.load(partials_ptr + offs, mask=offs < n, other=0.0)
    tl.store(out_ptr, tl.sum(val, axis=0))


def _fused_group_l2_norm_sq(group: Sequence[torch.Tensor]) -> torch.Tensor:
    """Summed squared L2 norm of non-empty, contiguous, 16-byte-aligned CUDA tensors sharing device and dtype."""
    count = len(group)
    base = group[0]
    device = base.device
    base_addr = base.data_ptr()
    elem_size = base.element_size()

    offsets = array.array("q")
    numels = array.array("q")
    prefix_tiles = array.array("q", (0,))
    total_tiles = 0
    for tensor in group:
        n = tensor.numel()
        offsets.append((tensor.data_ptr() - base_addr) // elem_size)
        numels.append(n)
        total_tiles += (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        prefix_tiles.append(total_tiles)

    dev_table = _staging_pool.stage(offsets, numels, prefix_tiles, device)
    dev_index = 0 if device.index is None else device.index
    num_ctas = min(total_tiles, _max_ctas_for_device(dev_index))
    partials = torch.empty(num_ctas, dtype=torch.float32, device=device)

    _multi_tensor_l2_norm_sq_kernel[(num_ctas,)](
        base,
        dev_table,
        dev_table[count:],
        dev_table[2 * count :],
        partials,
        count,
        total_tiles,
        num_ctas,
        ALIGN_ELEMS=_ALIGN_BYTES // elem_size,
        BLOCK_SIZE=_BLOCK_SIZE,
        FLUSH_INTERVAL=_FLUSH_INTERVAL,
        num_warps=_NUM_WARPS,
    )
    if num_ctas == 1:
        return partials.squeeze(0)
    out = torch.empty((), dtype=torch.float32, device=device)
    _reduce_partials_kernel[(1,)](partials, out, num_ctas, BLOCK_N=_MAX_CTAS, num_warps=4)
    return out


def multi_tensor_l2_norm_sq(shards: Sequence[torch.Tensor], *, device: torch.device | str) -> torch.Tensor:
    """Summed squared L2 norm of ``shards`` as a 0-dim fp32 tensor on ``device``, deterministic across calls."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    cuda_groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    fallback: list[torch.Tensor] = []

    for shard in shards:
        if shard.numel() == 0:
            continue
        if (
            shard.is_cuda
            and shard.dtype in _SUPPORTED_DTYPES
            and shard.is_contiguous()
            and (shard.data_ptr() & _ALIGN_MASK) == 0
        ):
            cuda_groups[(shard.device, shard.dtype)].append(shard)
        else:
            fallback.append(shard)

    if not cuda_groups and not fallback:
        return torch.zeros((), device=device, dtype=torch.float32)

    terms: list[torch.Tensor] = [_fused_group_l2_norm_sq(group) for group in cuda_groups.values()]
    if fallback:
        norms = torch._foreach_norm(fallback, dtype=torch.float32)
        terms.append(torch.linalg.vector_norm(torch.stack(norms)).pow(2))

    total = terms[0].to(device)
    for term in terms[1:]:
        total = total + term.to(device)
    return total
