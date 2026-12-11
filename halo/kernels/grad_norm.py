"""Fused multi-tensor L2 norm-squared Triton kernel for gradient clipping across hundreds of shards.
Groups contiguous 16-byte-aligned CUDA shards by dtype into one persistent launch plus a single-CTA deterministic
reduction, avoiding PyTorch's per-chunk ``multi_tensor_apply_kernel`` launch overhead while keeping fp32 precision."""

from __future__ import annotations

import array
import functools
from collections import deque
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
_INT32_MAX = 0x7FFFFFFF
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_norm_kernel_cache: dict[tuple, tuple] = {}
_reduce_kernel_cache: dict[tuple, tuple] = {}
_table_scratch: dict[tuple[int, int], torch.Tensor] = {}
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
        self._slots: dict[tuple[int, int], deque[_StagingSlot]] = {}

    def stage(
        self,
        offsets: array.array,
        numels: array.array,
        prefix_tiles: array.array,
        device: torch.device,
        dev_idx: int,
        stream_ptr: int,
    ) -> torch.Tensor:
        count = len(offsets)
        total_i64 = 3 * count + 1
        capacity = max(_MIN_SLOT_ELEMS, 1 << (total_i64 - 1).bit_length())
        slot_bytes = capacity * 8
        key = (dev_idx, capacity)
        pool = self._slots.get(key)
        if pool is None:
            pool = deque()
            self._slots[key] = pool

        slot: _StagingSlot | None = None
        if pool and pool[0].copy_event.query():
            slot = pool.popleft()
        elif len(pool) < max(1, _MAX_STAGING_BYTES // slot_bytes):
            slot = _StagingSlot(capacity)

        scratch_key = (dev_idx, stream_ptr)
        dev_buf = _table_scratch.get(scratch_key)
        if dev_buf is None or dev_buf.numel() < total_i64:
            dev_buf = torch.empty(capacity, dtype=torch.int64, device=device)
            _table_scratch[scratch_key] = dev_buf
        dev_table = dev_buf[:total_i64]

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
    table_ptr,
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

    num_tensors_i64 = num_tensors.to(tl.int64)
    offsets_ptr = table_ptr
    numels_ptr = table_ptr + num_tensors_i64
    prefix_tiles_ptr = table_ptr + 2 * num_tensors_i64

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


def _fused_group_l2_norm_sq(
    base: torch.Tensor,
    ptrs: list[int],
    numels_list: list[int],
    dev_idx: int,
) -> torch.Tensor:
    """Summed squared L2 norm of non-empty, contiguous, 16-byte-aligned CUDA tensors sharing device and dtype."""
    count = len(ptrs)
    device = base.device
    base_addr = ptrs[0]
    elem_size = base.element_size()

    offsets = array.array("q")
    numels = array.array("q", numels_list)
    prefix_tiles = array.array("q", (0,))
    total_tiles = 0
    if elem_size == 2:
        for ptr, n in zip(ptrs, numels_list, strict=True):
            offsets.append((ptr - base_addr) >> 1)
            total_tiles += (n + _BLOCK_SIZE - 1) >> 10
            prefix_tiles.append(total_tiles)
    elif elem_size == 4:
        for ptr, n in zip(ptrs, numels_list, strict=True):
            offsets.append((ptr - base_addr) >> 2)
            total_tiles += (n + _BLOCK_SIZE - 1) >> 10
            prefix_tiles.append(total_tiles)
    else:
        for ptr, n in zip(ptrs, numels_list, strict=True):
            offsets.append((ptr - base_addr) // elem_size)
            total_tiles += (n + _BLOCK_SIZE - 1) // _BLOCK_SIZE
            prefix_tiles.append(total_tiles)

    stream_ptr = _cuda_stream_ptr(device, dev_idx)
    dev_table = _staging_pool.stage(offsets, numels, prefix_tiles, device, dev_idx, stream_ptr)
    max_ctas = _max_ctas_for_device(dev_idx)
    num_ctas = min(total_tiles, max_ctas)
    out = torch.empty((), dtype=torch.float32, device=device)

    if num_ctas == 1:
        partials = out
    else:
        scratch_key = (dev_idx, stream_ptr)
        partials = _partials_scratch.get(scratch_key)
        if partials is None or partials.numel() < max_ctas:
            partials = torch.empty(max_ctas, dtype=torch.float32, device=device)
            _partials_scratch[scratch_key] = partials

    can_direct = (
        count <= _INT32_MAX
        and total_tiles <= _INT32_MAX
        and num_ctas <= _INT32_MAX
        and not torch.compiler.is_compiling()
    )
    if can_direct:
        key = (dev_idx, base.dtype)
        entry = _lookup_compiled(_multi_tensor_l2_norm_sq_kernel, dev_idx, _norm_kernel_cache, key)
        if entry is not None:
            entry[1](
                num_ctas, 1, 1, stream_ptr, entry[2], entry[3], None, None, None,
                base, dev_table, partials, count, total_tiles, num_ctas,
            )  # fmt: skip
        else:
            ck = _multi_tensor_l2_norm_sq_kernel[(num_ctas,)](
                base,
                dev_table,
                partials,
                count,
                total_tiles,
                num_ctas,
                ALIGN_ELEMS=_ALIGN_BYTES // elem_size,
                BLOCK_SIZE=_BLOCK_SIZE,
                FLUSH_INTERVAL=_FLUSH_INTERVAL,
                num_warps=_NUM_WARPS,
            )
            _store_compiled(_multi_tensor_l2_norm_sq_kernel, dev_idx, _norm_kernel_cache, key, ck)
    else:
        _multi_tensor_l2_norm_sq_kernel[(num_ctas,)](
            base,
            dev_table,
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
        return out

    if can_direct:
        r_key = (dev_idx,)
        r_entry = _lookup_compiled(_reduce_partials_kernel, dev_idx, _reduce_kernel_cache, r_key)
        if r_entry is not None:
            r_entry[1](
                1, 1, 1, stream_ptr, r_entry[2], r_entry[3], None, None, None,
                partials, out, num_ctas,
            )  # fmt: skip
            return out
        ck_r = _reduce_partials_kernel[(1,)](partials, out, num_ctas, BLOCK_N=_MAX_CTAS, num_warps=4)
        _store_compiled(_reduce_partials_kernel, dev_idx, _reduce_kernel_cache, r_key, ck_r)
        return out

    _reduce_partials_kernel[(1,)](partials, out, num_ctas, BLOCK_N=_MAX_CTAS, num_warps=4)
    return out


def multi_tensor_l2_norm_sq(shards: Sequence[torch.Tensor], *, device: torch.device | str) -> torch.Tensor:
    """Summed squared L2 norm of ``shards`` as a 0-dim fp32 tensor on ``device``, deterministic across calls."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    # Single-pass fast path for homogeneous aligned CUDA shards (avoids per-shard torch.device allocs and double pass).
    first = shards[0]
    first_dev = first.get_device()
    first_dt = first.dtype
    if first_dev >= 0 and first_dt in _SUPPORTED_DTYPES:
        fast_base: torch.Tensor | None = None
        fast_ptrs: list[int] = []
        fast_numels: list[int] = []
        extra_groups: dict[tuple[int, torch.dtype], tuple[torch.Tensor, list[int], list[int]]] | None = None
        fallback: list[torch.Tensor] | None = None

        for shard in shards:
            n = shard.numel()
            if n == 0:
                continue
            s_dev = shard.get_device()
            s_dt = shard.dtype
            if (
                s_dev == first_dev
                and s_dt is first_dt
                and shard.is_contiguous()
                and ((ptr := shard.data_ptr()) & _ALIGN_MASK) == 0
            ):
                if fast_base is None:
                    fast_base = shard
                fast_ptrs.append(ptr)
                fast_numels.append(n)
            elif s_dev >= 0 and s_dt in _SUPPORTED_DTYPES and shard.is_contiguous() and ((ptr := shard.data_ptr()) & _ALIGN_MASK) == 0:
                if extra_groups is None:
                    extra_groups = {}
                key = (s_dev, s_dt)
                entry = extra_groups.get(key)
                if entry is None:
                    extra_groups[key] = (shard, [ptr], [n])
                else:
                    entry[1].append(ptr)
                    entry[2].append(n)
            else:
                if fallback is None:
                    fallback = []
                fallback.append(shard)

        if fast_base is not None and extra_groups is None and fallback is None:
            total = _fused_group_l2_norm_sq(fast_base, fast_ptrs, fast_numels, first_dev)
            return total if total.device == device else total.to(device)

        terms: list[torch.Tensor] = []
        if fast_base is not None:
            terms.append(_fused_group_l2_norm_sq(fast_base, fast_ptrs, fast_numels, first_dev))
        if extra_groups is not None:
            for (g_dev, _), (g_base, g_ptrs, g_numels) in extra_groups.items():
                terms.append(_fused_group_l2_norm_sq(g_base, g_ptrs, g_numels, g_dev))
        if fallback is not None:
            norms = torch._foreach_norm(fallback, dtype=torch.float32)
            terms.append(torch.linalg.vector_norm(torch.stack(norms)).pow(2))
        if not terms:
            return torch.zeros((), device=device, dtype=torch.float32)
        total = terms[0].to(device)
        for term in terms[1:]:
            total = total + term.to(device)
        return total

    cuda_groups: dict[tuple[int, torch.dtype], tuple[torch.Tensor, list[int], list[int]]] = {}
    fallback_list: list[torch.Tensor] = []

    for shard in shards:
        n = shard.numel()
        if n == 0:
            continue
        s_dev = shard.get_device()
        s_dt = shard.dtype
        if (
            s_dev >= 0
            and s_dt in _SUPPORTED_DTYPES
            and shard.is_contiguous()
            and ((ptr := shard.data_ptr()) & _ALIGN_MASK) == 0
        ):
            key = (s_dev, s_dt)
            entry = cuda_groups.get(key)
            if entry is None:
                cuda_groups[key] = (shard, [ptr], [n])
            else:
                entry[1].append(ptr)
                entry[2].append(n)
        else:
            fallback_list.append(shard)

    if not cuda_groups and not fallback_list:
        return torch.zeros((), device=device, dtype=torch.float32)

    terms = [_fused_group_l2_norm_sq(g_base, g_ptrs, g_numels, g_dev) for (g_dev, _), (g_base, g_ptrs, g_numels) in cuda_groups.items()]
    if fallback_list:
        norms = torch._foreach_norm(fallback_list, dtype=torch.float32)
        terms.append(torch.linalg.vector_norm(torch.stack(norms)).pow(2))

    total = terms[0].to(device)
    for term in terms[1:]:
        total = total + term.to(device)
    return total
