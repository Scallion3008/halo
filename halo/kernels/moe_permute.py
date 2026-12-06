"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

_GATHER_MIN_BLOCK_H = 256
_GATHER_MAX_BLOCK_H = 1024
# Rows up to 4 * BLOCK_H (4096) keep all column tiles in registers inside one CTA so inv_map/idx is loaded once and
# every tile issues 128-bit vector loads/stores in flight; wider hidden dims fall back to a 2D grid.
_GATHER_MAX_REG_TILES = 4
# 16-byte vector alignment in bf16 elements; proving row offsets are multiples of 8 unlocks LDG.E.128 / STG.E.128.
_GATHER_ALIGN_ELEMS = 8
_BWD_MIN_BLOCK_H = 1024
_BWD_MAX_BLOCK_H = 4096
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


# ``n_src`` (the dispatch's sorted-row count) changes every step and ``out_stride`` varies between contiguous and
# DeepEP-padded outputs; unspecialized, one binary serves both when alignment and tile count match.
@triton.jit(do_not_specialize=["n_src", "out_stride"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    out_stride,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ALIGNED_H: tl.constexpr,
    ALIGNED_OUT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    N_TILES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_i64 = hidden.to(tl.int64)
    h_units = h_i64 // 8
    os_i64 = out_stride.to(tl.int64)
    os_units = os_i64 // 8
    out_off = (row * os_units) * 8 if ALIGNED_OUT else row * os_i64
    op = out_ptr + out_off
    inv_base = inv_map_ptr + row * TOP_K
    out_dtype = out_ptr.dtype.element_ty

    if N_TILES == 0:
        col_start = tl.program_id(1) * BLOCK_H
        cols = col_start + tl.arange(0, BLOCK_H)
        if col_start >= hidden:
            out_mask = cols < out_stride
            tl.store(op + cols, tl.zeros((BLOCK_H,), dtype=out_dtype), mask=out_mask, eviction_policy="evict_first")
        elif col_start + BLOCK_H <= hidden:
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                src_row = tl.load(inv_base + k).to(tl.int64)
                # CTA-uniform scalar check: skips vector loads and FMAs on sentinel slots (~4.7/6 at EP8).
                if src_row < n_src:
                    src_off = (src_row * h_units) * 8 if ALIGNED_H else src_row * h_i64
                    vals = tl.load((src_ptr + src_off) + cols, eviction_policy="evict_first").to(tl.float32)
                    if HAS_WEIGHT:
                        vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                    acc += vals
            tl.store(op + cols, acc.to(out_dtype), eviction_policy="evict_first")
        else:
            in_mask = cols < hidden
            out_mask = cols < out_stride
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                src_row = tl.load(inv_base + k).to(tl.int64)
                if src_row < n_src:
                    src_off = (src_row * h_units) * 8 if ALIGNED_H else src_row * h_i64
                    vals = tl.load(
                        (src_ptr + src_off) + cols, mask=in_mask, other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    if HAS_WEIGHT:
                        vals = vals * tl.load(weight_ptr + src_row).to(tl.float32)
                    acc += vals
            acc = tl.where(in_mask, acc, 0.0)
            tl.store(op + cols, acc.to(out_dtype), mask=out_mask, eviction_policy="evict_first")
    elif N_TILES == 1:
        c0 = tl.arange(0, BLOCK_H)
        m0_in = c0 < hidden
        m0_out = c0 < out_stride
        acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_base + k).to(tl.int64)
            if src_row < n_src:
                src_off = (src_row * h_units) * 8 if ALIGNED_H else src_row * h_i64
                v0 = tl.load((src_ptr + src_off) + c0, mask=m0_in, other=0.0, eviction_policy="evict_first").to(
                    tl.float32
                )
                if HAS_WEIGHT:
                    v0 = v0 * tl.load(weight_ptr + src_row).to(tl.float32)
                acc0 += v0
        acc0 = tl.where(m0_in, acc0, 0.0)
        tl.store(op + c0, acc0.to(out_dtype), mask=m0_out, eviction_policy="evict_first")
    elif N_TILES == 2:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H)
        m1_in = c1 < hidden
        m1_out = c1 < out_stride
        acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_base + k).to(tl.int64)
            if src_row < n_src:
                sp = src_ptr + ((src_row * h_units) * 8 if ALIGNED_H else src_row * h_i64)
                v0 = tl.load(sp + c0, eviction_policy="evict_first").to(tl.float32)
                v1 = tl.load(sp + c1, mask=m1_in, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(weight_ptr + src_row).to(tl.float32)
                    acc0 += v0 * w
                    acc1 += v1 * w
                else:
                    acc0 += v0
                    acc1 += v1
        acc1 = tl.where(m1_in, acc1, 0.0)
        tl.store(op + c0, acc0.to(out_dtype), eviction_policy="evict_first")
        tl.store(op + c1, acc1.to(out_dtype), mask=m1_out, eviction_policy="evict_first")
    elif N_TILES == 3:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H)
        c2 = 2 * BLOCK_H + tl.arange(0, BLOCK_H)
        m2_in = c2 < hidden
        m2_out = c2 < out_stride
        acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_base + k).to(tl.int64)
            if src_row < n_src:
                sp = src_ptr + ((src_row * h_units) * 8 if ALIGNED_H else src_row * h_i64)
                v0 = tl.load(sp + c0, eviction_policy="evict_first").to(tl.float32)
                v1 = tl.load(sp + c1, eviction_policy="evict_first").to(tl.float32)
                v2 = tl.load(sp + c2, mask=m2_in, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(weight_ptr + src_row).to(tl.float32)
                    acc0 += v0 * w
                    acc1 += v1 * w
                    acc2 += v2 * w
                else:
                    acc0 += v0
                    acc1 += v1
                    acc2 += v2
        acc2 = tl.where(m2_in, acc2, 0.0)
        tl.store(op + c0, acc0.to(out_dtype), eviction_policy="evict_first")
        tl.store(op + c1, acc1.to(out_dtype), eviction_policy="evict_first")
        tl.store(op + c2, acc2.to(out_dtype), mask=m2_out, eviction_policy="evict_first")
    else:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H)
        c2 = 2 * BLOCK_H + tl.arange(0, BLOCK_H)
        c3 = 3 * BLOCK_H + tl.arange(0, BLOCK_H)
        m3_in = c3 < hidden
        m3_out = c3 < out_stride
        acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            src_row = tl.load(inv_base + k).to(tl.int64)
            if src_row < n_src:
                sp = src_ptr + ((src_row * h_units) * 8 if ALIGNED_H else src_row * h_i64)
                v0 = tl.load(sp + c0, eviction_policy="evict_first").to(tl.float32)
                v1 = tl.load(sp + c1, eviction_policy="evict_first").to(tl.float32)
                v2 = tl.load(sp + c2, eviction_policy="evict_first").to(tl.float32)
                v3 = tl.load(sp + c3, mask=m3_in, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if HAS_WEIGHT:
                    w = tl.load(weight_ptr + src_row).to(tl.float32)
                    acc0 += v0 * w
                    acc1 += v1 * w
                    acc2 += v2 * w
                    acc3 += v3 * w
                else:
                    acc0 += v0
                    acc1 += v1
                    acc2 += v2
                    acc3 += v3
        acc3 = tl.where(m3_in, acc3, 0.0)
        tl.store(op + c0, acc0.to(out_dtype), eviction_policy="evict_first")
        tl.store(op + c1, acc1.to(out_dtype), eviction_policy="evict_first")
        tl.store(op + c2, acc2.to(out_dtype), eviction_policy="evict_first")
        tl.store(op + c3, acc3.to(out_dtype), mask=m3_out, eviction_policy="evict_first")


# ``row_stride`` varies between contiguous tokens and DeepEP-padded gradient views; unspecialized, one binary serves both.
@triton.jit(do_not_specialize=["row_stride"])
def _gather_rows_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    hidden,
    row_stride,
    ALIGNED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    N_TILES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src_row = tl.load(idx_ptr + row).to(tl.int64)
    h_i64 = hidden.to(tl.int64)
    rs_i64 = row_stride.to(tl.int64)
    sp = src_ptr + ((src_row * (rs_i64 // 8)) * 8 if ALIGNED else src_row * rs_i64)
    op = out_ptr + ((row * (h_i64 // 8)) * 8 if ALIGNED else row * h_i64)
    # Normal cache on src retains repeated tokens in L2; evict_first on write-only out avoids polluting L2.
    if N_TILES == 0:
        col_start = tl.program_id(1) * BLOCK_H
        cols = col_start + tl.arange(0, BLOCK_H)
        if col_start + BLOCK_H <= hidden:
            tl.store(op + cols, tl.load(sp + cols), eviction_policy="evict_first")
        else:
            mask = cols < hidden
            tl.store(op + cols, tl.load(sp + cols, mask=mask), mask=mask, eviction_policy="evict_first")
    elif N_TILES == 1:
        c0 = tl.arange(0, BLOCK_H)
        m0 = c0 < hidden
        tl.store(op + c0, tl.load(sp + c0, mask=m0), mask=m0, eviction_policy="evict_first")
    elif N_TILES == 2:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H)
        m1 = c1 < hidden
        v0 = tl.load(sp + c0)
        v1 = tl.load(sp + c1, mask=m1)
        tl.store(op + c0, v0, eviction_policy="evict_first")
        tl.store(op + c1, v1, mask=m1, eviction_policy="evict_first")
    elif N_TILES == 3:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H)
        c2 = 2 * BLOCK_H + tl.arange(0, BLOCK_H)
        m2 = c2 < hidden
        v0 = tl.load(sp + c0)
        v1 = tl.load(sp + c1)
        v2 = tl.load(sp + c2, mask=m2)
        tl.store(op + c0, v0, eviction_policy="evict_first")
        tl.store(op + c1, v1, eviction_policy="evict_first")
        tl.store(op + c2, v2, mask=m2, eviction_policy="evict_first")
    else:
        c0 = tl.arange(0, BLOCK_H)
        c1 = BLOCK_H + tl.arange(0, BLOCK_H)
        c2 = 2 * BLOCK_H + tl.arange(0, BLOCK_H)
        c3 = 3 * BLOCK_H + tl.arange(0, BLOCK_H)
        m3 = c3 < hidden
        v0 = tl.load(sp + c0)
        v1 = tl.load(sp + c1)
        v2 = tl.load(sp + c2)
        v3 = tl.load(sp + c3, mask=m3)
        tl.store(op + c0, v0, eviction_policy="evict_first")
        tl.store(op + c1, v1, eviction_policy="evict_first")
        tl.store(op + c2, v2, eviction_policy="evict_first")
        tl.store(op + c3, v3, mask=m3, eviction_policy="evict_first")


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


def _gather_tile_config(hidden: int) -> tuple[int, int, int]:
    """``(block_h, n_tiles_arg, num_warps)`` shared by ``_gather_reduce_kernel`` and ``_gather_rows_kernel``.
    ``n_tiles_arg`` is ``1.._GATHER_MAX_REG_TILES`` for 1D register tiling, or ``0`` for the 2D-grid fallback."""
    block_h = min(_GATHER_MAX_BLOCK_H, max(_GATHER_MIN_BLOCK_H, triton.next_power_of_2(hidden)))
    n_tiles = triton.cdiv(hidden, block_h)
    num_warps = 4 if block_h >= _GATHER_MAX_BLOCK_H else 2
    return block_h, (n_tiles if n_tiles <= _GATHER_MAX_REG_TILES else 0), num_warps


def _gather_reduce_tile_config(hidden: int, out_stride: int) -> tuple[int, int, int]:
    """Tile config for :func:`_gather_reduce_kernel`. Falls back to the 2D grid when ``out_stride`` crosses into a
    tile beyond ``hidden`` so the 1D register-tiled paths keep unmasked interior loads; 8 warps on multi-tile 1D rows
    cuts per-thread fp32 accumulator register pressure and raises occupancy."""
    block_h, n_tiles_arg, num_warps = _gather_tile_config(out_stride)
    if n_tiles_arg > 1 and (n_tiles_arg - 1) * block_h >= hidden:
        n_tiles_arg = 0
    if n_tiles_arg >= 2 and block_h >= _GATHER_MAX_BLOCK_H:
        num_warps = 8
    return block_h, n_tiles_arg, num_warps


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    out_padded_hidden: int | None = None,
    on_padded_buf: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out_stride = hidden if out_padded_hidden is None else out_padded_hidden
    if out_stride < hidden:
        raise ValueError(f"out_padded_hidden ({out_stride}) must be >= hidden ({hidden}).")
    buf = torch.empty((n_out, out_stride), device=src.device, dtype=src.dtype)
    out = buf[:, :hidden] if out_stride > hidden else buf
    if n_out == 0 or hidden == 0:
        if out_stride > hidden and n_out > 0:
            buf[:, hidden:].zero_()
        if out_stride > hidden and on_padded_buf is not None:
            on_padded_buf(buf)
        return out
    src = src.contiguous()
    block_h, n_tiles_arg, num_warps = _gather_reduce_tile_config(hidden, out_stride)
    grid = (n_out,) if n_tiles_arg > 0 else (n_out, triton.cdiv(out_stride, block_h))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        buf,
        src.shape[0],
        hidden,
        out_stride,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        ALIGNED_H=(hidden % _GATHER_ALIGN_ELEMS == 0),
        ALIGNED_OUT=(out_stride % _GATHER_ALIGN_ELEMS == 0),
        BLOCK_H=block_h,
        N_TILES=n_tiles_arg,
        num_warps=num_warps,
    )
    if out_stride > hidden and on_padded_buf is not None:
        on_padded_buf(buf)
    return out


def gather_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``src.index_select(0, idx)`` via a 128-bit coalesced Triton gather on CUDA (supports row-strided 2D views such as
    DeepEP-padded gradients without a leading ``.contiguous()`` copy)."""
    if not (src.is_cuda and src.ndim == 2):
        return src.index_select(0, idx)
    n_out = idx.shape[0]
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0 or hidden == 0:
        return out
    if src.stride(-1) != 1:
        src = src.contiguous()
    row_stride = src.stride(0)
    block_h, n_tiles_arg, num_warps = _gather_tile_config(hidden)
    grid = (n_out,) if n_tiles_arg > 0 else (n_out, triton.cdiv(hidden, block_h))
    _gather_rows_kernel[grid](
        src,
        idx.contiguous(),
        out,
        hidden,
        row_stride,
        ALIGNED=(row_stride % _GATHER_ALIGN_ELEMS == 0) and (hidden % _GATHER_ALIGN_ELEMS == 0),
        BLOCK_H=block_h,
        N_TILES=n_tiles_arg,
        num_warps=num_warps,
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    out_padded_hidden: int | None = None,
    on_padded_buf: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``. When
    ``out_padded_hidden`` exceeds ``src.shape[-1]``, zero-pads trailing columns in the same pass, hands the backing
    ``[n_out, out_padded_hidden]`` buffer to ``on_padded_buf`` if given, and returns its ``[:, :hidden]`` view."""
    if src.is_cuda:
        return _gather_reduce(
            src, inv_map, weight, out_padded_hidden=out_padded_hidden, on_padded_buf=on_padded_buf
        )
    hidden = src.shape[-1]
    out_stride = hidden if out_padded_hidden is None else out_padded_hidden
    if out_stride < hidden:
        raise ValueError(f"out_padded_hidden ({out_stride}) must be >= hidden ({hidden}).")
    reduced = padded_gather_reduce(src, inv_map, weight)
    if out_stride == hidden:
        return reduced
    buf = torch.empty((reduced.shape[0], out_stride), device=reduced.device, dtype=reduced.dtype)
    buf[:, :hidden].copy_(reduced)
    buf[:, hidden:].zero_()
    if on_padded_buf is not None:
        on_padded_buf(buf)
    return buf[:, :hidden]


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        out_padded_hidden: int | None = None,
        on_padded_buf: Callable[[torch.Tensor], None] | None = None,
    ):
        ctx.save_for_backward(inv_map)
        ctx.out_padded_hidden = out_padded_hidden
        ctx.on_padded_buf = on_padded_buf
        return gather_rows(tokens, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        grad_tokens = gather_reduce_rows(
            grad_sorted,
            inv_map,
            out_padded_hidden=ctx.out_padded_hidden,
            on_padded_buf=ctx.on_padded_buf,
        )
        return (grad_tokens, *(None,) * (len(ctx.needs_input_grad) - 1))


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(
        ctx,
        expert_out,
        weights,
        sorted_token_idx,
        inv_map,
        out_padded_hidden: int | None = None,
        on_padded_buf: Callable[[torch.Tensor], None] | None = None,
    ):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(
            expert_out, inv_map, weights, out_padded_hidden=out_padded_hidden, on_padded_buf=on_padded_buf
        )

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        extra_nones = (None,) * (len(ctx.needs_input_grad) - 2)
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return (grad_expert, None, *extra_nones)
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return (grad_expert, grad_weights.to(weights.dtype), *extra_nones)
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            block_h = min(_BWD_MAX_BLOCK_H, max(_BWD_MIN_BLOCK_H, triton.next_power_of_2(hidden)))
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                BLOCK_H=block_h,
                SINGLE_TILE=hidden <= block_h,
                num_warps=8,
            )
        return (grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, *extra_nones)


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


def warm_permute_kernels(
    num_tokens: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    out_padded_hidden: int | None = None,
) -> None:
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
    if out_padded_hidden is not None and out_padded_hidden > hidden:
        gather_reduce_rows(expert_out.detach(), inv_map, out_padded_hidden=out_padded_hidden)
        gather_reduce_rows(expert_out.detach(), inv_map, weights.detach(), out_padded_hidden=out_padded_hidden)
    if hidden % _GATHER_ALIGN_ELEMS == 0:
        gather_rows(torch.zeros((num_tokens, hidden + 1), device=device, dtype=dtype)[:, :hidden], sorted_token_idx)
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
