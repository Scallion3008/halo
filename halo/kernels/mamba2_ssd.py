"""Fused Tensor-Core Triton kernels for Mamba-2 SSD chunk scan (forward and backward) with native ``seq_idx``
document resets, 16-byte aligned memory access, 2-stage chunk-parallel state scans for small batch sizes, optional
state recomputation, and pre-allocated backward gradient views."""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice as tl_libdevice

from halo.env import env_str, parse_flag

_LOG2E = tl.constexpr(math.log2(math.e))
_NEG_BIG = tl.constexpr(-1.0e30)
_MAX_CHUNK_SIZE = 128
# Recomputing states saves ~384 MiB/layer at 4096x12 while avoiding extra compute on smaller batches (e.g. 16384x2).
_RECOMPUTE_STATES_MIN_TOKENS = 40960
_TWO_STAGE_MIN_CHUNKS = 64
_TWO_STAGE_MAX_BASE_CTAS = 512
_TWO_STAGE_TARGET_CTAS = 512
_TWO_STAGE_MAX_SEGMENTS = 16
_FIXUP_BLOCK_NP = 2048
_GROUP_SCAN_MIN_CTAS = 256


class Mamba2SSDFwdMeta(NamedTuple):
    """Saved scalar metadata bridging ``mamba2_ssd_fwd`` and ``mamba2_ssd_bwd``."""

    chunk_size: int
    dt_softplus: bool
    dt_min: float
    dt_max: float
    return_final_states: bool
    cb_in_tf32: bool
    states_fp32: bool
    recompute_states: bool
    A_is_log: bool
    has_D: bool
    has_dt_bias: bool
    has_init: bool
    has_seq_idx: bool
    A_dtype: torch.dtype
    D_dtype: torch.dtype | None
    dt_bias_dtype: torch.dtype | None
    init_dtype: torch.dtype | None
    tile_sizes: tuple[int, int, int, int, int, int, int, int]


@triton.jit
def _seg_add_combine(val_l, seg_l, val_r, seg_r):
    return tl.where(seg_l == seg_r, val_l + val_r, val_r), seg_r


@triton.jit
def _softplus(x):
    return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))), x)


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_dtb",
        "stride_sb",
        "dt_min",
        "dt_max",
    ]
)
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    B,
    L,
    NC,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_sb,
    stride_sl,
    dt_min,
    dt_max,
    H: tl.constexpr,
    Q: tl.constexpr,
    A_IS_LOG: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    BLOCK_H: tl.constexpr,
    Q_PAD: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    q_offs = tl.arange(0, Q_PAD)
    t_offs = c * Q + q_offs
    h_mask = h_offs < H
    t_mask = (q_offs < Q) & (t_offs < L)
    mask = h_mask[:, None] & t_mask[None, :]

    dt_ptrs = dt_ptr + b * stride_dtb + t_offs[None, :] * stride_dtl + h_offs[:, None] * stride_dth
    dt = tl.load(dt_ptrs, mask=mask, other=0.0).to(tl.float32)

    if HAS_DT_BIAS:
        bias = tl.load(dt_bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dt = dt + bias[:, None]
    if DT_SOFTPLUS:
        dt = _softplus(dt)
    dt = tl.minimum(tl.maximum(dt, dt_min), dt_max)
    dt = tl.where(mask, dt, 0.0)

    A = tl.load(A_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    if A_IS_LOG:
        A = -tl_libdevice.exp(A)
    dA = dt * A[:, None] * _LOG2E

    if HAS_SEQ_IDX:
        last_t = tl.minimum((c + 1) * Q, L) - 1
        s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
        s_row = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=t_mask, other=s_last).to(tl.int32)
        seg = tl.broadcast_to(s_row[None, :], (BLOCK_H, Q_PAD))
        dA_cs, _ = tl.associative_scan((dA, seg), axis=1, combine_fn=_seg_add_combine, reverse=False)
    else:
        dA_cs = tl.cumsum(dA, axis=1)

    out_base = (b * H + h_offs[:, None]) * (NC * Q_PAD) + c * Q_PAD + q_offs[None, :]
    out_mask = h_mask[:, None] & (q_offs[None, :] < Q_PAD)
    tl.store(dt_out_ptr + out_base, dt, mask=out_mask)
    tl.store(dA_cs_ptr + out_base, dA_cs, mask=out_mask)


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_bb",
        "stride_sb",
        "stride_ib",
    ]
)
def _fwd_pass_state_kernel(
    x_ptr,
    B_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    init_state_ptr,
    states_ptr,
    final_state_ptr,
    B,
    L,
    NC,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_bb,
    stride_bl,
    stride_bg,
    stride_bn,
    stride_sb,
    stride_sl,
    stride_ib,
    stride_ih,
    stride_ip,
    stride_in,
    H: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_INIT_STATE: tl.constexpr,
    RETURN_FINAL_STATE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)

    b = bh // H
    h = bh % H
    g = h // HEADS_PER_GROUP

    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_mask = p_offs < P
    n_mask = n_offs < N
    np_mask = n_mask[:, None] & p_mask[None, :]

    x_dtype = x_ptr.dtype.element_ty
    state_dtype = states_ptr.dtype.element_ty

    if HAS_INIT_STATE:
        init_ptrs = (
            init_state_ptr
            + b * stride_ib
            + h * stride_ih
            + p_offs[:, None] * stride_ip
            + n_offs[None, :] * stride_in
        )
        hid_T = tl.trans(tl.load(init_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32))
    else:
        hid_T = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)

    dt_base = bh * (NC * Q_PAD)
    st_base = bh * (NC * N * P)
    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_xb.to(tl.int64)
    sbb = ((stride_bb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_bb.to(tl.int64)
    x_bh_base = b * sxb + h * stride_xh
    b_bg_base = b * sbb + g * stride_bg

    for c in range(0, NC):
        st_ptrs = states_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        tl.store(st_ptrs, hid_T.to(state_dtype), mask=np_mask)

        d_last = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + (Q - 1))
        if HAS_SEQ_IDX:
            last_t = tl.minimum((c + 1) * Q, L) - 1
            s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
            prev_t = tl.where(c > 0, c * Q - 1, 0)
            s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
            decay_chunk = tl.where(s_last == s_prev, tl.math.exp2(d_last), 0.0)
        else:
            s_last = 0
            decay_chunk = tl.math.exp2(d_last)

        hid_T = hid_T * decay_chunk

        for k_start in range(0, Q_PAD, BLOCK_K):
            q_offs = k_start + tl.arange(0, BLOCK_K)
            t_offs = c * Q + q_offs
            t_mask = (q_offs < Q) & (t_offs < L)

            dt_tile = tl.load(dt_out_ptr + dt_base + c * Q_PAD + q_offs)
            d_tile = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + q_offs)
            if HAS_SEQ_IDX:
                s_row = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=t_mask, other=-1).to(tl.int32)
                same_last = t_mask & (s_row == s_last)
                scale_l = tl.where(same_last, dt_tile * tl.math.exp2(tl.where(same_last, d_last - d_tile, _NEG_BIG)), 0.0)
            else:
                scale_l = tl.where(t_mask, dt_tile * tl.math.exp2(tl.where(t_mask, d_last - d_tile, _NEG_BIG)), 0.0)

            b_ptrs = B_ptr + b_bg_base + t_offs[:, None] * stride_bl + n_offs[None, :] * stride_bn
            b_tile = tl.load(b_ptrs, mask=t_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            b_scaled_T = tl.trans(b_tile * scale_l[:, None])

            x_ptrs = x_ptr + x_bh_base + t_offs[:, None] * stride_xl + p_offs[None, :] * stride_xp
            x_tile = tl.load(x_ptrs, mask=t_mask[:, None] & p_mask[None, :], other=0.0)

            if USE_FP32_DOT:
                hid_T = tl.dot(b_scaled_T, x_tile.to(tl.float32), acc=hid_T, input_precision="ieee")
            else:
                hid_T = tl.dot(b_scaled_T.to(x_dtype), x_tile, acc=hid_T)

    if RETURN_FINAL_STATE:
        fin_ptrs = final_state_ptr + bh * (P * N) + p_offs[:, None] * N + n_offs[None, :]
        tl.store(fin_ptrs, tl.trans(hid_T), mask=p_mask[:, None] & n_mask[None, :])


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "S",
        "C_SEG",
        "stride_xb",
        "stride_bb",
        "stride_sb",
        "stride_ib",
    ]
)
def _fwd_state_stage1_kernel(
    x_ptr,
    B_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    seq_idx_ptr,
    init_state_ptr,
    states_ptr,
    seg_out_ptr,
    seg_decay_ptr,
    chunk_prefix_decay_ptr,
    B,
    L,
    NC,
    S,
    C_SEG,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_bb,
    stride_bl,
    stride_bg,
    stride_bn,
    stride_sb,
    stride_sl,
    stride_ib,
    stride_ih,
    stride_ip,
    stride_in,
    H: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_INIT_STATE: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    bhs = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)
    seg = bhs % S
    bh = bhs // S
    b = bh // H
    h = bh % H
    g = h // HEADS_PER_GROUP

    c_start = seg * C_SEG
    c_end = tl.minimum(c_start + C_SEG, NC)
    if c_start >= NC:
        return

    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_mask = p_offs < P
    n_mask = n_offs < N
    np_mask = n_mask[:, None] & p_mask[None, :]
    x_dtype = x_ptr.dtype.element_ty
    state_dtype = states_ptr.dtype.element_ty

    hid_T = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)
    if HAS_INIT_STATE:  # noqa: SIM102
        if seg == 0:
            init_ptrs = (
                init_state_ptr
                + b * stride_ib
                + h * stride_ih
                + p_offs[:, None] * stride_ip
                + n_offs[None, :] * stride_in
            )
            hid_T = tl.trans(tl.load(init_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32))

    dt_base = bh * (NC * Q_PAD)
    st_base = bh * (NC * N * P)
    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_xb.to(tl.int64)
    sbb = ((stride_bb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_bb.to(tl.int64)
    x_bh_base = b * sxb + h * stride_xh
    b_bg_base = b * sbb + g * stride_bg
    is_first_tile = (p_blk == 0) & (n_blk == 0)

    prefix_decay = tl.full((), 1.0, tl.float32)
    for c in range(c_start, c_end):
        st_ptrs = states_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        tl.store(st_ptrs, hid_T.to(state_dtype), mask=np_mask)
        if is_first_tile:
            tl.store(chunk_prefix_decay_ptr + bh * NC + c, prefix_decay)

        d_last = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + (Q - 1))
        if HAS_SEQ_IDX:
            last_t = tl.minimum((c + 1) * Q, L) - 1
            s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
            prev_t = tl.where(c > 0, c * Q - 1, 0)
            s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
            decay_chunk = tl.where(s_last == s_prev, tl.math.exp2(d_last), 0.0)
        else:
            s_last = 0
            decay_chunk = tl.math.exp2(d_last)

        prefix_decay = prefix_decay * decay_chunk
        hid_T = hid_T * decay_chunk

        for k_start in range(0, Q_PAD, BLOCK_K):
            q_offs = k_start + tl.arange(0, BLOCK_K)
            t_offs = c * Q + q_offs
            t_mask = (q_offs < Q) & (t_offs < L)

            dt_tile = tl.load(dt_out_ptr + dt_base + c * Q_PAD + q_offs)
            d_tile = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + q_offs)
            if HAS_SEQ_IDX:
                s_row = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=t_mask, other=-1).to(tl.int32)
                same_last = t_mask & (s_row == s_last)
                scale_l = tl.where(same_last, dt_tile * tl.math.exp2(tl.where(same_last, d_last - d_tile, _NEG_BIG)), 0.0)
            else:
                scale_l = tl.where(t_mask, dt_tile * tl.math.exp2(tl.where(t_mask, d_last - d_tile, _NEG_BIG)), 0.0)

            b_tile = tl.load(
                B_ptr + b_bg_base + t_offs[:, None] * stride_bl + n_offs[None, :] * stride_bn,
                mask=t_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            b_scaled_T = tl.trans(b_tile * scale_l[:, None])
            x_tile = tl.load(
                x_ptr + x_bh_base + t_offs[:, None] * stride_xl + p_offs[None, :] * stride_xp,
                mask=t_mask[:, None] & p_mask[None, :],
                other=0.0,
            )
            if USE_FP32_DOT:
                hid_T = tl.dot(b_scaled_T, x_tile.to(tl.float32), acc=hid_T, input_precision="ieee")
            else:
                hid_T = tl.dot(b_scaled_T.to(x_dtype), x_tile, acc=hid_T)

    tl.store(seg_out_ptr + (bh * S + seg) * (N * P) + n_offs[:, None] * P + p_offs[None, :], hid_T, mask=np_mask)
    if is_first_tile:
        tl.store(seg_decay_ptr + bh * S + seg, prefix_decay)


@triton.jit(do_not_specialize=["S"])
def _fwd_state_seg_scan_kernel(
    seg_out_ptr,
    seg_decay_ptr,
    seg_in_ptr,
    final_state_ptr,
    S,
    P: tl.constexpr,
    N: tl.constexpr,
    RETURN_FINAL_STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)
    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_mask = p_offs < P
    n_mask = n_offs < N
    np_mask = n_mask[:, None] & p_mask[None, :]
    off_np = n_offs[:, None] * P + p_offs[None, :]
    acc = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)
    for seg in range(0, S):
        tl.store(seg_in_ptr + (bh * S + seg) * (N * P) + off_np, acc, mask=np_mask)
        dec = tl.load(seg_decay_ptr + bh * S + seg)
        out_s = tl.load(seg_out_ptr + (bh * S + seg) * (N * P) + off_np, mask=np_mask, other=0.0)
        acc = acc * dec + out_s
    if RETURN_FINAL_STATE:
        tl.store(
            final_state_ptr + bh * (P * N) + p_offs[:, None] * N + n_offs[None, :],
            tl.trans(acc),
            mask=p_mask[:, None] & n_mask[None, :],
        )


@triton.jit(do_not_specialize=["NC", "S", "C_SEG"])
def _fwd_state_stage2_fixup_kernel(
    states_ptr,
    seg_in_ptr,
    chunk_prefix_decay_ptr,
    NC,
    S,
    C_SEG,
    P: tl.constexpr,
    N: tl.constexpr,
    BLOCK_NP: tl.constexpr,
):
    """Apply segment incoming state across all chunks in a segment, loading ``seg_in`` once per segment."""
    bhs = tl.program_id(0).to(tl.int64)
    np_blk = tl.program_id(1).to(tl.int64)
    seg_m1 = S - 1
    bh = bhs // seg_m1
    seg = 1 + (bhs % seg_m1)
    c_start = seg * C_SEG
    c_end = tl.minimum(c_start + C_SEG, NC)
    if c_start >= NC:
        return
    offs = np_blk * BLOCK_NP + tl.arange(0, BLOCK_NP)
    mask = offs < (N * P)
    hin = tl.load(seg_in_ptr + (bh * S + seg) * (N * P) + offs, mask=mask, other=0.0)
    st_bh = states_ptr + bh * (NC * N * P) + offs
    pdec_bh = chunk_prefix_decay_ptr + bh * NC
    state_dtype = states_ptr.dtype.element_ty
    for c in range(c_start, c_end):
        pdec = tl.load(pdec_bh + c)
        if pdec != 0.0:
            sp = st_bh + c * (N * P)
            loc = tl.load(sp, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(sp, (loc + pdec * hin).to(state_dtype), mask=mask, eviction_policy="evict_first")


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_bb",
        "stride_cb",
    ]
)
def _chunk_cb_ls_kernel(
    B_ptr,
    C_ptr,
    cb_ptr,
    B,
    L,
    NC,
    stride_bb,
    stride_bl,
    stride_bg,
    stride_bn,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    G: tl.constexpr,
    Q: tl.constexpr,
    N: tl.constexpr,
    NUM_TILES: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    """Precompute group-shared ``CB[b, g, c, l, s] = C[l] @ B[s]^T`` for the lower-triangular tiles once per group."""
    pid = tl.program_id(0).to(tl.int64)
    tile = pid % NUM_TILES
    bgc = pid // NUM_TILES
    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G

    l_tile = tl.where(tile == 0, 0, 1)
    s_tile = tl.where(tile == 2, 1, 0)

    l_offs = l_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    s_offs = s_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    t_l = c * Q + l_offs
    t_s = c * Q + s_offs
    l_mask = (l_offs < Q) & (t_l < L)
    s_mask = (s_offs < Q) & (t_s < L)

    sbb = ((stride_bb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_bb.to(tl.int64)
    scb = ((stride_cb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_cb.to(tl.int64)
    c_base = b * scb + g * stride_cg
    b_base = b * sbb + g * stride_bg
    acc = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)

    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        c_t = tl.load(
            C_ptr + c_base + t_l[:, None] * stride_cl + n_offs[None, :] * stride_cn,
            mask=l_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        b_t = tl.load(
            B_ptr + b_base + t_s[:, None] * stride_bl + n_offs[None, :] * stride_bn,
            mask=s_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            acc = tl.dot(c_t.to(tl.float32), tl.trans(b_t.to(tl.float32)), acc=acc, input_precision="ieee")
        else:
            acc = tl.dot(c_t, tl.trans(b_t), acc=acc)

    tl.store(
        cb_ptr + bgc * (Q_PAD * Q_PAD) + l_offs[:, None] * Q_PAD + s_offs[None, :],
        acc.to(cb_ptr.dtype.element_ty),
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_cb",
        "stride_sb",
        "stride_ob",
    ]
)
def _chunk_scan_fwd_kernel(
    x_ptr,
    C_ptr,
    D_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    states_ptr,
    cb_ptr,
    seq_idx_ptr,
    out_ptr,
    B,
    L,
    NC,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_sb,
    stride_sl,
    stride_ob,
    stride_ol,
    stride_oh,
    stride_op,
    H: tl.constexpr,
    G: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    CB_IN_TF32: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)

    num_q_tiles: tl.constexpr = Q_PAD // BLOCK_Q
    r = pid % HEADS_PER_GROUP
    tmp = pid // HEADS_PER_GROUP
    l_tile = tmp % num_q_tiles
    bgc = tmp // num_q_tiles
    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G
    h = g * HEADS_PER_GROUP + r
    bh = b * H + h
    bhc = bh * NC + c

    l_offs = l_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    t_l = c * Q + l_offs
    l_mask = (l_offs < Q) & (t_l < L)
    p_mask = p_offs < P

    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    dt_base = bhc * Q_PAD
    st_base = bhc * (N * P)
    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_xb.to(tl.int64)
    scb = ((stride_cb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_cb.to(tl.int64)
    sob = ((stride_ob.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_ob.to(tl.int64)
    x_bh_base = b * sxb + h * stride_xh
    c_bg_base = b * scb + g * stride_cg
    cb_bgc_base = bgc * (Q_PAD * Q_PAD)

    d_l = tl.load(dA_cs_ptr + dt_base + l_offs)
    if HAS_SEQ_IDX:
        prev_t = tl.where(c > 0, c * Q - 1, 0)
        s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
        s_l = tl.load(seq_idx_ptr + b * stride_sb + t_l * stride_sl, mask=l_mask, other=-1).to(tl.int32)
        scale_off = tl.where(l_mask & (s_l == s_prev), tl.math.exp2(d_l), 0.0)
    else:
        s_l = tl.zeros((BLOCK_Q,), dtype=tl.int32)
        scale_off = tl.where(l_mask, tl.math.exp2(d_l), 0.0)

    out_acc = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        c_tile = tl.load(
            C_ptr + c_bg_base + t_l[:, None] * stride_cl + n_offs[None, :] * stride_cn,
            mask=l_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        h_tile = tl.load(
            states_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            out_acc = tl.dot(c_tile.to(tl.float32), h_tile.to(tl.float32), acc=out_acc, input_precision="ieee")
        else:
            out_acc = tl.dot(c_tile, h_tile.to(x_dtype), acc=out_acc)

    out_acc = out_acc * scale_off[:, None]

    if num_q_tiles == 2:  # noqa: SIM102
        if l_tile == 1:
            s0_offs = tl.arange(0, BLOCK_Q)
            t_s0 = c * Q + s0_offs
            s0_mask = (s0_offs < Q) & (t_s0 < L)
            cb_off = tl.load(cb_ptr + cb_bgc_base + l_offs[:, None] * Q_PAD + s0_offs[None, :]).to(tl.float32)
            d_s0 = tl.load(dA_cs_ptr + dt_base + s0_offs)
            dt_s0 = tl.load(dt_out_ptr + dt_base + s0_offs)
            pair0 = l_mask[:, None] & s0_mask[None, :]
            if HAS_SEQ_IDX:
                s_s0 = tl.load(seq_idx_ptr + b * stride_sb + t_s0 * stride_sl, mask=s0_mask, other=-2).to(tl.int32)
                pair0 = pair0 & (s_l[:, None] == s_s0[None, :])
            diff0 = tl.where(pair0, d_l[:, None] - d_s0[None, :], _NEG_BIG)
            cb0_scaled = cb_off * tl.math.exp2(diff0) * dt_s0[None, :]
            x_s0 = tl.load(
                x_ptr + x_bh_base + t_s0[:, None] * stride_xl + p_offs[None, :] * stride_xp,
                mask=s0_mask[:, None] & p_mask[None, :],
                other=0.0,
            )
            if USE_FP32_DOT:
                out_acc = tl.dot(cb0_scaled, x_s0.to(tl.float32), acc=out_acc, input_precision="ieee")
            elif CB_IN_TF32:
                out_acc = tl.dot(cb0_scaled, x_s0.to(tl.float32), acc=out_acc, input_precision="tf32")
            else:
                out_acc = tl.dot(cb0_scaled.to(x_dtype), x_s0, acc=out_acc)

    cb_diag = tl.load(cb_ptr + cb_bgc_base + l_offs[:, None] * Q_PAD + l_offs[None, :]).to(tl.float32)
    dt_l = tl.load(dt_out_ptr + dt_base + l_offs)
    pair_d = l_mask[:, None] & l_mask[None, :] & (l_offs[:, None] >= l_offs[None, :])
    if HAS_SEQ_IDX:
        pair_d = pair_d & (s_l[:, None] == s_l[None, :])
    diff_d = tl.where(pair_d, d_l[:, None] - d_l[None, :], _NEG_BIG)
    cbd_scaled = cb_diag * tl.math.exp2(diff_d) * dt_l[None, :]

    x_l = tl.load(
        x_ptr + x_bh_base + t_l[:, None] * stride_xl + p_offs[None, :] * stride_xp,
        mask=l_mask[:, None] & p_mask[None, :],
        other=0.0,
    )
    if USE_FP32_DOT:
        out_acc = tl.dot(cbd_scaled, x_l.to(tl.float32), acc=out_acc, input_precision="ieee")
    elif CB_IN_TF32:
        out_acc = tl.dot(cbd_scaled, x_l.to(tl.float32), acc=out_acc, input_precision="tf32")
    else:
        out_acc = tl.dot(cbd_scaled.to(x_dtype), x_l, acc=out_acc)

    if HAS_D:
        D_val = tl.load(D_ptr + h).to(tl.float32)
        out_acc = out_acc + D_val * x_l.to(tl.float32)

    out_ptrs = (
        out_ptr
        + b * sob
        + t_l[:, None] * stride_ol
        + h * stride_oh
        + p_offs[None, :] * stride_op
    )
    tl.store(out_ptrs, out_acc.to(out_dtype), mask=l_mask[:, None] & p_mask[None, :])


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_cb",
        "stride_sb",
        "stride_ob",
    ]
)
def _chunk_scan_fwd_group_kernel(
    x_ptr,
    C_ptr,
    D_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    states_ptr,
    cb_ptr,
    seq_idx_ptr,
    out_ptr,
    B,
    L,
    NC,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_sb,
    stride_sl,
    stride_ob,
    stride_ol,
    stride_oh,
    stride_op,
    H: tl.constexpr,
    G: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_N1: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    """Group-shared forward chunk scan: loads ``C``, ``cb_diag``, and ``seq_idx`` once across all heads in a group."""
    pid = tl.program_id(0).to(tl.int64)
    num_q_tiles: tl.constexpr = Q_PAD // BLOCK_Q
    l_tile = pid % num_q_tiles
    bgc = pid // num_q_tiles
    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G

    l_offs = l_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    p_offs = tl.arange(0, BLOCK_P)
    t_l = c * Q + l_offs
    l_mask = (l_offs < Q) & (t_l < L)
    p_mask = p_offs < P
    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty

    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_xb.to(tl.int64)
    scb = ((stride_cb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_cb.to(tl.int64)
    sob = ((stride_ob.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_ob.to(tl.int64)
    c_bg_base = b * scb + g * stride_cg
    cb_bgc_base = bgc * (Q_PAD * Q_PAD)

    n0 = tl.arange(0, BLOCK_N)
    n0_mask = n0 < N
    c0 = tl.load(
        C_ptr + c_bg_base + t_l[:, None] * stride_cl + n0[None, :] * stride_cn,
        mask=l_mask[:, None] & n0_mask[None, :],
        other=0.0,
    )
    if HAS_N1:
        n1 = BLOCK_N + tl.arange(0, BLOCK_N)
        n1_mask = n1 < N
        c1 = tl.load(
            C_ptr + c_bg_base + t_l[:, None] * stride_cl + n1[None, :] * stride_cn,
            mask=l_mask[:, None] & n1_mask[None, :],
            other=0.0,
        )

    cb_diag_raw = tl.load(cb_ptr + cb_bgc_base + l_offs[:, None] * Q_PAD + l_offs[None, :])
    pair_d = l_mask[:, None] & l_mask[None, :] & (l_offs[:, None] >= l_offs[None, :])

    s0_offs = tl.arange(0, BLOCK_Q)
    t_s0 = c * Q + s0_offs
    s0_mask = (s0_offs < Q) & (t_s0 < L)
    if HAS_SEQ_IDX:
        prev_t = tl.where(c > 0, c * Q - 1, 0)
        s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
        s_l = tl.load(seq_idx_ptr + b * stride_sb + t_l * stride_sl, mask=l_mask, other=-1).to(tl.int32)
        m_off = l_mask & (s_l == s_prev)
        pair_d = pair_d & (s_l[:, None] == s_l[None, :])
        s_s0 = tl.load(seq_idx_ptr + b * stride_sb + t_s0 * stride_sl, mask=s0_mask, other=-2).to(tl.int32)
        pair0 = l_mask[:, None] & s0_mask[None, :] & (s_l[:, None] == s_s0[None, :])
    else:
        m_off = l_mask
        pair0 = l_mask[:, None] & s0_mask[None, :]

    h_base = g * HEADS_PER_GROUP
    for r in range(0, HEADS_PER_GROUP):
        h = h_base + r
        bhc = (b * H + h) * NC + c
        dt_base = bhc * Q_PAD
        st_base = bhc * (N * P)
        x_bh_base = b * sxb + h * stride_xh

        d_l = tl.load(dA_cs_ptr + dt_base + l_offs)
        scale_off = tl.where(m_off, tl.math.exp2(d_l), 0.0)
        h0 = tl.load(states_ptr + st_base + n0[:, None] * P + p_offs[None, :], mask=n0_mask[:, None] & p_mask[None, :], other=0.0)
        out_acc = tl.dot(c0, h0.to(x_dtype))
        if HAS_N1:
            h1 = tl.load(
                states_ptr + st_base + n1[:, None] * P + p_offs[None, :],
                mask=n1_mask[:, None] & p_mask[None, :],
                other=0.0,
            )
            out_acc = tl.dot(c1, h1.to(x_dtype), acc=out_acc)
        out_acc = out_acc * scale_off[:, None]

        if num_q_tiles == 2:  # noqa: SIM102
            if l_tile == 1:
                cb_off = tl.load(cb_ptr + cb_bgc_base + l_offs[:, None] * Q_PAD + s0_offs[None, :]).to(tl.float32)
                d_s0 = tl.load(dA_cs_ptr + dt_base + s0_offs)
                dt_s0 = tl.load(dt_out_ptr + dt_base + s0_offs)
                diff0 = tl.where(pair0, d_l[:, None] - d_s0[None, :], _NEG_BIG)
                cb0_scaled = cb_off * tl.math.exp2(diff0) * dt_s0[None, :]
                x_s0 = tl.load(
                    x_ptr + x_bh_base + t_s0[:, None] * stride_xl + p_offs[None, :] * stride_xp,
                    mask=s0_mask[:, None] & p_mask[None, :],
                    other=0.0,
                )
                out_acc = tl.dot(cb0_scaled.to(x_dtype), x_s0, acc=out_acc)

        dt_l = tl.load(dt_out_ptr + dt_base + l_offs)
        diff_d = tl.where(pair_d, d_l[:, None] - d_l[None, :], _NEG_BIG)
        cbd_scaled = cb_diag_raw.to(tl.float32) * tl.math.exp2(diff_d) * dt_l[None, :]
        x_l = tl.load(
            x_ptr + x_bh_base + t_l[:, None] * stride_xl + p_offs[None, :] * stride_xp,
            mask=l_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        out_acc = tl.dot(cbd_scaled.to(x_dtype), x_l, acc=out_acc)

        if HAS_D:
            D_val = tl.load(D_ptr + h).to(tl.float32)
            out_acc = out_acc + D_val * x_l.to(tl.float32)

        tl.store(
            out_ptr + b * sob + t_l[:, None] * stride_ol + h * stride_oh + p_offs[None, :] * stride_op,
            out_acc.to(out_dtype),
            mask=l_mask[:, None] & p_mask[None, :],
        )


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_cb",
        "stride_dob",
        "stride_sb",
        "stride_dfb",
    ]
)
def _bwd_pass_state_kernel(
    C_ptr,
    dA_cs_ptr,
    dout_ptr,
    states_ptr,
    seq_idx_ptr,
    dfinal_state_ptr,
    dstates_ptr,
    dd_carry_ptr,
    dinit_state_ptr,
    B,
    L,
    NC,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_sb,
    stride_sl,
    stride_dfb,
    stride_dfh,
    stride_dfp,
    stride_dfn,
    H: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_DINIT: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)
    num_n_blks = tl.num_programs(2).to(tl.int64)
    tile_id = p_blk * num_n_blks + n_blk

    b = bh // H
    h = bh % H
    g = h // HEADS_PER_GROUP

    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_mask = p_offs < P
    n_mask = n_offs < N
    np_mask = n_mask[:, None] & p_mask[None, :]

    c_dtype = C_ptr.dtype.element_ty
    dstate_dtype = dstates_ptr.dtype.element_ty

    if HAS_DFINAL:
        df_ptrs = (
            dfinal_state_ptr
            + b * stride_dfb
            + h * stride_dfh
            + p_offs[:, None] * stride_dfp
            + n_offs[None, :] * stride_dfn
        )
        dh_T = tl.trans(tl.load(df_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32))
    else:
        dh_T = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)

    dt_base = bh * (NC * Q_PAD)
    st_base = bh * (NC * N * P)
    carry_base = bh * (NC * NUM_TILES)
    scb = ((stride_cb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_cb.to(tl.int64)
    sdob = ((stride_dob.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dob.to(tl.int64)
    c_bg_base = b * scb + g * stride_cg
    do_bh_base = b * sdob + h * stride_doh

    for step in range(0, NC):
        c = NC - 1 - step
        dst_ptrs = dstates_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        tl.store(dst_ptrs, dh_T.to(dstate_dtype), mask=np_mask)

        d_last = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + (Q - 1))
        if HAS_SEQ_IDX:
            last_t = tl.minimum((c + 1) * Q, L) - 1
            s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
            prev_t = tl.where(c > 0, c * Q - 1, 0)
            s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
            decay_chunk = tl.where(s_last == s_prev, tl.math.exp2(d_last), 0.0)
        else:
            s_prev = 0
            decay_chunk = tl.math.exp2(d_last)

        h_ptrs = states_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        h_T = tl.load(h_ptrs, mask=np_mask, other=0.0).to(tl.float32)
        carry_part = tl.sum(h_T * dh_T) * decay_chunk
        tl.store(dd_carry_ptr + carry_base + c * NUM_TILES + tile_id, carry_part)

        dh_T = dh_T * decay_chunk

        for k_start in range(0, Q_PAD, BLOCK_K):
            q_offs = k_start + tl.arange(0, BLOCK_K)
            t_offs = c * Q + q_offs
            t_mask = (q_offs < Q) & (t_offs < L)

            d_tile = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + q_offs)
            if HAS_SEQ_IDX:
                s_row = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=t_mask, other=-1).to(tl.int32)
                scale_c = tl.where(t_mask & (s_row == s_prev), tl.math.exp2(d_tile), 0.0)
            else:
                scale_c = tl.where(t_mask, tl.math.exp2(d_tile), 0.0)

            c_ptrs = C_ptr + c_bg_base + t_offs[:, None] * stride_cl + n_offs[None, :] * stride_cn
            c_tile = tl.load(c_ptrs, mask=t_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            c_scaled_T = tl.trans(c_tile * scale_c[:, None])

            do_ptrs = dout_ptr + do_bh_base + t_offs[:, None] * stride_dol + p_offs[None, :] * stride_dop
            do_tile = tl.load(do_ptrs, mask=t_mask[:, None] & p_mask[None, :], other=0.0)

            if USE_FP32_DOT:
                dh_T = tl.dot(c_scaled_T, do_tile.to(tl.float32), acc=dh_T, input_precision="ieee")
            else:
                dh_T = tl.dot(c_scaled_T.to(c_dtype), do_tile.to(c_dtype), acc=dh_T)

    if HAS_DINIT:
        di_ptrs = dinit_state_ptr + bh * (P * N) + p_offs[:, None] * N + n_offs[None, :]
        tl.store(di_ptrs, tl.trans(dh_T), mask=p_mask[:, None] & n_mask[None, :])


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "S",
        "C_SEG",
        "stride_cb",
        "stride_dob",
        "stride_sb",
        "stride_dfb",
    ]
)
def _bwd_state_stage1_kernel(
    C_ptr,
    dA_cs_ptr,
    dout_ptr,
    seq_idx_ptr,
    dfinal_state_ptr,
    dstates_ptr,
    seg_out_ptr,
    seg_decay_ptr,
    chunk_suffix_decay_ptr,
    chunk_gamma_ptr,
    B,
    L,
    NC,
    S,
    C_SEG,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_sb,
    stride_sl,
    stride_dfb,
    stride_dfh,
    stride_dfp,
    stride_dfn,
    H: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    bhs = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)
    seg = bhs % S
    bh = bhs // S
    b = bh // H
    h = bh % H
    g = h // HEADS_PER_GROUP

    c_start = seg * C_SEG
    c_end = tl.minimum(c_start + C_SEG, NC)
    if c_start >= NC:
        return

    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_mask = p_offs < P
    n_mask = n_offs < N
    np_mask = n_mask[:, None] & p_mask[None, :]

    c_dtype = C_ptr.dtype.element_ty
    dstate_dtype = dstates_ptr.dtype.element_ty

    dh_T = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)
    if HAS_DFINAL:  # noqa: SIM102
        if seg == (S - 1):
            df_ptrs = (
                dfinal_state_ptr
                + b * stride_dfb
                + h * stride_dfh
                + p_offs[:, None] * stride_dfp
                + n_offs[None, :] * stride_dfn
            )
            dh_T = tl.trans(tl.load(df_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32))

    dt_base = bh * (NC * Q_PAD)
    st_base = bh * (NC * N * P)
    scb = ((stride_cb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_cb.to(tl.int64)
    sdob = ((stride_dob.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dob.to(tl.int64)
    c_bg_base = b * scb + g * stride_cg
    do_bh_base = b * sdob + h * stride_doh
    is_first_tile = (p_blk == 0) & (n_blk == 0)

    suffix_decay = tl.full((), 1.0, tl.float32)
    seg_len = c_end - c_start
    for step in range(0, seg_len):
        c = c_end - 1 - step
        dst_ptrs = dstates_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        tl.store(dst_ptrs, dh_T.to(dstate_dtype), mask=np_mask)

        d_last = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + (Q - 1))
        if HAS_SEQ_IDX:
            last_t = tl.minimum((c + 1) * Q, L) - 1
            s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
            prev_t = tl.where(c > 0, c * Q - 1, 0)
            s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
            decay_chunk = tl.where(s_last == s_prev, tl.math.exp2(d_last), 0.0)
        else:
            s_prev = 0
            decay_chunk = tl.math.exp2(d_last)

        if is_first_tile:
            tl.store(chunk_suffix_decay_ptr + bh * NC + c, suffix_decay)
            tl.store(chunk_gamma_ptr + bh * NC + c, decay_chunk)

        suffix_decay = suffix_decay * decay_chunk
        dh_T = dh_T * decay_chunk

        for k_start in range(0, Q_PAD, BLOCK_K):
            q_offs = k_start + tl.arange(0, BLOCK_K)
            t_offs = c * Q + q_offs
            t_mask = (q_offs < Q) & (t_offs < L)

            d_tile = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + q_offs)
            if HAS_SEQ_IDX:
                s_row = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=t_mask, other=-1).to(tl.int32)
                scale_c = tl.where(t_mask & (s_row == s_prev), tl.math.exp2(d_tile), 0.0)
            else:
                scale_c = tl.where(t_mask, tl.math.exp2(d_tile), 0.0)

            c_tile = tl.load(
                C_ptr + c_bg_base + t_offs[:, None] * stride_cl + n_offs[None, :] * stride_cn,
                mask=t_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            c_scaled_T = tl.trans(c_tile * scale_c[:, None])
            do_tile = tl.load(
                dout_ptr + do_bh_base + t_offs[:, None] * stride_dol + p_offs[None, :] * stride_dop,
                mask=t_mask[:, None] & p_mask[None, :],
                other=0.0,
            )
            if USE_FP32_DOT:
                dh_T = tl.dot(c_scaled_T, do_tile.to(tl.float32), acc=dh_T, input_precision="ieee")
            else:
                dh_T = tl.dot(c_scaled_T.to(c_dtype), do_tile.to(c_dtype), acc=dh_T)

    tl.store(seg_out_ptr + (bh * S + seg) * (N * P) + n_offs[:, None] * P + p_offs[None, :], dh_T, mask=np_mask)
    if is_first_tile:
        tl.store(seg_decay_ptr + bh * S + seg, suffix_decay)


@triton.jit(do_not_specialize=["S"])
def _bwd_state_seg_scan_kernel(
    seg_out_ptr,
    seg_decay_ptr,
    seg_in_ptr,
    dinit_state_ptr,
    S,
    P: tl.constexpr,
    N: tl.constexpr,
    HAS_DINIT: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)
    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_mask = p_offs < P
    n_mask = n_offs < N
    np_mask = n_mask[:, None] & p_mask[None, :]
    off_np = n_offs[:, None] * P + p_offs[None, :]
    acc = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)
    for step in range(0, S):
        seg = S - 1 - step
        tl.store(seg_in_ptr + (bh * S + seg) * (N * P) + off_np, acc, mask=np_mask)
        dec = tl.load(seg_decay_ptr + bh * S + seg)
        out_s = tl.load(seg_out_ptr + (bh * S + seg) * (N * P) + off_np, mask=np_mask, other=0.0)
        acc = acc * dec + out_s
    if HAS_DINIT:
        tl.store(
            dinit_state_ptr + bh * (P * N) + p_offs[:, None] * N + n_offs[None, :],
            tl.trans(acc),
            mask=p_mask[:, None] & n_mask[None, :],
        )


@triton.jit(do_not_specialize=["NC", "S", "C_SEG"])
def _bwd_state_stage2_fixup_kernel(
    states_ptr,
    dstates_ptr,
    seg_in_ptr,
    chunk_suffix_decay_ptr,
    chunk_gamma_ptr,
    dd_carry_ptr,
    NC,
    S,
    C_SEG,
    P: tl.constexpr,
    N: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_NP: tl.constexpr,
):
    """Apply segment incoming ``dstates`` once per segment and emit ``dd_carry`` for all chunks."""
    bhs = tl.program_id(0).to(tl.int64)
    np_blk = tl.program_id(1).to(tl.int64)
    bh = bhs // S
    seg = bhs % S
    c_start = seg * C_SEG
    c_end = tl.minimum(c_start + C_SEG, NC)
    if c_start >= NC:
        return

    offs = np_blk * BLOCK_NP + tl.arange(0, BLOCK_NP)
    mask = offs < (N * P)
    is_last_seg = seg == (S - 1)
    dhin = (
        tl.zeros((BLOCK_NP,), dtype=tl.float32)
        if is_last_seg
        else tl.load(seg_in_ptr + (bh * S + seg) * (N * P) + offs, mask=mask, other=0.0)
    )
    st_bh = states_ptr + bh * (NC * N * P) + offs
    dst_bh = dstates_ptr + bh * (NC * N * P) + offs
    sdec_bh = chunk_suffix_decay_ptr + bh * NC
    gam_bh = chunk_gamma_ptr + bh * NC
    carry_bh = dd_carry_ptr + bh * (NC * NUM_TILES)
    dstate_dtype = dstates_ptr.dtype.element_ty

    for c in range(c_start, c_end):
        sdec = tl.load(sdec_bh + c)
        gamma = tl.load(gam_bh + c)
        dh = tl.load(dst_bh + c * (N * P), mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if (not is_last_seg) and (sdec != 0.0):
            dh = dh + sdec * dhin
            tl.store(dst_bh + c * (N * P), dh.to(dstate_dtype), mask=mask, eviction_policy="evict_first")
        h = tl.load(st_bh + c * (N * P), mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(carry_bh + c * NUM_TILES + np_blk, tl.sum(h * dh) * gamma)


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_dob",
        "stride_sb",
    ]
)
def _bwd_dcb_group_kernel(
    x_ptr,
    dout_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    cb_ptr,
    seq_idx_ptr,
    dcb_g_ptr,
    ddt_t_ptr,
    dd_add_t_ptr,
    B,
    L,
    NC,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_sb,
    stride_sl,
    H: tl.constexpr,
    G: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    """Accumulate group-reduced ``dcb_g[b, g, c, l, s]`` across a group's heads in registers (zero atomics) and emit
    per-head intra-chunk ``ddt`` and ``dd_add`` vectors."""
    pid = tl.program_id(0).to(tl.int64)
    tile = pid % NUM_TILES
    bgc = pid // NUM_TILES
    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G

    l_tile = tl.where(tile == 0, 0, 1)
    s_tile = tl.where(tile == 2, 1, 0)
    is_diag = tile != 1

    q_idx = tl.arange(0, BLOCK_Q)
    l_offs = l_tile * BLOCK_Q + q_idx
    s_offs = s_tile * BLOCK_Q + q_idx
    p_offs = tl.arange(0, BLOCK_P)
    t_l = c * Q + l_offs
    t_s = c * Q + s_offs
    l_mask = (l_offs < Q) & (t_l < L)
    s_mask = (s_offs < Q) & (t_s < L)
    p_mask = p_offs < P

    x_dtype = x_ptr.dtype.element_ty
    dcb_dtype = dcb_g_ptr.dtype.element_ty
    cb_base = bgc * (Q_PAD * Q_PAD)
    cb_raw = tl.load(cb_ptr + cb_base + l_offs[:, None] * Q_PAD + s_offs[None, :])

    pair_mask = l_mask[:, None] & s_mask[None, :]
    if is_diag:
        pair_mask = pair_mask & (l_offs[:, None] >= s_offs[None, :])
    if HAS_SEQ_IDX:
        l_seq = tl.load(seq_idx_ptr + b * stride_sb + t_l * stride_sl, mask=l_mask, other=-1).to(tl.int32)
        s_seq = tl.load(seq_idx_ptr + b * stride_sb + t_s * stride_sl, mask=s_mask, other=-2).to(tl.int32)
        pair_mask = pair_mask & (l_seq[:, None] == s_seq[None, :])

    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_xb.to(tl.int64)
    sdob = ((stride_dob.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dob.to(tl.int64)
    x_b = x_ptr + b * sxb
    do_b = dout_ptr + b * sdob

    dcb_g = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
    h_start = g * HEADS_PER_GROUP

    for r in range(0, HEADS_PER_GROUP):
        h = h_start + r
        bh = b * H + h
        bhc = bh * NC + c
        dt_base = bhc * Q_PAD

        d_l = tl.load(dA_cs_ptr + dt_base + l_offs)
        d_s = tl.load(dA_cs_ptr + dt_base + s_offs)
        dt_s = tl.load(dt_out_ptr + dt_base + s_offs)

        do_l = tl.load(
            do_b + t_l[:, None] * stride_dol + h * stride_doh + p_offs[None, :] * stride_dop,
            mask=l_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        x_s = tl.load(
            x_b + t_s[:, None] * stride_xl + h * stride_xh + p_offs[None, :] * stride_xp,
            mask=s_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            dox = tl.dot(do_l.to(tl.float32), tl.trans(x_s.to(tl.float32)), input_precision="ieee")
        else:
            dox = tl.dot(do_l.to(x_dtype), tl.trans(x_s))

        diff = tl.where(pair_mask, d_l[:, None] - d_s[None, :], _NEG_BIG)
        dox = dox * tl.math.exp2(diff)
        dcb_g += dox * dt_s[None, :]

        dox = dox * cb_raw.to(tl.float32)
        sc_base = (bhc * NUM_TILES + tile) * BLOCK_Q
        tl.store(ddt_t_ptr + sc_base + q_idx, tl.sum(dox, axis=0))
        tl.store(dd_add_t_ptr + sc_base + q_idx, tl.sum(dox * dt_s[None, :], axis=1))

    tl.store(dcb_g_ptr + cb_base + l_offs[:, None] * Q_PAD + s_offs[None, :], dcb_g.to(dcb_dtype))


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_bb",
        "stride_dob",
        "stride_sb",
        "stride_dxb",
    ]
)
def _bwd_dx_kernel(
    x_ptr,
    B_ptr,
    D_ptr,
    dout_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    dstates_ptr,
    cb_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_off_ptr,
    dD_part_ptr,
    B,
    L,
    NC,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_bb,
    stride_bl,
    stride_bg,
    stride_bn,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_sb,
    stride_sl,
    stride_dxb,
    stride_dxl,
    stride_dxh,
    stride_dxp,
    H: tl.constexpr,
    G: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    CB_IN_TF32: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    """Compute ``dx``, ``ddt_off_B``, and ``dD_part`` per ``(b, h, c, s_tile)``, mirroring ``_chunk_scan_fwd_kernel``."""
    pid = tl.program_id(0).to(tl.int64)
    num_q_tiles: tl.constexpr = Q_PAD // BLOCK_Q
    r = pid % HEADS_PER_GROUP
    tmp = pid // HEADS_PER_GROUP
    s_tile = tmp % num_q_tiles
    bgc = tmp // num_q_tiles
    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G
    h = g * HEADS_PER_GROUP + r
    bh = b * H + h
    bhc = bh * NC + c

    s_offs = s_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    p_offs = tl.arange(0, BLOCK_P)
    t_s = c * Q + s_offs
    s_mask = (s_offs < Q) & (t_s < L)
    p_mask = p_offs < P

    x_dtype = x_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty
    dt_base = bhc * Q_PAD
    st_base = bhc * (N * P)
    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_xb.to(tl.int64)
    sbb = ((stride_bb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_bb.to(tl.int64)
    sdob = ((stride_dob.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dob.to(tl.int64)
    sdxb = ((stride_dxb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dxb.to(tl.int64)
    b_bg_base = b * sbb + g * stride_bg
    do_bh_base = b * sdob + h * stride_doh
    cb_bgc_base = bgc * (Q_PAD * Q_PAD)

    d_s = tl.load(dA_cs_ptr + dt_base + s_offs)
    dt_s = tl.load(dt_out_ptr + dt_base + s_offs)
    d_last = tl.load(dA_cs_ptr + dt_base + (Q - 1))
    if HAS_SEQ_IDX:
        last_t = tl.minimum((c + 1) * Q, L) - 1
        s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
        s_seq = tl.load(seq_idx_ptr + b * stride_sb + t_s * stride_sl, mask=s_mask, other=-1).to(tl.int32)
        same_last = s_mask & (s_seq == s_last)
        coef_B = tl.where(same_last, tl.math.exp2(tl.where(same_last, d_last - d_s, _NEG_BIG)), 0.0)
    else:
        s_seq = tl.zeros((BLOCK_Q,), dtype=tl.int32)
        coef_B = tl.where(s_mask, tl.math.exp2(tl.where(s_mask, d_last - d_s, _NEG_BIG)), 0.0)

    du_acc = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        b_t = tl.load(
            B_ptr + b_bg_base + t_s[:, None] * stride_bl + n_offs[None, :] * stride_bn,
            mask=s_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        dh_t = tl.load(
            dstates_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            du_acc = tl.dot(b_t.to(tl.float32), dh_t.to(tl.float32), acc=du_acc, input_precision="ieee")
        else:
            du_acc = tl.dot(b_t, dh_t.to(x_dtype), acc=du_acc)
    du_acc = du_acc * coef_B[:, None]

    # Reload x_s at the dD epilogue instead of holding it live across the intra-chunk dots (lets maxnreg=128 hit 4 CTAs/SM).
    x_ptrs = x_ptr + b * sxb + t_s[:, None] * stride_xl + h * stride_xh + p_offs[None, :] * stride_xp
    x_s_raw = tl.load(x_ptrs, mask=s_mask[:, None] & p_mask[None, :], other=0.0)
    tl.store(ddt_off_ptr + dt_base + s_offs, tl.sum(du_acc * x_s_raw.to(tl.float32), axis=1))

    if num_q_tiles == 2:  # noqa: SIM102
        if s_tile == 0:
            l1_offs = BLOCK_Q + tl.arange(0, BLOCK_Q)
            t_l1 = c * Q + l1_offs
            l1_mask = (l1_offs < Q) & (t_l1 < L)
            cb10 = tl.trans(tl.load(cb_ptr + cb_bgc_base + l1_offs[:, None] * Q_PAD + s_offs[None, :])).to(tl.float32)
            d_l1 = tl.load(dA_cs_ptr + dt_base + l1_offs)
            pair1 = s_mask[:, None] & l1_mask[None, :]
            if HAS_SEQ_IDX:
                l1_seq = tl.load(seq_idx_ptr + b * stride_sb + t_l1 * stride_sl, mask=l1_mask, other=-2).to(tl.int32)
                pair1 = pair1 & (l1_seq[None, :] == s_seq[:, None])
            diff1 = tl.where(pair1, d_l1[None, :] - d_s[:, None], _NEG_BIG)
            cbT1 = cb10 * tl.math.exp2(diff1)
            do_l1 = tl.load(
                dout_ptr + do_bh_base + t_l1[:, None] * stride_dol + p_offs[None, :] * stride_dop,
                mask=l1_mask[:, None] & p_mask[None, :],
                other=0.0,
            )
            if USE_FP32_DOT:
                du_acc = tl.dot(cbT1, do_l1.to(tl.float32), acc=du_acc, input_precision="ieee")
            elif CB_IN_TF32:
                du_acc = tl.dot(cbT1, do_l1.to(tl.float32), acc=du_acc, input_precision="tf32")
            else:
                du_acc = tl.dot(cbT1.to(x_dtype), do_l1.to(x_dtype), acc=du_acc)

    cbd = tl.trans(tl.load(cb_ptr + cb_bgc_base + s_offs[:, None] * Q_PAD + s_offs[None, :])).to(tl.float32)
    pair_d = s_mask[:, None] & s_mask[None, :] & (s_offs[None, :] >= s_offs[:, None])
    if HAS_SEQ_IDX:
        pair_d = pair_d & (s_seq[None, :] == s_seq[:, None])
    diff_d = tl.where(pair_d, d_s[None, :] - d_s[:, None], _NEG_BIG)
    cbTd = cbd * tl.math.exp2(diff_d)
    do_s = tl.load(
        dout_ptr + do_bh_base + t_s[:, None] * stride_dol + p_offs[None, :] * stride_dop,
        mask=s_mask[:, None] & p_mask[None, :],
        other=0.0,
    )
    if USE_FP32_DOT:
        du_acc = tl.dot(cbTd, do_s.to(tl.float32), acc=du_acc, input_precision="ieee")
    elif CB_IN_TF32:
        du_acc = tl.dot(cbTd, do_s.to(tl.float32), acc=du_acc, input_precision="tf32")
    else:
        du_acc = tl.dot(cbTd.to(x_dtype), do_s.to(x_dtype), acc=du_acc)

    do_s_f = do_s.to(tl.float32)
    dx_tile = du_acc * dt_s[:, None]
    if HAS_D:
        D_val = tl.load(D_ptr + h).to(tl.float32)
        dx_tile = dx_tile + D_val * do_s_f
        x_s_ep = tl.load(x_ptrs, mask=s_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
        tl.store(dD_part_ptr + bhc * num_q_tiles + s_tile, tl.sum(x_s_ep * do_s_f))

    tl.store(
        dx_ptr + b * sdxb + t_s[:, None] * stride_dxl + h * stride_dxh + p_offs[None, :] * stride_dxp,
        dx_tile.to(dx_dtype),
        mask=s_mask[:, None] & p_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_cb",
        "stride_sb",
        "stride_dbb",
    ]
)
def _bwd_db_kernel(
    x_ptr,
    C_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    dstates_ptr,
    dcb_g_ptr,
    seq_idx_ptr,
    dB_ptr,
    B,
    L,
    NC,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_sb,
    stride_sl,
    stride_dbb,
    stride_dbl,
    stride_dbg,
    stride_dbn,
    H: tl.constexpr,
    G: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    """Compute ``dB`` across the full chunk ``Q_PAD`` so ``x`` and ``dstates`` are read once per group."""
    bgc = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G

    s_offs = tl.arange(0, Q_PAD)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_offs = tl.arange(0, BLOCK_P)
    t_s = c * Q + s_offs
    s_mask = (s_offs < Q) & (t_s < L)
    n_mask = n_offs < N
    p_mask = p_offs < P
    x_dtype = x_ptr.dtype.element_ty

    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_xb.to(tl.int64)
    scb = ((stride_cb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_cb.to(tl.int64)
    sdbb = ((stride_dbb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dbb.to(tl.int64)
    x_b = x_ptr + b * sxb

    if HAS_SEQ_IDX:
        last_t = tl.minimum((c + 1) * Q, L) - 1
        s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
        s_seq = tl.load(seq_idx_ptr + b * stride_sb + t_s * stride_sl, mask=s_mask, other=-1).to(tl.int32)
        same_last = s_mask & (s_seq == s_last)
    else:
        same_last = s_mask

    dB_acc = tl.zeros((Q_PAD, BLOCK_N), dtype=tl.float32)
    h_start = g * HEADS_PER_GROUP
    for r in range(0, HEADS_PER_GROUP):
        h = h_start + r
        bh = b * H + h
        bhc = bh * NC + c
        dt_base = bhc * Q_PAD
        st_base = bhc * (N * P)

        d_s = tl.load(dA_cs_ptr + dt_base + s_offs)
        dt_s = tl.load(dt_out_ptr + dt_base + s_offs)
        d_last = tl.load(dA_cs_ptr + dt_base + (Q - 1))
        scale_B = tl.where(same_last, dt_s * tl.math.exp2(tl.where(same_last, d_last - d_s, _NEG_BIG)), 0.0)

        x_t = tl.load(
            x_b + t_s[:, None] * stride_xl + h * stride_xh + p_offs[None, :] * stride_xp,
            mask=s_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dh_t = tl.load(
            dstates_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            dB_acc = tl.dot(x_t * scale_B[:, None], tl.trans(dh_t.to(tl.float32)), acc=dB_acc, input_precision="ieee")
        else:
            dB_acc = tl.dot((x_t * scale_B[:, None]).to(x_dtype), tl.trans(dh_t.to(x_dtype)), acc=dB_acc)

    dcb_base = bgc * (Q_PAD * Q_PAD)
    c_bg_base = b * scb + g * stride_cg
    for l_start in range(0, Q_PAD, BLOCK_L):
        l_offs = l_start + tl.arange(0, BLOCK_L)
        t_l = c * Q + l_offs
        l_mask = (l_offs < Q) & (t_l < L)
        pair = (l_offs[:, None] >= s_offs[None, :]) & l_mask[:, None] & s_mask[None, :]
        dcb_ls = tl.load(dcb_g_ptr + dcb_base + l_offs[:, None] * Q_PAD + s_offs[None, :], mask=pair, other=0.0)
        c_t = tl.load(
            C_ptr + c_bg_base + t_l[:, None] * stride_cl + n_offs[None, :] * stride_cn,
            mask=l_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            dB_acc = tl.dot(tl.trans(dcb_ls.to(tl.float32)), c_t.to(tl.float32), acc=dB_acc, input_precision="ieee")
        else:
            dB_acc = tl.dot(tl.trans(dcb_ls).to(x_dtype), c_t, acc=dB_acc)

    tl.store(
        dB_ptr + b * sdbb + t_s[:, None] * stride_dbl + g * stride_dbg + n_offs[None, :] * stride_dbn,
        dB_acc.to(dB_ptr.dtype.element_ty),
        mask=s_mask[:, None] & n_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_dob",
        "stride_bb",
        "stride_cb",
        "stride_sb",
        "stride_dcb",
    ]
)
def _bwd_dc_kernel(
    dout_ptr,
    B_ptr,
    C_ptr,
    dA_cs_ptr,
    states_ptr,
    dcb_g_ptr,
    seq_idx_ptr,
    dC_ptr,
    dd_off_C_ptr,
    B,
    L,
    NC,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_bb,
    stride_bl,
    stride_bg,
    stride_bn,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_sb,
    stride_sl,
    stride_dcb,
    stride_dcl,
    stride_dcg,
    stride_dcn,
    H: tl.constexpr,
    G: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
):
    """Compute ``dC`` and fuse ``dd_off_C[h, l] = sum_n (dC_off_h[l, n] * C[l, n])`` via inner-product associativity."""
    bgc = tl.program_id(0).to(tl.int64)
    q_tile = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)
    num_n_blks = tl.num_programs(2).to(tl.int64)
    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G

    l_offs = q_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_offs = tl.arange(0, BLOCK_P)
    t_l = c * Q + l_offs
    l_mask = (l_offs < Q) & (t_l < L)
    n_mask = n_offs < N
    p_mask = p_offs < P
    b_dtype = B_ptr.dtype.element_ty

    sdob = ((stride_dob.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dob.to(tl.int64)
    sbb = ((stride_bb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_bb.to(tl.int64)
    scb = ((stride_cb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_cb.to(tl.int64)
    sdcb = ((stride_dcb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGN_ELEMS > 1 else stride_dcb.to(tl.int64)
    do_b = dout_ptr + b * sdob

    if HAS_SEQ_IDX:
        prev_t = tl.where(c > 0, c * Q - 1, 0)
        s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
        l_seq = tl.load(seq_idx_ptr + b * stride_sb + t_l * stride_sl, mask=l_mask, other=-1).to(tl.int32)
        same_prev = l_mask & (l_seq == s_prev)
    else:
        same_prev = l_mask

    c_tile = tl.load(
        C_ptr + b * scb + t_l[:, None] * stride_cl + g * stride_cg + n_offs[None, :] * stride_cn,
        mask=l_mask[:, None] & n_mask[None, :],
        other=0.0,
    )

    dC_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
    h_start = g * HEADS_PER_GROUP
    for r in range(0, HEADS_PER_GROUP):
        h = h_start + r
        bh = b * H + h
        bhc = bh * NC + c
        dt_base = bhc * Q_PAD
        st_base = bhc * (N * P)

        d_l = tl.load(dA_cs_ptr + dt_base + l_offs)
        scale_C = tl.where(same_prev, tl.math.exp2(d_l), 0.0)
        do_t = tl.load(
            do_b + t_l[:, None] * stride_dol + h * stride_doh + p_offs[None, :] * stride_dop,
            mask=l_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        h_t = tl.load(
            states_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            dC_h = tl.dot(do_t * scale_C[:, None], tl.trans(h_t.to(tl.float32)), input_precision="ieee")
        else:
            dC_h = tl.dot((do_t * scale_C[:, None]).to(b_dtype), tl.trans(h_t.to(b_dtype)))

        dC_acc += dC_h
        dd_off_C_h = tl.sum(dC_h * c_tile.to(tl.float32), axis=1)
        tl.store(dd_off_C_ptr + (bhc * num_n_blks + n_blk) * Q_PAD + l_offs, dd_off_C_h)

    dcb_base = bgc * (Q_PAD * Q_PAD)
    b_bg_base = b * sbb + g * stride_bg
    for s_start in range(0, Q_PAD, BLOCK_S):
        if s_start <= q_tile * BLOCK_Q:
            s_offs = s_start + tl.arange(0, BLOCK_S)
            t_s = c * Q + s_offs
            s_mask = (s_offs < Q) & (t_s < L)
            pair = (l_offs[:, None] >= s_offs[None, :]) & l_mask[:, None] & s_mask[None, :]
            dcb_ls = tl.load(dcb_g_ptr + dcb_base + l_offs[:, None] * Q_PAD + s_offs[None, :], mask=pair, other=0.0)
            b_t = tl.load(
                B_ptr + b_bg_base + t_s[:, None] * stride_bl + n_offs[None, :] * stride_bn,
                mask=s_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if USE_FP32_DOT:
                dC_acc = tl.dot(dcb_ls.to(tl.float32), b_t.to(tl.float32), acc=dC_acc, input_precision="ieee")
            else:
                dC_acc = tl.dot(dcb_ls.to(b_dtype), b_t, acc=dC_acc)

    tl.store(
        dC_ptr + b * sdcb + t_l[:, None] * stride_dcl + g * stride_dcg + n_offs[None, :] * stride_dcn,
        dC_acc.to(dC_ptr.dtype.element_ty),
        mask=l_mask[:, None] & n_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_dtb",
        "stride_sb",
        "stride_ddtb",
        "dt_min",
        "dt_max",
    ]
)
def _bwd_dt_da_scan_kernel(
    A_ptr,
    dt_raw_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dd_carry_ptr,
    ddt_t_ptr,
    dd_add_t_ptr,
    ddt_off_ptr,
    dd_off_C_ptr,
    seq_idx_ptr,
    ddt_raw_ptr,
    dA_part_ptr,
    ddt_bias_part_ptr,
    B,
    L,
    NC,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_sb,
    stride_sl,
    stride_ddtb,
    stride_ddtl,
    stride_ddth,
    dt_min,
    dt_max,
    H: tl.constexpr,
    Q: tl.constexpr,
    NUM_CARRY_TILES: tl.constexpr,
    A_IS_LOG: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    CARRY_PAD: tl.constexpr,
):
    """Reverse segmented scan for ``ddA`` and softplus/clamp backward for ``ddt``, ``dA``, and ``ddt_bias``."""
    pid = tl.program_id(0).to(tl.int64)
    c = pid % NC
    bh = pid // NC
    b = bh // H
    h = bh % H
    bhc = bh * NC + c
    dt_base = bhc * Q_PAD
    num_q_tiles: tl.constexpr = Q_PAD // BLOCK_Q

    A_val = tl.load(A_ptr + h).to(tl.float32)
    if A_IS_LOG:
        A_val = -tl_libdevice.exp(A_val)
    bias_val = tl.load(dt_bias_ptr + h).to(tl.float32) if HAS_DT_BIAS else 0.0
    carry_offs = tl.arange(0, CARRY_PAD)
    dd_carry = tl.sum(
        tl.load(
            dd_carry_ptr + bhc * NUM_CARRY_TILES + carry_offs,
            mask=carry_offs < NUM_CARRY_TILES,
            other=0.0,
        )
    )

    q_offs = tl.arange(0, Q_PAD)
    t_offs = c * Q + q_offs
    m_all = (q_offs < Q) & (t_offs < L)
    last_valid = tl.minimum(Q, L - c * Q) - 1

    dt_c = tl.load(dt_out_ptr + dt_base + q_offs)
    ddt_off_B = tl.load(ddt_off_ptr + dt_base + q_offs)
    dd_off_C = tl.load(dd_off_C_ptr + dt_base + q_offs)

    if num_q_tiles == 1:
        ddt_intra = tl.load(ddt_t_ptr + bhc * BLOCK_Q + q_offs)
        dd_add = tl.load(dd_add_t_ptr + bhc * BLOCK_Q + q_offs)
    else:
        is_lo = q_offs < BLOCK_Q
        local_q = q_offs % BLOCK_Q
        sc_base = bhc * (3 * BLOCK_Q)
        t0_ddt = tl.load(ddt_t_ptr + sc_base + 0 * BLOCK_Q + local_q)
        t1_ddt = tl.load(ddt_t_ptr + sc_base + 1 * BLOCK_Q + local_q)
        t2_ddt = tl.load(ddt_t_ptr + sc_base + 2 * BLOCK_Q + local_q)
        ddt_intra = tl.where(is_lo, t0_ddt + t1_ddt, t2_ddt)

        t0_add = tl.load(dd_add_t_ptr + sc_base + 0 * BLOCK_Q + local_q)
        t1_add = tl.load(dd_add_t_ptr + sc_base + 1 * BLOCK_Q + local_q)
        t2_add = tl.load(dd_add_t_ptr + sc_base + 2 * BLOCK_Q + local_q)
        dd_add = tl.where(is_lo, t0_add, t1_add + t2_add)

    dd_sub = ddt_intra * dt_c
    r1 = ddt_off_B * dt_c
    dd = dd_add - dd_sub + dd_off_C - r1
    dd_last = dd_carry + tl.sum(r1)
    dd = tl.where(q_offs == last_valid, dd + dd_last, dd)
    dd = tl.where(m_all, dd, 0.0)

    if HAS_SEQ_IDX:
        seq_all = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=m_all, other=-1).to(tl.int32)
        ddA, _ = tl.associative_scan((dd, seq_all), axis=0, combine_fn=_seg_add_combine, reverse=True)
    else:
        ddA = tl.cumsum(dd, axis=0, reverse=True)
    ddA = tl.where(m_all, ddA, 0.0)

    ddt_total = (ddt_intra + ddt_off_B) + ddA * A_val
    dA_part = tl.sum(ddA * dt_c)

    dt_pre = tl.load(
        dt_raw_ptr + b * stride_dtb + t_offs * stride_dtl + h * stride_dth,
        mask=m_all,
        other=0.0,
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_pre = dt_pre + bias_val
    if DT_SOFTPLUS:
        dt_sp = _softplus(dt_pre)
        sp_grad = tl.where(dt_pre <= 20.0, tl.sigmoid(dt_pre), 1.0)
    else:
        dt_sp = dt_pre
        sp_grad = 1.0

    in_bounds = m_all & (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_raw = tl.where(in_bounds, ddt_total * sp_grad, 0.0)
    tl.store(
        ddt_raw_ptr + b * stride_ddtb + t_offs * stride_ddtl + h * stride_ddth,
        ddt_raw.to(ddt_raw_ptr.dtype.element_ty),
        mask=m_all,
    )
    tl.store(dA_part_ptr + bhc, dA_part)
    if HAS_DT_BIAS:
        tl.store(ddt_bias_part_ptr + bhc, tl.sum(ddt_raw))


@triton.jit(do_not_specialize=["B", "NC"])
def _bwd_reduce_params_kernel(
    A_ptr,
    dA_part_ptr,
    dD_part_ptr,
    ddt_bias_part_ptr,
    dA_out_ptr,
    dD_out_ptr,
    ddt_bias_out_ptr,
    B,
    NC,
    H: tl.constexpr,
    NUM_Q_TILES: tl.constexpr,
    A_IS_LOG: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduce per-(batch, chunk) partial gradients for ``A`` (or ``A_log``), ``D``, and ``dt_bias`` in one launch."""
    h = tl.program_id(0).to(tl.int64)
    acc_A = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc_D = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc_bias = tl.zeros((BLOCK_C,), dtype=tl.float32)
    c_idx = tl.arange(0, BLOCK_C)

    for b in range(0, B):
        bh_nc = (b * H + h) * NC
        for c_start in range(0, NC, BLOCK_C):
            c_offs = c_start + c_idx
            m = c_offs < NC
            acc_A += tl.load(dA_part_ptr + bh_nc + c_offs, mask=m, other=0.0)
            if HAS_DT_BIAS:
                acc_bias += tl.load(ddt_bias_part_ptr + bh_nc + c_offs, mask=m, other=0.0)
            if HAS_D:
                d_base = (bh_nc + c_offs) * NUM_Q_TILES
                acc_D += tl.load(dD_part_ptr + d_base, mask=m, other=0.0)
                if NUM_Q_TILES == 2:
                    acc_D += tl.load(dD_part_ptr + d_base + 1, mask=m, other=0.0)

    dA_val = tl.sum(acc_A)
    if A_IS_LOG:
        dA_val = dA_val * (-tl_libdevice.exp(tl.load(A_ptr + h).to(tl.float32)))
    tl.store(dA_out_ptr + h, dA_val.to(dA_out_ptr.dtype.element_ty))
    if HAS_D:
        tl.store(dD_out_ptr + h, tl.sum(acc_D).to(dD_out_ptr.dtype.element_ty))
    if HAS_DT_BIAS:
        tl.store(ddt_bias_out_ptr + h, tl.sum(acc_bias).to(ddt_bias_out_ptr.dtype.element_ty))


@functools.lru_cache(maxsize=64)
def _resolve_tile_sizes(Q: int, P: int, N: int, use_fp32_dot: bool) -> tuple[int, int, int, int, int, int, int, int]:
    q_pad = max(16, triton.next_power_of_2(Q))
    block_q = min(64, q_pad)
    block_p = max(16, triton.next_power_of_2(P))
    block_n = min(64, max(16, triton.next_power_of_2(N)))
    block_k_state = min(64, q_pad)
    block_p_state = block_p
    block_n_state = min(64, max(16, triton.next_power_of_2(N)))
    block_n_db = min(64 if use_fp32_dot else 128, max(16, triton.next_power_of_2(N)))
    return q_pad, block_q, block_p, block_n, block_k_state, block_p_state, block_n_state, block_n_db


def _batch_align_elems(*tensors: torch.Tensor) -> int:
    align = 16 // tensors[0].element_size()
    if align <= 1:
        return 1
    for t in tensors:
        if (t.data_ptr() & 15) != 0 or (t.stride(0) % align) != 0:
            return 1
    return align


def _resolve_state_segments(batch: int, heads: int, n_chunks: int, num_p: int, num_n: int) -> tuple[int, int]:
    """Choose ``(n_segments, chunks_per_segment)``; returns ``(1, n_chunks)`` when the 1-stage grid saturates SMs."""
    base_ctas = batch * heads * num_p * num_n
    if n_chunks < _TWO_STAGE_MIN_CHUNKS or base_ctas >= _TWO_STAGE_MAX_BASE_CTAS:
        return 1, n_chunks
    target_s = min(_TWO_STAGE_MAX_SEGMENTS, n_chunks // 8, (_TWO_STAGE_TARGET_CTAS + base_ctas - 1) // base_ctas)
    if target_s <= 1:
        return 1, n_chunks
    c_seg = (n_chunks + target_s - 1) // target_s
    n_seg = (n_chunks + c_seg - 1) // c_seg
    return n_seg, c_seg


def _in_checkpoint_recompute_or_hook() -> bool:
    """Whether forward is running inside autograd backward (reentrant GC recompute) or ``torch.utils.checkpoint``'s
    non-reentrant ``saved_tensors_hooks`` (where initial forward discards saved tensors and recompute feeds backward
    immediately)."""
    if torch._C._current_graph_task_id() != -1:
        return True
    top_hooks = torch._C._autograd._top_saved_tensors_default_hooks(True)
    return top_hooks is not None and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"


def _resolve_recompute_states(
    batch: int,
    length: int,
    recompute_states: bool | None,
    *,
    allow_checkpoint_save: bool = True,
) -> bool:
    if recompute_states is not None:
        return bool(recompute_states)
    raw = env_str("HALO_MAMBA2_SSD_RECOMPUTE_STATES", "auto")
    if not raw or raw.strip().lower() == "auto":
        if allow_checkpoint_save and _in_checkpoint_recompute_or_hook():
            return False
        return batch * length >= _RECOMPUTE_STATES_MIN_TOKENS
    parsed = parse_flag(raw)
    if parsed is not None:
        return parsed
    if allow_checkpoint_save and _in_checkpoint_recompute_or_hook():
        return False
    return batch * length >= _RECOMPUTE_STATES_MIN_TOKENS


def _run_fwd_pass_state(
    hidden_states: torch.Tensor,
    B: torch.Tensor,
    dt_out: torch.Tensor,
    dA_cs: torch.Tensor,
    seq_idx_t: torch.Tensor,
    init_t: torch.Tensor,
    *,
    batch: int,
    length: int,
    heads: int,
    head_dim: int,
    state_size: int,
    heads_per_group: int,
    chunk_size: int,
    n_chunks: int,
    q_pad: int,
    block_k_state: int,
    block_p_state: int,
    block_n_state: int,
    state_dtype: torch.dtype,
    has_init: bool,
    return_final_states: bool,
    has_seq_idx: bool,
    stride_sb: int,
    stride_sl: int,
    use_fp32_dot: bool,
    x_stride: tuple[int, int, int, int] | None = None,
    b_stride: tuple[int, int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    device = hidden_states.device
    states = torch.empty((batch, heads, n_chunks, state_size, head_dim), device=device, dtype=state_dtype)
    final_state = (
        torch.empty((batch, heads, head_dim, state_size), device=device, dtype=torch.float32)
        if return_final_states
        else states
    )
    sx0, sx1, sx2, sx3 = x_stride if x_stride is not None else hidden_states.stride()
    sb0, sb1, sb2, sb3 = b_stride if b_stride is not None else B.stride()
    si0, si1, si2, si3 = init_t.stride() if has_init else (0, 0, 0, 0)
    num_p = (head_dim + block_p_state - 1) // block_p_state
    num_n = (state_size + block_n_state - 1) // block_n_state
    align_elems = _batch_align_elems(hidden_states, B)
    n_seg, c_seg = _resolve_state_segments(batch, heads, n_chunks, num_p, num_n)

    if n_seg == 1:
        _fwd_pass_state_kernel[(batch * heads, num_p, num_n)](
            hidden_states,
            B,
            dt_out,
            dA_cs,
            seq_idx_t,
            init_t,
            states,
            final_state,
            batch,
            length,
            n_chunks,
            sx0,
            sx1,
            sx2,
            sx3,
            sb0,
            sb1,
            sb2,
            sb3,
            stride_sb,
            stride_sl,
            si0,
            si1,
            si2,
            si3,
            H=heads,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            HAS_INIT_STATE=has_init,
            RETURN_FINAL_STATE=return_final_states,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            Q_PAD=q_pad,
            BLOCK_K=block_k_state,
            BLOCK_P=block_p_state,
            BLOCK_N=block_n_state,
            ALIGN_ELEMS=align_elems,
            num_warps=4,
            num_stages=2 if use_fp32_dot else 3,
        )
    else:
        seg_out = torch.empty((batch, heads, n_seg, state_size, head_dim), device=device, dtype=torch.float32)
        seg_in = torch.empty((batch, heads, n_seg, state_size, head_dim), device=device, dtype=torch.float32)
        seg_decay = torch.empty((batch, heads, n_seg), device=device, dtype=torch.float32)
        chunk_pdec = torch.empty((batch, heads, n_chunks), device=device, dtype=torch.float32)
        s1_launch = {"num_warps": 4, "num_stages": 2} if use_fp32_dot else {"num_warps": 4, "num_stages": 2, "maxnreg": 128}
        _fwd_state_stage1_kernel[(batch * heads * n_seg, num_p, num_n)](
            hidden_states,
            B,
            dt_out,
            dA_cs,
            seq_idx_t,
            init_t,
            states,
            seg_out,
            seg_decay,
            chunk_pdec,
            batch,
            length,
            n_chunks,
            n_seg,
            c_seg,
            sx0,
            sx1,
            sx2,
            sx3,
            sb0,
            sb1,
            sb2,
            sb3,
            stride_sb,
            stride_sl,
            si0,
            si1,
            si2,
            si3,
            H=heads,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            HAS_INIT_STATE=has_init,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            Q_PAD=q_pad,
            BLOCK_K=block_k_state,
            BLOCK_P=block_p_state,
            BLOCK_N=block_n_state,
            ALIGN_ELEMS=align_elems,
            **s1_launch,
        )
        scan_bp = min(32, block_p_state)
        scan_bn = min(32, block_n_state)
        _fwd_state_seg_scan_kernel[
            (batch * heads, (head_dim + scan_bp - 1) // scan_bp, (state_size + scan_bn - 1) // scan_bn)
        ](
            seg_out,
            seg_decay,
            seg_in,
            final_state,
            n_seg,
            P=head_dim,
            N=state_size,
            RETURN_FINAL_STATE=return_final_states,
            BLOCK_P=scan_bp,
            BLOCK_N=scan_bn,
            num_warps=4,
        )
        if n_chunks > c_seg:
            np_tiles = (state_size * head_dim + _FIXUP_BLOCK_NP - 1) // _FIXUP_BLOCK_NP
            _fwd_state_stage2_fixup_kernel[(batch * heads * (n_seg - 1), np_tiles)](
                states,
                seg_in,
                chunk_pdec,
                n_chunks,
                n_seg,
                c_seg,
                P=head_dim,
                N=state_size,
                BLOCK_NP=_FIXUP_BLOCK_NP,
                num_warps=4,
            )

    return states, (final_state if return_final_states else None)


def _run_bwd_pass_state(
    C: torch.Tensor,
    dA_cs: torch.Tensor,
    dout: torch.Tensor,
    states: torch.Tensor,
    seq_arg: torch.Tensor,
    dfinal_state: torch.Tensor | None,
    *,
    batch: int,
    length: int,
    heads: int,
    head_dim: int,
    state_size: int,
    heads_per_group: int,
    chunk_size: int,
    n_chunks: int,
    q_pad: int,
    block_k_state: int,
    block_p_state: int,
    block_n_state: int,
    state_dtype: torch.dtype,
    has_init: bool,
    has_seq_idx: bool,
    stride_sb: int,
    stride_sl: int,
    use_fp32_dot: bool,
    c_stride: tuple[int, int, int, int] | None = None,
    do_stride: tuple[int, int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    device = dout.device
    num_p = (head_dim + block_p_state - 1) // block_p_state
    num_n = (state_size + block_n_state - 1) // block_n_state
    n_seg, c_seg = _resolve_state_segments(batch, heads, n_chunks, num_p, num_n)
    num_carry_tiles = num_p * num_n if n_seg == 1 else (state_size * head_dim + _FIXUP_BLOCK_NP - 1) // _FIXUP_BLOCK_NP
    dstates = torch.empty((batch, heads, n_chunks, state_size, head_dim), device=device, dtype=state_dtype)
    dd_carry = torch.empty((batch, heads, n_chunks, num_carry_tiles), device=device, dtype=torch.float32)
    has_dfinal = dfinal_state is not None
    dfinal_arg = dfinal_state if has_dfinal else dstates
    dinit_state = (
        torch.empty((batch, heads, head_dim, state_size), device=device, dtype=torch.float32) if has_init else dstates
    )

    sc0, sc1, sc2, sc3 = c_stride if c_stride is not None else C.stride()
    sdo0, sdo1, sdo2, sdo3 = do_stride if do_stride is not None else dout.stride()
    sdf0, sdf1, sdf2, sdf3 = dfinal_arg.stride() if has_dfinal else (0, 0, 0, 0)
    align_elems = _batch_align_elems(C, dout)

    if n_seg == 1:
        _bwd_pass_state_kernel[(batch * heads, num_p, num_n)](
            C,
            dA_cs,
            dout,
            states,
            seq_arg,
            dfinal_arg,
            dstates,
            dd_carry,
            dinit_state,
            batch,
            length,
            n_chunks,
            sc0,
            sc1,
            sc2,
            sc3,
            sdo0,
            sdo1,
            sdo2,
            sdo3,
            stride_sb,
            stride_sl,
            sdf0,
            sdf1,
            sdf2,
            sdf3,
            H=heads,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            NUM_TILES=num_carry_tiles,
            HAS_DFINAL=has_dfinal,
            HAS_DINIT=has_init,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            Q_PAD=q_pad,
            BLOCK_K=block_k_state,
            BLOCK_P=block_p_state,
            BLOCK_N=block_n_state,
            ALIGN_ELEMS=align_elems,
            num_warps=4,
            num_stages=2 if use_fp32_dot else 3,
        )
    else:
        seg_out = torch.empty((batch, heads, n_seg, state_size, head_dim), device=device, dtype=torch.float32)
        seg_in = torch.empty((batch, heads, n_seg, state_size, head_dim), device=device, dtype=torch.float32)
        seg_decay = torch.empty((batch, heads, n_seg), device=device, dtype=torch.float32)
        chunk_sdec = torch.empty((batch, heads, n_chunks), device=device, dtype=torch.float32)
        chunk_gamma = torch.empty((batch, heads, n_chunks), device=device, dtype=torch.float32)
        s1_launch = {"num_warps": 4, "num_stages": 2} if use_fp32_dot else {"num_warps": 4, "num_stages": 2, "maxnreg": 128}
        _bwd_state_stage1_kernel[(batch * heads * n_seg, num_p, num_n)](
            C,
            dA_cs,
            dout,
            seq_arg,
            dfinal_arg,
            dstates,
            seg_out,
            seg_decay,
            chunk_sdec,
            chunk_gamma,
            batch,
            length,
            n_chunks,
            n_seg,
            c_seg,
            sc0,
            sc1,
            sc2,
            sc3,
            sdo0,
            sdo1,
            sdo2,
            sdo3,
            stride_sb,
            stride_sl,
            sdf0,
            sdf1,
            sdf2,
            sdf3,
            H=heads,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            HAS_DFINAL=has_dfinal,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            Q_PAD=q_pad,
            BLOCK_K=block_k_state,
            BLOCK_P=block_p_state,
            BLOCK_N=block_n_state,
            ALIGN_ELEMS=align_elems,
            **s1_launch,
        )
        scan_bp = min(32, block_p_state)
        scan_bn = min(32, block_n_state)
        _bwd_state_seg_scan_kernel[
            (batch * heads, (head_dim + scan_bp - 1) // scan_bp, (state_size + scan_bn - 1) // scan_bn)
        ](
            seg_out,
            seg_decay,
            seg_in,
            dinit_state,
            n_seg,
            P=head_dim,
            N=state_size,
            HAS_DINIT=has_init,
            BLOCK_P=scan_bp,
            BLOCK_N=scan_bn,
            num_warps=4,
        )
        _bwd_state_stage2_fixup_kernel[(batch * heads * n_seg, num_carry_tiles)](
            states,
            dstates,
            seg_in,
            chunk_sdec,
            chunk_gamma,
            dd_carry,
            n_chunks,
            n_seg,
            c_seg,
            P=head_dim,
            N=state_size,
            NUM_TILES=num_carry_tiles,
            BLOCK_NP=_FIXUP_BLOCK_NP,
            num_warps=4,
        )

    return dstates, dd_carry, (dinit_state if has_init else None), num_carry_tiles


def _can_use_triton_ssd(hidden_states: torch.Tensor, B: torch.Tensor, C: torch.Tensor, chunk_size: int) -> bool:
    if not hidden_states.is_cuda or hidden_states.numel() == 0:
        return False
    if chunk_size < 1 or chunk_size > _MAX_CHUNK_SIZE or hidden_states.shape[-1] > 64:
        return False
    if hidden_states.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return B.dtype == hidden_states.dtype and C.dtype == hidden_states.dtype


def mamba2_ssd_fwd(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    *,
    chunk_size: int,
    dt_softplus: bool,
    dt_min: float,
    dt_max: float,
    return_final_states: bool,
    cb_in_tf32: bool,
    states_fp32: bool,
    recompute_states: bool | None = None,
    A_is_log: bool = False,
    allow_checkpoint_save: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    Mamba2SSDFwdMeta,
]:
    """Run the fused Triton SSD forward pass and return outputs, backward intermediates, and metadata."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    heads_per_group = heads // groups
    n_chunks = (length + chunk_size - 1) // chunk_size
    device = hidden_states.device

    use_fp32_dot = hidden_states.dtype == torch.float32
    tile_sizes = _resolve_tile_sizes(chunk_size, head_dim, state_size, use_fp32_dot)
    q_pad, block_q, block_p, block_n, block_k_state, block_p_state, block_n_state, _ = tile_sizes
    state_dtype = torch.float32 if (use_fp32_dot or states_fp32) else hidden_states.dtype
    cb_dtype = torch.float32 if use_fp32_dot else hidden_states.dtype
    num_q_tiles = q_pad // block_q
    num_cb_tiles = 3 if num_q_tiles == 2 else 1

    A_c = A if A.is_contiguous() else A.contiguous()
    has_D = D is not None
    D_c = (D if D.is_contiguous() else D.contiguous()) if has_D else A_c
    has_dt_bias = dt_bias is not None
    dt_bias_c = (dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()) if has_dt_bias else A_c

    has_seq_idx = seq_idx is not None
    if has_seq_idx:
        seq_idx_t = seq_idx if seq_idx.dtype == torch.int32 else seq_idx.to(torch.int32)
        stride_sb, stride_sl = seq_idx_t.stride()
    else:
        seq_idx_t = A_c
        stride_sb, stride_sl = 0, 0

    dt_out = torch.empty((batch, heads, n_chunks, q_pad), device=device, dtype=torch.float32)
    dA_cs = torch.empty((batch, heads, n_chunks, q_pad), device=device, dtype=torch.float32)
    sdt0, sdt1, sdt2 = dt.stride()
    block_h = 8 if heads >= 8 else triton.next_power_of_2(heads)
    _chunk_cumsum_fwd_kernel[(n_chunks, (heads + block_h - 1) // block_h, batch)](
        dt,
        A_c,
        dt_bias_c,
        seq_idx_t,
        dt_out,
        dA_cs,
        batch,
        length,
        n_chunks,
        sdt0,
        sdt1,
        sdt2,
        stride_sb,
        stride_sl,
        dt_min,
        dt_max,
        H=heads,
        Q=chunk_size,
        A_IS_LOG=A_is_log,
        HAS_DT_BIAS=has_dt_bias,
        DT_SOFTPLUS=dt_softplus,
        HAS_SEQ_IDX=has_seq_idx,
        BLOCK_H=block_h,
        Q_PAD=q_pad,
        num_warps=4,
    )

    x_stride = hidden_states.stride()
    b_stride = B.stride()
    c_stride = C.stride()
    sx0, sx1, sx2, sx3 = x_stride
    sb0, sb1, sb2, sb3 = b_stride
    sc0, sc1, sc2, sc3 = c_stride

    has_init = initial_states is not None
    init_t = initial_states if has_init else dt_out
    states, final_state = _run_fwd_pass_state(
        hidden_states,
        B,
        dt_out,
        dA_cs,
        seq_idx_t,
        init_t,
        batch=batch,
        length=length,
        heads=heads,
        head_dim=head_dim,
        state_size=state_size,
        heads_per_group=heads_per_group,
        chunk_size=chunk_size,
        n_chunks=n_chunks,
        q_pad=q_pad,
        block_k_state=block_k_state,
        block_p_state=block_p_state,
        block_n_state=block_n_state,
        state_dtype=state_dtype,
        has_init=has_init,
        return_final_states=return_final_states,
        has_seq_idx=has_seq_idx,
        stride_sb=stride_sb,
        stride_sl=stride_sl,
        use_fp32_dot=use_fp32_dot,
        x_stride=x_stride,
        b_stride=b_stride,
    )

    cb_ls = torch.empty((batch, groups, n_chunks, q_pad, q_pad), device=device, dtype=cb_dtype)
    _chunk_cb_ls_kernel[(batch * groups * n_chunks * num_cb_tiles,)](
        B,
        C,
        cb_ls,
        batch,
        length,
        n_chunks,
        sb0,
        sb1,
        sb2,
        sb3,
        sc0,
        sc1,
        sc2,
        sc3,
        G=groups,
        Q=chunk_size,
        N=state_size,
        NUM_TILES=num_cb_tiles,
        USE_FP32_DOT=use_fp32_dot,
        Q_PAD=q_pad,
        BLOCK_Q=block_q,
        BLOCK_N=block_n,
        ALIGN_ELEMS=_batch_align_elems(B, C),
        num_warps=4,
        num_stages=2 if use_fp32_dot else 3,
    )

    out = torch.empty((batch, length, heads, head_dim), device=device, dtype=hidden_states.dtype)
    so0, so1, so2, so3 = out.stride()
    align_scan = _batch_align_elems(hidden_states, C, out)
    bgc_qt = batch * groups * n_chunks * num_q_tiles
    if (
        not use_fp32_dot
        and not cb_in_tf32
        and block_p >= head_dim
        and state_size <= 2 * block_n
        and heads_per_group >= 4
        and bgc_qt >= _GROUP_SCAN_MIN_CTAS
    ):
        _chunk_scan_fwd_group_kernel[(bgc_qt,)](
            hidden_states,
            C,
            D_c,
            dt_out,
            dA_cs,
            states,
            cb_ls,
            seq_idx_t,
            out,
            batch,
            length,
            n_chunks,
            sx0,
            sx1,
            sx2,
            sx3,
            sc0,
            sc1,
            sc2,
            sc3,
            stride_sb,
            stride_sl,
            so0,
            so1,
            so2,
            so3,
            H=heads,
            G=groups,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            HAS_D=has_D,
            HAS_SEQ_IDX=has_seq_idx,
            HAS_N1=state_size > block_n,
            Q_PAD=q_pad,
            BLOCK_Q=block_q,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            ALIGN_ELEMS=align_scan,
            num_warps=4,
            num_stages=3,
        )
    else:
        _chunk_scan_fwd_kernel[(bgc_qt * heads_per_group, (head_dim + block_p - 1) // block_p)](
            hidden_states,
            C,
            D_c,
            dt_out,
            dA_cs,
            states,
            cb_ls,
            seq_idx_t,
            out,
            batch,
            length,
            n_chunks,
            sx0,
            sx1,
            sx2,
            sx3,
            sc0,
            sc1,
            sc2,
            sc3,
            stride_sb,
            stride_sl,
            so0,
            so1,
            so2,
            so3,
            H=heads,
            G=groups,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            HAS_D=has_D,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            CB_IN_TF32=cb_in_tf32,
            Q_PAD=q_pad,
            BLOCK_Q=block_q,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            ALIGN_ELEMS=align_scan,
            num_warps=4,
            num_stages=2,
        )

    do_recompute = _resolve_recompute_states(
        batch, length, recompute_states, allow_checkpoint_save=allow_checkpoint_save
    )
    meta = Mamba2SSDFwdMeta(
        chunk_size=chunk_size,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=dt_max,
        return_final_states=return_final_states,
        cb_in_tf32=cb_in_tf32,
        states_fp32=states_fp32,
        recompute_states=do_recompute,
        A_is_log=A_is_log,
        has_D=has_D,
        has_dt_bias=has_dt_bias,
        has_init=has_init,
        has_seq_idx=has_seq_idx,
        A_dtype=A.dtype,
        D_dtype=D.dtype if has_D else None,
        dt_bias_dtype=dt_bias.dtype if has_dt_bias else None,
        init_dtype=initial_states.dtype if has_init else None,
        tile_sizes=tile_sizes,
    )
    return (
        out,
        final_state,
        A_c,
        D_c if has_D else None,
        dt_bias_c if has_dt_bias else None,
        seq_idx_t if has_seq_idx else None,
        dt_out,
        dA_cs,
        None if do_recompute else states,
        None if do_recompute else cb_ls,
        meta,
    )


def mamba2_ssd_bwd(
    dout: torch.Tensor,
    dfinal_state: torch.Tensor | None,
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A_c: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D_c: torch.Tensor | None,
    dt_bias_c: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    seq_idx_t: torch.Tensor | None,
    dt_out: torch.Tensor,
    dA_cs: torch.Tensor,
    states: torch.Tensor | None,
    meta: Mamba2SSDFwdMeta,
    *,
    cb_ls: torch.Tensor | None = None,
    dx_out: torch.Tensor | None = None,
    dB_out: torch.Tensor | None = None,
    dC_out: torch.Tensor | None = None,
    ddt_out: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run the fused Triton SSD backward pass, optionally writing gradients into pre-allocated output views."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2], B.shape[3]
    heads_per_group = heads // groups
    chunk_size = meta.chunk_size
    n_chunks = (length + chunk_size - 1) // chunk_size
    device = hidden_states.device

    use_fp32_dot = hidden_states.dtype == torch.float32
    q_pad, block_q, block_p, block_n, block_k_state, block_p_state, block_n_state, block_n_db = meta.tile_sizes
    state_dtype = torch.float32 if (use_fp32_dot or meta.states_fp32) else hidden_states.dtype
    cb_dtype = torch.float32 if use_fp32_dot else hidden_states.dtype
    num_q_tiles = q_pad // block_q
    num_cb_tiles = 3 if num_q_tiles == 2 else 1

    has_seq_idx = meta.has_seq_idx
    if has_seq_idx:
        seq_arg = seq_idx_t
        stride_sb, stride_sl = seq_arg.stride()
    else:
        seq_arg = A_c
        stride_sb, stride_sl = 0, 0

    x_stride = hidden_states.stride()
    b_stride = B.stride()
    c_stride = C.stride()
    do_stride = dout.stride()
    sx0, sx1, sx2, sx3 = x_stride
    sb0, sb1, sb2, sb3 = b_stride
    sc0, sc1, sc2, sc3 = c_stride
    sdo0, sdo1, sdo2, sdo3 = do_stride

    if states is None:
        init_t = initial_states if meta.has_init else dt_out
        states, _ = _run_fwd_pass_state(
            hidden_states,
            B,
            dt_out,
            dA_cs,
            seq_arg,
            init_t,
            batch=batch,
            length=length,
            heads=heads,
            head_dim=head_dim,
            state_size=state_size,
            heads_per_group=heads_per_group,
            chunk_size=chunk_size,
            n_chunks=n_chunks,
            q_pad=q_pad,
            block_k_state=block_k_state,
            block_p_state=block_p_state,
            block_n_state=block_n_state,
            state_dtype=state_dtype,
            has_init=meta.has_init,
            return_final_states=False,
            has_seq_idx=has_seq_idx,
            stride_sb=stride_sb,
            stride_sl=stride_sl,
            use_fp32_dot=use_fp32_dot,
            x_stride=x_stride,
            b_stride=b_stride,
        )

    dstates, dd_carry, dinit_state, num_carry_tiles = _run_bwd_pass_state(
        C,
        dA_cs,
        dout,
        states,
        seq_arg,
        dfinal_state,
        batch=batch,
        length=length,
        heads=heads,
        head_dim=head_dim,
        state_size=state_size,
        heads_per_group=heads_per_group,
        chunk_size=chunk_size,
        n_chunks=n_chunks,
        q_pad=q_pad,
        block_k_state=block_k_state,
        block_p_state=block_p_state,
        block_n_state=block_n_state,
        state_dtype=state_dtype,
        has_init=meta.has_init,
        has_seq_idx=has_seq_idx,
        stride_sb=stride_sb,
        stride_sl=stride_sl,
        use_fp32_dot=use_fp32_dot,
        c_stride=c_stride,
        do_stride=do_stride,
    )

    if cb_ls is None:
        cb_ls = torch.empty((batch, groups, n_chunks, q_pad, q_pad), device=device, dtype=cb_dtype)
        _chunk_cb_ls_kernel[(batch * groups * n_chunks * num_cb_tiles,)](
            B,
            C,
            cb_ls,
            batch,
            length,
            n_chunks,
            sb0,
            sb1,
            sb2,
            sb3,
            sc0,
            sc1,
            sc2,
            sc3,
            G=groups,
            Q=chunk_size,
            N=state_size,
            NUM_TILES=num_cb_tiles,
            USE_FP32_DOT=use_fp32_dot,
            Q_PAD=q_pad,
            BLOCK_Q=block_q,
            BLOCK_N=block_n,
            ALIGN_ELEMS=_batch_align_elems(B, C),
            num_warps=4,
            num_stages=2 if use_fp32_dot else 3,
        )

    dcb_g = torch.empty((batch, groups, n_chunks, q_pad, q_pad), device=device, dtype=cb_dtype)
    ddt_t = torch.empty((batch, heads, n_chunks, num_cb_tiles, block_q), device=device, dtype=torch.float32)
    dd_add_t = torch.empty((batch, heads, n_chunks, num_cb_tiles, block_q), device=device, dtype=torch.float32)
    _bwd_dcb_group_kernel[(batch * groups * n_chunks * num_cb_tiles,)](
        hidden_states,
        dout,
        dt_out,
        dA_cs,
        cb_ls,
        seq_arg,
        dcb_g,
        ddt_t,
        dd_add_t,
        batch,
        length,
        n_chunks,
        sx0,
        sx1,
        sx2,
        sx3,
        sdo0,
        sdo1,
        sdo2,
        sdo3,
        stride_sb,
        stride_sl,
        H=heads,
        G=groups,
        Q=chunk_size,
        P=head_dim,
        HEADS_PER_GROUP=heads_per_group,
        NUM_TILES=num_cb_tiles,
        HAS_SEQ_IDX=has_seq_idx,
        USE_FP32_DOT=use_fp32_dot,
        Q_PAD=q_pad,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        ALIGN_ELEMS=_batch_align_elems(hidden_states, dout),
        num_warps=4,
        num_stages=2,
    )

    dx = (
        dx_out
        if dx_out is not None
        else torch.empty((batch, length, heads, head_dim), device=device, dtype=hidden_states.dtype)
    )
    sdx0, sdx1, sdx2, sdx3 = dx.stride()
    ddt_off = torch.empty((batch, heads, n_chunks, q_pad), device=device, dtype=torch.float32)
    dD_part = (
        torch.empty((batch, heads, n_chunks, num_q_tiles), device=device, dtype=torch.float32)
        if meta.has_D
        else ddt_off
    )
    dx_launch = {"num_warps": 4, "num_stages": 2} if use_fp32_dot else {"num_warps": 4, "num_stages": 2, "maxnreg": 128}
    _bwd_dx_kernel[(batch * groups * n_chunks * num_q_tiles * heads_per_group,)](
        hidden_states,
        B,
        D_c if meta.has_D else A_c,
        dout,
        dt_out,
        dA_cs,
        dstates,
        cb_ls,
        seq_arg,
        dx,
        ddt_off,
        dD_part,
        batch,
        length,
        n_chunks,
        sx0,
        sx1,
        sx2,
        sx3,
        sb0,
        sb1,
        sb2,
        sb3,
        sdo0,
        sdo1,
        sdo2,
        sdo3,
        stride_sb,
        stride_sl,
        sdx0,
        sdx1,
        sdx2,
        sdx3,
        H=heads,
        G=groups,
        Q=chunk_size,
        P=head_dim,
        N=state_size,
        HEADS_PER_GROUP=heads_per_group,
        HAS_D=meta.has_D,
        HAS_SEQ_IDX=has_seq_idx,
        USE_FP32_DOT=use_fp32_dot,
        CB_IN_TF32=meta.cb_in_tf32,
        Q_PAD=q_pad,
        BLOCK_Q=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
        ALIGN_ELEMS=_batch_align_elems(hidden_states, B, dout, dx),
        **dx_launch,
    )

    del cb_ls

    num_n_db = (state_size + block_n_db - 1) // block_n_db
    dB = dB_out if dB_out is not None else torch.empty((batch, length, groups, state_size), device=device, dtype=B.dtype)
    sdb0, sdb1, sdb2, sdb3 = dB.stride()
    _bwd_db_kernel[(batch * groups * n_chunks, num_n_db)](
        hidden_states,
        C,
        dt_out,
        dA_cs,
        dstates,
        dcb_g,
        seq_arg,
        dB,
        batch,
        length,
        n_chunks,
        sx0,
        sx1,
        sx2,
        sx3,
        sc0,
        sc1,
        sc2,
        sc3,
        stride_sb,
        stride_sl,
        sdb0,
        sdb1,
        sdb2,
        sdb3,
        H=heads,
        G=groups,
        Q=chunk_size,
        P=head_dim,
        N=state_size,
        HEADS_PER_GROUP=heads_per_group,
        HAS_SEQ_IDX=has_seq_idx,
        USE_FP32_DOT=use_fp32_dot,
        Q_PAD=q_pad,
        BLOCK_L=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n_db,
        ALIGN_ELEMS=_batch_align_elems(hidden_states, C, dB),
        num_warps=4,
        num_stages=2 if use_fp32_dot else 3,
    )

    del dstates

    dC = dC_out if dC_out is not None else torch.empty((batch, length, groups, state_size), device=device, dtype=C.dtype)
    sdc0, sdc1, sdc2, sdc3 = dC.stride()
    dd_off_C_buf = torch.empty((batch, heads, n_chunks, num_n_db, q_pad), device=device, dtype=torch.float32)
    _bwd_dc_kernel[(batch * groups * n_chunks, num_q_tiles, num_n_db)](
        dout,
        B,
        C,
        dA_cs,
        states,
        dcb_g,
        seq_arg,
        dC,
        dd_off_C_buf,
        batch,
        length,
        n_chunks,
        sdo0,
        sdo1,
        sdo2,
        sdo3,
        sb0,
        sb1,
        sb2,
        sb3,
        sc0,
        sc1,
        sc2,
        sc3,
        stride_sb,
        stride_sl,
        sdc0,
        sdc1,
        sdc2,
        sdc3,
        H=heads,
        G=groups,
        Q=chunk_size,
        P=head_dim,
        N=state_size,
        HEADS_PER_GROUP=heads_per_group,
        HAS_SEQ_IDX=has_seq_idx,
        USE_FP32_DOT=use_fp32_dot,
        Q_PAD=q_pad,
        BLOCK_Q=block_q,
        BLOCK_S=block_q,
        BLOCK_P=block_p,
        BLOCK_N=block_n_db,
        ALIGN_ELEMS=_batch_align_elems(dout, B, C, dC),
        num_warps=4,
        num_stages=2 if use_fp32_dot else 3,
    )
    del states, dcb_g
    dd_off_C = dd_off_C_buf.view(batch, heads, n_chunks, q_pad) if num_n_db == 1 else dd_off_C_buf.sum(dim=3)

    ddt_raw = ddt_out if ddt_out is not None else torch.empty((batch, length, heads), device=device, dtype=dt.dtype)
    sdt0, sdt1, sdt2 = dt.stride()
    sddt0, sddt1, sddt2 = ddt_raw.stride()
    dA_part = torch.empty((batch, heads, n_chunks), device=device, dtype=torch.float32)
    ddt_bias_part = (
        torch.empty((batch, heads, n_chunks), device=device, dtype=torch.float32) if meta.has_dt_bias else dA_part
    )
    _bwd_dt_da_scan_kernel[(batch * heads * n_chunks,)](
        A_c,
        dt,
        dt_bias_c if meta.has_dt_bias else A_c,
        dt_out,
        dd_carry,
        ddt_t,
        dd_add_t,
        ddt_off,
        dd_off_C,
        seq_arg,
        ddt_raw,
        dA_part,
        ddt_bias_part,
        batch,
        length,
        n_chunks,
        sdt0,
        sdt1,
        sdt2,
        stride_sb,
        stride_sl,
        sddt0,
        sddt1,
        sddt2,
        meta.dt_min,
        meta.dt_max,
        H=heads,
        Q=chunk_size,
        NUM_CARRY_TILES=num_carry_tiles,
        A_IS_LOG=meta.A_is_log,
        HAS_DT_BIAS=meta.has_dt_bias,
        DT_SOFTPLUS=meta.dt_softplus,
        HAS_SEQ_IDX=has_seq_idx,
        Q_PAD=q_pad,
        BLOCK_Q=block_q,
        CARRY_PAD=triton.next_power_of_2(num_carry_tiles),
        num_warps=4,
    )

    dA = torch.empty((heads,), device=device, dtype=meta.A_dtype)
    dD = torch.empty((heads,), device=device, dtype=meta.D_dtype) if meta.has_D else dA
    ddt_bias = torch.empty((heads,), device=device, dtype=meta.dt_bias_dtype) if meta.has_dt_bias else dA
    block_c = min(256, max(16, triton.next_power_of_2(n_chunks)))
    _bwd_reduce_params_kernel[(heads,)](
        A_c,
        dA_part,
        dD_part,
        ddt_bias_part,
        dA,
        dD,
        ddt_bias,
        batch,
        n_chunks,
        H=heads,
        NUM_Q_TILES=num_q_tiles,
        A_IS_LOG=meta.A_is_log,
        HAS_D=meta.has_D,
        HAS_DT_BIAS=meta.has_dt_bias,
        BLOCK_C=block_c,
        num_warps=4,
    )

    dinit = (
        (dinit_state if dinit_state.dtype == meta.init_dtype else dinit_state.to(meta.init_dtype))
        if meta.has_init
        else None
    )
    return (
        dx,
        ddt_raw,
        dA,
        dB,
        dC,
        dD if meta.has_D else None,
        ddt_bias if meta.has_dt_bias else None,
        dinit,
    )


class _Mamba2SSDFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
        return_final_states: bool,
        cb_in_tf32: bool,
        states_fp32: bool,
        recompute_states: bool | None,
        allow_checkpoint_save: bool,
    ):
        out, final_state, A_c, D_c, dt_bias_c, seq_idx_t, dt_out, dA_cs, states, cb_ls, meta = mamba2_ssd_fwd(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            initial_states,
            seq_idx,
            chunk_size=chunk_size,
            dt_softplus=dt_softplus,
            dt_min=dt_min,
            dt_max=dt_max,
            return_final_states=return_final_states,
            cb_in_tf32=cb_in_tf32,
            states_fp32=states_fp32,
            recompute_states=recompute_states,
            allow_checkpoint_save=allow_checkpoint_save,
        )
        ctx.meta = meta
        ctx.save_for_backward(
            hidden_states,
            dt,
            A_c,
            B,
            C,
            D_c,
            dt_bias_c,
            initial_states if meta.recompute_states else None,
            seq_idx_t,
            dt_out,
            dA_cs,
            states,
            cb_ls,
        )
        if return_final_states:
            return out, final_state
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        dfinal_state = grad_outputs[1] if ctx.meta.return_final_states else None
        (
            hidden_states,
            dt,
            A_c,
            B,
            C,
            D_c,
            dt_bias_c,
            initial_states,
            seq_idx_t,
            dt_out,
            dA_cs,
            states,
            cb_ls,
        ) = ctx.saved_tensors
        dx, ddt_raw, dA, dB, dC, dD, ddt_bias, dinit = mamba2_ssd_bwd(
            dout,
            dfinal_state,
            hidden_states,
            dt,
            A_c,
            B,
            C,
            D_c,
            dt_bias_c,
            initial_states,
            seq_idx_t,
            dt_out,
            dA_cs,
            states,
            ctx.meta,
            cb_ls=cb_ls,
        )
        return (
            dx,
            ddt_raw,
            dA,
            dB,
            dC,
            dD,
            ddt_bias,
            dinit,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def supports_mamba2_ssd_kernel(
    hidden_states: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
) -> bool:
    """Whether ``mamba2_ssd_chunk_scan`` can run on these tensors and chunk size."""
    return _can_use_triton_ssd(hidden_states, B, C, chunk_size)


def mamba2_ssd_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
    *,
    cb_in_tf32: bool = False,
    states_fp32: bool = False,
    recompute_states: bool | None = None,
    allow_checkpoint_save: bool = True,
):
    """Fused Mamba-2 SSD chunk scan matching ``mamba2_chunk_scan`` with native ``seq_idx`` resets."""
    if not _can_use_triton_ssd(hidden_states, B, C, chunk_size):
        raise ValueError(
            f"mamba2_ssd_chunk_scan requires CUDA bf16/fp16/fp32 tensors with matching B/C dtype, "
            f"head_dim <= 64, and 1 <= chunk_size <= {_MAX_CHUNK_SIZE}; got device={hidden_states.device}, "
            f"dtypes=({hidden_states.dtype}, {B.dtype}, {C.dtype}), head_dim={hidden_states.shape[-1]}, "
            f"chunk_size={chunk_size}"
        )
    return _Mamba2SSDFunction.apply(
        hidden_states,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        chunk_size,
        dt_softplus,
        float(dt_limit[0]),
        float(dt_limit[1]),
        return_final_states,
        cb_in_tf32,
        states_fp32,
        recompute_states,
        allow_checkpoint_save,
    )
