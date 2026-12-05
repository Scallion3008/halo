"""Fused Tensor-Core Triton kernels for Mamba-2 SSD chunk scan (forward and backward) with native ``seq_idx``
document resets, arbitrary sequence lengths, and grouped B/C projections. Uses a 3-kernel forward and 3-kernel
backward formulation with base-2 log decays (``exp2``) and zero atomics."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_LOG2E = tl.constexpr(math.log2(math.e))
_NEG_BIG = tl.constexpr(-1.0e30)
_MAX_CHUNK_SIZE = 128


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
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)

    b = bh // H
    h = bh % H
    g = h // HEADS_PER_GROUP

    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    q_offs = tl.arange(0, Q_PAD)
    p_mask = p_offs < P
    n_mask = n_offs < N
    np_mask = n_mask[:, None] & p_mask[None, :]

    x_dtype = x_ptr.dtype.element_ty
    state_dtype = states_ptr.dtype.element_ty

    # Keep hidden tile as [BLOCK_N, BLOCK_P] so fused B*dt*decay is operand A on Blackwell tcgen05.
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
    x_bh_base = b * stride_xb + h * stride_xh
    b_bg_base = b * stride_bb + g * stride_bg

    for c in range(0, NC):
        st_ptrs = states_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        tl.store(st_ptrs, hid_T.to(state_dtype), mask=np_mask)

        t_offs = c * Q + q_offs
        t_mask = (q_offs < Q) & (t_offs < L)

        dt_tile = tl.load(dt_out_ptr + dt_base + c * Q_PAD + q_offs)
        d_tile = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + q_offs)
        d_last = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + (Q - 1))

        if HAS_SEQ_IDX:
            last_t = tl.minimum((c + 1) * Q, L) - 1
            s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
            prev_t = tl.where(c > 0, c * Q - 1, 0)
            s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
            s_row = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=t_mask, other=-1).to(tl.int32)
            same_last = t_mask & (s_row == s_last)
            decay_chunk = tl.where(s_last == s_prev, tl.math.exp2(d_last), 0.0)
            scale_l = tl.where(same_last, dt_tile * tl.math.exp2(tl.where(same_last, d_last - d_tile, _NEG_BIG)), 0.0)
        else:
            decay_chunk = tl.math.exp2(d_last)
            scale_l = tl.where(t_mask, dt_tile * tl.math.exp2(tl.where(t_mask, d_last - d_tile, _NEG_BIG)), 0.0)

        hid_T = hid_T * decay_chunk

        # Load B contiguously along N (stride 1), scale, then transpose in registers.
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
        "stride_xb",
        "stride_bb",
        "stride_cb",
        "stride_sb",
        "stride_ob",
    ]
)
def _chunk_scan_fwd_kernel(
    x_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    states_ptr,
    seq_idx_ptr,
    out_ptr,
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
):
    q_blk_c = tl.program_id(0).to(tl.int64)
    p_blk = tl.program_id(1).to(tl.int64)
    bh = tl.program_id(2).to(tl.int64)

    num_q_tiles: tl.constexpr = Q_PAD // BLOCK_Q
    c = q_blk_c // num_q_tiles
    l_tile = q_blk_c % num_q_tiles

    b = bh // H
    h = bh % H
    g = h // HEADS_PER_GROUP

    l_offs = l_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    p_offs = p_blk * BLOCK_P + tl.arange(0, BLOCK_P)
    t_l = c * Q + l_offs
    l_mask = (l_offs < Q) & (t_l < L)
    p_mask = p_offs < P

    x_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    dt_base = bh * (NC * Q_PAD) + c * Q_PAD
    st_base = (bh * NC + c) * (N * P)
    x_bh_base = b * stride_xb + h * stride_xh
    b_bg_base = b * stride_bb + g * stride_bg
    c_bg_base = b * stride_cb + g * stride_cg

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

    # Fuse C_l loads across C@H and C@B_diag^T (and C@B_0^T when l_tile == 1) in one pass over N.
    t_s_diag = t_l
    s_diag_mask = l_mask
    cb_diag = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)

    if num_q_tiles == 2:
        s0_offs = tl.arange(0, BLOCK_Q)
        t_s0 = c * Q + s0_offs
        s0_mask = (s0_offs < Q) & (t_s0 < L)
        cb_off = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)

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
        b_diag = tl.load(
            B_ptr + b_bg_base + t_s_diag[:, None] * stride_bl + n_offs[None, :] * stride_bn,
            mask=s_diag_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            c_f = c_tile.to(tl.float32)
            out_acc = tl.dot(c_f, h_tile.to(tl.float32), acc=out_acc, input_precision="ieee")
            cb_diag = tl.dot(c_f, tl.trans(b_diag.to(tl.float32)), acc=cb_diag, input_precision="ieee")
        else:
            out_acc = tl.dot(c_tile, h_tile.to(x_dtype), acc=out_acc)
            cb_diag = tl.dot(c_tile, tl.trans(b_diag), acc=cb_diag)

        if num_q_tiles == 2:  # noqa: SIM102
            if l_tile == 1:
                b0 = tl.load(
                    B_ptr + b_bg_base + t_s0[:, None] * stride_bl + n_offs[None, :] * stride_bn,
                    mask=s0_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )
                if USE_FP32_DOT:
                    cb_off = tl.dot(c_tile.to(tl.float32), tl.trans(b0.to(tl.float32)), acc=cb_off, input_precision="ieee")
                else:
                    cb_off = tl.dot(c_tile, tl.trans(b0), acc=cb_off)

    out_acc = out_acc * scale_off[:, None]

    # Apply off-diagonal sub-block (l_tile == 1, s_tile == 0) first if present.
    if num_q_tiles == 2:  # noqa: SIM102
        if l_tile == 1:
            d_s0 = tl.load(dA_cs_ptr + dt_base + s0_offs)
            dt_s0 = tl.load(dt_out_ptr + dt_base + s0_offs)
            pair0 = l_mask[:, None] & s0_mask[None, :]
            if HAS_SEQ_IDX:
                s_s0 = tl.load(seq_idx_ptr + b * stride_sb + t_s0 * stride_sl, mask=s0_mask, other=-2).to(tl.int32)
                pair0 = pair0 & (s_l[:, None] == s_s0[None, :])
            diff0 = tl.where(pair0, d_l[:, None] - d_s0[None, :], _NEG_BIG)
            cb0_scaled = tl.where(pair0, cb_off * tl.math.exp2(diff0) * dt_s0[None, :], 0.0)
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

    # Apply causal diagonal sub-block (s_tile == l_tile) and reuse x_l for residual D * x.
    dt_l = tl.load(dt_out_ptr + dt_base + l_offs)
    pair_d = l_mask[:, None] & l_mask[None, :] & (l_offs[:, None] >= l_offs[None, :])
    if HAS_SEQ_IDX:
        pair_d = pair_d & (s_l[:, None] == s_l[None, :])
    diff_d = tl.where(pair_d, d_l[:, None] - d_l[None, :], _NEG_BIG)
    cbd_scaled = tl.where(pair_d, cb_diag * tl.math.exp2(diff_d) * dt_l[None, :], 0.0)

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
        + b * stride_ob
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
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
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
    q_offs = tl.arange(0, Q_PAD)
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
    c_bg_base = b * stride_cb + g * stride_cg
    do_bh_base = b * stride_dob + h * stride_doh

    for step in range(0, NC):
        c = NC - 1 - step
        dst_ptrs = dstates_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        tl.store(dst_ptrs, dh_T.to(dstate_dtype), mask=np_mask)

        t_offs = c * Q + q_offs
        t_mask = (q_offs < Q) & (t_offs < L)

        d_tile = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + q_offs)
        d_last = tl.load(dA_cs_ptr + dt_base + c * Q_PAD + (Q - 1))

        if HAS_SEQ_IDX:
            last_t = tl.minimum((c + 1) * Q, L) - 1
            s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
            prev_t = tl.where(c > 0, c * Q - 1, 0)
            s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
            s_row = tl.load(seq_idx_ptr + b * stride_sb + t_offs * stride_sl, mask=t_mask, other=-1).to(tl.int32)
            decay_chunk = tl.where(s_last == s_prev, tl.math.exp2(d_last), 0.0)
            scale_c = tl.where(t_mask & (s_row == s_prev), tl.math.exp2(d_tile), 0.0)
        else:
            decay_chunk = tl.math.exp2(d_last)
            scale_c = tl.where(t_mask, tl.math.exp2(d_tile), 0.0)

        h_ptrs = states_ptr + st_base + c * (N * P) + n_offs[:, None] * P + p_offs[None, :]
        h_T = tl.load(h_ptrs, mask=np_mask, other=0.0).to(tl.float32)
        carry_part = tl.sum(h_T * dh_T) * decay_chunk
        tl.store(dd_carry_ptr + carry_base + c * NUM_TILES + tile_id, carry_part)

        dh_T = dh_T * decay_chunk

        # Load C contiguously along N (stride 1), scale, then transpose in registers.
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


@triton.jit
def _bwd_intra_and_accum_du(
    x_ptr,
    B_ptr,
    C_ptr,
    dout_ptr,
    dcb_ptr,
    x_bh_base,
    b_bg_base,
    c_bg_base,
    do_bh_base,
    dcb_base,
    s_offs,
    l_offs,
    t_s,
    t_l,
    s_mask,
    l_mask,
    d_s,
    d_l,
    dt_s,
    s_seq,
    l_seq,
    du_acc,
    stride_xl,
    stride_xp,
    stride_bl,
    stride_bn,
    stride_cl,
    stride_cn,
    stride_dol,
    stride_dop,
    P: tl.constexpr,
    N: tl.constexpr,
    IS_DIAG: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    CB_IN_TF32: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute one [BQ, BQ] intra-chunk block, store dcb, and immediately consume cbT into du_acc to avoid spills."""
    x_dtype = x_ptr.dtype.element_ty
    dcb_dtype = dcb_ptr.dtype.element_ty

    # rawT[s, l] = B[s] @ C[l]^T (both loaded stride-1 along N).
    rawT = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        b_tile = tl.load(
            B_ptr + b_bg_base + t_s[:, None] * stride_bl + n_offs[None, :] * stride_bn,
            mask=s_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        c_tile = tl.load(
            C_ptr + c_bg_base + t_l[:, None] * stride_cl + n_offs[None, :] * stride_cn,
            mask=l_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            rawT = tl.dot(b_tile.to(tl.float32), tl.trans(c_tile.to(tl.float32)), acc=rawT, input_precision="ieee")
        else:
            rawT = tl.dot(b_tile, tl.trans(c_tile), acc=rawT)

    # xdoT[s, l] = x[s] @ dout[l]^T (both loaded stride-1 along P; P <= BLOCK_P = 64 on Nemotron).
    p_offs = tl.arange(0, BLOCK_P)
    p_mask = p_offs < P
    x_s = tl.load(
        x_ptr + x_bh_base + t_s[:, None] * stride_xl + p_offs[None, :] * stride_xp,
        mask=s_mask[:, None] & p_mask[None, :],
        other=0.0,
    )
    do_l = tl.load(
        dout_ptr + do_bh_base + t_l[:, None] * stride_dol + p_offs[None, :] * stride_dop,
        mask=l_mask[:, None] & p_mask[None, :],
        other=0.0,
    )
    if USE_FP32_DOT:
        xdoT = tl.dot(x_s.to(tl.float32), tl.trans(do_l.to(tl.float32)), input_precision="ieee")
    else:
        xdoT = tl.dot(x_s, tl.trans(do_l.to(x_dtype)))

    pair_mask = s_mask[:, None] & l_mask[None, :]
    if IS_DIAG:
        pair_mask = pair_mask & (l_offs[None, :] >= s_offs[:, None])
    if HAS_SEQ_IDX:
        pair_mask = pair_mask & (l_seq[None, :] == s_seq[:, None])

    diff = tl.where(pair_mask, d_l[None, :] - d_s[:, None], _NEG_BIG)
    W = tl.where(pair_mask, tl.math.exp2(diff), 0.0)
    cbT = rawT * W

    dcbT = xdoT * W * dt_s[:, None]
    tl.store(dcb_ptr + dcb_base + s_offs[:, None] * Q_PAD + l_offs[None, :], dcbT.to(dcb_dtype))

    # Consume cbT immediately into du_acc = cbT @ do_l (reusing do_l already in registers!).
    if USE_FP32_DOT:
        du_acc = tl.dot(cbT, do_l.to(tl.float32), acc=du_acc, input_precision="ieee")
    elif CB_IN_TF32:
        du_acc = tl.dot(cbT, do_l.to(tl.float32), acc=du_acc, input_precision="tf32")
    else:
        du_acc = tl.dot(cbT.to(x_dtype), do_l.to(x_dtype), acc=du_acc)

    raw_W_xdoT = cbT * xdoT
    ddt_add = tl.sum(raw_W_xdoT, axis=1)
    M_term = raw_W_xdoT * dt_s[:, None]
    dd_sub_s = tl.sum(M_term, axis=1)
    dd_add_l = tl.sum(M_term, axis=0)
    dD_add = tl.sum(tl.where(s_offs[:, None] == l_offs[None, :], xdoT, 0.0)) if IS_DIAG else 0.0
    return du_acc, ddt_add, dd_sub_s, dd_add_l, dD_add


@triton.jit
def _bwd_off_and_store_dx(
    x_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    dout_ptr,
    states_ptr,
    dstates_ptr,
    dx_ptr,
    h,
    x_bh_base,
    b_bg_base,
    c_bg_base,
    do_bh_base,
    dx_bh_base,
    st_base,
    t_s,
    s_mask,
    dt_s,
    coef_B,
    coef_C,
    du_diag,
    stride_xl,
    stride_xp,
    stride_bl,
    stride_bn,
    stride_cl,
    stride_cn,
    stride_dol,
    stride_dop,
    stride_dxl,
    stride_dxp,
    P: tl.constexpr,
    N: tl.constexpr,
    HAS_D: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    x_dtype = x_ptr.dtype.element_ty
    dx_dtype = dx_ptr.dtype.element_ty
    p_offs = tl.arange(0, BLOCK_P)
    p_mask = p_offs < P

    bdh = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
    ch = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        b_tile = tl.load(
            B_ptr + b_bg_base + t_s[:, None] * stride_bl + n_offs[None, :] * stride_bn,
            mask=s_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        dh_tile = tl.load(
            dstates_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        c_tile = tl.load(
            C_ptr + c_bg_base + t_s[:, None] * stride_cl + n_offs[None, :] * stride_cn,
            mask=s_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        h_tile = tl.load(
            states_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        if USE_FP32_DOT:
            bdh = tl.dot(b_tile.to(tl.float32), dh_tile.to(tl.float32), acc=bdh, input_precision="ieee")
            ch = tl.dot(c_tile.to(tl.float32), h_tile.to(tl.float32), acc=ch, input_precision="ieee")
        else:
            bdh = tl.dot(b_tile, dh_tile.to(x_dtype), acc=bdh)
            ch = tl.dot(c_tile, h_tile.to(x_dtype), acc=ch)

    do_s = tl.load(
        dout_ptr + do_bh_base + t_s[:, None] * stride_dol + p_offs[None, :] * stride_dop,
        mask=s_mask[:, None] & p_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    x_s = tl.load(
        x_ptr + x_bh_base + t_s[:, None] * stride_xl + p_offs[None, :] * stride_xp,
        mask=s_mask[:, None] & p_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    du_off = bdh * coef_B[:, None]
    dx_tile = (du_diag + du_off) * dt_s[:, None]
    if HAS_D:
        D_val = tl.load(D_ptr + h).to(tl.float32)
        dx_tile = dx_tile + D_val * do_s

    tl.store(
        dx_ptr + dx_bh_base + t_s[:, None] * stride_dxl + p_offs[None, :] * stride_dxp,
        dx_tile.to(dx_dtype),
        mask=s_mask[:, None] & p_mask[None, :],
    )
    ddt_off_B = tl.sum(du_off * x_s, axis=1)
    dd_off_C = tl.sum(ch * do_s, axis=1) * coef_C
    return ddt_off_B, dd_off_C


@triton.jit
def _bwd_store_dt_tile(
    dt_raw_ptr,
    ddt_raw_ptr,
    b,
    h,
    t_offs,
    t_mask,
    dt_clamped,
    ddt_clamped,
    ddA_raw,
    bias_val,
    A_val,
    dt_min,
    dt_max,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_ddtb,
    stride_ddtl,
    stride_ddth,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
):
    ddt_total = ddt_clamped + ddA_raw * A_val
    dA_part = tl.sum(ddA_raw * dt_clamped)

    dt_pre = tl.load(
        dt_raw_ptr + b * stride_dtb + t_offs * stride_dtl + h * stride_dth,
        mask=t_mask,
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

    in_bounds = t_mask & (dt_sp >= dt_min) & (dt_sp <= dt_max)
    ddt_raw = tl.where(in_bounds, ddt_total * sp_grad, 0.0)
    tl.store(
        ddt_raw_ptr + b * stride_ddtb + t_offs * stride_ddtl + h * stride_ddth,
        ddt_raw.to(ddt_raw_ptr.dtype.element_ty),
        mask=t_mask,
    )
    ddt_bias_part = tl.sum(ddt_raw)
    return dA_part, ddt_bias_part


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_bb",
        "stride_cb",
        "stride_dob",
        "stride_dtb",
        "stride_sb",
        "stride_dxb",
        "stride_ddtb",
        "dt_min",
        "dt_max",
    ]
)
def _bwd_dx_ddt_da_dcb_kernel(
    x_ptr,
    B_ptr,
    C_ptr,
    A_ptr,
    D_ptr,
    dt_raw_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    states_ptr,
    dstates_ptr,
    dd_carry_ptr,
    dout_ptr,
    seq_idx_ptr,
    dx_ptr,
    ddt_raw_ptr,
    dA_part_ptr,
    dD_part_ptr,
    ddt_bias_part_ptr,
    dcb_ptr,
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
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_dop,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_sb,
    stride_sl,
    stride_dxb,
    stride_dxl,
    stride_dxh,
    stride_dxp,
    stride_ddtb,
    stride_ddtl,
    stride_ddth,
    dt_min,
    dt_max,
    H: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    NUM_CARRY_TILES: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    CB_IN_TF32: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CARRY_PAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    c = pid % NC
    bh = pid // NC
    b = bh // H
    h = bh % H
    g = h // HEADS_PER_GROUP

    num_q_tiles: tl.constexpr = Q_PAD // BLOCK_Q
    dt_base = bh * (NC * Q_PAD) + c * Q_PAD
    st_base = (bh * NC + c) * (N * P)
    dcb_base = (bh * NC + c) * (Q_PAD * Q_PAD)
    x_bh_base = b * stride_xb + h * stride_xh
    b_bg_base = b * stride_bb + g * stride_bg
    c_bg_base = b * stride_cb + g * stride_cg
    do_bh_base = b * stride_dob + h * stride_doh
    dx_bh_base = b * stride_dxb + h * stride_dxh

    A_val = tl.load(A_ptr + h).to(tl.float32)
    bias_val = tl.load(dt_bias_ptr + h).to(tl.float32) if HAS_DT_BIAS else 0.0
    d_last = tl.load(dA_cs_ptr + dt_base + (Q - 1))

    carry_offs = tl.arange(0, CARRY_PAD)
    dd_carry = tl.sum(
        tl.load(
            dd_carry_ptr + (bh * NC + c) * NUM_CARRY_TILES + carry_offs,
            mask=carry_offs < NUM_CARRY_TILES,
            other=0.0,
        )
    )

    last_valid = tl.minimum(Q, L - c * Q) - 1

    if HAS_SEQ_IDX:
        last_t = c * Q + last_valid
        s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
        prev_t = tl.where(c > 0, c * Q - 1, 0)
        s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
    else:
        s_last = 0
        s_prev = 0

    # Tile 0: q in [0, BLOCK_Q).
    q0 = tl.arange(0, BLOCK_Q)
    t0 = c * Q + q0
    m0 = (q0 < Q) & (t0 < L)
    d0 = tl.load(dA_cs_ptr + dt_base + q0)
    dt0 = tl.load(dt_out_ptr + dt_base + q0)
    if HAS_SEQ_IDX:
        seq0 = tl.load(seq_idx_ptr + b * stride_sb + t0 * stride_sl, mask=m0, other=-1).to(tl.int32)
        same_last0 = m0 & (seq0 == s_last)
        coef_B0 = tl.where(same_last0, tl.math.exp2(tl.where(same_last0, d_last - d0, _NEG_BIG)), 0.0)
        coef_C0 = tl.where(m0 & (seq0 == s_prev), tl.math.exp2(d0), 0.0)
    else:
        seq0 = tl.zeros((BLOCK_Q,), dtype=tl.int32)
        coef_B0 = tl.where(m0, tl.math.exp2(tl.where(m0, d_last - d0, _NEG_BIG)), 0.0)
        coef_C0 = tl.where(m0, tl.math.exp2(d0), 0.0)

    du0 = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
    du0, ddt0, dd0_sub, dd0_add, dD_acc = _bwd_intra_and_accum_du(
        x_ptr, B_ptr, C_ptr, dout_ptr, dcb_ptr,
        x_bh_base, b_bg_base, c_bg_base, do_bh_base, dcb_base,
        q0, q0, t0, t0, m0, m0, d0, d0, dt0, seq0, seq0, du0,
        stride_xl, stride_xp, stride_bl, stride_bn, stride_cl, stride_cn, stride_dol, stride_dop,
        P, N, True, HAS_SEQ_IDX, USE_FP32_DOT, CB_IN_TF32, Q_PAD, BLOCK_Q, BLOCK_P, BLOCK_N,
    )
    dd0 = dd0_add - dd0_sub

    if num_q_tiles == 1:
        ddt_off_B0, dd_off_C0 = _bwd_off_and_store_dx(
            x_ptr, B_ptr, C_ptr, D_ptr, dout_ptr, states_ptr, dstates_ptr, dx_ptr,
            h, x_bh_base, b_bg_base, c_bg_base, do_bh_base, dx_bh_base, st_base,
            t0, m0, dt0, coef_B0, coef_C0, du0,
            stride_xl, stride_xp, stride_bl, stride_bn, stride_cl, stride_cn,
            stride_dol, stride_dop, stride_dxl, stride_dxp,
            P, N, HAS_D, USE_FP32_DOT, BLOCK_Q, BLOCK_P, BLOCK_N,
        )
        r1_0 = ddt_off_B0 * dt0
        dd0 = dd0 + dd_off_C0 - r1_0
        dd_last = dd_carry + tl.sum(r1_0)
        dd0 = tl.where(q0 == last_valid, dd0 + dd_last, dd0)
        dd0 = tl.where(m0, dd0, 0.0)
        if HAS_SEQ_IDX:
            ddA0, _ = tl.associative_scan((dd0, seq0), axis=0, combine_fn=_seg_add_combine, reverse=True)
        else:
            ddA0 = tl.cumsum(dd0, axis=0, reverse=True)
        ddA0 = tl.where(m0, ddA0, 0.0)
        dA_part, ddt_bias_part = _bwd_store_dt_tile(
            dt_raw_ptr, ddt_raw_ptr, b, h, t0, m0, dt0, ddt0 + ddt_off_B0, ddA0,
            bias_val, A_val, dt_min, dt_max,
            stride_dtb, stride_dtl, stride_dth, stride_ddtb, stride_ddtl, stride_ddth,
            HAS_DT_BIAS, DT_SOFTPLUS,
        )
    else:
        q1 = BLOCK_Q + tl.arange(0, BLOCK_Q)
        t1 = c * Q + q1
        m1 = (q1 < Q) & (t1 < L)
        d1 = tl.load(dA_cs_ptr + dt_base + q1)
        dt1 = tl.load(dt_out_ptr + dt_base + q1)
        if HAS_SEQ_IDX:
            seq1 = tl.load(seq_idx_ptr + b * stride_sb + t1 * stride_sl, mask=m1, other=-2).to(tl.int32)
            same_last1 = m1 & (seq1 == s_last)
            coef_B1 = tl.where(same_last1, tl.math.exp2(tl.where(same_last1, d_last - d1, _NEG_BIG)), 0.0)
            coef_C1 = tl.where(m1 & (seq1 == s_prev), tl.math.exp2(d1), 0.0)
        else:
            seq1 = tl.zeros((BLOCK_Q,), dtype=tl.int32)
            coef_B1 = tl.where(m1, tl.math.exp2(tl.where(m1, d_last - d1, _NEG_BIG)), 0.0)
            coef_C1 = tl.where(m1, tl.math.exp2(d1), 0.0)

        du0, ddt0_off, dd0_sub_01, dd1_add_01, _ = _bwd_intra_and_accum_du(
            x_ptr, B_ptr, C_ptr, dout_ptr, dcb_ptr,
            x_bh_base, b_bg_base, c_bg_base, do_bh_base, dcb_base,
            q0, q1, t0, t1, m0, m1, d0, d1, dt0, seq0, seq1, du0,
            stride_xl, stride_xp, stride_bl, stride_bn, stride_cl, stride_cn, stride_dol, stride_dop,
            P, N, False, HAS_SEQ_IDX, USE_FP32_DOT, CB_IN_TF32, Q_PAD, BLOCK_Q, BLOCK_P, BLOCK_N,
        )
        ddt0 = ddt0 + ddt0_off
        dd0 = dd0 - dd0_sub_01

        ddt_off_B0, dd_off_C0 = _bwd_off_and_store_dx(
            x_ptr, B_ptr, C_ptr, D_ptr, dout_ptr, states_ptr, dstates_ptr, dx_ptr,
            h, x_bh_base, b_bg_base, c_bg_base, do_bh_base, dx_bh_base, st_base,
            t0, m0, dt0, coef_B0, coef_C0, du0,
            stride_xl, stride_xp, stride_bl, stride_bn, stride_cl, stride_cn,
            stride_dol, stride_dop, stride_dxl, stride_dxp,
            P, N, HAS_D, USE_FP32_DOT, BLOCK_Q, BLOCK_P, BLOCK_N,
        )

        du1 = tl.zeros((BLOCK_Q, BLOCK_P), dtype=tl.float32)
        du1, ddt1, dd1_sub, dd1_add, dD_add1 = _bwd_intra_and_accum_du(
            x_ptr, B_ptr, C_ptr, dout_ptr, dcb_ptr,
            x_bh_base, b_bg_base, c_bg_base, do_bh_base, dcb_base,
            q1, q1, t1, t1, m1, m1, d1, d1, dt1, seq1, seq1, du1,
            stride_xl, stride_xp, stride_bl, stride_bn, stride_cl, stride_cn, stride_dol, stride_dop,
            P, N, True, HAS_SEQ_IDX, USE_FP32_DOT, CB_IN_TF32, Q_PAD, BLOCK_Q, BLOCK_P, BLOCK_N,
        )
        dD_acc = dD_acc + dD_add1
        dd1 = dd1_add_01 + dd1_add - dd1_sub

        ddt_off_B1, dd_off_C1 = _bwd_off_and_store_dx(
            x_ptr, B_ptr, C_ptr, D_ptr, dout_ptr, states_ptr, dstates_ptr, dx_ptr,
            h, x_bh_base, b_bg_base, c_bg_base, do_bh_base, dx_bh_base, st_base,
            t1, m1, dt1, coef_B1, coef_C1, du1,
            stride_xl, stride_xp, stride_bl, stride_bn, stride_cl, stride_cn,
            stride_dol, stride_dop, stride_dxl, stride_dxp,
            P, N, HAS_D, USE_FP32_DOT, BLOCK_Q, BLOCK_P, BLOCK_N,
        )

        r1_0 = ddt_off_B0 * dt0
        r1_1 = ddt_off_B1 * dt1
        dd0 = dd0 + dd_off_C0 - r1_0
        dd1 = dd1 + dd_off_C1 - r1_1
        dd_last = dd_carry + tl.sum(r1_0) + tl.sum(r1_1)

        dd1 = tl.where(q1 == last_valid, dd1 + dd_last, dd1)
        dd1 = tl.where(m1, dd1, 0.0)
        if HAS_SEQ_IDX:
            ddA1, _ = tl.associative_scan((dd1, seq1), axis=0, combine_fn=_seg_add_combine, reverse=True)
            s_left_edge = tl.sum(tl.where(q0 == (BLOCK_Q - 1), seq0, 0))
            s_right_edge = tl.sum(tl.where(q1 == BLOCK_Q, seq1, 0))
            ddA1_first = tl.sum(tl.where(q1 == BLOCK_Q, ddA1, 0.0))
            cross_carry = tl.where((s_left_edge == s_right_edge) & (last_valid >= BLOCK_Q), ddA1_first, 0.0)
        else:
            ddA1 = tl.cumsum(dd1, axis=0, reverse=True)
            ddA1_first = tl.sum(tl.where(q1 == BLOCK_Q, ddA1, 0.0))
            cross_carry = tl.where(last_valid >= BLOCK_Q, ddA1_first, 0.0)
        ddA1 = tl.where(m1, ddA1, 0.0)

        dd0 = tl.where(q0 == last_valid, dd0 + dd_last, dd0)
        dd0 = tl.where(q0 == (BLOCK_Q - 1), dd0 + cross_carry, dd0)
        dd0 = tl.where(m0, dd0, 0.0)
        if HAS_SEQ_IDX:
            ddA0, _ = tl.associative_scan((dd0, seq0), axis=0, combine_fn=_seg_add_combine, reverse=True)
        else:
            ddA0 = tl.cumsum(dd0, axis=0, reverse=True)
        ddA0 = tl.where(m0, ddA0, 0.0)

        dA0, ddt_b0 = _bwd_store_dt_tile(
            dt_raw_ptr, ddt_raw_ptr, b, h, t0, m0, dt0, ddt0 + ddt_off_B0, ddA0,
            bias_val, A_val, dt_min, dt_max,
            stride_dtb, stride_dtl, stride_dth, stride_ddtb, stride_ddtl, stride_ddth,
            HAS_DT_BIAS, DT_SOFTPLUS,
        )
        dA1, ddt_b1 = _bwd_store_dt_tile(
            dt_raw_ptr, ddt_raw_ptr, b, h, t1, m1, dt1, ddt1 + ddt_off_B1, ddA1,
            bias_val, A_val, dt_min, dt_max,
            stride_dtb, stride_dtl, stride_dth, stride_ddtb, stride_ddtl, stride_ddth,
            HAS_DT_BIAS, DT_SOFTPLUS,
        )
        dA_part = dA0 + dA1
        ddt_bias_part = ddt_b0 + ddt_b1

    part_idx = bh * NC + c
    tl.store(dA_part_ptr + part_idx, dA_part)
    if HAS_D:
        tl.store(dD_part_ptr + part_idx, dD_acc)
    if HAS_DT_BIAS:
        tl.store(ddt_bias_part_ptr + part_idx, ddt_bias_part)


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "NC",
        "stride_xb",
        "stride_bb",
        "stride_cb",
        "stride_dob",
        "stride_sb",
        "stride_dbb",
        "stride_dcb",
    ]
)
def _bwd_db_dc_kernel(
    x_ptr,
    B_ptr,
    C_ptr,
    dout_ptr,
    dt_out_ptr,
    dA_cs_ptr,
    states_ptr,
    dstates_ptr,
    dcb_ptr,
    seq_idx_ptr,
    dB_ptr,
    dC_ptr,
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
    stride_dbb,
    stride_dbl,
    stride_dbg,
    stride_dbn,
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
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bgc = tl.program_id(0).to(tl.int64)
    q_tile = tl.program_id(1).to(tl.int64)
    n_blk = tl.program_id(2).to(tl.int64)

    c = bgc % NC
    bg = bgc // NC
    b = bg // G
    g = bg % G

    num_q_tiles: tl.constexpr = Q_PAD // BLOCK_Q
    q_offs = q_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    n_offs = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    p_offs = tl.arange(0, BLOCK_P)
    t_q = c * Q + q_offs
    q_mask = (q_offs < Q) & (t_q < L)
    n_mask = n_offs < N
    p_mask = p_offs < P

    x_dtype = x_ptr.dtype.element_ty
    dB_dtype = dB_ptr.dtype.element_ty
    dC_dtype = dC_ptr.dtype.element_ty

    if HAS_SEQ_IDX:
        last_t = tl.minimum((c + 1) * Q, L) - 1
        s_last = tl.load(seq_idx_ptr + b * stride_sb + last_t * stride_sl).to(tl.int32)
        prev_t = tl.where(c > 0, c * Q - 1, 0)
        s_prev = tl.load(seq_idx_ptr + b * stride_sb + prev_t * stride_sl).to(tl.int32)
        s_q = tl.load(seq_idx_ptr + b * stride_sb + t_q * stride_sl, mask=q_mask, other=-1).to(tl.int32)
        same_last = q_mask & (s_q == s_last)
        same_prev = q_mask & (s_q == s_prev)
    else:
        same_last = q_mask
        same_prev = q_mask

    dB_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)
    dC_acc = tl.zeros((BLOCK_Q, BLOCK_N), dtype=tl.float32)

    # Off-diagonal state contributions summed across all heads in group g (zero atomics, stride-1 coalesced).
    h_start = g * HEADS_PER_GROUP
    for r in range(0, HEADS_PER_GROUP):
        h = h_start + r
        bh = b * H + h
        dt_base = bh * (NC * Q_PAD) + c * Q_PAD
        st_base = (bh * NC + c) * (N * P)

        d_q = tl.load(dA_cs_ptr + dt_base + q_offs)
        dt_q = tl.load(dt_out_ptr + dt_base + q_offs)
        d_last = tl.load(dA_cs_ptr + dt_base + (Q - 1))

        scale_B = tl.where(same_last, dt_q * tl.math.exp2(tl.where(same_last, d_last - d_q, _NEG_BIG)), 0.0)
        scale_C = tl.where(same_prev, tl.math.exp2(d_q), 0.0)

        x_tile = tl.load(
            x_ptr + b * stride_xb + t_q[:, None] * stride_xl + h * stride_xh + p_offs[None, :] * stride_xp,
            mask=q_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x_scaled = x_tile * scale_B[:, None]
        # Load dstates contiguously along P (stride 1), then transpose in registers.
        dh_tile = tl.load(
            dstates_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )

        do_tile = tl.load(
            dout_ptr + b * stride_dob + t_q[:, None] * stride_dol + h * stride_doh + p_offs[None, :] * stride_dop,
            mask=q_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        do_scaled = do_tile * scale_C[:, None]
        h_tile = tl.load(
            states_ptr + st_base + n_offs[:, None] * P + p_offs[None, :],
            mask=n_mask[:, None] & p_mask[None, :],
            other=0.0,
        )

        if USE_FP32_DOT:
            dB_acc = tl.dot(x_scaled, tl.trans(dh_tile.to(tl.float32)), acc=dB_acc, input_precision="ieee")
            dC_acc = tl.dot(do_scaled, tl.trans(h_tile.to(tl.float32)), acc=dC_acc, input_precision="ieee")
        else:
            dB_acc = tl.dot(x_scaled.to(x_dtype), tl.trans(dh_tile.to(x_dtype)), acc=dB_acc)
            dC_acc = tl.dot(do_scaled.to(x_dtype), tl.trans(h_tile.to(x_dtype)), acc=dC_acc)

    # Intra-chunk contributions: reduce dcb across the group FIRST so each [BQ, BQ] @ [BQ, BN] runs once per group.
    for other_tile in range(0, num_q_tiles):
        other_offs = other_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
        t_other = c * Q + other_offs
        other_mask = (other_offs < Q) & (t_other < L)

        if other_tile >= q_tile:
            dcb_row = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
            for r in range(0, HEADS_PER_GROUP):
                bh = b * H + h_start + r
                dcb_base = (bh * NC + c) * (Q_PAD * Q_PAD)
                dcb_row += tl.load(dcb_ptr + dcb_base + q_offs[:, None] * Q_PAD + other_offs[None, :]).to(tl.float32)
            c_tile = tl.load(
                C_ptr + b * stride_cb + t_other[:, None] * stride_cl + g * stride_cg + n_offs[None, :] * stride_cn,
                mask=other_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if USE_FP32_DOT:
                dB_acc = tl.dot(dcb_row, c_tile.to(tl.float32), acc=dB_acc, input_precision="ieee")
            else:
                dB_acc = tl.dot(dcb_row.to(x_dtype), c_tile, acc=dB_acc)

        if other_tile <= q_tile:
            dcb_col = tl.zeros((BLOCK_Q, BLOCK_Q), dtype=tl.float32)
            for r in range(0, HEADS_PER_GROUP):
                bh = b * H + h_start + r
                dcb_base = (bh * NC + c) * (Q_PAD * Q_PAD)
                dcb_col += tl.load(dcb_ptr + dcb_base + other_offs[:, None] * Q_PAD + q_offs[None, :]).to(tl.float32)
            b_tile = tl.load(
                B_ptr + b * stride_bb + t_other[:, None] * stride_bl + g * stride_bg + n_offs[None, :] * stride_bn,
                mask=other_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if USE_FP32_DOT:
                dC_acc = tl.dot(tl.trans(dcb_col), b_tile.to(tl.float32), acc=dC_acc, input_precision="ieee")
            else:
                dC_acc = tl.dot(tl.trans(dcb_col).to(x_dtype), b_tile, acc=dC_acc)

    dB_ptrs = dB_ptr + b * stride_dbb + t_q[:, None] * stride_dbl + g * stride_dbg + n_offs[None, :] * stride_dbn
    dC_ptrs = dC_ptr + b * stride_dcb + t_q[:, None] * stride_dcl + g * stride_dcg + n_offs[None, :] * stride_dcn
    tl.store(dB_ptrs, dB_acc.to(dB_dtype), mask=q_mask[:, None] & n_mask[None, :])
    tl.store(dC_ptrs, dC_acc.to(dC_dtype), mask=q_mask[:, None] & n_mask[None, :])


def _resolve_tile_sizes(Q: int, P: int, N: int) -> tuple[int, int, int, int, int, int]:
    q_pad = max(16, triton.next_power_of_2(Q))
    block_q = min(64, q_pad)
    block_p = max(16, triton.next_power_of_2(P))
    block_n = min(64, max(16, triton.next_power_of_2(N)))
    # In state pass, full P=64 keeps x/dout/states 128B cache-line aligned while BN=32 gives 256 CTAs at B=1, H=64.
    block_p_state = block_p
    block_n_state = 32 if N >= 64 else block_n
    return q_pad, block_q, block_p, block_n, block_p_state, block_n_state


def _can_use_triton_ssd(hidden_states: torch.Tensor, B: torch.Tensor, C: torch.Tensor, chunk_size: int) -> bool:
    if not hidden_states.is_cuda or hidden_states.numel() == 0:
        return False
    if chunk_size < 1 or chunk_size > _MAX_CHUNK_SIZE or hidden_states.shape[-1] > 64:
        return False
    if hidden_states.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return B.dtype == hidden_states.dtype and C.dtype == hidden_states.dtype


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
    ):
        batch, length, heads, head_dim = hidden_states.shape
        groups, state_size = B.shape[2], B.shape[3]
        heads_per_group = heads // groups
        n_chunks = (length + chunk_size - 1) // chunk_size

        q_pad, block_q, block_p, block_n, block_p_state, block_n_state = _resolve_tile_sizes(
            chunk_size, head_dim, state_size
        )
        use_fp32_dot = hidden_states.dtype == torch.float32
        state_dtype = torch.float32 if (use_fp32_dot or states_fp32) else hidden_states.dtype

        A_c = A.contiguous()
        D_c = D.contiguous() if D is not None else A_c
        dt_bias_c = dt_bias.contiguous() if dt_bias is not None else A_c

        has_seq_idx = seq_idx is not None
        seq_idx_t = seq_idx.to(torch.int32) if has_seq_idx else A_c
        stride_sb = seq_idx_t.stride(0) if has_seq_idx else 0
        stride_sl = seq_idx_t.stride(1) if has_seq_idx else 0

        dt_out = torch.empty((batch, heads, n_chunks, q_pad), device=hidden_states.device, dtype=torch.float32)
        dA_cs = torch.empty((batch, heads, n_chunks, q_pad), device=hidden_states.device, dtype=torch.float32)
        block_h = min(8, triton.next_power_of_2(heads))
        _chunk_cumsum_fwd_kernel[(n_chunks, triton.cdiv(heads, block_h), batch)](
            dt,
            A_c,
            dt_bias_c,
            seq_idx_t,
            dt_out,
            dA_cs,
            batch,
            length,
            n_chunks,
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            stride_sb,
            stride_sl,
            dt_min,
            dt_max,
            H=heads,
            Q=chunk_size,
            HAS_DT_BIAS=dt_bias is not None,
            DT_SOFTPLUS=dt_softplus,
            HAS_SEQ_IDX=has_seq_idx,
            BLOCK_H=block_h,
            Q_PAD=q_pad,
            num_warps=4,
        )

        states = torch.empty(
            (batch, heads, n_chunks, state_size, head_dim), device=hidden_states.device, dtype=state_dtype
        )
        final_state = (
            torch.empty((batch, heads, head_dim, state_size), device=hidden_states.device, dtype=torch.float32)
            if return_final_states
            else states
        )
        has_init = initial_states is not None
        init_t = initial_states if has_init else states
        _fwd_pass_state_kernel[
            (batch * heads, triton.cdiv(head_dim, block_p_state), triton.cdiv(state_size, block_n_state))
        ](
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
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            stride_sb,
            stride_sl,
            init_t.stride(0) if has_init else 0,
            init_t.stride(1) if has_init else 0,
            init_t.stride(2) if has_init else 0,
            init_t.stride(3) if has_init else 0,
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
            BLOCK_P=block_p_state,
            BLOCK_N=block_n_state,
            num_warps=4,
            num_stages=3,
        )

        out = torch.empty((batch, length, heads, head_dim), device=hidden_states.device, dtype=hidden_states.dtype)
        num_q_tiles = q_pad // block_q
        _chunk_scan_fwd_kernel[(n_chunks * num_q_tiles, triton.cdiv(head_dim, block_p), batch * heads)](
            hidden_states,
            B,
            C,
            D_c,
            dt_out,
            dA_cs,
            states,
            seq_idx_t,
            out,
            batch,
            length,
            n_chunks,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            stride_sb,
            stride_sl,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            H=heads,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            HAS_D=D is not None,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            CB_IN_TF32=cb_in_tf32,
            Q_PAD=q_pad,
            BLOCK_Q=block_q,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            num_warps=8,
            num_stages=2,
        )

        ctx.chunk_size = chunk_size
        ctx.dt_softplus = dt_softplus
        ctx.dt_min = dt_min
        ctx.dt_max = dt_max
        ctx.return_final_states = return_final_states
        ctx.cb_in_tf32 = cb_in_tf32
        ctx.states_fp32 = states_fp32
        ctx.has_D = D is not None
        ctx.has_dt_bias = dt_bias is not None
        ctx.has_init = has_init
        ctx.has_seq_idx = has_seq_idx
        ctx.A_dtype = A.dtype
        ctx.D_dtype = D.dtype if D is not None else None
        ctx.dt_bias_dtype = dt_bias.dtype if dt_bias is not None else None
        ctx.init_dtype = initial_states.dtype if has_init else None
        ctx.save_for_backward(
            hidden_states,
            dt,
            A_c,
            B,
            C,
            D_c if D is not None else None,
            dt_bias_c if dt_bias is not None else None,
            seq_idx_t if has_seq_idx else None,
            dt_out,
            dA_cs,
            states,
        )
        if return_final_states:
            return out, final_state
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        dout = grad_outputs[0]
        dfinal_state = grad_outputs[1] if ctx.return_final_states else None
        hidden_states, dt, A_c, B, C, D_c, dt_bias_c, seq_idx_t, dt_out, dA_cs, states = ctx.saved_tensors

        batch, length, heads, head_dim = hidden_states.shape
        groups, state_size = B.shape[2], B.shape[3]
        heads_per_group = heads // groups
        chunk_size = ctx.chunk_size
        n_chunks = (length + chunk_size - 1) // chunk_size

        q_pad, block_q, block_p, block_n, block_p_state, block_n_state = _resolve_tile_sizes(
            chunk_size, head_dim, state_size
        )
        use_fp32_dot = hidden_states.dtype == torch.float32
        state_dtype = torch.float32 if (use_fp32_dot or ctx.states_fp32) else hidden_states.dtype

        has_seq_idx = ctx.has_seq_idx
        seq_arg = seq_idx_t if has_seq_idx else A_c
        stride_sb = seq_arg.stride(0) if has_seq_idx else 0
        stride_sl = seq_arg.stride(1) if has_seq_idx else 0

        num_p_state = triton.cdiv(head_dim, block_p_state)
        num_n_state = triton.cdiv(state_size, block_n_state)
        num_carry_tiles = num_p_state * num_n_state
        dstates = torch.empty(
            (batch, heads, n_chunks, state_size, head_dim), device=hidden_states.device, dtype=state_dtype
        )
        dd_carry = torch.empty(
            (batch, heads, n_chunks, num_carry_tiles), device=hidden_states.device, dtype=torch.float32
        )
        has_dfinal = dfinal_state is not None
        dfinal_arg = dfinal_state if has_dfinal else dstates
        dinit_state = (
            torch.empty((batch, heads, head_dim, state_size), device=hidden_states.device, dtype=torch.float32)
            if ctx.has_init
            else dstates
        )
        _bwd_pass_state_kernel[(batch * heads, num_p_state, num_n_state)](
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
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            stride_sb,
            stride_sl,
            dfinal_arg.stride(0) if has_dfinal else 0,
            dfinal_arg.stride(1) if has_dfinal else 0,
            dfinal_arg.stride(2) if has_dfinal else 0,
            dfinal_arg.stride(3) if has_dfinal else 0,
            H=heads,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            NUM_TILES=num_carry_tiles,
            HAS_DFINAL=has_dfinal,
            HAS_DINIT=ctx.has_init,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            Q_PAD=q_pad,
            BLOCK_P=block_p_state,
            BLOCK_N=block_n_state,
            num_warps=4,
            num_stages=3,
        )

        dx = torch.empty((batch, length, heads, head_dim), device=hidden_states.device, dtype=hidden_states.dtype)
        ddt_raw = torch.empty((batch, length, heads), device=hidden_states.device, dtype=dt.dtype)
        dA_part = torch.empty((batch, heads, n_chunks), device=hidden_states.device, dtype=torch.float32)
        dD_part = (
            torch.empty((batch, heads, n_chunks), device=hidden_states.device, dtype=torch.float32)
            if ctx.has_D
            else dA_part
        )
        ddt_bias_part = (
            torch.empty((batch, heads, n_chunks), device=hidden_states.device, dtype=torch.float32)
            if ctx.has_dt_bias
            else dA_part
        )
        dcb_dtype = torch.float32 if use_fp32_dot else hidden_states.dtype
        dcb = torch.empty((batch, heads, n_chunks, q_pad, q_pad), device=hidden_states.device, dtype=dcb_dtype)

        _bwd_dx_ddt_da_dcb_kernel[(batch * heads * n_chunks,)](
            hidden_states,
            B,
            C,
            A_c,
            D_c if ctx.has_D else A_c,
            dt,
            dt_bias_c if ctx.has_dt_bias else A_c,
            dt_out,
            dA_cs,
            states,
            dstates,
            dd_carry,
            dout,
            seq_arg,
            dx,
            ddt_raw,
            dA_part,
            dD_part,
            ddt_bias_part,
            dcb,
            batch,
            length,
            n_chunks,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            stride_sb,
            stride_sl,
            dx.stride(0),
            dx.stride(1),
            dx.stride(2),
            dx.stride(3),
            ddt_raw.stride(0),
            ddt_raw.stride(1),
            ddt_raw.stride(2),
            ctx.dt_min,
            ctx.dt_max,
            H=heads,
            Q=chunk_size,
            P=head_dim,
            N=state_size,
            HEADS_PER_GROUP=heads_per_group,
            NUM_CARRY_TILES=num_carry_tiles,
            HAS_D=ctx.has_D,
            HAS_DT_BIAS=ctx.has_dt_bias,
            DT_SOFTPLUS=ctx.dt_softplus,
            HAS_SEQ_IDX=has_seq_idx,
            USE_FP32_DOT=use_fp32_dot,
            CB_IN_TF32=ctx.cb_in_tf32,
            Q_PAD=q_pad,
            BLOCK_Q=block_q,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            CARRY_PAD=triton.next_power_of_2(num_carry_tiles),
            num_warps=8,
            num_stages=2,
        )

        dB = torch.empty((batch, length, groups, state_size), device=hidden_states.device, dtype=B.dtype)
        dC = torch.empty((batch, length, groups, state_size), device=hidden_states.device, dtype=C.dtype)
        num_q_tiles = q_pad // block_q
        _bwd_db_dc_kernel[(batch * groups * n_chunks, num_q_tiles, triton.cdiv(state_size, block_n))](
            hidden_states,
            B,
            C,
            dout,
            dt_out,
            dA_cs,
            states,
            dstates,
            dcb,
            seq_arg,
            dB,
            dC,
            batch,
            length,
            n_chunks,
            hidden_states.stride(0),
            hidden_states.stride(1),
            hidden_states.stride(2),
            hidden_states.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            dout.stride(3),
            stride_sb,
            stride_sl,
            dB.stride(0),
            dB.stride(1),
            dB.stride(2),
            dB.stride(3),
            dC.stride(0),
            dC.stride(1),
            dC.stride(2),
            dC.stride(3),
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
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )

        dA = dA_part.sum(dim=(0, 2)).to(ctx.A_dtype)
        dD = dD_part.sum(dim=(0, 2)).to(ctx.D_dtype) if ctx.has_D else None
        ddt_bias = ddt_bias_part.sum(dim=(0, 2)).to(ctx.dt_bias_dtype) if ctx.has_dt_bias else None
        dinit = dinit_state.to(ctx.init_dtype) if ctx.has_init else None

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
    )
