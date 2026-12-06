"""Blackwell Triton channel-last backward kernel for depthwise causal Conv1d (width=4, SiLU) with native ``seq_idx``
document resets, 16-byte aligned 4-way unrolled vector loads/stores, optional pre-allocated ``dx_out``, and an aligned
last-dimension slice copy helper."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

try:
    from causal_conv1d.causal_conv1d_interface import (
        causal_conv1d_bwd_function as _causal_conv1d_bwd_function,
    )
    from causal_conv1d.causal_conv1d_interface import (
        causal_conv1d_fwd_function as _causal_conv1d_fwd_function,
    )
except ImportError:
    _causal_conv1d_bwd_function = None
    _causal_conv1d_fwd_function = None

_LOG2E = tl.constexpr(math.log2(math.e))
# Below 4096 tokens, upstream CUDA backward's single-kernel reduction avoids partial-buffer overhead.
_MIN_TRITON_BWD_TOKENS = 4096
_TILE_L_SMALL = 128
_TILE_L_LARGE = 256
_LARGE_TOKENS_THRESHOLD = 16384
_BLOCK_D = 256
_COPY_BLOCK_C = 4096


@triton.jit(
    do_not_specialize=[
        "B",
        "L",
        "n_l_tiles",
        "stride_xb",
        "stride_dyb",
        "stride_dxb",
        "stride_sb",
        "stride_sl",
    ]
)
def _causal_conv1d_bwd_w4_silu_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    bias_ptr,
    seq_idx_ptr,
    dx_ptr,
    dw_part_ptr,
    db_part_ptr,
    B,
    L,
    D,
    n_l_tiles,
    stride_xb,
    stride_xl,
    stride_dyb,
    stride_dyl,
    stride_dxb,
    stride_dxl,
    stride_wd,
    stride_ww,
    stride_sb,
    stride_sl,
    TILE_L: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
    ALIGNED_X: tl.constexpr,
    ALIGNED_DY: tl.constexpr,
    ALIGNED_DX: tl.constexpr,
    D_MULT_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    d_blk = tl.program_id(0).to(tl.int64)
    bl_tile = tl.program_id(1).to(tl.int64)
    b = bl_tile // n_l_tiles
    lt = bl_tile % n_l_tiles

    d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    dx_dtype = dx_ptr.dtype.element_ty

    # Re-express aligned strides as (* ALIGN_ELEMS) so Triton AxisInfo proves 16-byte vector alignment.
    sxb = ((stride_xb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_X else stride_xb.to(tl.int64)
    sxl = ((stride_xl.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_X else stride_xl.to(tl.int64)
    sdyb = ((stride_dyb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_DY else stride_dyb.to(tl.int64)
    sdyl = ((stride_dyl.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_DY else stride_dyl.to(tl.int64)
    sdxb = ((stride_dxb.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_DX else stride_dxb.to(tl.int64)
    sdxl = ((stride_dxl.to(tl.int64) // ALIGN_ELEMS) * ALIGN_ELEMS) if ALIGNED_DX else stride_dxl.to(tl.int64)

    w0 = tl.load(w_ptr + d_offs * stride_wd + 0 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + d_offs * stride_wd + 1 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + d_offs * stride_wd + 2 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + d_offs * stride_wd + 3 * stride_ww, mask=d_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    t_start = lt * TILE_L
    t_end = tl.minimum(t_start + TILE_L, L)

    x_b = x_ptr + b * sxb + d_offs
    dy_b = dy_ptr + b * sdyb + d_offs
    dx_b = dx_ptr + b * sdxb + d_offs
    s_b = seq_idx_ptr + b * stride_sb

    x_m3 = tl.load(x_b + (t_start - 3) * sxl, mask=d_mask & (t_start >= 3), other=0.0)
    x_m2 = tl.load(x_b + (t_start - 2) * sxl, mask=d_mask & (t_start >= 2), other=0.0)
    x_m1 = tl.load(x_b + (t_start - 1) * sxl, mask=d_mask & (t_start >= 1), other=0.0)
    if HAS_SEQ_IDX:
        s_m3 = tl.load(s_b + (t_start - 3) * stride_sl, mask=(t_start >= 3), other=-1).to(tl.int32)
        s_m2 = tl.load(s_b + (t_start - 2) * stride_sl, mask=(t_start >= 2), other=-1).to(tl.int32)
        s_m1 = tl.load(s_b + (t_start - 1) * stride_sl, mask=(t_start >= 1), other=-1).to(tl.int32)
    else:
        s_m3 = 0
        s_m2 = 0
        s_m1 = 0

    du_m3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    du_m2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    du_m1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    db = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # Prologue: fill the 3-slot du shift register before emitting dx[t_start].
    pro_end = tl.minimum(t_start + 3, t_end)
    for t in range(t_start, pro_end):
        x_0 = tl.load(x_b + t * sxl, mask=d_mask, other=0.0)
        x0_f = x_0.to(tl.float32)
        if HAS_SEQ_IDX:
            s_0 = tl.load(s_b + t * stride_sl).to(tl.int32)
            xm1_v = tl.where((t >= 1) & (s_m1 == s_0), x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where((t >= 2) & (s_m2 == s_0), x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where((t >= 3) & (s_m3 == s_0), x_m3.to(tl.float32), 0.0)
        else:
            s_0 = 0
            xm1_v = tl.where(t >= 1, x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where(t >= 2, x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where(t >= 3, x_m3.to(tl.float32), 0.0)
        u = bias + w3 * x0_f + w2 * xm1_v + w1 * xm2_v + w0 * xm3_v
        sig = 1.0 / (1.0 + tl.math.exp2(-u * _LOG2E))
        dy_0 = tl.load(dy_b + t * sdyl, mask=d_mask, other=0.0).to(tl.float32)
        du_0 = dy_0 * sig * (1.0 + u * (1.0 - sig))
        dw3 += du_0 * x0_f
        dw2 += du_0 * xm1_v
        dw1 += du_0 * xm2_v
        dw0 += du_0 * xm3_v
        if HAS_BIAS:
            db += du_0
        x_m3, x_m2, x_m1 = x_m2, x_m1, x_0
        s_m3, s_m2, s_m1 = s_m2, s_m1, s_0
        du_m3, du_m2, du_m1 = du_m2, du_m1, du_0

    # Interior loop: when seq_idx is uniform across the tile (or absent), run the branchless 4-way unrolled fast path
    # with zero per-tap masking; only tiles that cross a document boundary run the masked scalar loop.
    if HAS_SEQ_IDX:
        chk_offs = pro_end + tl.arange(0, TILE_L)
        chk_mask = chk_offs < t_end
        s_chk = tl.load(s_b + chk_offs * stride_sl, mask=chk_mask, other=s_m3).to(tl.int32)
        run_fast = (s_m2 == s_m3) & (s_m1 == s_m3) & (tl.min(s_chk) == s_m3) & (tl.max(s_chk) == s_m3)
    else:
        run_fast = True

    if run_fast:
        n_interior = t_end - pro_end
        main_end = pro_end + (n_interior // 4) * 4
        for t in range(pro_end, main_end, 4):
            if D_MULT_BLOCK:
                x_0 = tl.load(x_b + t * sxl, eviction_policy="evict_first")
                x_1 = tl.load(x_b + (t + 1) * sxl, eviction_policy="evict_first")
                x_2 = tl.load(x_b + (t + 2) * sxl, eviction_policy="evict_first")
                x_3 = tl.load(x_b + (t + 3) * sxl, eviction_policy="evict_first")
                dy_0 = tl.load(dy_b + t * sdyl, eviction_policy="evict_first").to(tl.float32)
                dy_1 = tl.load(dy_b + (t + 1) * sdyl, eviction_policy="evict_first").to(tl.float32)
                dy_2 = tl.load(dy_b + (t + 2) * sdyl, eviction_policy="evict_first").to(tl.float32)
                dy_3 = tl.load(dy_b + (t + 3) * sdyl, eviction_policy="evict_first").to(tl.float32)
            else:
                x_0 = tl.load(x_b + t * sxl, mask=d_mask, other=0.0, eviction_policy="evict_first")
                x_1 = tl.load(x_b + (t + 1) * sxl, mask=d_mask, other=0.0, eviction_policy="evict_first")
                x_2 = tl.load(x_b + (t + 2) * sxl, mask=d_mask, other=0.0, eviction_policy="evict_first")
                x_3 = tl.load(x_b + (t + 3) * sxl, mask=d_mask, other=0.0, eviction_policy="evict_first")
                dy_0 = tl.load(dy_b + t * sdyl, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dy_1 = tl.load(dy_b + (t + 1) * sdyl, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dy_2 = tl.load(dy_b + (t + 2) * sdyl, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dy_3 = tl.load(dy_b + (t + 3) * sdyl, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            xm3_f = x_m3.to(tl.float32)
            xm2_f = x_m2.to(tl.float32)
            xm1_f = x_m1.to(tl.float32)
            x0_f = x_0.to(tl.float32)
            x1_f = x_1.to(tl.float32)
            x2_f = x_2.to(tl.float32)
            x3_f = x_3.to(tl.float32)

            u0 = bias + w3 * x0_f + w2 * xm1_f + w1 * xm2_f + w0 * xm3_f
            u1 = bias + w3 * x1_f + w2 * x0_f + w1 * xm1_f + w0 * xm2_f
            u2 = bias + w3 * x2_f + w2 * x1_f + w1 * x0_f + w0 * xm1_f
            u3 = bias + w3 * x3_f + w2 * x2_f + w1 * x1_f + w0 * x0_f

            sig0 = 1.0 / (1.0 + tl.math.exp2(-u0 * _LOG2E))
            sig1 = 1.0 / (1.0 + tl.math.exp2(-u1 * _LOG2E))
            sig2 = 1.0 / (1.0 + tl.math.exp2(-u2 * _LOG2E))
            sig3 = 1.0 / (1.0 + tl.math.exp2(-u3 * _LOG2E))

            du_0 = dy_0 * sig0 * (1.0 + u0 * (1.0 - sig0))
            du_1 = dy_1 * sig1 * (1.0 + u1 * (1.0 - sig1))
            du_2 = dy_2 * sig2 * (1.0 + u2 * (1.0 - sig2))
            du_3 = dy_3 * sig3 * (1.0 + u3 * (1.0 - sig3))

            dw3 += du_0 * x0_f + du_1 * x1_f + du_2 * x2_f + du_3 * x3_f
            dw2 += du_0 * xm1_f + du_1 * x0_f + du_2 * x1_f + du_3 * x2_f
            dw1 += du_0 * xm2_f + du_1 * xm1_f + du_2 * x0_f + du_3 * x1_f
            dw0 += du_0 * xm3_f + du_1 * xm2_f + du_2 * xm1_f + du_3 * x0_f
            if HAS_BIAS:
                db += du_0 + du_1 + du_2 + du_3

            dx_0 = w3 * du_m3 + w2 * du_m2 + w1 * du_m1 + w0 * du_0
            dx_1 = w3 * du_m2 + w2 * du_m1 + w1 * du_0 + w0 * du_1
            dx_2 = w3 * du_m1 + w2 * du_0 + w1 * du_1 + w0 * du_2
            dx_3 = w3 * du_0 + w2 * du_1 + w1 * du_2 + w0 * du_3

            if D_MULT_BLOCK:
                tl.store(dx_b + (t - 3) * sdxl, dx_0.to(dx_dtype), eviction_policy="evict_first")
                tl.store(dx_b + (t - 2) * sdxl, dx_1.to(dx_dtype), eviction_policy="evict_first")
                tl.store(dx_b + (t - 1) * sdxl, dx_2.to(dx_dtype), eviction_policy="evict_first")
                tl.store(dx_b + t * sdxl, dx_3.to(dx_dtype), eviction_policy="evict_first")
            else:
                tl.store(dx_b + (t - 3) * sdxl, dx_0.to(dx_dtype), mask=d_mask, eviction_policy="evict_first")
                tl.store(dx_b + (t - 2) * sdxl, dx_1.to(dx_dtype), mask=d_mask, eviction_policy="evict_first")
                tl.store(dx_b + (t - 1) * sdxl, dx_2.to(dx_dtype), mask=d_mask, eviction_policy="evict_first")
                tl.store(dx_b + t * sdxl, dx_3.to(dx_dtype), mask=d_mask, eviction_policy="evict_first")

            x_m3, x_m2, x_m1 = x_1, x_2, x_3
            du_m3, du_m2, du_m1 = du_1, du_2, du_3

        for t in range(main_end, t_end):
            if D_MULT_BLOCK:
                x_0 = tl.load(x_b + t * sxl, eviction_policy="evict_first")
                dy_0 = tl.load(dy_b + t * sdyl, eviction_policy="evict_first").to(tl.float32)
            else:
                x_0 = tl.load(x_b + t * sxl, mask=d_mask, other=0.0, eviction_policy="evict_first")
                dy_0 = tl.load(dy_b + t * sdyl, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x0_f = x_0.to(tl.float32)
            xm1_f = x_m1.to(tl.float32)
            xm2_f = x_m2.to(tl.float32)
            xm3_f = x_m3.to(tl.float32)
            u = bias + w3 * x0_f + w2 * xm1_f + w1 * xm2_f + w0 * xm3_f
            sig = 1.0 / (1.0 + tl.math.exp2(-u * _LOG2E))
            du_0 = dy_0 * sig * (1.0 + u * (1.0 - sig))
            dw3 += du_0 * x0_f
            dw2 += du_0 * xm1_f
            dw1 += du_0 * xm2_f
            dw0 += du_0 * xm3_f
            if HAS_BIAS:
                db += du_0
            dx_val = w3 * du_m3 + w2 * du_m2 + w1 * du_m1 + w0 * du_0
            if D_MULT_BLOCK:
                tl.store(dx_b + (t - 3) * sdxl, dx_val.to(dx_dtype), eviction_policy="evict_first")
            else:
                tl.store(dx_b + (t - 3) * sdxl, dx_val.to(dx_dtype), mask=d_mask, eviction_policy="evict_first")
            x_m3, x_m2, x_m1 = x_m2, x_m1, x_0
            du_m3, du_m2, du_m1 = du_m2, du_m1, du_0
    else:
        for t in range(pro_end, t_end):
            if D_MULT_BLOCK:
                x_0 = tl.load(x_b + t * sxl, eviction_policy="evict_first")
                dy_0 = tl.load(dy_b + t * sdyl, eviction_policy="evict_first").to(tl.float32)
            else:
                x_0 = tl.load(x_b + t * sxl, mask=d_mask, other=0.0, eviction_policy="evict_first")
                dy_0 = tl.load(dy_b + t * sdyl, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            x0_f = x_0.to(tl.float32)
            s_0 = tl.load(s_b + t * stride_sl).to(tl.int32)
            xm1_v = tl.where(s_m1 == s_0, x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where(s_m2 == s_0, x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where(s_m3 == s_0, x_m3.to(tl.float32), 0.0)
            u = bias + w3 * x0_f + w2 * xm1_v + w1 * xm2_v + w0 * xm3_v
            sig = 1.0 / (1.0 + tl.math.exp2(-u * _LOG2E))
            du_0 = dy_0 * sig * (1.0 + u * (1.0 - sig))
            dw3 += du_0 * x0_f
            dw2 += du_0 * xm1_v
            dw1 += du_0 * xm2_v
            dw0 += du_0 * xm3_v
            if HAS_BIAS:
                db += du_0
            dx_val = (
                w3 * du_m3
                + w2 * tl.where(s_m2 == s_m3, du_m2, 0.0)
                + w1 * tl.where(s_m1 == s_m3, du_m1, 0.0)
                + w0 * tl.where(s_0 == s_m3, du_0, 0.0)
            )
            if D_MULT_BLOCK:
                tl.store(dx_b + (t - 3) * sdxl, dx_val.to(dx_dtype), eviction_policy="evict_first")
            else:
                tl.store(dx_b + (t - 3) * sdxl, dx_val.to(dx_dtype), mask=d_mask, eviction_policy="evict_first")
            x_m3, x_m2, x_m1 = x_m2, x_m1, x_0
            s_m3, s_m2, s_m1 = s_m2, s_m1, s_0
            du_m3, du_m2, du_m1 = du_m2, du_m1, du_0

    # Epilogue: 3 halo tokens to drain dx[t_end - 3 .. t_end - 1] without double-counting dw/db.
    for t in range(t_end, t_end + 3):
        in_L = t < L
        m_t = d_mask & in_L
        x_0 = tl.load(x_b + t * sxl, mask=m_t, other=0.0)
        dy_0 = tl.load(dy_b + t * sdyl, mask=m_t, other=0.0).to(tl.float32)
        x0_f = x_0.to(tl.float32)
        if HAS_SEQ_IDX:
            s_0 = tl.load(s_b + t * stride_sl, mask=in_L, other=-2).to(tl.int32)
            xm1_v = tl.where((t >= 1) & (s_m1 == s_0), x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where((t >= 2) & (s_m2 == s_0), x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where((t >= 3) & (s_m3 == s_0), x_m3.to(tl.float32), 0.0)
        else:
            s_0 = 0
            xm1_v = tl.where(t >= 1, x_m1.to(tl.float32), 0.0)
            xm2_v = tl.where(t >= 2, x_m2.to(tl.float32), 0.0)
            xm3_v = tl.where(t >= 3, x_m3.to(tl.float32), 0.0)
        u = bias + w3 * x0_f + w2 * xm1_v + w1 * xm2_v + w0 * xm3_v
        sig = 1.0 / (1.0 + tl.math.exp2(-u * _LOG2E))
        du_0 = tl.where(in_L, dy_0 * sig * (1.0 + u * (1.0 - sig)), 0.0)
        t_out = t - 3
        if t_out >= t_start:
            if HAS_SEQ_IDX:
                dm2 = (t_out + 1 < L) & (s_m2 == s_m3)
                dm1 = (t_out + 2 < L) & (s_m1 == s_m3)
                dm0 = (t_out + 3 < L) & (s_0 == s_m3)
            else:
                dm2 = t_out + 1 < L
                dm1 = t_out + 2 < L
                dm0 = t_out + 3 < L
            dx_val = (
                w3 * du_m3
                + w2 * tl.where(dm2, du_m2, 0.0)
                + w1 * tl.where(dm1, du_m1, 0.0)
                + w0 * tl.where(dm0, du_0, 0.0)
            )
            tl.store(dx_b + t_out * sdxl, dx_val.to(dx_dtype), mask=d_mask)
        x_m3, x_m2, x_m1 = x_m2, x_m1, x_0
        s_m3, s_m2, s_m1 = s_m2, s_m1, s_0
        du_m3, du_m2, du_m1 = du_m2, du_m1, du_0

    d_stride = D.to(tl.int64)
    dw_base = bl_tile * (4 * d_stride)
    tl.store(dw_part_ptr + dw_base + 0 * d_stride + d_offs, dw0, mask=d_mask)
    tl.store(dw_part_ptr + dw_base + 1 * d_stride + d_offs, dw1, mask=d_mask)
    tl.store(dw_part_ptr + dw_base + 2 * d_stride + d_offs, dw2, mask=d_mask)
    tl.store(dw_part_ptr + dw_base + 3 * d_stride + d_offs, dw3, mask=d_mask)
    if HAS_BIAS:
        tl.store(db_part_ptr + bl_tile * d_stride + d_offs, db, mask=d_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _copy_rows_strided_kernel(
    src_ptr,
    dst_ptr,
    n_rows,
    stride_src,
    stride_dst,
    COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    offs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    sp = src_ptr + row * stride_src + offs
    dp = dst_ptr + row * stride_dst + offs
    if COLS % BLOCK_C == 0:
        val = tl.load(sp, eviction_policy="evict_first")
        tl.store(dp, val, eviction_policy="evict_first")
    else:
        mask = offs < COLS
        val = tl.load(sp, mask=mask, other=0.0, eviction_policy="evict_first")
        tl.store(dp, val, mask=mask, eviction_policy="evict_first")


def copy_last_dim_slice(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy a contiguous last-dim tensor ``src`` into a row-strided slice ``dst`` at full 128-bit HBM bandwidth."""
    cols = src.shape[-1]
    n_rows = src.numel() // cols
    if n_rows == 0 or cols == 0:
        return
    src_2d = src.reshape(n_rows, cols)
    dst_2d = dst.reshape(n_rows, cols)
    align_elems = 16 // src.element_size()
    if (
        src.is_cuda
        and src.dtype == dst.dtype
        and src_2d.stride(1) == 1
        and dst_2d.stride(1) == 1
        and src_2d.data_ptr() % 16 == 0
        and dst_2d.data_ptr() % 16 == 0
        and src_2d.stride(0) % align_elems == 0
        and dst_2d.stride(0) % align_elems == 0
    ):
        block_c = min(_COPY_BLOCK_C, max(64, triton.next_power_of_2(cols)))
        num_warps = 1 if block_c <= 64 else (2 if block_c <= 256 else (4 if block_c <= 1024 else 8))
        _copy_rows_strided_kernel[(n_rows, triton.cdiv(cols, block_c))](
            src_2d,
            dst_2d,
            n_rows,
            src_2d.stride(0),
            dst_2d.stride(0),
            COLS=cols,
            BLOCK_C=block_c,
            num_warps=num_warps,
        )
        return
    dst.copy_(src)


def causal_conv1d_bwd_w4_silu_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dout: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
    *,
    dx_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run the Triton channel-last width=4 SiLU backward, returning ``(dx, dweight, dbias)``."""
    batch, dim, seqlen = x.shape
    if x.stride(1) != 1:
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    if dout.stride(1) != 1:
        dout = dout.transpose(1, 2).contiguous().transpose(1, 2)
    has_bias = bias is not None
    bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else weight
    has_seq_idx = seq_idx is not None
    seq_t = (seq_idx if seq_idx.is_contiguous() else seq_idx.contiguous()) if has_seq_idx else weight

    if dx_out is not None and dx_out.shape == x.shape and dx_out.dtype == x.dtype and dx_out.stride(1) == 1:
        dx = dx_out
    else:
        dx = torch.empty((batch, seqlen, dim), device=x.device, dtype=x.dtype).transpose(1, 2)

    tile_l = _TILE_L_LARGE if (batch * seqlen >= _LARGE_TOKENS_THRESHOLD and seqlen >= _TILE_L_LARGE) else _TILE_L_SMALL
    n_l_tiles = (seqlen + tile_l - 1) // tile_l
    total_tiles = batch * n_l_tiles
    dw_part = torch.empty((total_tiles, 4, dim), device=x.device, dtype=torch.float32)
    db_part = torch.empty((total_tiles, dim), device=x.device, dtype=torch.float32) if has_bias else dw_part

    align_elems = max(1, 16 // x.element_size())
    sxb, _, sxl = x.stride()
    sdyb, _, sdyl = dout.stride()
    sdxb, _, sdxl = dx.stride()
    swd, sww = weight.stride()
    aligned_x = (x.data_ptr() % 16 == 0) and (sxb % align_elems == 0) and (sxl % align_elems == 0)
    aligned_dy = (dout.data_ptr() % 16 == 0) and (sdyb % align_elems == 0) and (sdyl % align_elems == 0)
    aligned_dx = (dx.data_ptr() % 16 == 0) and (sdxb % align_elems == 0) and (sdxl % align_elems == 0)

    _causal_conv1d_bwd_w4_silu_kernel[(triton.cdiv(dim, _BLOCK_D), total_tiles)](
        x,
        dout,
        weight,
        bias_c,
        seq_t,
        dx,
        dw_part,
        db_part,
        batch,
        seqlen,
        dim,
        n_l_tiles,
        sxb,
        sxl,
        sdyb,
        sdyl,
        sdxb,
        sdxl,
        swd,
        sww,
        seq_t.stride(0) if has_seq_idx else 0,
        seq_t.stride(1) if has_seq_idx else 0,
        TILE_L=tile_l,
        HAS_BIAS=has_bias,
        HAS_SEQ_IDX=has_seq_idx,
        ALIGN_ELEMS=align_elems,
        ALIGNED_X=aligned_x,
        ALIGNED_DY=aligned_dy,
        ALIGNED_DX=aligned_dx,
        D_MULT_BLOCK=(dim % _BLOCK_D == 0),
        BLOCK_D=_BLOCK_D,
        num_warps=4,
    )

    dweight = dw_part.sum(dim=0).transpose(0, 1).to(weight.dtype)
    dbias = db_part.sum(dim=0).to(bias.dtype) if has_bias else None
    if dx_out is not None and dx is not dx_out:
        dx_out.copy_(dx)
        dx = dx_out
    return dx, dweight, dbias


def causal_conv1d_fwd_w4_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run upstream CUDA width=4 SiLU forward and return ``(out, x, bias_c, seq_c)`` ready for backward."""
    if _causal_conv1d_fwd_function is None:
        raise RuntimeError("causal_conv1d package is required for causal_conv1d_fwd_w4_silu")
    if x.stride(1) != 1 and x.stride(2) != 1:
        x = x.contiguous()
    bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
    seq_c = (seq_idx if seq_idx.is_contiguous() else seq_idx.contiguous()) if seq_idx is not None else None
    out = _causal_conv1d_fwd_function(x, weight, bias_c, seq_c, None, None, True)
    return out, x, bias_c, seq_c


def has_causal_conv1d_cuda() -> bool:
    """Whether the upstream ``causal_conv1d`` CUDA forward/backward bindings are importable."""
    return _causal_conv1d_fwd_function is not None and _causal_conv1d_bwd_function is not None


def _can_run_triton_conv1d_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str | None,
    *,
    min_tokens: int = _MIN_TRITON_BWD_TOKENS,
) -> bool:
    if not x.is_cuda or x.ndim != 3 or x.numel() == 0 or _causal_conv1d_fwd_function is None:
        return False
    if x.stride(1) != 1 or x.shape[1] % 8 != 0 or weight.ndim != 2 or weight.shape[1] != 4:
        return False
    if activation not in ("silu", "swish"):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return x.shape[0] * x.shape[2] >= min_tokens


def causal_conv1d_bwd_w4_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dout: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
    *,
    dx_out: torch.Tensor | None = None,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run width=4 SiLU backward into optional ``dx_out``, dispatching to Triton or upstream CUDA."""
    if use_triton and _can_run_triton_conv1d_bwd(x, weight, "silu"):
        return causal_conv1d_bwd_w4_silu_triton(x, weight, bias, dout, seq_idx, dx_out=dx_out)
    if _causal_conv1d_bwd_function is None:
        raise RuntimeError("causal_conv1d package is required for causal_conv1d_bwd_w4_silu")
    if dout.stride(2) != 1 and dout.stride(1) != 1:
        dout = dout.contiguous()
    dx, dweight, dbias, _ = _causal_conv1d_bwd_function(
        x, weight, bias, dout, seq_idx, None, None, dx_out, False, True
    )
    return dx, dweight, (dbias if bias is not None else None)


class _CausalConv1dTritonBwdFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
    ) -> torch.Tensor:
        out, x, bias_c, seq_c = causal_conv1d_fwd_w4_silu(x, weight, bias, seq_idx)
        ctx.save_for_backward(x, weight, bias_c, seq_c)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout: torch.Tensor):
        x, weight, bias, seq_idx = ctx.saved_tensors
        dx, dweight, dbias = causal_conv1d_bwd_w4_silu_triton(x, weight, bias, dout, seq_idx)
        return dx, dweight, dbias, None


def supports_triton_causal_conv1d_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str | None,
    *,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    min_tokens: int = _MIN_TRITON_BWD_TOKENS,
) -> bool:
    """Whether ``causal_conv1d_fn_triton_bwd`` applies and is faster than upstream CUDA backward."""
    if initial_states is not None or return_final_states or final_states_out is not None:
        return False
    if not torch.is_grad_enabled() or not (x.requires_grad or weight.requires_grad):
        return False
    return _can_run_triton_conv1d_bwd(x, weight, activation, min_tokens=min_tokens)


def causal_conv1d_fn_triton_bwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channel-last width=4 SiLU causal conv1d using upstream CUDA forward and Triton backward."""
    return _CausalConv1dTritonBwdFunction.apply(x, weight, bias, seq_idx)
