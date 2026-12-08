"""Blackwell SM100/SM103 Fused 2CTA CuTe DSL Multi-Head Latent Attention (MLA) for head_dim_v=512
and head_dim_qk in {0, 64, 128} (causal, dense and varlen ``cu_seqlens``), plus the exact algebraic
Gemma 4 ``D=512`` global-attention decomposition (``attention_k_eq_v=True``, proportional RoPE).

All forward and backward kernels are atomic-free and bitwise deterministic."""
# ruff: noqa: UP045  # CuTe DSL JIT inspects typing.Optional annotations directly

import functools
import logging
from functools import partial
from typing import Any, Optional

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass import Float32, Int32, Int64, const_expr
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from flash_attn.cute import blackwell_helpers as fa_sm100_utils
    from flash_attn.cute.block_info import BlockInfo
    from flash_attn.cute.flash_fwd_mla_sm100 import FlashAttentionMLAForwardSm100
    from flash_attn.cute.pack_gqa import pack_gqa_layout
    from flash_attn.cute.seqlen_info import SeqlenInfoQK
    from flash_attn.cute.tile_scheduler import (
        SchedulingMode,
        SingleTileScheduler,
        SingleTileVarlenScheduler,
        TileSchedulerArguments,
        TileSchedulerProtocol,
    )
    from flash_attn.cute.utils import convert_from_dlpack_leading_static

    _CUTE_IMPORT_OK = True
except ImportError:
    _CUTE_IMPORT_OK = False

logger = logging.getLogger(__name__)

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_QK_DIMS = (0, 64, 128)
SUPPORTED_V_DIM = 512
_LOG2_E = 1.4426950408889634
_BWD_CTA_TILE = 64
_BWD_CLUSTER_TILE = 128
_BWD_TILE_K = 128
_DW_CTAS_PER_SM = 4
_PREP_BLOCK_S = 16
_POST_Q_BLOCK_S = 8
_POST_KV_BLOCK_S = 8
_REDUCE_DW_BLOCK_D = 8
_REDUCE_DW_BLOCK_R = 32

# Compiled CuTe DSL executables keyed by static kernel parameters and tensor dim orders.
_mla_fwd_cache: dict[tuple, Any] = {}
_mla_bwd_dq_cache: dict[tuple, Any] = {}
_mla_bwd_dkdv_cache: dict[tuple, Any] = {}
_d512_bwd_dq_cache: dict[tuple, Any] = {}
_gemma4_bwd_dkdv_cache: dict[tuple, Any] = {}


@functools.lru_cache(maxsize=16)
def _device_sm_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


@functools.lru_cache(maxsize=16)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _cute_mla_stack_available() -> bool:
    return _CUTE_IMPORT_OK


# ---------------------------------------------------------------------------
# Triton helpers: dPsum, deterministic reduction, and Gemma 4 exact MLA prep/post
# ---------------------------------------------------------------------------


@triton.jit
def _mla_dpsum_kernel(
    O_ptr,  # noqa: N803
    DO_ptr,  # noqa: N803
    DPSUM_ptr,  # noqa: N803
    total_rows,
    n_heads,
    o_s0,
    o_s1,
    do_s0,
    do_s1,
    dpsum_s0,
    D: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    if row >= total_rows:
        return
    offs = tl.arange(0, D)
    o_v = tl.load(O_ptr + row * o_s0 + head * o_s1 + offs).to(tl.float32)
    do_v = tl.load(DO_ptr + row * do_s0 + head * do_s1 + offs).to(tl.float32)
    tl.store(DPSUM_ptr + row * dpsum_s0 + head, tl.sum(o_v * do_v, axis=0))


@triton.jit
def _reduce_dw_deterministic_kernel(
    PARTIAL_ptr,  # noqa: N803  [num_ctas, DIM] fp32
    OUT_ptr,  # noqa: N803  [DIM] dtype
    num_ctas,
    HALF_ROT: tl.constexpr,  # noqa: N803
    HALF_DIM: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    BLOCK_D: tl.constexpr,  # noqa: N803
    BLOCK_R: tl.constexpr,  # noqa: N803
):
    """Channel-parallel 2D-tiled bitwise-deterministic reduction of ``dw_partial`` (skips zero RoPE slices)."""
    pid_d = tl.program_id(0).to(tl.int64)
    col_start = pid_d * BLOCK_D
    col_offs = col_start + tl.arange(0, BLOCK_D)
    if col_start < HALF_ROT or (col_start >= HALF_DIM and col_start < HALF_DIM + HALF_ROT):
        tl.store(OUT_ptr + col_offs, tl.zeros((BLOCK_D,), dtype=OUT_ptr.dtype.element_ty))
        return
    acc = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
    r_ar = tl.arange(0, BLOCK_R).to(tl.int64)
    for r in range(0, num_ctas, BLOCK_R):
        r_offs = r + r_ar
        mask = r_offs[:, None] < num_ctas
        acc += tl.load(PARTIAL_ptr + r_offs[:, None] * DIM + col_offs[None, :], mask=mask, other=0.0)
    tl.store(OUT_ptr + col_offs, tl.sum(acc, axis=0).to(OUT_ptr.dtype.element_ty))


@triton.jit
def _gemma4_mla_prep_fwd_kernel(
    Q_ptr,  # noqa: N803  [B, Hq, S, 512]
    K_ptr,  # noqa: N803  [B, Hkv, S, 512]
    V_ptr,  # noqa: N803  [B, Hkv, S, 512]
    W_ptr,  # noqa: N803  [512]
    QR_ptr,  # noqa: N803  [B, S, Hq, ROT]
    QV_ptr,  # noqa: N803  [B, S, Hq, 512]
    KR_ptr,  # noqa: N803  [B, S, Hkv, ROT]
    VB_ptr,  # noqa: N803  [B, S, Hkv, 512]
    seq_len,
    n_q_heads,
    n_kv_heads,
    q_sb,
    q_sh,
    q_ss,
    k_sb,
    k_sh,
    k_ss,
    v_sb,
    v_sh,
    v_ss,
    qr_sb,
    qr_ss,
    qr_sh,
    qv_sb,
    qv_ss,
    qv_sh,
    kr_sb,
    kr_ss,
    kr_sh,
    vb_sb,
    vb_ss,
    vb_sh,
    HALF_ROT: tl.constexpr,  # noqa: N803
    HALF_DIM: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    BLOCK_S: tl.constexpr,  # noqa: N803
):
    """Multi-token 128-bit vectorized forward prep (BHSD -> BSHD Q_rope, Q_nope*w, K_rope, V)."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    mask_s = (s_offs < seq_len)[:, None]

    o64 = tl.arange(0, 64)
    o128 = tl.arange(0, 128)
    o64_2d = o64[None, :]
    o128_2d = o128[None, :]

    if pid_h < n_q_heads:
        h = pid_h
        q_row = b * q_sb + h * q_sh + s_offs[:, None] * q_ss
        qv_row = b * qv_sb + s_offs[:, None] * qv_ss + h * qv_sh
        qr_row = b * qr_sb + s_offs[:, None] * qr_ss + h * qr_sh

        zeros64 = tl.zeros((BLOCK_S, 64), dtype=QV_ptr.dtype.element_ty)
        # Rope chunks [0:64] and [256:320]: copy to QR, zero in QV
        tl.store(QR_ptr + qr_row + o64_2d, tl.load(Q_ptr + q_row + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(QR_ptr + qr_row + 64 + o64_2d, tl.load(Q_ptr + q_row + 256 + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(QV_ptr + qv_row + o64_2d, zeros64, mask=mask_s)
        tl.store(QV_ptr + qv_row + 256 + o64_2d, zeros64, mask=mask_s)

        # Nope chunks [64:128], [128:256], [320:384], [384:512]: 128-bit vectorized loads/stores
        w64a = tl.load(W_ptr + 64 + o64).to(tl.float32)[None, :]
        q64a = tl.load(Q_ptr + q_row + 64 + o64_2d, mask=mask_s).to(tl.float32)
        tl.store(QV_ptr + qv_row + 64 + o64_2d, (q64a * w64a).to(QV_ptr.dtype.element_ty), mask=mask_s)

        w128a = tl.load(W_ptr + 128 + o128).to(tl.float32)[None, :]
        q128a = tl.load(Q_ptr + q_row + 128 + o128_2d, mask=mask_s).to(tl.float32)
        tl.store(QV_ptr + qv_row + 128 + o128_2d, (q128a * w128a).to(QV_ptr.dtype.element_ty), mask=mask_s)

        w64b = tl.load(W_ptr + 320 + o64).to(tl.float32)[None, :]
        q64b = tl.load(Q_ptr + q_row + 320 + o64_2d, mask=mask_s).to(tl.float32)
        tl.store(QV_ptr + qv_row + 320 + o64_2d, (q64b * w64b).to(QV_ptr.dtype.element_ty), mask=mask_s)

        w128b = tl.load(W_ptr + 384 + o128).to(tl.float32)[None, :]
        q128b = tl.load(Q_ptr + q_row + 384 + o128_2d, mask=mask_s).to(tl.float32)
        tl.store(QV_ptr + qv_row + 384 + o128_2d, (q128b * w128b).to(QV_ptr.dtype.element_ty), mask=mask_s)
    else:
        hk = pid_h - n_q_heads
        if hk < n_kv_heads:
            k_row = b * k_sb + hk * k_sh + s_offs[:, None] * k_ss
            v_row = b * v_sb + hk * v_sh + s_offs[:, None] * v_ss
            kr_row = b * kr_sb + s_offs[:, None] * kr_ss + hk * kr_sh
            vb_row = b * vb_sb + s_offs[:, None] * vb_ss + hk * vb_sh

            tl.store(VB_ptr + vb_row + o128_2d, tl.load(V_ptr + v_row + o128_2d, mask=mask_s), mask=mask_s)
            tl.store(VB_ptr + vb_row + 128 + o128_2d, tl.load(V_ptr + v_row + 128 + o128_2d, mask=mask_s), mask=mask_s)
            tl.store(VB_ptr + vb_row + 256 + o128_2d, tl.load(V_ptr + v_row + 256 + o128_2d, mask=mask_s), mask=mask_s)
            tl.store(VB_ptr + vb_row + 384 + o128_2d, tl.load(V_ptr + v_row + 384 + o128_2d, mask=mask_s), mask=mask_s)

            tl.store(KR_ptr + kr_row + o64_2d, tl.load(K_ptr + k_row + o64_2d, mask=mask_s), mask=mask_s)
            tl.store(KR_ptr + kr_row + 64 + o64_2d, tl.load(K_ptr + k_row + 256 + o64_2d, mask=mask_s), mask=mask_s)


@triton.jit
def _gemma4_mla_prep_bwd_kernel(
    Q_ptr,  # noqa: N803  [B, Hq, S, 512]
    K_ptr,  # noqa: N803  [B, Hkv, S, 512]
    V_ptr,  # noqa: N803  [B, Hkv, S, 512]
    O_ptr,  # noqa: N803  [B, S, Hq, 512]
    DO_ptr,  # noqa: N803  [B, S, Hq, 512]
    W_ptr,  # noqa: N803  [512]
    QE_ptr,  # noqa: N803  [B, S, Hq, 512]  permuted: [0:128]=Q_rope, [128:512]=Q_nope*w
    KE_ptr,  # noqa: N803  [B, S, Hkv, 512] permuted: [0:128]=K_rope, [128:512]=V_nope
    VP_ptr,  # noqa: N803  [B, S, Hkv, 512] permuted V
    DOP_ptr,  # noqa: N803  [B, S, Hq, 512]  permuted dO
    DPSUM_ptr,  # noqa: N803  [B, S, Hq] fp32
    seq_len,
    n_q_heads,
    n_kv_heads,
    q_sb,
    q_sh,
    q_ss,
    k_sb,
    k_sh,
    k_ss,
    v_sb,
    v_sh,
    v_ss,
    o_sb,
    o_ss,
    o_sh,
    do_sb,
    do_ss,
    do_sh,
    qe_sb,
    qe_ss,
    qe_sh,
    ke_sb,
    ke_ss,
    ke_sh,
    dp_sb,
    dp_ss,
    HALF_ROT: tl.constexpr,  # noqa: N803  64
    HALF_DIM: tl.constexpr,  # noqa: N803  256
    DIM: tl.constexpr,  # noqa: N803  512
    BLOCK_S: tl.constexpr,  # noqa: N803
):
    """Multi-token 128-bit vectorized single-pass backward prep swapping [64:128] <-> [256:320] and computing dPsum."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    s_valid = s_offs < seq_len
    mask_s = s_valid[:, None]

    o64 = tl.arange(0, 64)
    o128 = tl.arange(0, 128)
    o64_2d = o64[None, :]
    o128_2d = o128[None, :]

    if pid_h < n_q_heads:
        h = pid_h
        q_row = b * q_sb + h * q_sh + s_offs[:, None] * q_ss
        o_row = b * o_sb + s_offs[:, None] * o_ss + h * o_sh
        do_row = b * do_sb + s_offs[:, None] * do_ss + h * do_sh
        qe_row = b * qe_sb + s_offs[:, None] * qe_ss + h * qe_sh

        # Contiguous power-of-2 chunks (64 / 128) for 100% 128-bit vectorized loads & stores.
        # Swaps [64:128] <-> [256:320] so output [0:128] holds rope and [128:512] holds nope * w.
        tl.store(QE_ptr + qe_row + o64_2d, tl.load(Q_ptr + q_row + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(QE_ptr + qe_row + 64 + o64_2d, tl.load(Q_ptr + q_row + 256 + o64_2d, mask=mask_s), mask=mask_s)

        w128a = tl.load(W_ptr + 128 + o128).to(tl.float32)[None, :]
        q128a = tl.load(Q_ptr + q_row + 128 + o128_2d, mask=mask_s).to(tl.float32)
        tl.store(QE_ptr + qe_row + 128 + o128_2d, (q128a * w128a).to(QE_ptr.dtype.element_ty), mask=mask_s)

        w64a = tl.load(W_ptr + 64 + o64).to(tl.float32)[None, :]
        q64a = tl.load(Q_ptr + q_row + 64 + o64_2d, mask=mask_s).to(tl.float32)
        tl.store(QE_ptr + qe_row + 256 + o64_2d, (q64a * w64a).to(QE_ptr.dtype.element_ty), mask=mask_s)

        w64b = tl.load(W_ptr + 320 + o64).to(tl.float32)[None, :]
        q64b = tl.load(Q_ptr + q_row + 320 + o64_2d, mask=mask_s).to(tl.float32)
        tl.store(QE_ptr + qe_row + 320 + o64_2d, (q64b * w64b).to(QE_ptr.dtype.element_ty), mask=mask_s)

        w128b = tl.load(W_ptr + 384 + o128).to(tl.float32)[None, :]
        q128b = tl.load(Q_ptr + q_row + 384 + o128_2d, mask=mask_s).to(tl.float32)
        tl.store(QE_ptr + qe_row + 384 + o128_2d, (q128b * w128b).to(QE_ptr.dtype.element_ty), mask=mask_s)

        # Single-pass dO permute + dPsum = rowsum(O * dO): reads each dO chunk once.
        dpsum = tl.zeros((BLOCK_S,), dtype=tl.float32)

        do0 = tl.load(DO_ptr + do_row + o64_2d, mask=mask_s, other=0.0)
        o0 = tl.load(O_ptr + o_row + o64_2d, mask=mask_s, other=0.0)
        dpsum += tl.sum(o0.to(tl.float32) * do0.to(tl.float32), axis=1)
        tl.store(DOP_ptr + qe_row + o64_2d, do0, mask=mask_s)

        do1 = tl.load(DO_ptr + do_row + 256 + o64_2d, mask=mask_s, other=0.0)
        o1 = tl.load(O_ptr + o_row + 256 + o64_2d, mask=mask_s, other=0.0)
        dpsum += tl.sum(o1.to(tl.float32) * do1.to(tl.float32), axis=1)
        tl.store(DOP_ptr + qe_row + 64 + o64_2d, do1, mask=mask_s)

        do2 = tl.load(DO_ptr + do_row + 128 + o128_2d, mask=mask_s, other=0.0)
        o2 = tl.load(O_ptr + o_row + 128 + o128_2d, mask=mask_s, other=0.0)
        dpsum += tl.sum(o2.to(tl.float32) * do2.to(tl.float32), axis=1)
        tl.store(DOP_ptr + qe_row + 128 + o128_2d, do2, mask=mask_s)

        do3 = tl.load(DO_ptr + do_row + 64 + o64_2d, mask=mask_s, other=0.0)
        o3 = tl.load(O_ptr + o_row + 64 + o64_2d, mask=mask_s, other=0.0)
        dpsum += tl.sum(o3.to(tl.float32) * do3.to(tl.float32), axis=1)
        tl.store(DOP_ptr + qe_row + 256 + o64_2d, do3, mask=mask_s)

        do4 = tl.load(DO_ptr + do_row + 320 + o64_2d, mask=mask_s, other=0.0)
        o4 = tl.load(O_ptr + o_row + 320 + o64_2d, mask=mask_s, other=0.0)
        dpsum += tl.sum(o4.to(tl.float32) * do4.to(tl.float32), axis=1)
        tl.store(DOP_ptr + qe_row + 320 + o64_2d, do4, mask=mask_s)

        do5 = tl.load(DO_ptr + do_row + 384 + o128_2d, mask=mask_s, other=0.0)
        o5 = tl.load(O_ptr + o_row + 384 + o128_2d, mask=mask_s, other=0.0)
        dpsum += tl.sum(o5.to(tl.float32) * do5.to(tl.float32), axis=1)
        tl.store(DOP_ptr + qe_row + 384 + o128_2d, do5, mask=mask_s)

        tl.store(DPSUM_ptr + b * dp_sb + s_offs * dp_ss + h, dpsum, mask=s_valid)
    else:
        hk = pid_h - n_q_heads
        if hk < n_kv_heads:
            k_row = b * k_sb + hk * k_sh + s_offs[:, None] * k_ss
            v_row = b * v_sb + hk * v_sh + s_offs[:, None] * v_ss
            ke_row = b * ke_sb + s_offs[:, None] * ke_ss + hk * ke_sh

            # [0:64] and [64:128] differ between K_eff (K_rope) and V_perm (V_rope)
            tl.store(VP_ptr + ke_row + o64_2d, tl.load(V_ptr + v_row + o64_2d, mask=mask_s), mask=mask_s)
            tl.store(VP_ptr + ke_row + 64 + o64_2d, tl.load(V_ptr + v_row + 256 + o64_2d, mask=mask_s), mask=mask_s)
            tl.store(KE_ptr + ke_row + o64_2d, tl.load(K_ptr + k_row + o64_2d, mask=mask_s), mask=mask_s)
            tl.store(KE_ptr + ke_row + 64 + o64_2d, tl.load(K_ptr + k_row + 256 + o64_2d, mask=mask_s), mask=mask_s)

            # [128:256], [256:320], [320:384], [384:512] are IDENTICAL (V_nope) in both V_perm and K_eff
            v128a = tl.load(V_ptr + v_row + 128 + o128_2d, mask=mask_s)
            tl.store(VP_ptr + ke_row + 128 + o128_2d, v128a, mask=mask_s)
            tl.store(KE_ptr + ke_row + 128 + o128_2d, v128a, mask=mask_s)

            v64a = tl.load(V_ptr + v_row + 64 + o64_2d, mask=mask_s)
            tl.store(VP_ptr + ke_row + 256 + o64_2d, v64a, mask=mask_s)
            tl.store(KE_ptr + ke_row + 256 + o64_2d, v64a, mask=mask_s)

            v64b = tl.load(V_ptr + v_row + 320 + o64_2d, mask=mask_s)
            tl.store(VP_ptr + ke_row + 320 + o64_2d, v64b, mask=mask_s)
            tl.store(KE_ptr + ke_row + 320 + o64_2d, v64b, mask=mask_s)

            v128b = tl.load(V_ptr + v_row + 384 + o128_2d, mask=mask_s)
            tl.store(VP_ptr + ke_row + 384 + o128_2d, v128b, mask=mask_s)
            tl.store(KE_ptr + ke_row + 384 + o128_2d, v128b, mask=mask_s)


@triton.jit
def _gemma4_mla_post_bwd_q_perm_kernel(
    Q_ptr,  # noqa: N803  [B, Hq, S, 512] original order
    W_ptr,  # noqa: N803  [512] original order
    DQE_ptr,  # noqa: N803  [B, S, Hq, 512] permuted order
    GQ_ptr,  # noqa: N803  [B, Hq, S, 512] original order
    DW_PARTIAL_ptr,  # noqa: N803  [num_ctas, 512] fp32 original order
    num_tiles,
    num_s_tiles,
    seq_len,
    n_q_heads,
    q_sb,
    q_sh,
    q_ss,
    dqe_sb,
    dqe_ss,
    dqe_sh,
    gq_sb,
    gq_sh,
    gq_ss,
    NEEDS_Q: tl.constexpr,  # noqa: N803
    NEEDS_W: tl.constexpr,  # noqa: N803
    HALF_ROT: tl.constexpr,  # noqa: N803
    HALF_DIM: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    BLOCK_S: tl.constexpr,  # noqa: N803
):
    """Multi-token contiguous-S persistent unpermute dQ_eff -> grad_Q and deterministic partial grad_w."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    o64 = tl.arange(0, 64)
    o128 = tl.arange(0, 128)
    o64_2d = o64[None, :]
    o128_2d = o128[None, :]
    s_ar = tl.arange(0, BLOCK_S).to(tl.int64)

    w64a = tl.load(W_ptr + 64 + o64).to(tl.float32)[None, :]
    w128a = tl.load(W_ptr + 128 + o128).to(tl.float32)[None, :]
    w64b = tl.load(W_ptr + 320 + o64).to(tl.float32)[None, :]
    w128b = tl.load(W_ptr + 384 + o128).to(tl.float32)[None, :]

    dw64a = tl.zeros((BLOCK_S, 64), dtype=tl.float32)
    dw128a = tl.zeros((BLOCK_S, 128), dtype=tl.float32)
    dw64b = tl.zeros((BLOCK_S, 64), dtype=tl.float32)
    dw128b = tl.zeros((BLOCK_S, 128), dtype=tl.float32)

    tiles_per_cta = num_tiles // num_ctas
    rem = num_tiles - tiles_per_cta * num_ctas
    start_tile = pid * tiles_per_cta + tl.minimum(pid, rem)
    end_tile = start_tile + tiles_per_cta + tl.where(pid < rem, 1, 0)

    for tile_id in range(start_tile, end_tile):
        bh = tile_id // num_s_tiles
        s_tile = tile_id - bh * num_s_tiles
        b = bh // n_q_heads
        h = bh - b * n_q_heads

        s_offs = s_tile * BLOCK_S + s_ar
        mask_s = (s_offs < seq_len)[:, None]

        dqe_row = b * dqe_sb + s_offs[:, None] * dqe_ss + h * dqe_sh
        # Unpermute 4 power-of-2 nope chunks back to original channel order.
        dq64a = tl.load(DQE_ptr + dqe_row + 256 + o64_2d, mask=mask_s, other=0.0).to(tl.float32)
        dq128a = tl.load(DQE_ptr + dqe_row + 128 + o128_2d, mask=mask_s, other=0.0).to(tl.float32)
        dq64b = tl.load(DQE_ptr + dqe_row + 320 + o64_2d, mask=mask_s, other=0.0).to(tl.float32)
        dq128b = tl.load(DQE_ptr + dqe_row + 384 + o128_2d, mask=mask_s, other=0.0).to(tl.float32)

        if NEEDS_W:
            q_row = b * q_sb + h * q_sh + s_offs[:, None] * q_ss
            dw64a += dq64a * tl.load(Q_ptr + q_row + 64 + o64_2d, mask=mask_s, other=0.0).to(tl.float32)
            dw128a += dq128a * tl.load(Q_ptr + q_row + 128 + o128_2d, mask=mask_s, other=0.0).to(tl.float32)
            dw64b += dq64b * tl.load(Q_ptr + q_row + 320 + o64_2d, mask=mask_s, other=0.0).to(tl.float32)
            dw128b += dq128b * tl.load(Q_ptr + q_row + 384 + o128_2d, mask=mask_s, other=0.0).to(tl.float32)

        if NEEDS_Q:
            gq_row = b * gq_sb + h * gq_sh + s_offs[:, None] * gq_ss
            tl.store(GQ_ptr + gq_row + o64_2d, tl.load(DQE_ptr + dqe_row + o64_2d, mask=mask_s), mask=mask_s)
            tl.store(GQ_ptr + gq_row + 256 + o64_2d, tl.load(DQE_ptr + dqe_row + 64 + o64_2d, mask=mask_s), mask=mask_s)
            tl.store(GQ_ptr + gq_row + 64 + o64_2d, (dq64a * w64a).to(GQ_ptr.dtype.element_ty), mask=mask_s)
            tl.store(GQ_ptr + gq_row + 128 + o128_2d, (dq128a * w128a).to(GQ_ptr.dtype.element_ty), mask=mask_s)
            tl.store(GQ_ptr + gq_row + 320 + o64_2d, (dq64b * w64b).to(GQ_ptr.dtype.element_ty), mask=mask_s)
            tl.store(GQ_ptr + gq_row + 384 + o128_2d, (dq128b * w128b).to(GQ_ptr.dtype.element_ty), mask=mask_s)

    if NEEDS_W:
        dw_base = pid * DIM
        tl.store(DW_PARTIAL_ptr + dw_base + 64 + o64, tl.sum(dw64a, axis=0))
        tl.store(DW_PARTIAL_ptr + dw_base + 128 + o128, tl.sum(dw128a, axis=0))
        tl.store(DW_PARTIAL_ptr + dw_base + 320 + o64, tl.sum(dw64b, axis=0))
        tl.store(DW_PARTIAL_ptr + dw_base + 384 + o128, tl.sum(dw128b, axis=0))


@triton.jit
def _gemma4_mla_post_bwd_kv_perm_kernel(
    DKR_ptr,  # noqa: N803  [B, S, Hkv, ROT]
    DVP_ptr,  # noqa: N803  [B, S, Hkv, 512] permuted
    GK_ptr,  # noqa: N803  [B, Hkv, S, 512] original
    GV_ptr,  # noqa: N803  [B, Hkv, S, 512] original
    seq_len,
    dkr_sb,
    dkr_ss,
    dkr_sh,
    dvp_sb,
    dvp_ss,
    dvp_sh,
    gk_sb,
    gk_sh,
    gk_ss,
    gv_sb,
    gv_sh,
    gv_ss,
    NEEDS_K: tl.constexpr,  # noqa: N803
    NEEDS_V: tl.constexpr,  # noqa: N803
    HALF_ROT: tl.constexpr,  # noqa: N803
    HALF_DIM: tl.constexpr,  # noqa: N803
    DIM: tl.constexpr,  # noqa: N803
    BLOCK_S: tl.constexpr,  # noqa: N803
):
    """Multi-token 128-bit vectorized unpermute dK_rope, dV_perm -> grad_K, grad_V."""
    pid_s = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    mask_s = (s_offs < seq_len)[:, None]
    o64_2d = tl.arange(0, 64)[None, :]
    o128_2d = tl.arange(0, 128)[None, :]

    if NEEDS_V:
        dvp_row = b * dvp_sb + s_offs[:, None] * dvp_ss + hk * dvp_sh
        gv_row = b * gv_sb + hk * gv_sh + s_offs[:, None] * gv_ss
        tl.store(GV_ptr + gv_row + o64_2d, tl.load(DVP_ptr + dvp_row + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(GV_ptr + gv_row + 64 + o64_2d, tl.load(DVP_ptr + dvp_row + 256 + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(GV_ptr + gv_row + 128 + o128_2d, tl.load(DVP_ptr + dvp_row + 128 + o128_2d, mask=mask_s), mask=mask_s)
        tl.store(GV_ptr + gv_row + 256 + o64_2d, tl.load(DVP_ptr + dvp_row + 64 + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(GV_ptr + gv_row + 320 + o64_2d, tl.load(DVP_ptr + dvp_row + 320 + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(GV_ptr + gv_row + 384 + o128_2d, tl.load(DVP_ptr + dvp_row + 384 + o128_2d, mask=mask_s), mask=mask_s)

    if NEEDS_K:
        gk_row = b * gk_sb + hk * gk_sh + s_offs[:, None] * gk_ss
        dkr_row = b * dkr_sb + s_offs[:, None] * dkr_ss + hk * dkr_sh
        zeros64 = tl.zeros((BLOCK_S, 64), dtype=GK_ptr.dtype.element_ty)
        zeros128 = tl.zeros((BLOCK_S, 128), dtype=GK_ptr.dtype.element_ty)
        tl.store(GK_ptr + gk_row + o64_2d, tl.load(DKR_ptr + dkr_row + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(GK_ptr + gk_row + 256 + o64_2d, tl.load(DKR_ptr + dkr_row + 64 + o64_2d, mask=mask_s), mask=mask_s)
        tl.store(GK_ptr + gk_row + 64 + o64_2d, zeros64, mask=mask_s)
        tl.store(GK_ptr + gk_row + 128 + o128_2d, zeros128, mask=mask_s)
        tl.store(GK_ptr + gk_row + 320 + o64_2d, zeros64, mask=mask_s)
        tl.store(GK_ptr + gk_row + 384 + o128_2d, zeros128, mask=mask_s)


# ---------------------------------------------------------------------------
# Blackwell SM100/SM103 2CTA CuTe DSL Kernels
# ---------------------------------------------------------------------------

if _CUTE_IMPORT_OK:

    class _FlashAttentionMLAForwardSm100D128(FlashAttentionMLAForwardSm100):
        """2CTA SM100/SM103 MLA forward extended to ``hdim=128, hdimv=512`` by trimming the V ring from
        4 to 3 stages (208 KB <= 227 KB SMEM) and overlapping ``sO`` with ``sQv``."""

        def __init__(self, *args, num_stages_V: int = 3, **kwargs):
            super().__init__(*args, **kwargs)
            self.num_stages_V = num_stages_V
            self._overlap_sO_sV = num_stages_V >= 4

        @property
        def overlap_sO_sV(self) -> bool:
            return self._overlap_sO_sV

        @overlap_sO_sV.setter
        def overlap_sO_sV(self, value: bool) -> None:
            del value

    class _D512BackwardDQSm100:
        """Software-pipelined, atomic-free, bitwise-deterministic 2CTA SM100/SM103 fused D=512 dQ kernel.

        Computes ``dQ = dS @ K`` for general ``(Q, K, V, dO)`` of width 512 (zero wasted FLOPs: 1,536 D-units).
        TMEM: dQ0(128) + dQ1(128) + S[0..1](128) + dP[0..1](128) = 512 / 512 cols (2-stage S & dP!).
        SMEM: sQ(64K) + sdO(64K) + sKV(2*32K=64K) + sdS(16K) + stats(1K) = 209 KB <= 227 KB!
        Overlaps S(t+1), dP(t+1) MMAs with Compute exp2/dS(t) for near-peak Blackwell tcgen05 utilization.
        """

        ptxas_options = "--ptxas-options=-O2"

        def __init__(
            self,
            *,
            is_causal: bool = True,
            pack_gqa: bool = True,
            qhead_per_kvhead: int = 8,
            nheads_kv: int = 2,
            hdim: int = 512,
            has_cu_seqlens_q: bool = False,
            shared_kv_hi: bool = False,
        ):
            self.is_causal = is_causal
            self.pack_gqa = pack_gqa and qhead_per_kvhead > 1
            self.qhead_per_kvhead = qhead_per_kvhead
            self.nheads_kv = nheads_kv
            self.hdim = hdim
            self.has_cu_seqlens_q = has_cu_seqlens_q
            self.shared_kv_hi = shared_kv_hi

            self.cta_group = tcgen05.CtaGroup.TWO
            self.cta_group_size = 2
            self.cluster_shape_mn = (2, 1)
            self.cluster_shape_mnk = (2, 1, 1)

            self.cta_tile_m = _BWD_CTA_TILE
            self.cluster_tile_m = _BWD_CLUSTER_TILE
            self.tile_n = _BWD_TILE_K
            self.num_splits = 2
            assert hdim == 512
            assert not self.pack_gqa or self.cluster_tile_m % self.qhead_per_kvhead == 0

            self.TileScheduler = SingleTileVarlenScheduler if has_cu_seqlens_q else SingleTileScheduler
            self.scheduling_mode = SchedulingMode.STATIC

            self.num_compute_threads = 128
            self.load_warp_id = 4
            self.mma_warp_id = 5
            self.num_threads = 256

            self.mma_tiler_QK = (self.cluster_tile_m, self.tile_n, self.hdim // self.num_splits)
            self.mma_tiler_dSKt = (self.cluster_tile_m, self.hdim // self.num_splits, self.tile_n)

            self.num_stages_Q = 2
            self.num_stages_dO = 2
            self.num_stages_KV = 2
            self.num_stages_S = 2
            self.num_stages_dP = 2
            self.num_stages_dS = 1
            self.num_stages_dQ = 1

            self.dtype_acc = Float32
            self.tmem_alloc_cols = 512
            self.tmem_offset_dQ0 = 0
            self.tmem_offset_dQ1 = 128
            self.tmem_offset_S0 = 256
            self.tmem_offset_S1 = 320
            self.tmem_offset_dP0 = 384
            self.tmem_offset_dP1 = 448

        def _get_shared_storage_cls(self):
            align = 128

            def smem_range(dtype, layout):
                return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], align]

            def mbar(n):
                return cute.struct.MemRange[Int64, 2 * n]

            sQ_s = smem_range(self.dtype_ab, self.sQ_layout_staged)
            sdO_s = smem_range(self.dtype_ab, self.sdO_layout_staged)
            sKV_s = smem_range(self.dtype_ab, self.sKV_layout_staged)
            sdS_s = smem_range(self.dtype_ab, self.sdS_layout_staged)
            sStats_s = cute.struct.MemRange[Float32, self.cta_tile_m]

            mbar_Q_s = mbar(self.num_stages_Q)
            mbar_dO_s = mbar(self.num_stages_dO)
            mbar_KV_s = mbar(self.num_stages_KV)
            mbar_S_s = mbar(self.num_stages_S)
            mbar_dP_s = mbar(self.num_stages_dP)
            mbar_dS_s = mbar(self.num_stages_dS)
            mbar_dQ_s = mbar(self.num_stages_dQ)

            @cute.struct
            class SharedStorage:
                mbar_Q: mbar_Q_s
                mbar_dO: mbar_dO_s
                mbar_KV: mbar_KV_s
                mbar_S: mbar_S_s
                mbar_dP: mbar_dP_s
                mbar_dS: mbar_dS_s
                mbar_dQ: mbar_dQ_s
                tmem_dealloc_mbar: Int64
                tmem_holding_buf: Int32
                sLSE: sStats_s
                sdPsum: sStats_s
                sQ: sQ_s
                sdO: sdO_s
                sKV: sKV_s
                sdS: sdS_s

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mV: cute.Tensor,
            mdO: cute.Tensor,
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdQ: cute.Tensor,
            softmax_scale: Float32,
            mCuSeqlensQ: Optional[cute.Tensor] = None,
            mCuSeqlensK: Optional[cute.Tensor] = None,
            stream: cuda.CUstream = None,
        ):
            self.dtype_ab = mQ.element_type
            def new_stride(t):
                return (
                    *(cute.assume(s, divby=128 // t.element_type.width) for s in t.stride[:-1]),
                    t.stride[-1],
                )
            mQ, mK, mV, mdO, mdQ = [
                cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=new_stride(t)))
                for t in (mQ, mK, mV, mdO, mdQ)
            ]

            qo_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
            kv_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
            lse_perm = [1, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 1]
            t_perm = [1, 0, 2, 3] if const_expr(mCuSeqlensK is None) else [1, 0, 2]

            mQ, mdO, mdQ = [cute.make_tensor(t.iterator, cute.select(t.layout, mode=qo_perm)) for t in (mQ, mdO, mdQ)]
            mK, mV = [cute.make_tensor(t.iterator, cute.select(t.layout, mode=kv_perm)) for t in (mK, mV)]
            mKt = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=t_perm))
            mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))
            mdPsum = cute.make_tensor(mdPsum.iterator, cute.select(mdPsum.layout, mode=lse_perm))

            if const_expr(self.pack_gqa):
                mQ, mdO, mdQ = [
                    pack_gqa_layout(t, self.qhead_per_kvhead, self.nheads_kv, head_idx=2) for t in (mQ, mdO, mdQ)
                ]
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)
                mdPsum = pack_gqa_layout(mdPsum, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)

            K_maj = cute.nvgpu.OperandMajorMode.K
            MN_maj = cute.nvgpu.OperandMajorMode.MN
            SMEM = tcgen05.OperandSource.SMEM

            tiled_mma_QK = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, K_maj, self.dtype_acc, self.cta_group, self.mma_tiler_QK[:2], SMEM
            )
            tiled_mma_dSKt = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, MN_maj, self.dtype_acc, self.cta_group, self.mma_tiler_dSKt[:2], SMEM
            )

            self.sQ_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_QK, mma_tiler_mnk=self.mma_tiler_QK, a_dtype=self.dtype_ab, num_stages=self.num_stages_Q
            )
            self.sQ_layout = cute.select(self.sQ_layout_staged, mode=[0, 1, 2])
            self.sdO_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_QK, mma_tiler_mnk=self.mma_tiler_QK, a_dtype=self.dtype_ab, num_stages=self.num_stages_dO
            )
            self.sdO_layout = cute.select(self.sdO_layout_staged, mode=[0, 1, 2])
            self.sKV_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_QK, mma_tiler_mnk=self.mma_tiler_QK, b_dtype=self.dtype_ab, num_stages=self.num_stages_KV
            )
            self.sKV_layout = cute.select(self.sKV_layout_staged, mode=[0, 1, 2])
            self.sKt_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_dSKt, mma_tiler_mnk=self.mma_tiler_dSKt, b_dtype=self.dtype_ab, num_stages=self.num_stages_KV
            )
            self.sKt_layout = cute.select(self.sKt_layout_staged, mode=[0, 1, 2])
            self.sdS_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_dSKt, mma_tiler_mnk=self.mma_tiler_dSKt, a_dtype=self.dtype_ab, num_stages=self.num_stages_dS
            )

            self.tma_bytes_Q = cute.size_in_bytes(self.dtype_ab, self.sQ_layout) * self.cta_group_size
            self.tma_bytes_dO = cute.size_in_bytes(self.dtype_ab, self.sdO_layout) * self.cta_group_size
            self.tma_bytes_KV = cute.size_in_bytes(self.dtype_ab, self.sKV_layout) * self.cta_group_size

            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            cta_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk), (tiled_mma_QK.thr_id.shape,)
            )
            cta_shape = cta_layout_vmnk.shape

            tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQ, self.sQ_layout, self.mma_tiler_QK, tiled_mma_QK, cta_shape
            )
            tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mdO, self.sdO_layout, self.mma_tiler_QK, tiled_mma_QK, cta_shape
            )
            tma_atom_K, tma_tensor_K = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mK, self.sKV_layout, self.mma_tiler_QK, tiled_mma_QK, cta_shape
            )
            tma_atom_V, tma_tensor_V = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mV, self.sKV_layout, self.mma_tiler_QK, tiled_mma_QK, cta_shape
            )
            tma_atom_Kt, tma_tensor_Kt = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mKt, self.sKt_layout, self.mma_tiler_dSKt, tiled_mma_dSKt, cta_shape
            )

            atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
            tiled_copy_dQ_r2g = cute.make_tiled_copy_tv(
                atom=atom_r2g,
                thr_layout=cute.make_layout((64, 2), stride=(1, 64)),
                val_layout=cute.make_layout((1, self.hdim // self.num_splits // self.cta_group_size)),
            )

            SharedStorage = self._get_shared_storage_cls()

            batch_for_sched = (
                cute.size(mQ.shape[3]) if const_expr(mCuSeqlensQ is None) else cute.size(mCuSeqlensQ.shape[0] - 1)
            )
            num_head_sched = cute.size(mQ.shape[2])
            num_m_blocks = cute.ceil_div(cute.size(mQ.shape[0]), self.cluster_tile_m)
            tile_sched_args = TileSchedulerArguments(
                num_block=num_m_blocks,
                num_head=num_head_sched,
                num_batch=batch_for_sched,
                num_splits=1,
                seqlen_k=cute.size(mK.shape[0]),
                headdim=self.hdim,
                headdim_v=self.hdim,
                total_q=(
                    cute.size(mQ.shape[0])
                    if const_expr(mCuSeqlensQ is not None)
                    else cute.size(mQ.shape[0]) * cute.size(mQ.shape[3])
                ),
                tile_shape_mn=(self.cta_tile_m, self.tile_n),
                mCuSeqlensQ=mCuSeqlensQ,
                mSeqUsedQ=None,
                qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                element_size=self.dtype_ab.width // 8,
                is_persistent=False,
                lpt=False,
                is_split_kv=False,
                cluster_shape_mn=self.cluster_shape_mn,
                use_cluster_idx=True,
            )
            tile_sched_params = self.TileScheduler.to_underlying_arguments(
                tile_sched_args, scheduling_mode=self.scheduling_mode
            )
            if const_expr(mCuSeqlensQ is None):
                # Global LPT grid: x scans all (head, batch) clusters, y scans block index outermost
                grid_dim = (self.cta_group_size * num_head_sched * batch_for_sched, num_m_blocks, Int32(1))
            else:
                grid_dim = self.TileScheduler.get_grid_shape(tile_sched_params)

            self.compute_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_compute_threads)
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_compute_threads + 32)

            self.kernel(
                tma_tensor_Q,
                tma_tensor_K,
                tma_tensor_Kt,
                tma_tensor_V,
                tma_tensor_dO,
                mLSE,
                mdPsum,
                mdQ,
                mCuSeqlensQ,
                mCuSeqlensK,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_Kt,
                tma_atom_V,
                tma_atom_dO,
                tiled_mma_QK,
                tiled_mma_dSKt,
                tiled_copy_dQ_r2g,
                self.sQ_layout_staged,
                self.sdO_layout_staged,
                self.sKV_layout_staged,
                self.sKt_layout_staged,
                self.sdS_layout_staged,
                cta_layout_vmnk,
                tile_sched_params,
                SharedStorage,
                softmax_scale,
                Float32(softmax_scale * _LOG2_E),
                Int32(num_m_blocks),
                Int32(num_head_sched),
            ).launch(
                grid=grid_dim,
                block=[self.num_threads, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mQ: cute.Tensor,
            mK: cute.Tensor,
            mKt: cute.Tensor,
            mV: cute.Tensor,
            mdO: cute.Tensor,
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdQ: cute.Tensor,
            mCuSeqlensQ: Optional[cute.Tensor],
            mCuSeqlensK: Optional[cute.Tensor],
            tma_atom_Q: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom,
            tma_atom_Kt: cute.CopyAtom,
            tma_atom_V: cute.CopyAtom,
            tma_atom_dO: cute.CopyAtom,
            tiled_mma_QK: cute.TiledMma,
            tiled_mma_dSKt: cute.TiledMma,
            tiled_copy_dQ_r2g: cute.TiledCopy,
            sQ_layout_staged: cute.ComposedLayout,
            sdO_layout_staged: cute.ComposedLayout,
            sKV_layout_staged: cute.ComposedLayout,
            sKt_layout_staged: cute.ComposedLayout,
            sdS_layout_staged: cute.ComposedLayout,
            cta_layout_vmnk: cute.Layout,
            tile_sched_params,
            SharedStorage: cutlass.Constexpr,
            softmax_scale: Float32,
            softmax_scale_log2: Float32,
            num_m_blocks_dense: Int32,
            num_head_dense: Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank_in_cluster == 0
            mma_tile_coord_v = cta_rank_in_cluster % cute.size(tiled_mma_QK.thr_id.shape)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tmem = cutlass.utils.TmemAllocator(
                storage.tmem_holding_buf,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
            )

            if warp_idx == self.load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_Q)
                cpasync.prefetch_descriptor(tma_atom_dO)
                cpasync.prefetch_descriptor(tma_atom_K)
                cpasync.prefetch_descriptor(tma_atom_V)
                cpasync.prefetch_descriptor(tma_atom_Kt)

            tma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            mma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            comp_cluster = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_compute_threads * self.cta_group_size
            )

            def mk_pipe(cls, ptr, n, prod, cons, tx=None):
                return cls.create(
                    barrier_storage=ptr.data_ptr(),
                    num_stages=n,
                    producer_group=prod,
                    consumer_group=cons,
                    defer_sync=True,
                    cta_layout_vmnk=cta_layout_vmnk,
                    **({"tx_count": tx} if tx is not None else {}),
                )

            TmaUmma = pipeline.PipelineTmaUmma
            UmmaAsync = pipeline.PipelineUmmaAsync
            AsyncUmma = pipeline.PipelineAsyncUmma

            pipe_Q = mk_pipe(TmaUmma, storage.mbar_Q, self.num_stages_Q, tma_grp, mma_grp, self.tma_bytes_Q)
            pipe_dO = mk_pipe(TmaUmma, storage.mbar_dO, self.num_stages_dO, tma_grp, mma_grp, self.tma_bytes_dO)
            pipe_KV = mk_pipe(TmaUmma, storage.mbar_KV, self.num_stages_KV, tma_grp, mma_grp, self.tma_bytes_KV)
            pipe_S = mk_pipe(UmmaAsync, storage.mbar_S, self.num_stages_S, mma_grp, comp_cluster)
            pipe_dP = mk_pipe(UmmaAsync, storage.mbar_dP, self.num_stages_dP, mma_grp, comp_cluster)
            pipe_dS = mk_pipe(AsyncUmma, storage.mbar_dS, self.num_stages_dS, comp_cluster, mma_grp)
            pipe_dQ = mk_pipe(UmmaAsync, storage.mbar_dQ, self.num_stages_dQ, mma_grp, comp_cluster)

            pipeline.pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

            sQ = storage.sQ.get_tensor(sQ_layout_staged.outer, swizzle=sQ_layout_staged.inner)
            sdO = storage.sdO.get_tensor(sdO_layout_staged.outer, swizzle=sdO_layout_staged.inner)
            sKV = storage.sKV.get_tensor(sKV_layout_staged.outer, swizzle=sKV_layout_staged.inner)
            sKt = storage.sKV.get_tensor(sKt_layout_staged.outer, swizzle=sKt_layout_staged.inner)
            sdS = storage.sdS.get_tensor(sdS_layout_staged.outer, swizzle=sdS_layout_staged.inner)
            sLSE = storage.sLSE.get_tensor(cute.make_layout((self.cta_tile_m,)))
            sdPsum = storage.sdPsum.get_tensor(cute.make_layout((self.cta_tile_m,)))

            thr_mma_QK = tiled_mma_QK.get_slice(mma_tile_coord_v)
            thr_mma_dSKt = tiled_mma_dSKt.get_slice(mma_tile_coord_v)

            acc_shape_S = thr_mma_QK.partition_shape_C(self.mma_tiler_QK[:2])
            tStS_fake = thr_mma_QK.make_fragment_C(acc_shape_S)
            acc_shape_dQi = thr_mma_dSKt.partition_shape_C(self.mma_tiler_dSKt[:2])
            tDQ_fake = thr_mma_dSKt.make_fragment_C(acc_shape_dQi)

            block_info = BlockInfo(
                self.cluster_tile_m,
                self.tile_n,
                is_causal=self.is_causal,
                qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            )
            SeqlenInfoCls = partial(
                SeqlenInfoQK.create,
                seqlen_q_static=mQ.shape[0] if const_expr(not self.pack_gqa) else mQ.shape[0][1],
                seqlen_k_static=mK.shape[0],
                tile_m=self.cta_tile_m,
                tile_n=self.tile_n,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mSeqUsedQ=None,
                mSeqUsedK=None,
            )
            tile_scheduler = self.TileScheduler.create(tile_sched_params)
            assert isinstance(tile_scheduler, TileSchedulerProtocol)

            pipeline.pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

            # ---- Load warp ----
            if warp_idx == self.load_warp_id:
                cute.arch.setmaxregister_decrease(64)
                Producer = pipeline.PipelineUserType.Producer
                st_Q = pipeline.make_pipeline_state(Producer, stages=self.num_stages_Q)
                st_dO = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dO)
                st_KV = pipeline.make_pipeline_state(Producer, stages=self.num_stages_KV)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    if const_expr(not self.has_cu_seqlens_q):
                        hb_idx, raw_m_block, _, _ = work_tile.tile_idx
                        head_idx = hb_idx % num_head_dense
                        batch_idx = hb_idx // num_head_dense
                        cluster_m_block = (
                            num_m_blocks_dense - 1 - raw_m_block if const_expr(self.is_causal) else raw_m_block
                        )
                    else:
                        cluster_m_block, head_idx, batch_idx, _ = work_tile.tile_idx
                    head_idx_kv = head_idx if const_expr(self.pack_gqa) else head_idx // self.qhead_per_kvhead
                    seqlen = SeqlenInfoCls(batch_idx)
                    n_min, n_max = block_info.get_n_block_min_max(seqlen, cluster_m_block)
                    num_n = n_max - n_min

                    if num_n > 0:
                        mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
                        gQ = cute.local_tile(mQ_cur, (self.mma_tiler_QK[0], self.mma_tiler_QK[2]), (cluster_m_block, None))
                        tQsQ, tQgQ = cpasync.tma_partition(
                            tma_atom_Q, 0, cute.make_layout(1),
                            cute.group_modes(sQ, 0, 3), cute.group_modes(thr_mma_QK.partition_A(gQ), 0, 3),
                        )
                        for split in cutlass.range_constexpr(self.num_splits):
                            pipe_Q.producer_acquire(st_Q)
                            cute.copy(tma_atom_Q, tQgQ[None, split], tQsQ[None, st_Q.index], tma_bar_ptr=pipe_Q.producer_get_barrier(st_Q))
                            st_Q.advance()

                        mdO_cur = seqlen.offset_batch_Q(mdO, batch_idx, dim=3)[None, None, head_idx]
                        gdO = cute.local_tile(mdO_cur, (self.mma_tiler_QK[0], self.mma_tiler_QK[2]), (cluster_m_block, None))
                        tdOsdO, tdOgdO = cpasync.tma_partition(
                            tma_atom_dO, 0, cute.make_layout(1),
                            cute.group_modes(sdO, 0, 3), cute.group_modes(thr_mma_QK.partition_A(gdO), 0, 3),
                        )
                        for split in cutlass.range_constexpr(self.num_splits):
                            pipe_dO.producer_acquire(st_dO)
                            cute.copy(tma_atom_dO, tdOgdO[None, split], tdOsdO[None, st_dO.index], tma_bar_ptr=pipe_dO.producer_get_barrier(st_dO))
                            st_dO.advance()

                        mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, head_idx_kv]
                        gK = cute.local_tile(mK_cur, (self.mma_tiler_QK[1], self.mma_tiler_QK[2]), (None, None))
                        gK = cute.make_tensor(gK.iterator, cute.select(gK.layout, mode=[0, 1, 3, 2]))
                        tKsK, tKgK = cpasync.tma_partition(
                            tma_atom_K, 0, cute.make_layout(1),
                            cute.group_modes(sKV, 0, 3), cute.group_modes(thr_mma_QK.partition_B(gK), 0, 3),
                        )
                        mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx_kv]
                        gV = cute.local_tile(mV_cur, (self.mma_tiler_QK[1], self.mma_tiler_QK[2]), (None, None))
                        gV = cute.make_tensor(gV.iterator, cute.select(gV.layout, mode=[0, 1, 3, 2]))
                        tVsV, tVgV = cpasync.tma_partition(
                            tma_atom_V, 0, cute.make_layout(1),
                            cute.group_modes(sKV, 0, 3), cute.group_modes(thr_mma_QK.partition_B(gV), 0, 3),
                        )
                        if const_expr(not seqlen.has_cu_seqlens_k):
                            mKt_cur = mKt[None, None, head_idx_kv, batch_idx]
                        else:
                            mKt_cur = cute.domain_offset((0, seqlen.offset_k), mKt[None, None, head_idx_kv])
                        gKt = cute.local_tile(mKt_cur, (self.mma_tiler_dSKt[1], self.mma_tiler_dSKt[2]), (None, None))
                        tKtsKt, tKtgKt = cpasync.tma_partition(
                            tma_atom_Kt, 0, cute.make_layout(1),
                            cute.group_modes(sKt, 0, 3), cute.group_modes(thr_mma_dSKt.partition_B(gKt), 0, 3),
                        )

                        # Software-pipelined prologue: load K(n_min), V(n_min)
                        for split in cutlass.range_constexpr(self.num_splits):
                            pipe_KV.producer_acquire(st_KV)
                            cute.copy(tma_atom_K, tKgK[None, split, n_min], tKsK[None, st_KV.index], tma_bar_ptr=pipe_KV.producer_get_barrier(st_KV))
                            st_KV.advance()
                        v_splits = 1 if const_expr(self.shared_kv_hi) else self.num_splits
                        for split in cutlass.range_constexpr(v_splits):
                            pipe_KV.producer_acquire(st_KV)
                            cute.copy(tma_atom_V, tVgV[None, split, n_min], tVsV[None, st_KV.index], tma_bar_ptr=pipe_KV.producer_get_barrier(st_KV))
                            st_KV.advance()

                        # Mainloop: load K(nb+1), V(nb+1) ahead of Kt(nb)
                        for nb_idx in cutlass.range(num_n - 1, unroll=1):
                            nb = n_min + nb_idx
                            nb_next = nb + 1
                            for split in cutlass.range_constexpr(self.num_splits):
                                pipe_KV.producer_acquire(st_KV)
                                cute.copy(tma_atom_K, tKgK[None, split, nb_next], tKsK[None, st_KV.index], tma_bar_ptr=pipe_KV.producer_get_barrier(st_KV))
                                st_KV.advance()
                            for split in cutlass.range_constexpr(v_splits):
                                pipe_KV.producer_acquire(st_KV)
                                cute.copy(tma_atom_V, tVgV[None, split, nb_next], tVsV[None, st_KV.index], tma_bar_ptr=pipe_KV.producer_get_barrier(st_KV))
                                st_KV.advance()
                            for split in cutlass.range_constexpr(self.num_splits):
                                pipe_KV.producer_acquire(st_KV)
                                cute.copy(tma_atom_Kt, tKtgKt[None, split, nb], tKtsKt[None, st_KV.index], tma_bar_ptr=pipe_KV.producer_get_barrier(st_KV))
                                st_KV.advance()

                        # Epilogue: load Kt(n_max - 1)
                        nb_last = n_max - 1
                        for split in cutlass.range_constexpr(self.num_splits):
                            pipe_KV.producer_acquire(st_KV)
                            cute.copy(tma_atom_Kt, tKtgKt[None, split, nb_last], tKtsKt[None, st_KV.index], tma_bar_ptr=pipe_KV.producer_get_barrier(st_KV))
                            st_KV.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                pipe_Q.producer_tail(st_Q)
                pipe_dO.producer_tail(st_dO)
                pipe_KV.producer_tail(st_KV)

            # ---- MMA warp ----
            if warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(64)
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)

                tSrQ = tiled_mma_QK.make_fragment_A(sQ)
                tSrdO = tiled_mma_QK.make_fragment_A(sdO)
                tSrKV = tiled_mma_QK.make_fragment_B(sKV)
                tDQrdS = tiled_mma_dSKt.make_fragment_A(sdS)
                tDQrKt = tiled_mma_dSKt.make_fragment_B(sKt)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_Q = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_Q)
                cs_dO = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dO)
                cs_KV = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_KV)
                ps_S = pipeline.make_pipeline_state(Producer, stages=self.num_stages_S)
                ps_dP = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dP)
                cs_dS = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dS)
                ps_dQ = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dQ)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    if const_expr(not self.has_cu_seqlens_q):
                        hb_idx, raw_m_block, _, _ = work_tile.tile_idx
                        head_idx = hb_idx % num_head_dense
                        batch_idx = hb_idx // num_head_dense
                        cluster_m_block = (
                            num_m_blocks_dense - 1 - raw_m_block if const_expr(self.is_causal) else raw_m_block
                        )
                    else:
                        cluster_m_block, head_idx, batch_idx, _ = work_tile.tile_idx
                    seqlen = SeqlenInfoCls(batch_idx)
                    n_min, n_max = block_info.get_n_block_min_max(seqlen, cluster_m_block)
                    num_n = n_max - n_min

                    if is_leader_cta:
                        pipe_dQ.producer_acquire(ps_dQ)
                        if num_n > 0:
                            w_q = cs_Q.clone()
                            w_do = cs_dO.clone()
                            for _ in cutlass.range_constexpr(self.num_splits):
                                pipe_Q.consumer_wait(w_q)
                                w_q.advance()
                                pipe_dO.consumer_wait(w_do)
                                w_do.advance()

                            # Prologue: S(n_min), dP(n_min)
                            pipe_S.producer_acquire(ps_S)
                            s_is_0 = ps_S.index == 0
                            if const_expr(self.shared_kv_hi):
                                # K0 -> S0, K1 -> S1 & dP1 (reuse K1!), V0 -> dP0
                                pipe_KV.consumer_wait(cs_KV)
                                if s_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_S0,
                                        tSrQ[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                        sQ[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_S1,
                                        tSrQ[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                        sQ[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                pipe_KV.consumer_release(cs_KV)
                                cs_KV.advance()
                                pipe_KV.consumer_wait(cs_KV)
                                if s_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_S0,
                                        tSrQ[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                        sQ[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                        zero_init=False, cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_S1,
                                        tSrQ[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                        sQ[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                        zero_init=False, cta_group=self.cta_group_size,
                                    )
                                pipe_S.producer_commit(ps_S)
                                ps_S.advance()

                                pipe_dP.producer_acquire(ps_dP)
                                dp_is_0 = ps_dP.index == 0
                                if dp_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_dP0,
                                        tSrdO[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                        sdO[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_dP1,
                                        tSrdO[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                        sdO[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                pipe_KV.consumer_release(cs_KV)
                                cs_KV.advance()
                                pipe_KV.consumer_wait(cs_KV)
                                if dp_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_dP0,
                                        tSrdO[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                        sdO[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                        zero_init=False, cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_dP1,
                                        tSrdO[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                        sdO[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                        zero_init=False, cta_group=self.cta_group_size,
                                    )
                                pipe_KV.consumer_release(cs_KV)
                                cs_KV.advance()
                                pipe_dP.producer_commit(ps_dP)
                                ps_dP.advance()
                            else:
                                for split in cutlass.range_constexpr(self.num_splits):
                                    pipe_KV.consumer_wait(cs_KV)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S0,
                                            tSrQ[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                            sQ[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                            zero_init=(split == 0), cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S1,
                                            tSrQ[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                            sQ[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                            zero_init=(split == 0), cta_group=self.cta_group_size,
                                        )
                                    pipe_KV.consumer_release(cs_KV)
                                    cs_KV.advance()
                                pipe_S.producer_commit(ps_S)
                                ps_S.advance()

                                pipe_dP.producer_acquire(ps_dP)
                                dp_is_0 = ps_dP.index == 0
                                for split in cutlass.range_constexpr(self.num_splits):
                                    pipe_KV.consumer_wait(cs_KV)
                                    if dp_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_dP0,
                                            tSrdO[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                            sdO[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                            zero_init=(split == 0), cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_dP1,
                                            tSrdO[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                            sdO[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                            zero_init=(split == 0), cta_group=self.cta_group_size,
                                        )
                                    pipe_KV.consumer_release(cs_KV)
                                    cs_KV.advance()
                                pipe_dP.producer_commit(ps_dP)
                                ps_dP.advance()

                            # Mainloop: S(t+1), dP(t+1) overlap Compute(t), then dQ += dS(t) @ Kt(t)
                            for nb_idx in cutlass.range(num_n - 1, unroll=1):
                                is_first = nb_idx == 0

                                pipe_S.producer_acquire(ps_S)
                                s_is_0 = ps_S.index == 0
                                if const_expr(self.shared_kv_hi):
                                    pipe_KV.consumer_wait(cs_KV)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S0,
                                            tSrQ[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                            sQ[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S1,
                                            tSrQ[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                            sQ[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    pipe_KV.consumer_release(cs_KV)
                                    cs_KV.advance()
                                    pipe_KV.consumer_wait(cs_KV)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S0,
                                            tSrQ[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                            sQ[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                            zero_init=False, cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S1,
                                            tSrQ[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                            sQ[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                            zero_init=False, cta_group=self.cta_group_size,
                                        )
                                    pipe_S.producer_commit(ps_S)
                                    ps_S.advance()

                                    pipe_dP.producer_acquire(ps_dP)
                                    dp_is_0 = ps_dP.index == 0
                                    if dp_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_dP0,
                                            tSrdO[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                            sdO[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_dP1,
                                            tSrdO[None, None, None, 1], tSrKV[None, None, None, cs_KV.index],
                                            sdO[None, None, None, 1], sKV[None, None, None, cs_KV.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    pipe_KV.consumer_release(cs_KV)
                                    cs_KV.advance()
                                    pipe_KV.consumer_wait(cs_KV)
                                    if dp_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_dP0,
                                            tSrdO[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                            sdO[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                            zero_init=False, cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_dP1,
                                            tSrdO[None, None, None, 0], tSrKV[None, None, None, cs_KV.index],
                                            sdO[None, None, None, 0], sKV[None, None, None, cs_KV.index],
                                            zero_init=False, cta_group=self.cta_group_size,
                                        )
                                    pipe_KV.consumer_release(cs_KV)
                                    cs_KV.advance()
                                    pipe_dP.producer_commit(ps_dP)
                                    ps_dP.advance()
                                else:
                                    for split in cutlass.range_constexpr(self.num_splits):
                                        pipe_KV.consumer_wait(cs_KV)
                                        if s_is_0:
                                            fa_sm100_utils.gemm_ptx_partial(
                                                tiled_mma_QK.op, self.tmem_offset_S0,
                                                tSrQ[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                                sQ[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                                zero_init=(split == 0), cta_group=self.cta_group_size,
                                            )
                                        else:
                                            fa_sm100_utils.gemm_ptx_partial(
                                                tiled_mma_QK.op, self.tmem_offset_S1,
                                                tSrQ[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                                sQ[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                                zero_init=(split == 0), cta_group=self.cta_group_size,
                                            )
                                        pipe_KV.consumer_release(cs_KV)
                                        cs_KV.advance()
                                    pipe_S.producer_commit(ps_S)
                                    ps_S.advance()

                                    pipe_dP.producer_acquire(ps_dP)
                                    dp_is_0 = ps_dP.index == 0
                                    for split in cutlass.range_constexpr(self.num_splits):
                                        pipe_KV.consumer_wait(cs_KV)
                                        if dp_is_0:
                                            fa_sm100_utils.gemm_ptx_partial(
                                                tiled_mma_QK.op, self.tmem_offset_dP0,
                                                tSrdO[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                                sdO[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                                zero_init=(split == 0), cta_group=self.cta_group_size,
                                            )
                                        else:
                                            fa_sm100_utils.gemm_ptx_partial(
                                                tiled_mma_QK.op, self.tmem_offset_dP1,
                                                tSrdO[None, None, None, split], tSrKV[None, None, None, cs_KV.index],
                                                sdO[None, None, None, split], sKV[None, None, None, cs_KV.index],
                                                zero_init=(split == 0), cta_group=self.cta_group_size,
                                            )
                                        pipe_KV.consumer_release(cs_KV)
                                        cs_KV.advance()
                                    pipe_dP.producer_commit(ps_dP)
                                    ps_dP.advance()

                                pipe_dS.consumer_wait(cs_dS)
                                for split in cutlass.range_constexpr(self.num_splits):
                                    tmem_dq = self.tmem_offset_dQ0 if const_expr(split == 0) else self.tmem_offset_dQ1
                                    pipe_KV.consumer_wait(cs_KV)
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_dSKt.op, tmem_dq,
                                        tDQrdS[None, None, None, cs_dS.index], tDQrKt[None, None, None, cs_KV.index],
                                        sdS[None, None, None, cs_dS.index], sKt[None, None, None, cs_KV.index],
                                        zero_init=is_first, cta_group=self.cta_group_size,
                                    )
                                    pipe_KV.consumer_release(cs_KV)
                                    cs_KV.advance()
                                pipe_dS.consumer_release(cs_dS)
                                cs_dS.advance()

                            # Epilogue: dQ += dS(last) @ Kt(last)
                            last_zero_init = num_n == 1
                            pipe_dS.consumer_wait(cs_dS)
                            for split in cutlass.range_constexpr(self.num_splits):
                                tmem_dq = self.tmem_offset_dQ0 if const_expr(split == 0) else self.tmem_offset_dQ1
                                pipe_KV.consumer_wait(cs_KV)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_dSKt.op, tmem_dq,
                                    tDQrdS[None, None, None, cs_dS.index], tDQrKt[None, None, None, cs_KV.index],
                                    sdS[None, None, None, cs_dS.index], sKt[None, None, None, cs_KV.index],
                                    zero_init=last_zero_init, cta_group=self.cta_group_size,
                                )
                                pipe_KV.consumer_release(cs_KV)
                                cs_KV.advance()
                            pipe_dS.consumer_release(cs_dS)
                            cs_dS.advance()

                            for _ in cutlass.range_constexpr(self.num_splits):
                                pipe_Q.consumer_release(cs_Q)
                                cs_Q.advance()
                                pipe_dO.consumer_release(cs_dO)
                                cs_dO.advance()

                        pipe_dQ.producer_commit(ps_dQ)
                        ps_dQ.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                if is_leader_cta:
                    pipe_S.producer_tail(ps_S)
                    pipe_dP.producer_tail(ps_dP)
                    pipe_dQ.producer_tail(ps_dQ)
                tmem.relinquish_alloc_permit()
                self.tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr)

            # ---- Compute + Epilogue warpgroup (warps 0..3) ----
            if warp_idx < 4:
                cute.arch.setmaxregister_increase(232)
                tidx = cute.arch.thread_idx()[0]
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)
                tStS0 = cute.make_tensor(tmem_ptr + self.tmem_offset_S0, tStS_fake.layout)
                tStS1 = cute.make_tensor(tmem_ptr + self.tmem_offset_S1, tStS_fake.layout)
                tStDP0 = cute.make_tensor(tmem_ptr + self.tmem_offset_dP0, tStS_fake.layout)
                tStDP1 = cute.make_tensor(tmem_ptr + self.tmem_offset_dP1, tStS_fake.layout)
                tDQ0 = cute.make_tensor(tmem_ptr + self.tmem_offset_dQ0, tDQ_fake.layout)
                tDQ1 = cute.make_tensor(tmem_ptr + self.tmem_offset_dQ1, tDQ_fake.layout)

                tS0Acc = tStS0[(None, None), 0, 0]
                tS1Acc = tStS1[(None, None), 0, 0]
                tDP0Acc = tStDP0[(None, None), 0, 0]
                tDP1Acc = tStDP1[(None, None), 0, 0]
                cS = cute.make_identity_tensor(self.mma_tiler_QK[:2])
                tScS = thr_mma_QK.partition_C(cS)[(None, None), 0, 0]

                tmem_load_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.dtype_acc
                )
                tmem_load_S = tcgen05.make_tmem_copy(tmem_load_atom, tS0Acc)
                thr_tmem_S = tmem_load_S.get_slice(tidx)
                tStS0_t2r = thr_tmem_S.partition_S(tS0Acc)
                tStS1_t2r = thr_tmem_S.partition_S(tS1Acc)
                tStDP0_t2r = thr_tmem_S.partition_S(tDP0Acc)
                tStDP1_t2r = thr_tmem_S.partition_S(tDP1Acc)
                tScS_t2r = thr_tmem_S.partition_D(tScS)
                tSrS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrDP = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrdS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_ab)

                smem_store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
                smem_store_dS = cute.make_tiled_copy_D(smem_store_atom, tmem_load_S)
                thr_store_dS = smem_store_dS.get_slice(tidx)
                sdS_mnp = cute.composition(
                    sdS, cute.make_ordered_layout((self.cta_tile_m, self.tile_n, self.num_stages_dS), order=(0, 1, 2))
                )
                sdS_view = thr_store_dS.partition_D(sdS_mnp)
                rdS_view = thr_store_dS.retile(tSrdS)

                tDQ0_acc = tDQ0[(None, None), 0, 0]
                tDQ1_acc = tDQ1[(None, None), 0, 0]
                cDQi = cute.make_identity_tensor(self.mma_tiler_dSKt[:2])
                tDQcDQ = thr_mma_dSKt.partition_C(cDQi)[(None, None), 0, 0]
                tmem_load_dQ = tcgen05.make_tmem_copy(tmem_load_atom, tDQ0_acc)
                thr_tmem_dQ = tmem_load_dQ.get_slice(tidx)
                tDQ0_t2r = thr_tmem_dQ.partition_S(tDQ0_acc)
                tDQ1_t2r = thr_tmem_dQ.partition_S(tDQ1_acc)
                tDQc_t2r = thr_tmem_dQ.partition_D(tDQcDQ)
                thr_r2g_dQ = tiled_copy_dQ_r2g.get_slice(tidx)
                tDQr_f32 = cute.make_rmem_tensor(tDQc_t2r.shape, self.dtype_acc)
                tDQr_r2g_f32 = thr_r2g_dQ.retile(tDQr_f32)
                tDQr_r2g = cute.make_rmem_tensor_like(tDQr_r2g_f32, self.dtype_ab)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_S = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_S)
                cs_dP = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dP)
                ps_dS = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dS)
                cs_dQ = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dQ)

                row_local = tidx % self.cta_tile_m
                ncol = const_expr(cute.size(tScS_t2r.shape))

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    if const_expr(not self.has_cu_seqlens_q):
                        hb_idx, raw_m_block, _, _ = work_tile.tile_idx
                        head_idx = hb_idx % num_head_dense
                        batch_idx = hb_idx // num_head_dense
                        cluster_m_block = (
                            num_m_blocks_dense - 1 - raw_m_block if const_expr(self.is_causal) else raw_m_block
                        )
                    else:
                        cluster_m_block, head_idx, batch_idx, _ = work_tile.tile_idx
                    cta_m_block = cluster_m_block * self.cta_group_size + cta_rank_in_cluster
                    seqlen = SeqlenInfoCls(batch_idx)
                    n_min, n_max = block_info.get_n_block_min_max(seqlen, cluster_m_block)
                    num_n = n_max - n_min
                    seqlen_q_packed = (
                        seqlen.seqlen_q * self.qhead_per_kvhead if const_expr(self.pack_gqa) else seqlen.seqlen_q
                    )

                    if const_expr(not seqlen.has_cu_seqlens_q):
                        mLSE_cur = mLSE[None, head_idx, batch_idx]
                        mdPsum_cur = mdPsum[None, head_idx, batch_idx]
                    else:
                        q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                        mLSE_cur = cute.domain_offset((q_off,), mLSE[None, head_idx])
                        mdPsum_cur = cute.domain_offset((q_off,), mdPsum[None, head_idx])
                    gLSE = cute.local_tile(mLSE_cur, (self.cta_tile_m,), (cta_m_block,))
                    gdPsum = cute.local_tile(mdPsum_cur, (self.cta_tile_m,), (cta_m_block,))
                    if tidx < self.cta_tile_m:
                        r_abs = cta_m_block * self.cta_tile_m + tidx
                        if r_abs < seqlen_q_packed:
                            sLSE[tidx] = gLSE[tidx] * Float32(_LOG2_E)
                            sdPsum[tidx] = gdPsum[tidx]
                        else:
                            sLSE[tidx] = Float32(0.0)
                            sdPsum[tidx] = Float32(0.0)
                    self.compute_barrier.arrive_and_wait()

                    lse_log2_row = sLSE[row_local]
                    dpsum_row = sdPsum[row_local]
                    row_packed_abs = cta_m_block * self.cta_tile_m + row_local
                    q_pos = row_packed_abs // self.qhead_per_kvhead if const_expr(self.pack_gqa) else row_packed_abs
                    row_valid = row_packed_abs < seqlen_q_packed and lse_log2_row > Float32(-1.0e30)
                    k_causal_limit = q_pos + 1 if const_expr(self.is_causal) else seqlen.seqlen_k
                    k_limit = min(seqlen.seqlen_k, k_causal_limit)

                    for nb_idx in cutlass.range(num_n, unroll=1):
                        nb = n_min + nb_idx
                        k_base = nb * self.tile_n

                        pipe_S.consumer_wait(cs_S)
                        if cs_S.index == 0:
                            cute.copy(thr_tmem_S, tStS0_t2r, tSrS)
                        else:
                            cute.copy(thr_tmem_S, tStS1_t2r, tSrS)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_S.consumer_release(cs_S)
                        cs_S.advance()

                        pipe_dP.consumer_wait(cs_dP)
                        if cs_dP.index == 0:
                            cute.copy(thr_tmem_S, tStDP0_t2r, tSrDP)
                        else:
                            cute.copy(thr_tmem_S, tStDP1_t2r, tSrDP)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_dP.consumer_release(cs_dP)
                        cs_dP.advance()

                        if row_valid and (k_base + self.tile_n <= k_limit):
                            for i in cutlass.range_constexpr(ncol):
                                p_val = cute.math.exp2(
                                    tSrS[i] * softmax_scale_log2 - lse_log2_row, fastmath=True
                                )
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - dpsum_row)
                        else:
                            for i in cutlass.range_constexpr(ncol):
                                k_pos = k_base + tScS_t2r[i][1]
                                valid = row_valid and (k_pos < k_limit)
                                s_val = tSrS[i] * softmax_scale_log2 - lse_log2_row
                                p_val = cute.math.exp2(s_val, fastmath=True) if valid else Float32(0.0)
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - dpsum_row)
                        tSrdS.store(tSrDP.load().to(self.dtype_ab))

                        pipe_dS.producer_acquire(ps_dS)
                        cute.copy(thr_store_dS, rdS_view, sdS_view[None, None, None, ps_dS.index])
                        cute.arch.fence_view_async_shared()
                        pipe_dS.producer_commit(ps_dS)
                        ps_dS.advance()

                    pipe_dQ.consumer_wait(cs_dQ)
                    mdQ_cur = seqlen.offset_batch_Q(mdQ, batch_idx, dim=3)[None, None, head_idx]
                    gdQ = cute.local_tile(mdQ_cur, (self.cta_tile_m, self.hdim // self.num_splits), (cta_m_block, None))
                    tgdQ = thr_r2g_dQ.partition_D(gdQ)
                    row_out_valid = row_packed_abs < seqlen_q_packed

                    for split in cutlass.range_constexpr(self.num_splits):
                        t_src = tDQ0_t2r if const_expr(split == 0) else tDQ1_t2r
                        if num_n > 0:
                            cute.copy(thr_tmem_dQ, t_src, tDQr_f32)
                        else:
                            tDQr_f32.fill(0.0)
                        tDQr_r2g.store(tDQr_r2g_f32.load().to(self.dtype_ab))
                        if row_out_valid:
                            cute.copy(thr_r2g_dQ, tDQr_r2g, tgdQ[None, None, None, split])

                    cute.arch.fence_view_async_tmem_load()
                    pipe_dQ.consumer_release(cs_dQ)
                    cs_dQ.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                pipe_dS.producer_tail(ps_dS)
                self.tmem_alloc_barrier.arrive()

            if warp_idx >= 6:
                cute.arch.setmaxregister_decrease(24)

    class _D512Gemma4BackwardDKDVSm100:
        """Software-pipelined, zero-wasted-FLOP 2CTA SM100/SM103 fused Gemma 4 D=512 dK_rope + dV kernel.

        Operates on the permuted [rope(128), nope(384)] layout:
          K_eff = [K_rope(128), V_nope(384)],  Q_eff = [Q_rope(128), Q_nope*w(384)],  V_perm = [V_rope(128), V_nope(384)]
          S^T = K_eff @ Q_eff^T (512),  dP^T = V_perm @ dO_perm^T (512)
          dV_q0[0:128] += P^T @ dO[0:128]
          dV_q1[128:256] += P^T @ dO[128:256] + dS^T @ Q_eff[128:256]
          dV_hi[256:512] += P^T @ dO[256:512] + dS^T @ Q_eff[256:512]
          dK_rope[0:128] += dS^T @ Q_eff[0:128]
        Total = 2,048 D-units (ZERO wasted FLOPs!).
        TMEM: dV_q0(64) + dV_q1(64) + dV_hi(128) + dK_rope(64) + S[0..1](128) + dP(64) = 512 / 512 cols!
        SMEM: sKeff(64K) + sV0(32K) + s32k(2*32K=64K) + s16k(16K) + sP(16K) + sdS(16K) + stats(2K) = 210 KB <= 227 KB!
        """

        ptxas_options = "--ptxas-options=-O2"

        def __init__(
            self,
            *,
            is_causal: bool = True,
            pack_gqa: bool = True,
            qhead_per_kvhead: int = 8,
            nheads_kv: int = 2,
            has_cu_seqlens_k: bool = False,
        ):
            self.is_causal = is_causal
            self.pack_gqa = pack_gqa and qhead_per_kvhead > 1
            self.qhead_per_kvhead = qhead_per_kvhead
            self.nheads_kv = nheads_kv
            self.hdim = 512
            self.hdim_rope = 128
            self.has_cu_seqlens_k = has_cu_seqlens_k

            self.cta_group = tcgen05.CtaGroup.TWO
            self.cta_group_size = 2
            self.cluster_shape_mn = (2, 1)
            self.cluster_shape_mnk = (2, 1, 1)

            self.cta_tile_n = _BWD_CTA_TILE
            self.cluster_tile_n = _BWD_CLUSTER_TILE
            self.tile_m = _BWD_TILE_K
            self.num_splits = 2
            assert not self.pack_gqa or self.tile_m % self.qhead_per_kvhead == 0

            self.TileScheduler = SingleTileVarlenScheduler if has_cu_seqlens_k else SingleTileScheduler
            self.scheduling_mode = SchedulingMode.STATIC

            self.num_compute_threads = 128
            self.load_warp_id = 4
            self.mma_warp_id = 5
            self.num_threads = 256

            self.mma_tiler_KQ = (self.cluster_tile_n, self.tile_m, 256)
            self.mma_tiler_hi = (self.cluster_tile_n, 256, self.tile_m)
            self.mma_tiler_q = (self.cluster_tile_n, 128, self.tile_m)

            self.num_stages_KV_stat = 3  # Keff0, Keff1 (= V1!), V0
            self.num_stages_32k = 2
            self.num_stages_16k = 2
            self.num_stages_S = 2
            self.num_stages_dP = 1
            self.num_stages_P = 1
            self.num_stages_dS = 1
            self.num_stages_dKV = 1

            self.dtype_acc = Float32
            self.tmem_alloc_cols = 512
            self.tmem_offset_dVq0 = 0
            self.tmem_offset_dVq1 = 64
            self.tmem_offset_dVhi = 128
            self.tmem_offset_dKr = 256
            self.tmem_offset_S0 = 320
            self.tmem_offset_S1 = 384
            self.tmem_offset_dP = 448

        def _get_shared_storage_cls(self):
            align = 128

            def smem_range(dtype, layout):
                return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], align]

            def mbar(n):
                return cute.struct.MemRange[Int64, 2 * n]

            sKV_stat_s = smem_range(self.dtype_ab, self.sKV_stat_layout_staged)
            s32k_s = smem_range(self.dtype_ab, self.s32k_layout_staged)
            s16k_s = smem_range(self.dtype_ab, self.s16k_layout_staged)
            sP_s = smem_range(self.dtype_ab, self.sP_layout_staged)
            sdS_s = smem_range(self.dtype_ab, self.sdS_layout_staged)
            sStats_s = cute.struct.MemRange[Float32, 2 * self.tile_m]

            mbar_KV_stat_s = mbar(self.num_stages_KV_stat)
            mbar_32k_s = mbar(self.num_stages_32k)
            mbar_16k_s = mbar(self.num_stages_16k)
            mbar_S_s = mbar(self.num_stages_S)
            mbar_dP_s = mbar(self.num_stages_dP)
            mbar_P_s = mbar(self.num_stages_P)
            mbar_dS_s = mbar(self.num_stages_dS)
            mbar_dKV_s = mbar(self.num_stages_dKV)

            @cute.struct
            class SharedStorage:
                mbar_KV_stat: mbar_KV_stat_s
                mbar_32k: mbar_32k_s
                mbar_16k: mbar_16k_s
                mbar_S: mbar_S_s
                mbar_dP: mbar_dP_s
                mbar_P: mbar_P_s
                mbar_dS: mbar_dS_s
                mbar_dKV: mbar_dKV_s
                tmem_dealloc_mbar: Int64
                tmem_holding_buf: Int32
                sLSE: sStats_s
                sdPsum: sStats_s
                sKV_stat: sKV_stat_s
                s32k: s32k_s
                s16k: s16k_s
                sP: sP_s
                sdS: sdS_s

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mQeff: cute.Tensor,  # (b, s_q, h, 512) or (total_q, h, 512)
            mKeff: cute.Tensor,  # (b, s_k, h_k, 512) or (total_k, h_k, 512)
            mV: cute.Tensor,  # (b, s_k, h_k, 512) or (total_k, h_k, 512)
            mdO: cute.Tensor,  # (b, s_q, h, 512) or (total_q, h, 512)
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdKr: cute.Tensor,  # (b, s_k, h_k, 128) or (total_k, h_k, 128)
            mdV: cute.Tensor,  # (b, s_k, h_k, 512) or (total_k, h_k, 512)
            softmax_scale: Float32,
            mCuSeqlensQ: Optional[cute.Tensor] = None,
            mCuSeqlensK: Optional[cute.Tensor] = None,
            stream: cuda.CUstream = None,
        ):
            self.dtype_ab = mV.element_type
            def new_stride(t):
                return (
                    *(cute.assume(s, divby=128 // t.element_type.width) for s in t.stride[:-1]),
                    t.stride[-1],
                )
            mQeff, mKeff, mV, mdO, mdKr, mdV = [
                cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=new_stride(t)))
                for t in (mQeff, mKeff, mV, mdO, mdKr, mdV)
            ]

            qo_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
            kv_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
            lse_perm = [1, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 1]
            t_perm = [1, 0, 2, 3] if const_expr(mCuSeqlensQ is None) else [1, 0, 2]

            mQeff, mdO = [cute.make_tensor(t.iterator, cute.select(t.layout, mode=qo_perm)) for t in (mQeff, mdO)]
            mKeff, mV, mdKr, mdV = [
                cute.make_tensor(t.iterator, cute.select(t.layout, mode=kv_perm)) for t in (mKeff, mV, mdKr, mdV)
            ]
            mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))
            mdPsum = cute.make_tensor(mdPsum.iterator, cute.select(mdPsum.layout, mode=lse_perm))

            if const_expr(self.pack_gqa):
                mQeff, mdO = [
                    pack_gqa_layout(t, self.qhead_per_kvhead, self.nheads_kv, head_idx=2) for t in (mQeff, mdO)
                ]
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)
                mdPsum = pack_gqa_layout(mdPsum, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)

            mQefft = cute.make_tensor(mQeff.iterator, cute.select(mQeff.layout, mode=t_perm))
            mdOt = cute.make_tensor(mdO.iterator, cute.select(mdO.layout, mode=t_perm))

            K_maj = cute.nvgpu.OperandMajorMode.K
            MN_maj = cute.nvgpu.OperandMajorMode.MN
            SMEM = tcgen05.OperandSource.SMEM

            tiled_mma_KQ = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, K_maj, self.dtype_acc, self.cta_group, self.mma_tiler_KQ[:2], SMEM
            )
            tiled_mma_hi = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, MN_maj, self.dtype_acc, self.cta_group, self.mma_tiler_hi[:2], SMEM
            )
            tiled_mma_q = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, MN_maj, self.dtype_acc, self.cta_group, self.mma_tiler_q[:2], SMEM
            )

            self.sKV_stat_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_KQ, mma_tiler_mnk=self.mma_tiler_KQ, a_dtype=self.dtype_ab, num_stages=self.num_stages_KV_stat
            )
            self.sKV_stat_layout = cute.select(self.sKV_stat_layout_staged, mode=[0, 1, 2])
            self.s32k_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_KQ, mma_tiler_mnk=self.mma_tiler_KQ, b_dtype=self.dtype_ab, num_stages=self.num_stages_32k
            )
            self.s32k_layout = cute.select(self.s32k_layout_staged, mode=[0, 1, 2])
            self.s32kt_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_hi, mma_tiler_mnk=self.mma_tiler_hi, b_dtype=self.dtype_ab, num_stages=self.num_stages_32k
            )
            self.s32kt_layout = cute.select(self.s32kt_layout_staged, mode=[0, 1, 2])
            self.s16k_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_q, mma_tiler_mnk=self.mma_tiler_q, b_dtype=self.dtype_ab, num_stages=self.num_stages_16k
            )
            self.s16k_layout = cute.select(self.s16k_layout_staged, mode=[0, 1, 2])
            self.sP_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_hi, mma_tiler_mnk=self.mma_tiler_hi, a_dtype=self.dtype_ab, num_stages=self.num_stages_P
            )
            self.sdS_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_hi, mma_tiler_mnk=self.mma_tiler_hi, a_dtype=self.dtype_ab, num_stages=self.num_stages_dS
            )

            self.tma_bytes_KV_stat = cute.size_in_bytes(self.dtype_ab, self.sKV_stat_layout) * self.cta_group_size
            self.tma_bytes_32k = cute.size_in_bytes(self.dtype_ab, self.s32k_layout) * self.cta_group_size
            self.tma_bytes_16k = cute.size_in_bytes(self.dtype_ab, self.s16k_layout) * self.cta_group_size

            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            cta_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk), (tiled_mma_KQ.thr_id.shape,)
            )
            cta_shape = cta_layout_vmnk.shape

            tma_atom_Keff, tma_tensor_Keff = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mKeff, self.sKV_stat_layout, self.mma_tiler_KQ, tiled_mma_KQ, cta_shape
            )
            tma_atom_V, tma_tensor_V = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mV, self.sKV_stat_layout, self.mma_tiler_KQ, tiled_mma_KQ, cta_shape
            )
            tma_atom_Qeff, tma_tensor_Qeff = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQeff, self.s32k_layout, self.mma_tiler_KQ, tiled_mma_KQ, cta_shape
            )
            tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mdO, self.s32k_layout, self.mma_tiler_KQ, tiled_mma_KQ, cta_shape
            )
            tma_atom_dOt_hi, tma_tensor_dOt_hi = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mdOt, self.s32kt_layout, self.mma_tiler_hi, tiled_mma_hi, cta_shape
            )
            tma_atom_Qefft_hi, tma_tensor_Qefft_hi = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQefft, self.s32kt_layout, self.mma_tiler_hi, tiled_mma_hi, cta_shape
            )
            tma_atom_dOt_q, tma_tensor_dOt_q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mdOt, self.s16k_layout, self.mma_tiler_q, tiled_mma_q, cta_shape
            )
            tma_atom_Qefft_q, tma_tensor_Qefft_q = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQefft, self.s16k_layout, self.mma_tiler_q, tiled_mma_q, cta_shape
            )

            atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
            thr_layout_r2g = cute.make_layout((64, 2), stride=(1, 64))
            tiled_copy_hi_r2g = cute.make_tiled_copy_tv(
                atom=atom_r2g, thr_layout=thr_layout_r2g, val_layout=cute.make_layout((1, 128))
            )
            tiled_copy_q_r2g = cute.make_tiled_copy_tv(
                atom=atom_r2g, thr_layout=thr_layout_r2g, val_layout=cute.make_layout((1, 64))
            )

            SharedStorage = self._get_shared_storage_cls()

            batch_for_sched = (
                cute.size(mV.shape[3]) if const_expr(mCuSeqlensK is None) else cute.size(mCuSeqlensK.shape[0] - 1)
            )
            num_head_sched = cute.size(mV.shape[2])
            num_n_blocks = cute.ceil_div(cute.size(mV.shape[0]), self.cluster_tile_n)
            tile_sched_args = TileSchedulerArguments(
                num_block=num_n_blocks,
                num_head=num_head_sched,
                num_batch=batch_for_sched,
                num_splits=1,
                seqlen_k=cute.size(mQeff.shape[0]),
                headdim=self.hdim,
                headdim_v=self.hdim,
                total_q=(
                    cute.size(mV.shape[0])
                    if const_expr(mCuSeqlensK is not None)
                    else cute.size(mV.shape[0]) * cute.size(mV.shape[3])
                ),
                tile_shape_mn=(self.cta_tile_n, self.tile_m),
                mCuSeqlensQ=mCuSeqlensK,
                mSeqUsedQ=None,
                qhead_per_kvhead_packgqa=1,
                element_size=self.dtype_ab.width // 8,
                is_persistent=False,
                lpt=False,
                is_split_kv=False,
                cluster_shape_mn=self.cluster_shape_mn,
                use_cluster_idx=True,
            )
            tile_sched_params = self.TileScheduler.to_underlying_arguments(
                tile_sched_args, scheduling_mode=self.scheduling_mode
            )
            if const_expr(mCuSeqlensK is None):
                # Global LPT grid: x scans all (head_kv, batch), y scans n_block ascending (longest first for causal!)
                grid_dim = (self.cta_group_size * num_head_sched * batch_for_sched, num_n_blocks, Int32(1))
            else:
                grid_dim = self.TileScheduler.get_grid_shape(tile_sched_params)

            self.compute_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_compute_threads)
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_compute_threads + 32)

            self.kernel(
                tma_tensor_Qeff,
                tma_tensor_Qefft_hi,
                tma_tensor_Qefft_q,
                tma_tensor_Keff,
                tma_tensor_V,
                tma_tensor_dO,
                tma_tensor_dOt_hi,
                tma_tensor_dOt_q,
                mLSE,
                mdPsum,
                mdKr,
                mdV,
                mCuSeqlensQ,
                mCuSeqlensK,
                tma_atom_Qeff,
                tma_atom_Qefft_hi,
                tma_atom_Qefft_q,
                tma_atom_Keff,
                tma_atom_V,
                tma_atom_dO,
                tma_atom_dOt_hi,
                tma_atom_dOt_q,
                tiled_mma_KQ,
                tiled_mma_hi,
                tiled_mma_q,
                tiled_copy_hi_r2g,
                tiled_copy_q_r2g,
                self.sKV_stat_layout_staged,
                self.s32k_layout_staged,
                self.s32kt_layout_staged,
                self.s16k_layout_staged,
                self.sP_layout_staged,
                self.sdS_layout_staged,
                cta_layout_vmnk,
                tile_sched_params,
                SharedStorage,
                softmax_scale,
                Float32(softmax_scale * _LOG2_E),
                Int32(num_head_sched),
            ).launch(
                grid=grid_dim,
                block=[self.num_threads, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mQeff: cute.Tensor,
            mQefft_hi: cute.Tensor,
            mQefft_q: cute.Tensor,
            mKeff: cute.Tensor,
            mV: cute.Tensor,
            mdO: cute.Tensor,
            mdOt_hi: cute.Tensor,
            mdOt_q: cute.Tensor,
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdKr: cute.Tensor,
            mdV: cute.Tensor,
            mCuSeqlensQ: Optional[cute.Tensor],
            mCuSeqlensK: Optional[cute.Tensor],
            tma_atom_Qeff: cute.CopyAtom,
            tma_atom_Qefft_hi: cute.CopyAtom,
            tma_atom_Qefft_q: cute.CopyAtom,
            tma_atom_Keff: cute.CopyAtom,
            tma_atom_V: cute.CopyAtom,
            tma_atom_dO: cute.CopyAtom,
            tma_atom_dOt_hi: cute.CopyAtom,
            tma_atom_dOt_q: cute.CopyAtom,
            tiled_mma_KQ: cute.TiledMma,
            tiled_mma_hi: cute.TiledMma,
            tiled_mma_q: cute.TiledMma,
            tiled_copy_hi_r2g: cute.TiledCopy,
            tiled_copy_q_r2g: cute.TiledCopy,
            sKV_stat_layout_staged: cute.ComposedLayout,
            s32k_layout_staged: cute.ComposedLayout,
            s32kt_layout_staged: cute.ComposedLayout,
            s16k_layout_staged: cute.ComposedLayout,
            sP_layout_staged: cute.ComposedLayout,
            sdS_layout_staged: cute.ComposedLayout,
            cta_layout_vmnk: cute.Layout,
            tile_sched_params,
            SharedStorage: cutlass.Constexpr,
            softmax_scale: Float32,
            softmax_scale_log2: Float32,
            num_head_dense: Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank_in_cluster == 0
            mma_tile_coord_v = cta_rank_in_cluster % cute.size(tiled_mma_KQ.thr_id.shape)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tmem = cutlass.utils.TmemAllocator(
                storage.tmem_holding_buf,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
            )

            if warp_idx == self.load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_Keff)
                cpasync.prefetch_descriptor(tma_atom_V)
                cpasync.prefetch_descriptor(tma_atom_Qeff)
                cpasync.prefetch_descriptor(tma_atom_dO)
                cpasync.prefetch_descriptor(tma_atom_dOt_hi)
                cpasync.prefetch_descriptor(tma_atom_Qefft_hi)
                cpasync.prefetch_descriptor(tma_atom_dOt_q)
                cpasync.prefetch_descriptor(tma_atom_Qefft_q)

            tma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            mma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            comp_cluster = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_compute_threads * self.cta_group_size
            )

            def mk_pipe(cls, ptr, n, prod, cons, tx=None):
                return cls.create(
                    barrier_storage=ptr.data_ptr(),
                    num_stages=n,
                    producer_group=prod,
                    consumer_group=cons,
                    defer_sync=True,
                    cta_layout_vmnk=cta_layout_vmnk,
                    **({"tx_count": tx} if tx is not None else {}),
                )

            TmaUmma = pipeline.PipelineTmaUmma
            UmmaAsync = pipeline.PipelineUmmaAsync
            AsyncUmma = pipeline.PipelineAsyncUmma

            pipe_KV_stat = mk_pipe(
                TmaUmma, storage.mbar_KV_stat, self.num_stages_KV_stat, tma_grp, mma_grp, self.tma_bytes_KV_stat
            )
            pipe_32k = mk_pipe(TmaUmma, storage.mbar_32k, self.num_stages_32k, tma_grp, mma_grp, self.tma_bytes_32k)
            pipe_16k = mk_pipe(TmaUmma, storage.mbar_16k, self.num_stages_16k, tma_grp, mma_grp, self.tma_bytes_16k)
            pipe_S = mk_pipe(UmmaAsync, storage.mbar_S, self.num_stages_S, mma_grp, comp_cluster)
            pipe_dP = mk_pipe(UmmaAsync, storage.mbar_dP, self.num_stages_dP, mma_grp, comp_cluster)
            pipe_P = mk_pipe(AsyncUmma, storage.mbar_P, self.num_stages_P, comp_cluster, mma_grp)
            pipe_dS = mk_pipe(AsyncUmma, storage.mbar_dS, self.num_stages_dS, comp_cluster, mma_grp)
            pipe_dKV = mk_pipe(UmmaAsync, storage.mbar_dKV, self.num_stages_dKV, mma_grp, comp_cluster)

            pipeline.pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

            sKV_stat = storage.sKV_stat.get_tensor(sKV_stat_layout_staged.outer, swizzle=sKV_stat_layout_staged.inner)
            s32k = storage.s32k.get_tensor(s32k_layout_staged.outer, swizzle=s32k_layout_staged.inner)
            s32kt = storage.s32k.get_tensor(s32kt_layout_staged.outer, swizzle=s32kt_layout_staged.inner)
            s16k = storage.s16k.get_tensor(s16k_layout_staged.outer, swizzle=s16k_layout_staged.inner)
            sP = storage.sP.get_tensor(sP_layout_staged.outer, swizzle=sP_layout_staged.inner)
            sdS = storage.sdS.get_tensor(sdS_layout_staged.outer, swizzle=sdS_layout_staged.inner)
            sLSE = storage.sLSE.get_tensor(cute.make_layout((self.tile_m, 2)))
            sdPsum = storage.sdPsum.get_tensor(cute.make_layout((self.tile_m, 2)))

            thr_mma_KQ = tiled_mma_KQ.get_slice(mma_tile_coord_v)
            thr_mma_hi = tiled_mma_hi.get_slice(mma_tile_coord_v)
            thr_mma_q = tiled_mma_q.get_slice(mma_tile_coord_v)

            acc_shape_S = thr_mma_KQ.partition_shape_C(self.mma_tiler_KQ[:2])
            tStS_fake = thr_mma_KQ.make_fragment_C(acc_shape_S)
            tDVhi_fake = thr_mma_hi.make_fragment_C(thr_mma_hi.partition_shape_C(self.mma_tiler_hi[:2]))
            tDVq_fake = thr_mma_q.make_fragment_C(thr_mma_q.partition_shape_C(self.mma_tiler_q[:2]))

            SeqlenInfoCls = partial(
                SeqlenInfoQK.create,
                seqlen_q_static=mQeff.shape[0] if const_expr(not self.pack_gqa) else mQeff.shape[0][1],
                seqlen_k_static=mV.shape[0],
                tile_m=self.cta_tile_n,
                tile_n=self.tile_m,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mSeqUsedQ=None,
                mSeqUsedK=None,
            )
            tile_scheduler = self.TileScheduler.create(tile_sched_params)
            assert isinstance(tile_scheduler, TileSchedulerProtocol)

            pipeline.pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

            pack_factor = self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1

            # ---- Load warp ----
            if warp_idx == self.load_warp_id:
                cute.arch.setmaxregister_decrease(64)
                Producer = pipeline.PipelineUserType.Producer
                st_stat = pipeline.make_pipeline_state(Producer, stages=self.num_stages_KV_stat)
                st_32k = pipeline.make_pipeline_state(Producer, stages=self.num_stages_32k)
                st_16k = pipeline.make_pipeline_state(Producer, stages=self.num_stages_16k)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    if const_expr(not self.has_cu_seqlens_k):
                        hb_idx, cluster_n_block, _, _ = work_tile.tile_idx
                        head_idx_kv = hb_idx % num_head_dense
                        batch_idx = hb_idx // num_head_dense
                    else:
                        cluster_n_block, head_idx_kv, batch_idx, _ = work_tile.tile_idx
                    seqlen = SeqlenInfoCls(batch_idx)
                    seqlen_q_packed = seqlen.seqlen_q * pack_factor
                    m_max = cute.ceil_div(seqlen_q_packed, self.tile_m)
                    k_start = cluster_n_block * self.cluster_tile_n
                    m_min = (k_start * pack_factor) // self.tile_m if const_expr(self.is_causal) else Int32(0)
                    num_m = m_max - m_min if m_max > m_min else Int32(0)

                    if num_m > 0:
                        # Stationary: Keff[0:256] -> stage 0, Keff[256:512] (=V[256:512]) -> stage 1, V[0:256] -> stage 2
                        mKeff_cur = seqlen.offset_batch_K(mKeff, batch_idx, dim=3)[None, None, head_idx_kv]
                        gKeff = cute.local_tile(mKeff_cur, (self.mma_tiler_KQ[0], self.mma_tiler_KQ[2]), (cluster_n_block, None))
                        tKsK, tKgK = cpasync.tma_partition(
                            tma_atom_Keff, 0, cute.make_layout(1),
                            cute.group_modes(sKV_stat, 0, 3), cute.group_modes(thr_mma_KQ.partition_A(gKeff), 0, 3),
                        )
                        for split in cutlass.range_constexpr(2):
                            pipe_KV_stat.producer_acquire(st_stat)
                            cute.copy(tma_atom_Keff, tKgK[None, split], tKsK[None, st_stat.index], tma_bar_ptr=pipe_KV_stat.producer_get_barrier(st_stat))
                            st_stat.advance()

                        mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx_kv]
                        gV0 = cute.local_tile(mV_cur, (self.mma_tiler_KQ[0], self.mma_tiler_KQ[2]), (cluster_n_block, 0))
                        tVsV, tVgV = cpasync.tma_partition(
                            tma_atom_V, 0, cute.make_layout(1),
                            cute.group_modes(sKV_stat, 0, 3), cute.group_modes(thr_mma_KQ.partition_A(gV0), 0, 3),
                        )
                        pipe_KV_stat.producer_acquire(st_stat)
                        cute.copy(tma_atom_V, tVgV, tVsV[None, st_stat.index], tma_bar_ptr=pipe_KV_stat.producer_get_barrier(st_stat))
                        st_stat.advance()

                        # Streaming Q_eff, dO (K-major 256)
                        mQeff_cur = seqlen.offset_batch_Q(mQeff, batch_idx, dim=3)[None, None, head_idx_kv]
                        gQeff = cute.local_tile(mQeff_cur, (self.mma_tiler_KQ[1], self.mma_tiler_KQ[2]), (None, None))
                        gQeff = cute.make_tensor(gQeff.iterator, cute.select(gQeff.layout, mode=[0, 1, 3, 2]))
                        tQsQ, tQgQ = cpasync.tma_partition(
                            tma_atom_Qeff, 0, cute.make_layout(1),
                            cute.group_modes(s32k, 0, 3), cute.group_modes(thr_mma_KQ.partition_B(gQeff), 0, 3),
                        )
                        mdO_cur = seqlen.offset_batch_Q(mdO, batch_idx, dim=3)[None, None, head_idx_kv]
                        gdO = cute.local_tile(mdO_cur, (self.mma_tiler_KQ[1], self.mma_tiler_KQ[2]), (None, None))
                        gdO = cute.make_tensor(gdO.iterator, cute.select(gdO.layout, mode=[0, 1, 3, 2]))
                        tdOsdO, tdOgdO = cpasync.tma_partition(
                            tma_atom_dO, 0, cute.make_layout(1),
                            cute.group_modes(s32k, 0, 3), cute.group_modes(thr_mma_KQ.partition_B(gdO), 0, 3),
                        )

                        # Streaming MN-major views: hi (256 split 1) & q (128 splits 0, 1)
                        if const_expr(not seqlen.has_cu_seqlens_q):
                            mdOt_hi_cur = mdOt_hi[None, None, head_idx_kv, batch_idx]
                            mQefft_hi_cur = mQefft_hi[None, None, head_idx_kv, batch_idx]
                            mdOt_q_cur = mdOt_q[None, None, head_idx_kv, batch_idx]
                            mQefft_q_cur = mQefft_q[None, None, head_idx_kv, batch_idx]
                        else:
                            q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                            mdOt_hi_cur = cute.domain_offset((0, q_off), mdOt_hi[None, None, head_idx_kv])
                            mQefft_hi_cur = cute.domain_offset((0, q_off), mQefft_hi[None, None, head_idx_kv])
                            mdOt_q_cur = cute.domain_offset((0, q_off), mdOt_q[None, None, head_idx_kv])
                            mQefft_q_cur = cute.domain_offset((0, q_off), mQefft_q[None, None, head_idx_kv])

                        gdOt_hi = cute.local_tile(mdOt_hi_cur, (self.mma_tiler_hi[1], self.mma_tiler_hi[2]), (1, None))
                        tdOhi_s, tdOhi_g = cpasync.tma_partition(
                            tma_atom_dOt_hi, 0, cute.make_layout(1),
                            cute.group_modes(s32kt, 0, 3), cute.group_modes(thr_mma_hi.partition_B(gdOt_hi), 0, 3),
                        )
                        gQhi = cute.local_tile(mQefft_hi_cur, (self.mma_tiler_hi[1], self.mma_tiler_hi[2]), (1, None))
                        tQhi_s, tQhi_g = cpasync.tma_partition(
                            tma_atom_Qefft_hi, 0, cute.make_layout(1),
                            cute.group_modes(s32kt, 0, 3), cute.group_modes(thr_mma_hi.partition_B(gQhi), 0, 3),
                        )
                        gdOt_q = cute.local_tile(mdOt_q_cur, (self.mma_tiler_q[1], self.mma_tiler_q[2]), (None, None))
                        tdOq_s, tdOq_g = cpasync.tma_partition(
                            tma_atom_dOt_q, 0, cute.make_layout(1),
                            cute.group_modes(s16k, 0, 3), cute.group_modes(thr_mma_q.partition_B(gdOt_q), 0, 3),
                        )
                        gQq = cute.local_tile(mQefft_q_cur, (self.mma_tiler_q[1], self.mma_tiler_q[2]), (None, None))
                        tQq_s, tQq_g = cpasync.tma_partition(
                            tma_atom_Qefft_q, 0, cute.make_layout(1),
                            cute.group_modes(s16k, 0, 3), cute.group_modes(thr_mma_q.partition_B(gQq), 0, 3),
                        )

                        # Descending m traversal (m_max - 1 down to m_min) keeps concurrent causal KV clusters
                        # in L2 lockstep on streaming Q_eff and dO tiles (eliminating L2 thrashing).
                        m_first = m_max - 1
                        # Prologue: Q_eff(m_first), dO(m_first)
                        for split in cutlass.range_constexpr(2):
                            pipe_32k.producer_acquire(st_32k)
                            cute.copy(tma_atom_Qeff, tQgQ[None, split, m_first], tQsQ[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                            st_32k.advance()
                        for split in cutlass.range_constexpr(2):
                            pipe_32k.producer_acquire(st_32k)
                            cute.copy(tma_atom_dO, tdOgdO[None, split, m_first], tdOsdO[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                            st_32k.advance()

                        # Mainloop: Q_eff(mb-1), dO(mb-1) ahead of dOt(mb), Q_efft(mb)
                        for mb_idx in cutlass.range(num_m - 1, unroll=1):
                            mb = m_first - mb_idx
                            mb_next = mb - 1
                            for split in cutlass.range_constexpr(2):
                                pipe_32k.producer_acquire(st_32k)
                                cute.copy(tma_atom_Qeff, tQgQ[None, split, mb_next], tQsQ[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                                st_32k.advance()
                            for split in cutlass.range_constexpr(2):
                                pipe_32k.producer_acquire(st_32k)
                                cute.copy(tma_atom_dO, tdOgdO[None, split, mb_next], tdOsdO[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                                st_32k.advance()
                            # dOt(mb): q0, q1 (16k) + hi (32k)
                            for q_s in cutlass.range_constexpr(2):
                                pipe_16k.producer_acquire(st_16k)
                                cute.copy(tma_atom_dOt_q, tdOq_g[None, q_s, mb], tdOq_s[None, st_16k.index], tma_bar_ptr=pipe_16k.producer_get_barrier(st_16k))
                                st_16k.advance()
                            pipe_32k.producer_acquire(st_32k)
                            cute.copy(tma_atom_dOt_hi, tdOhi_g[None, mb], tdOhi_s[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                            st_32k.advance()
                            # Q_efft(mb): q0 (rope), q1 (nope_lo) (16k) + hi (32k)
                            for q_s in cutlass.range_constexpr(2):
                                pipe_16k.producer_acquire(st_16k)
                                cute.copy(tma_atom_Qefft_q, tQq_g[None, q_s, mb], tQq_s[None, st_16k.index], tma_bar_ptr=pipe_16k.producer_get_barrier(st_16k))
                                st_16k.advance()
                            pipe_32k.producer_acquire(st_32k)
                            cute.copy(tma_atom_Qefft_hi, tQhi_g[None, mb], tQhi_s[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                            st_32k.advance()

                        # Epilogue: dOt(last), Q_efft(last)
                        mb_last = m_min
                        for q_s in cutlass.range_constexpr(2):
                            pipe_16k.producer_acquire(st_16k)
                            cute.copy(tma_atom_dOt_q, tdOq_g[None, q_s, mb_last], tdOq_s[None, st_16k.index], tma_bar_ptr=pipe_16k.producer_get_barrier(st_16k))
                            st_16k.advance()
                        pipe_32k.producer_acquire(st_32k)
                        cute.copy(tma_atom_dOt_hi, tdOhi_g[None, mb_last], tdOhi_s[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                        st_32k.advance()
                        for q_s in cutlass.range_constexpr(2):
                            pipe_16k.producer_acquire(st_16k)
                            cute.copy(tma_atom_Qefft_q, tQq_g[None, q_s, mb_last], tQq_s[None, st_16k.index], tma_bar_ptr=pipe_16k.producer_get_barrier(st_16k))
                            st_16k.advance()
                        pipe_32k.producer_acquire(st_32k)
                        cute.copy(tma_atom_Qefft_hi, tQhi_g[None, mb_last], tQhi_s[None, st_32k.index], tma_bar_ptr=pipe_32k.producer_get_barrier(st_32k))
                        st_32k.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                pipe_KV_stat.producer_tail(st_stat)
                pipe_32k.producer_tail(st_32k)
                pipe_16k.producer_tail(st_16k)

            # ---- MMA warp ----
            if warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(64)
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)

                tSrKV = tiled_mma_KQ.make_fragment_A(sKV_stat)
                tSr32k = tiled_mma_KQ.make_fragment_B(s32k)
                tDVrP_hi = tiled_mma_hi.make_fragment_A(sP)
                tDVrdS_hi = tiled_mma_hi.make_fragment_A(sdS)
                tDVr32kt = tiled_mma_hi.make_fragment_B(s32kt)
                tDVrP_q = tiled_mma_q.make_fragment_A(sP)
                tDVrdS_q = tiled_mma_q.make_fragment_A(sdS)
                tDVr16k = tiled_mma_q.make_fragment_B(s16k)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_stat = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_KV_stat)
                cs_32k = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_32k)
                cs_16k = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_16k)
                ps_S = pipeline.make_pipeline_state(Producer, stages=self.num_stages_S)
                ps_dP = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dP)
                cs_P = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_P)
                cs_dS = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dS)
                ps_dKV = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dKV)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    if const_expr(not self.has_cu_seqlens_k):
                        hb_idx, cluster_n_block, _, _ = work_tile.tile_idx
                        head_idx_kv = hb_idx % num_head_dense
                        batch_idx = hb_idx // num_head_dense
                    else:
                        cluster_n_block, head_idx_kv, batch_idx, _ = work_tile.tile_idx
                    seqlen = SeqlenInfoCls(batch_idx)
                    seqlen_q_packed = seqlen.seqlen_q * pack_factor
                    m_max = cute.ceil_div(seqlen_q_packed, self.tile_m)
                    k_start = cluster_n_block * self.cluster_tile_n
                    m_min = (k_start * pack_factor) // self.tile_m if const_expr(self.is_causal) else Int32(0)
                    num_m = m_max - m_min if m_max > m_min else Int32(0)

                    if is_leader_cta:
                        pipe_dKV.producer_acquire(ps_dKV)
                        if num_m > 0:
                            w_st = cs_stat.clone()
                            for _ in cutlass.range_constexpr(self.num_stages_KV_stat):
                                pipe_KV_stat.consumer_wait(w_st)
                                w_st.advance()

                            # Prologue: S(m_min), dP(m_min)
                            pipe_S.producer_acquire(ps_S)
                            s_is_0 = ps_S.index == 0
                            for split in cutlass.range_constexpr(2):
                                pipe_32k.consumer_wait(cs_32k)
                                if s_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_KQ.op, self.tmem_offset_S0,
                                        tSrKV[None, None, None, split], tSr32k[None, None, None, cs_32k.index],
                                        sKV_stat[None, None, None, split], s32k[None, None, None, cs_32k.index],
                                        zero_init=(split == 0), cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_KQ.op, self.tmem_offset_S1,
                                        tSrKV[None, None, None, split], tSr32k[None, None, None, cs_32k.index],
                                        sKV_stat[None, None, None, split], s32k[None, None, None, cs_32k.index],
                                        zero_init=(split == 0), cta_group=self.cta_group_size,
                                    )
                                pipe_32k.consumer_release(cs_32k)
                                cs_32k.advance()
                            pipe_S.producer_commit(ps_S)
                            ps_S.advance()

                            # dP = V0 @ dO0^T + V1(=Keff1) @ dO1^T (V0 is stage 2, V1 is stage 1)
                            pipe_dP.producer_acquire(ps_dP)
                            pipe_32k.consumer_wait(cs_32k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_KQ.op, self.tmem_offset_dP,
                                tSrKV[None, None, None, 2], tSr32k[None, None, None, cs_32k.index],
                                sKV_stat[None, None, None, 2], s32k[None, None, None, cs_32k.index],
                                zero_init=True, cta_group=self.cta_group_size,
                            )
                            pipe_32k.consumer_release(cs_32k)
                            cs_32k.advance()
                            pipe_32k.consumer_wait(cs_32k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_KQ.op, self.tmem_offset_dP,
                                tSrKV[None, None, None, 1], tSr32k[None, None, None, cs_32k.index],
                                sKV_stat[None, None, None, 1], s32k[None, None, None, cs_32k.index],
                                zero_init=False, cta_group=self.cta_group_size,
                            )
                            pipe_32k.consumer_release(cs_32k)
                            cs_32k.advance()
                            pipe_dP.producer_commit(ps_dP)
                            ps_dP.advance()

                            # Mainloop: S(t+1), dP(t+1) overlap Compute(t), then dV & dK_rope for t
                            for mb_idx in cutlass.range(num_m - 1, unroll=1):
                                is_first = mb_idx == 0

                                pipe_S.producer_acquire(ps_S)
                                s_is_0 = ps_S.index == 0
                                for split in cutlass.range_constexpr(2):
                                    pipe_32k.consumer_wait(cs_32k)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_KQ.op, self.tmem_offset_S0,
                                            tSrKV[None, None, None, split], tSr32k[None, None, None, cs_32k.index],
                                            sKV_stat[None, None, None, split], s32k[None, None, None, cs_32k.index],
                                            zero_init=(split == 0), cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_KQ.op, self.tmem_offset_S1,
                                            tSrKV[None, None, None, split], tSr32k[None, None, None, cs_32k.index],
                                            sKV_stat[None, None, None, split], s32k[None, None, None, cs_32k.index],
                                            zero_init=(split == 0), cta_group=self.cta_group_size,
                                        )
                                    pipe_32k.consumer_release(cs_32k)
                                    cs_32k.advance()
                                pipe_S.producer_commit(ps_S)
                                ps_S.advance()

                                pipe_dP.producer_acquire(ps_dP)
                                pipe_32k.consumer_wait(cs_32k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_KQ.op, self.tmem_offset_dP,
                                    tSrKV[None, None, None, 2], tSr32k[None, None, None, cs_32k.index],
                                    sKV_stat[None, None, None, 2], s32k[None, None, None, cs_32k.index],
                                    zero_init=True, cta_group=self.cta_group_size,
                                )
                                pipe_32k.consumer_release(cs_32k)
                                cs_32k.advance()
                                pipe_32k.consumer_wait(cs_32k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_KQ.op, self.tmem_offset_dP,
                                    tSrKV[None, None, None, 1], tSr32k[None, None, None, cs_32k.index],
                                    sKV_stat[None, None, None, 1], s32k[None, None, None, cs_32k.index],
                                    zero_init=False, cta_group=self.cta_group_size,
                                )
                                pipe_32k.consumer_release(cs_32k)
                                cs_32k.advance()
                                pipe_dP.producer_commit(ps_dP)
                                ps_dP.advance()

                                # Accumulate dV from P^T @ dOt(t)
                                pipe_P.consumer_wait(cs_P)
                                pipe_16k.consumer_wait(cs_16k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_q.op, self.tmem_offset_dVq0,
                                    tDVrP_q[None, None, None, cs_P.index], tDVr16k[None, None, None, cs_16k.index],
                                    sP[None, None, None, cs_P.index], s16k[None, None, None, cs_16k.index],
                                    zero_init=is_first, cta_group=self.cta_group_size,
                                )
                                pipe_16k.consumer_release(cs_16k)
                                cs_16k.advance()
                                pipe_16k.consumer_wait(cs_16k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_q.op, self.tmem_offset_dVq1,
                                    tDVrP_q[None, None, None, cs_P.index], tDVr16k[None, None, None, cs_16k.index],
                                    sP[None, None, None, cs_P.index], s16k[None, None, None, cs_16k.index],
                                    zero_init=is_first, cta_group=self.cta_group_size,
                                )
                                pipe_16k.consumer_release(cs_16k)
                                cs_16k.advance()
                                pipe_32k.consumer_wait(cs_32k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_hi.op, self.tmem_offset_dVhi,
                                    tDVrP_hi[None, None, None, cs_P.index], tDVr32kt[None, None, None, cs_32k.index],
                                    sP[None, None, None, cs_P.index], s32kt[None, None, None, cs_32k.index],
                                    zero_init=is_first, cta_group=self.cta_group_size,
                                )
                                pipe_32k.consumer_release(cs_32k)
                                cs_32k.advance()
                                pipe_P.consumer_release(cs_P)
                                cs_P.advance()

                                # dK_rope += dS^T @ Q_efft[0:128], dV_nope += dS^T @ Q_efft[128:512]
                                pipe_dS.consumer_wait(cs_dS)
                                pipe_16k.consumer_wait(cs_16k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_q.op, self.tmem_offset_dKr,
                                    tDVrdS_q[None, None, None, cs_dS.index], tDVr16k[None, None, None, cs_16k.index],
                                    sdS[None, None, None, cs_dS.index], s16k[None, None, None, cs_16k.index],
                                    zero_init=is_first, cta_group=self.cta_group_size,
                                )
                                pipe_16k.consumer_release(cs_16k)
                                cs_16k.advance()
                                pipe_16k.consumer_wait(cs_16k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_q.op, self.tmem_offset_dVq1,
                                    tDVrdS_q[None, None, None, cs_dS.index], tDVr16k[None, None, None, cs_16k.index],
                                    sdS[None, None, None, cs_dS.index], s16k[None, None, None, cs_16k.index],
                                    zero_init=False, cta_group=self.cta_group_size,
                                )
                                pipe_16k.consumer_release(cs_16k)
                                cs_16k.advance()
                                pipe_32k.consumer_wait(cs_32k)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_hi.op, self.tmem_offset_dVhi,
                                    tDVrdS_hi[None, None, None, cs_dS.index], tDVr32kt[None, None, None, cs_32k.index],
                                    sdS[None, None, None, cs_dS.index], s32kt[None, None, None, cs_32k.index],
                                    zero_init=False, cta_group=self.cta_group_size,
                                )
                                pipe_32k.consumer_release(cs_32k)
                                cs_32k.advance()
                                pipe_dS.consumer_release(cs_dS)
                                cs_dS.advance()

                            # Epilogue: last m_block
                            last_zero_init = num_m == 1
                            pipe_P.consumer_wait(cs_P)
                            pipe_16k.consumer_wait(cs_16k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_q.op, self.tmem_offset_dVq0,
                                tDVrP_q[None, None, None, cs_P.index], tDVr16k[None, None, None, cs_16k.index],
                                sP[None, None, None, cs_P.index], s16k[None, None, None, cs_16k.index],
                                zero_init=last_zero_init, cta_group=self.cta_group_size,
                            )
                            pipe_16k.consumer_release(cs_16k)
                            cs_16k.advance()
                            pipe_16k.consumer_wait(cs_16k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_q.op, self.tmem_offset_dVq1,
                                tDVrP_q[None, None, None, cs_P.index], tDVr16k[None, None, None, cs_16k.index],
                                sP[None, None, None, cs_P.index], s16k[None, None, None, cs_16k.index],
                                zero_init=last_zero_init, cta_group=self.cta_group_size,
                            )
                            pipe_16k.consumer_release(cs_16k)
                            cs_16k.advance()
                            pipe_32k.consumer_wait(cs_32k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_hi.op, self.tmem_offset_dVhi,
                                tDVrP_hi[None, None, None, cs_P.index], tDVr32kt[None, None, None, cs_32k.index],
                                sP[None, None, None, cs_P.index], s32kt[None, None, None, cs_32k.index],
                                zero_init=last_zero_init, cta_group=self.cta_group_size,
                            )
                            pipe_32k.consumer_release(cs_32k)
                            cs_32k.advance()
                            pipe_P.consumer_release(cs_P)
                            cs_P.advance()

                            pipe_dS.consumer_wait(cs_dS)
                            pipe_16k.consumer_wait(cs_16k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_q.op, self.tmem_offset_dKr,
                                tDVrdS_q[None, None, None, cs_dS.index], tDVr16k[None, None, None, cs_16k.index],
                                sdS[None, None, None, cs_dS.index], s16k[None, None, None, cs_16k.index],
                                zero_init=last_zero_init, cta_group=self.cta_group_size,
                            )
                            pipe_16k.consumer_release(cs_16k)
                            cs_16k.advance()
                            pipe_16k.consumer_wait(cs_16k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_q.op, self.tmem_offset_dVq1,
                                tDVrdS_q[None, None, None, cs_dS.index], tDVr16k[None, None, None, cs_16k.index],
                                sdS[None, None, None, cs_dS.index], s16k[None, None, None, cs_16k.index],
                                zero_init=False, cta_group=self.cta_group_size,
                            )
                            pipe_16k.consumer_release(cs_16k)
                            cs_16k.advance()
                            pipe_32k.consumer_wait(cs_32k)
                            fa_sm100_utils.gemm_ptx_partial(
                                tiled_mma_hi.op, self.tmem_offset_dVhi,
                                tDVrdS_hi[None, None, None, cs_dS.index], tDVr32kt[None, None, None, cs_32k.index],
                                sdS[None, None, None, cs_dS.index], s32kt[None, None, None, cs_32k.index],
                                zero_init=False, cta_group=self.cta_group_size,
                            )
                            pipe_32k.consumer_release(cs_32k)
                            cs_32k.advance()
                            pipe_dS.consumer_release(cs_dS)
                            cs_dS.advance()

                            for _ in cutlass.range_constexpr(self.num_stages_KV_stat):
                                pipe_KV_stat.consumer_release(cs_stat)
                                cs_stat.advance()

                        pipe_dKV.producer_commit(ps_dKV)
                        ps_dKV.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                if is_leader_cta:
                    pipe_S.producer_tail(ps_S)
                    pipe_dP.producer_tail(ps_dP)
                    pipe_dKV.producer_tail(ps_dKV)
                tmem.relinquish_alloc_permit()
                self.tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr)

            # ---- Compute + Epilogue warpgroup (warps 0..3) ----
            if warp_idx < 4:
                cute.arch.setmaxregister_increase(232)
                tidx = cute.arch.thread_idx()[0]
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)
                tStS0 = cute.make_tensor(tmem_ptr + self.tmem_offset_S0, tStS_fake.layout)
                tStS1 = cute.make_tensor(tmem_ptr + self.tmem_offset_S1, tStS_fake.layout)
                tStDP = cute.make_tensor(tmem_ptr + self.tmem_offset_dP, tStS_fake.layout)
                tDVq0 = cute.make_tensor(tmem_ptr + self.tmem_offset_dVq0, tDVq_fake.layout)
                tDVq1 = cute.make_tensor(tmem_ptr + self.tmem_offset_dVq1, tDVq_fake.layout)
                tDVhi = cute.make_tensor(tmem_ptr + self.tmem_offset_dVhi, tDVhi_fake.layout)
                tDKr = cute.make_tensor(tmem_ptr + self.tmem_offset_dKr, tDVq_fake.layout)

                tS0Acc = tStS0[(None, None), 0, 0]
                tS1Acc = tStS1[(None, None), 0, 0]
                tDPAcc = tStDP[(None, None), 0, 0]
                cS = cute.make_identity_tensor(self.mma_tiler_KQ[:2])
                tScS = thr_mma_KQ.partition_C(cS)[(None, None), 0, 0]

                tmem_load_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.dtype_acc
                )
                tmem_load_S = tcgen05.make_tmem_copy(tmem_load_atom, tS0Acc)
                thr_tmem_S = tmem_load_S.get_slice(tidx)
                tStS0_t2r = thr_tmem_S.partition_S(tS0Acc)
                tStS1_t2r = thr_tmem_S.partition_S(tS1Acc)
                tStDP_t2r = thr_tmem_S.partition_S(tDPAcc)
                tScS_t2r = thr_tmem_S.partition_D(tScS)
                tSrS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrDP = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrP = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_ab)
                tSrdS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_ab)

                smem_store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
                smem_store_P = cute.make_tiled_copy_D(smem_store_atom, tmem_load_S)
                thr_store_P = smem_store_P.get_slice(tidx)
                sP_mnp = cute.composition(
                    sP, cute.make_ordered_layout((self.cta_tile_n, self.tile_m, self.num_stages_P), order=(0, 1, 2))
                )
                sdS_mnp = cute.composition(
                    sdS, cute.make_ordered_layout((self.cta_tile_n, self.tile_m, self.num_stages_dS), order=(0, 1, 2))
                )
                sP_view = thr_store_P.partition_D(sP_mnp)
                sdS_view = thr_store_P.partition_D(sdS_mnp)
                rP_view = thr_store_P.retile(tSrP)
                rdS_view = thr_store_P.retile(tSrdS)

                # Epilogue copy objects for hi (256-wide) and q (128-wide)
                tDVhi_acc = tDVhi[(None, None), 0, 0]
                cDVhi = cute.make_identity_tensor(self.mma_tiler_hi[:2])
                tmem_load_hi = tcgen05.make_tmem_copy(tmem_load_atom, tDVhi_acc)
                thr_tmem_hi = tmem_load_hi.get_slice(tidx)
                tDVhi_t2r = thr_tmem_hi.partition_S(tDVhi_acc)
                tDVhic_t2r = thr_tmem_hi.partition_D(thr_mma_hi.partition_C(cDVhi)[(None, None), 0, 0])
                thr_r2g_hi = tiled_copy_hi_r2g.get_slice(tidx)
                tDVhir_f32 = cute.make_rmem_tensor(tDVhic_t2r.shape, self.dtype_acc)
                tDVhir_r2g_f32 = thr_r2g_hi.retile(tDVhir_f32)
                tDVhir_r2g = cute.make_rmem_tensor_like(tDVhir_r2g_f32, self.dtype_ab)

                tDVq0_acc = tDVq0[(None, None), 0, 0]
                tDVq1_acc = tDVq1[(None, None), 0, 0]
                tDKr_acc = tDKr[(None, None), 0, 0]
                cDVq = cute.make_identity_tensor(self.mma_tiler_q[:2])
                tmem_load_q = tcgen05.make_tmem_copy(tmem_load_atom, tDVq0_acc)
                thr_tmem_q = tmem_load_q.get_slice(tidx)
                tDVq0_t2r = thr_tmem_q.partition_S(tDVq0_acc)
                tDVq1_t2r = thr_tmem_q.partition_S(tDVq1_acc)
                tDKr_t2r = thr_tmem_q.partition_S(tDKr_acc)
                tDVqc_t2r = thr_tmem_q.partition_D(thr_mma_q.partition_C(cDVq)[(None, None), 0, 0])
                thr_r2g_q = tiled_copy_q_r2g.get_slice(tidx)
                tDVqr_f32 = cute.make_rmem_tensor(tDVqc_t2r.shape, self.dtype_acc)
                tDVqr_r2g_f32 = thr_r2g_q.retile(tDVqr_f32)
                tDVqr_r2g = cute.make_rmem_tensor_like(tDVqr_r2g_f32, self.dtype_ab)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_S = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_S)
                cs_dP = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dP)
                ps_P = pipeline.make_pipeline_state(Producer, stages=self.num_stages_P)
                ps_dS = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dS)
                cs_dKV = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dKV)

                row_local = tidx % self.cta_tile_n
                ncol = const_expr(cute.size(tScS_t2r.shape))

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    if const_expr(not self.has_cu_seqlens_k):
                        hb_idx, cluster_n_block, _, _ = work_tile.tile_idx
                        head_idx_kv = hb_idx % num_head_dense
                        batch_idx = hb_idx // num_head_dense
                    else:
                        cluster_n_block, head_idx_kv, batch_idx, _ = work_tile.tile_idx
                    cta_n_block = cluster_n_block * self.cta_group_size + cta_rank_in_cluster
                    seqlen = SeqlenInfoCls(batch_idx)
                    seqlen_q_packed = seqlen.seqlen_q * pack_factor
                    m_max = cute.ceil_div(seqlen_q_packed, self.tile_m)
                    k_start = cluster_n_block * self.cluster_tile_n
                    m_min = (k_start * pack_factor) // self.tile_m if const_expr(self.is_causal) else Int32(0)
                    num_m = m_max - m_min if m_max > m_min else Int32(0)

                    k_pos = cta_n_block * self.cta_tile_n + row_local
                    k_valid = k_pos < seqlen.seqlen_k
                    k_packed_lo = k_pos * pack_factor

                    if const_expr(not seqlen.has_cu_seqlens_q):
                        mLSE_cur = mLSE[None, head_idx_kv, batch_idx]
                        mdPsum_cur = mdPsum[None, head_idx_kv, batch_idx]
                    else:
                        q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                        mLSE_cur = cute.domain_offset((q_off,), mLSE[None, head_idx_kv])
                        mdPsum_cur = cute.domain_offset((q_off,), mdPsum[None, head_idx_kv])

                    for mb_idx in cutlass.range(num_m, unroll=1):
                        mb = (m_max - 1) - mb_idx
                        m_base = mb * self.tile_m
                        stat_stage = mb_idx & 1

                        gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (mb,))
                        gdPsum = cute.local_tile(mdPsum_cur, (self.tile_m,), (mb,))
                        m_abs_thr = m_base + tidx
                        if m_abs_thr < seqlen_q_packed:
                            sLSE[tidx, stat_stage] = gLSE[tidx] * Float32(_LOG2_E)
                            sdPsum[tidx, stat_stage] = gdPsum[tidx]
                        else:
                            sLSE[tidx, stat_stage] = Float32(0.0)
                            sdPsum[tidx, stat_stage] = Float32(0.0)
                        self.compute_barrier.arrive_and_wait()

                        pipe_S.consumer_wait(cs_S)
                        if cs_S.index == 0:
                            cute.copy(thr_tmem_S, tStS0_t2r, tSrS)
                        else:
                            cute.copy(thr_tmem_S, tStS1_t2r, tSrS)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_S.consumer_release(cs_S)
                        cs_S.advance()

                        pipe_dP.consumer_wait(cs_dP)
                        cute.copy(thr_tmem_S, tStDP_t2r, tSrDP)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_dP.consumer_release(cs_dP)
                        cs_dP.advance()

                        causal_full = (k_packed_lo <= m_base) if const_expr(self.is_causal) else True
                        if k_valid and (m_base + self.tile_m <= seqlen_q_packed) and causal_full:
                            for i in cutlass.range_constexpr(ncol):
                                c_idx = tScS_t2r[i][1]
                                p_val = cute.math.exp2(
                                    tSrS[i] * softmax_scale_log2 - sLSE[c_idx, stat_stage], fastmath=True
                                )
                                tSrS[i] = p_val
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - sdPsum[c_idx, stat_stage])
                        else:
                            for i in cutlass.range_constexpr(ncol):
                                c_idx = tScS_t2r[i][1]
                                m_packed = m_base + c_idx
                                q_pos = m_packed // pack_factor if const_expr(self.pack_gqa) else m_packed
                                lse_log2_col = sLSE[c_idx, stat_stage]
                                dpsum_col = sdPsum[c_idx, stat_stage]
                                valid = (
                                    k_valid
                                    and (m_packed < seqlen_q_packed)
                                    and (lse_log2_col > Float32(-1.0e30))
                                )
                                if const_expr(self.is_causal):
                                    valid = valid and (k_pos <= q_pos)
                                s_val = tSrS[i] * softmax_scale_log2 - lse_log2_col
                                p_val = cute.math.exp2(s_val, fastmath=True) if valid else Float32(0.0)
                                tSrS[i] = p_val
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - dpsum_col)
                        tSrP.store(tSrS.load().to(self.dtype_ab))
                        tSrdS.store(tSrDP.load().to(self.dtype_ab))

                        pipe_P.producer_acquire(ps_P)
                        cute.copy(thr_store_P, rP_view, sP_view[None, None, None, ps_P.index])
                        cute.arch.fence_view_async_shared()
                        pipe_P.producer_commit(ps_P)
                        ps_P.advance()

                        pipe_dS.producer_acquire(ps_dS)
                        cute.copy(thr_store_P, rdS_view, sdS_view[None, None, None, ps_dS.index])
                        cute.arch.fence_view_async_shared()
                        pipe_dS.producer_commit(ps_dS)
                        ps_dS.advance()

                    # Epilogue: store dV[0:128], dV[128:256], dV[256:512], dK_rope[0:128]
                    pipe_dKV.consumer_wait(cs_dKV)
                    mdV_cur = seqlen.offset_batch_K(mdV, batch_idx, dim=3)[None, None, head_idx_kv]
                    gdV_q = cute.local_tile(mdV_cur, (self.cta_tile_n, 128), (cta_n_block, None))
                    tgdV_q = thr_r2g_q.partition_D(gdV_q)
                    for q_s in cutlass.range_constexpr(2):
                        t_src = tDVq0_t2r if const_expr(q_s == 0) else tDVq1_t2r
                        if num_m > 0:
                            cute.copy(thr_tmem_q, t_src, tDVqr_f32)
                        else:
                            tDVqr_f32.fill(0.0)
                        tDVqr_r2g.store(tDVqr_r2g_f32.load().to(self.dtype_ab))
                        if k_valid:
                            cute.copy(thr_r2g_q, tDVqr_r2g, tgdV_q[None, None, None, q_s])

                    gdV_hi = cute.local_tile(mdV_cur, (self.cta_tile_n, 256), (cta_n_block, 1))
                    tgdV_hi = thr_r2g_hi.partition_D(gdV_hi)
                    if num_m > 0:
                        cute.copy(thr_tmem_hi, tDVhi_t2r, tDVhir_f32)
                    else:
                        tDVhir_f32.fill(0.0)
                    tDVhir_r2g.store(tDVhir_r2g_f32.load().to(self.dtype_ab))
                    if k_valid:
                        cute.copy(thr_r2g_hi, tDVhir_r2g, tgdV_hi)

                    mdK_cur = seqlen.offset_batch_K(mdKr, batch_idx, dim=3)[None, None, head_idx_kv]
                    gdK = cute.local_tile(mdK_cur, (self.cta_tile_n, 128), (cta_n_block, 0))
                    tgdK = thr_r2g_q.partition_D(gdK)
                    if num_m > 0:
                        cute.copy(thr_tmem_q, tDKr_t2r, tDVqr_f32)
                    else:
                        tDVqr_f32.fill(0.0)
                    tDVqr_r2g.store(tDVqr_r2g_f32.load().to(self.dtype_ab))
                    if k_valid:
                        cute.copy(thr_r2g_q, tDVqr_r2g, tgdK)

                    cute.arch.fence_view_async_tmem_load()
                    pipe_dKV.consumer_release(cs_dKV)
                    cs_dKV.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                pipe_P.producer_tail(ps_P)
                pipe_dS.producer_tail(ps_dS)
                self.tmem_alloc_barrier.arrive()

            if warp_idx >= 6:
                cute.arch.setmaxregister_decrease(24)

    class _MLABackwardDQSm100:
        """General atomic-free 2CTA SM100/SM103 fused MLA backward dQ_rope + dQv kernel (hdim in {0, 64, 128})."""

        ptxas_options = "--ptxas-options=-O2"

        def __init__(
            self,
            *,
            is_causal: bool = True,
            pack_gqa: bool = True,
            qhead_per_kvhead: int = 8,
            nheads_kv: int = 2,
            hdim: int = 128,
            hdimv: int = 512,
            has_cu_seqlens_q: bool = False,
            has_qk: bool = True,
        ):
            self.is_causal = is_causal
            self.pack_gqa = pack_gqa and qhead_per_kvhead > 1
            self.qhead_per_kvhead = qhead_per_kvhead
            self.nheads_kv = nheads_kv
            self.hdim = hdim
            self.hdimv = hdimv
            self.has_cu_seqlens_q = has_cu_seqlens_q
            self.has_qk = has_qk

            self.cta_group = tcgen05.CtaGroup.TWO
            self.cta_group_size = 2
            self.cluster_shape_mn = (2, 1)
            self.cluster_shape_mnk = (2, 1, 1)

            self.cta_tile_m = _BWD_CTA_TILE
            self.cluster_tile_m = _BWD_CLUSTER_TILE
            self.tile_n = _BWD_TILE_K
            self.num_hdimv_splits = 2
            assert not self.pack_gqa or self.cluster_tile_m % self.qhead_per_kvhead == 0

            self.TileScheduler = SingleTileVarlenScheduler if has_cu_seqlens_q else SingleTileScheduler
            self.scheduling_mode = SchedulingMode.STATIC

            self.num_compute_threads = 128
            self.load_warp_id = 4
            self.mma_warp_id = 5
            self.num_threads = 256

            self.mma_tiler_QK = (self.cluster_tile_m, self.tile_n, self.hdim)
            self.mma_tiler_QvV = (self.cluster_tile_m, self.tile_n, self.hdimv // self.num_hdimv_splits)
            self.mma_tiler_dSKt = (self.cluster_tile_m, self.hdim, self.tile_n)
            self.mma_tiler_dSVt = (self.cluster_tile_m, self.hdimv // self.num_hdimv_splits, self.tile_n)

            self.num_stages_Q = 1
            self.num_stages_Qv = 2
            self.num_stages_dO = 2
            self.num_stages_K = 1
            self.num_stages_V = 1
            self.num_stages_S = 2
            self.num_stages_dP = 1
            self.num_stages_dS = 1
            self.num_stages_dQ = 1

            self.dtype_acc = Float32
            self.tmem_alloc_cols = 512
            self.tmem_cols_dQvi = (self.hdimv // self.num_hdimv_splits) // self.cta_group_size
            self.tmem_cols_dQr = (self.hdim // self.cta_group_size) if self.has_qk else 0
            self.tmem_cols_S = self.tile_n // self.cta_group_size
            self.tmem_offset_dQv0 = 0
            self.tmem_offset_dQv1 = self.tmem_cols_dQvi
            self.tmem_offset_dQr = 2 * self.tmem_cols_dQvi
            self.tmem_offset_S0 = self.tmem_offset_dQr + self.tmem_cols_dQr
            self.tmem_offset_S1 = self.tmem_offset_S0 + self.tmem_cols_S
            self.tmem_offset_dP = self.tmem_offset_S1 + self.tmem_cols_S
            assert self.tmem_offset_dP + self.tmem_cols_S <= self.tmem_alloc_cols

        def _get_shared_storage_cls(self):
            align = 128

            def smem_range(dtype, layout, disabled=False):
                if disabled:
                    return cute.struct.MemRange[dtype, 0]
                return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], align]

            def mbar(n):
                return cute.struct.MemRange[Int64, 2 * n]

            sQ_s = smem_range(self.dtype_ab, self.sQ_layout_staged, not self.has_qk)
            sK_s = smem_range(self.dtype_ab, self.sK_layout_staged, not self.has_qk)
            sQv_s = smem_range(self.dtype_ab, self.sQv_layout_staged)
            sdO_s = smem_range(self.dtype_ab, self.sdO_layout_staged)
            sV_s = smem_range(self.dtype_ab, self.sV_layout_staged)
            sdS_s = smem_range(self.dtype_ab, self.sdS_layout_staged)
            sStats_s = cute.struct.MemRange[Float32, self.cta_tile_m]

            mbar_Q_s = mbar(self.num_stages_Q)
            mbar_Qv_s = mbar(self.num_stages_Qv)
            mbar_dO_s = mbar(self.num_stages_dO)
            mbar_K_s = mbar(self.num_stages_K)
            mbar_V_s = mbar(self.num_stages_V)
            mbar_S_s = mbar(self.num_stages_S)
            mbar_dP_s = mbar(self.num_stages_dP)
            mbar_dS_s = mbar(self.num_stages_dS)
            mbar_dQ_s = mbar(self.num_stages_dQ)

            @cute.struct
            class SharedStorage:
                mbar_Q: mbar_Q_s
                mbar_Qv: mbar_Qv_s
                mbar_dO: mbar_dO_s
                mbar_K: mbar_K_s
                mbar_V: mbar_V_s
                mbar_S: mbar_S_s
                mbar_dP: mbar_dP_s
                mbar_dS: mbar_dS_s
                mbar_dQ: mbar_dQ_s
                tmem_dealloc_mbar: Int64
                tmem_holding_buf: Int32
                sLSE: sStats_s
                sdPsum: sStats_s
                sQv: sQv_s
                sdO: sdO_s
                sQ: sQ_s
                sK: sK_s
                sV: sV_s
                sdS: sdS_s

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mQ: Optional[cute.Tensor],
            mQv: cute.Tensor,
            mK: Optional[cute.Tensor],
            mV: cute.Tensor,
            mdO: cute.Tensor,
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdQ: Optional[cute.Tensor],
            mdQv: cute.Tensor,
            softmax_scale: Float32,
            mCuSeqlensQ: Optional[cute.Tensor] = None,
            mCuSeqlensK: Optional[cute.Tensor] = None,
            stream: cuda.CUstream = None,
        ):
            self.dtype_ab = mQv.element_type
            def new_stride(t):
                return (
                    *(cute.assume(s, divby=128 // t.element_type.width) for s in t.stride[:-1]),
                    t.stride[-1],
                )
            mQ, mQv, mK, mV, mdO, mdQ, mdQv = [
                cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=new_stride(t)))
                if t is not None
                else None
                for t in (mQ, mQv, mK, mV, mdO, mdQ, mdQv)
            ]

            qo_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
            kv_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
            lse_perm = [1, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 1]
            t_perm = [1, 0, 2, 3] if const_expr(mCuSeqlensK is None) else [1, 0, 2]

            mQ, mQv, mdO, mdQ, mdQv = [
                cute.make_tensor(t.iterator, cute.select(t.layout, mode=qo_perm)) if t is not None else None
                for t in (mQ, mQv, mdO, mdQ, mdQv)
            ]
            mK, mV = [
                cute.make_tensor(t.iterator, cute.select(t.layout, mode=kv_perm)) if t is not None else None
                for t in (mK, mV)
            ]
            mKt = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=t_perm)) if mK is not None else None
            mVt = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=t_perm))
            mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))
            mdPsum = cute.make_tensor(mdPsum.iterator, cute.select(mdPsum.layout, mode=lse_perm))

            if const_expr(self.pack_gqa):
                mQ, mQv, mdO, mdQ, mdQv = [
                    pack_gqa_layout(t, self.qhead_per_kvhead, self.nheads_kv, head_idx=2) if t is not None else None
                    for t in (mQ, mQv, mdO, mdQ, mdQv)
                ]
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)
                mdPsum = pack_gqa_layout(mdPsum, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)

            K_maj = cute.nvgpu.OperandMajorMode.K
            MN_maj = cute.nvgpu.OperandMajorMode.MN
            SMEM = tcgen05.OperandSource.SMEM

            tiled_mma_QK = (
                sm100_utils.make_trivial_tiled_mma(
                    self.dtype_ab, self.dtype_ab, K_maj, K_maj, self.dtype_acc, self.cta_group, self.mma_tiler_QK[:2], SMEM
                )
                if const_expr(self.has_qk)
                else None
            )
            tiled_mma_QvV = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, K_maj, self.dtype_acc, self.cta_group, self.mma_tiler_QvV[:2], SMEM
            )
            tiled_mma_dSKt = (
                sm100_utils.make_trivial_tiled_mma(
                    self.dtype_ab, self.dtype_ab, K_maj, MN_maj, self.dtype_acc, self.cta_group, self.mma_tiler_dSKt[:2], SMEM
                )
                if const_expr(self.has_qk)
                else None
            )
            tiled_mma_dSVt = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, MN_maj, self.dtype_acc, self.cta_group, self.mma_tiler_dSVt[:2], SMEM
            )

            self.sQv_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_QvV, mma_tiler_mnk=self.mma_tiler_QvV, a_dtype=self.dtype_ab, num_stages=self.num_stages_Qv
            )
            self.sQv_layout = cute.select(self.sQv_layout_staged, mode=[0, 1, 2])
            self.sdO_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_QvV, mma_tiler_mnk=self.mma_tiler_QvV, a_dtype=self.dtype_ab, num_stages=self.num_stages_dO
            )
            self.sdO_layout = cute.select(self.sdO_layout_staged, mode=[0, 1, 2])
            self.sV_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_QvV, mma_tiler_mnk=self.mma_tiler_QvV, b_dtype=self.dtype_ab, num_stages=self.num_stages_V
            )
            self.sV_layout = cute.select(self.sV_layout_staged, mode=[0, 1, 2])
            self.sVt_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_dSVt, mma_tiler_mnk=self.mma_tiler_dSVt, b_dtype=self.dtype_ab, num_stages=self.num_stages_V
            )
            self.sVt_layout = cute.select(self.sVt_layout_staged, mode=[0, 1, 2])
            self.sdS_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_dSVt, mma_tiler_mnk=self.mma_tiler_dSVt, a_dtype=self.dtype_ab, num_stages=self.num_stages_dS
            )

            if const_expr(self.has_qk):
                self.sQ_layout_staged = sm100_utils.make_smem_layout_a(
                    tiled_mma=tiled_mma_QK, mma_tiler_mnk=self.mma_tiler_QK, a_dtype=self.dtype_ab, num_stages=self.num_stages_Q
                )
                self.sQ_layout = cute.select(self.sQ_layout_staged, mode=[0, 1, 2])
                self.sK_layout_staged = sm100_utils.make_smem_layout_b(
                    tiled_mma=tiled_mma_QK, mma_tiler_mnk=self.mma_tiler_QK, b_dtype=self.dtype_ab, num_stages=self.num_stages_K
                )
                self.sK_layout = cute.select(self.sK_layout_staged, mode=[0, 1, 2])
                self.sKt_layout_staged = sm100_utils.make_smem_layout_b(
                    tiled_mma=tiled_mma_dSKt, mma_tiler_mnk=self.mma_tiler_dSKt, b_dtype=self.dtype_ab, num_stages=self.num_stages_K
                )
                self.sKt_layout = cute.select(self.sKt_layout_staged, mode=[0, 1, 2])
                self.tma_bytes_Q = cute.size_in_bytes(self.dtype_ab, self.sQ_layout) * self.cta_group_size
                self.tma_bytes_K = cute.size_in_bytes(self.dtype_ab, self.sK_layout) * self.cta_group_size
            else:
                self.sQ_layout_staged = self.sK_layout_staged = self.sKt_layout_staged = None
                self.sQ_layout = self.sK_layout = self.sKt_layout = None
                self.tma_bytes_Q = self.tma_bytes_K = 0

            self.tma_bytes_Qv = cute.size_in_bytes(self.dtype_ab, self.sQv_layout) * self.cta_group_size
            self.tma_bytes_dO = cute.size_in_bytes(self.dtype_ab, self.sdO_layout) * self.cta_group_size
            self.tma_bytes_V = cute.size_in_bytes(self.dtype_ab, self.sV_layout) * self.cta_group_size

            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            cta_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk), (tiled_mma_QvV.thr_id.shape,)
            )
            cta_shape = cta_layout_vmnk.shape

            tma_atom_Qv, tma_tensor_Qv = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mQv, self.sQv_layout, self.mma_tiler_QvV, tiled_mma_QvV, cta_shape
            )
            tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mdO, self.sdO_layout, self.mma_tiler_QvV, tiled_mma_QvV, cta_shape
            )
            tma_atom_V, tma_tensor_V = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mV, self.sV_layout, self.mma_tiler_QvV, tiled_mma_QvV, cta_shape
            )
            tma_atom_Vt, tma_tensor_Vt = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mVt, self.sVt_layout, self.mma_tiler_dSVt, tiled_mma_dSVt, cta_shape
            )
            if const_expr(self.has_qk):
                tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mQ, self.sQ_layout, self.mma_tiler_QK, tiled_mma_QK, cta_shape
                )
                tma_atom_K, tma_tensor_K = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mK, self.sK_layout, self.mma_tiler_QK, tiled_mma_QK, cta_shape
                )
                tma_atom_Kt, tma_tensor_Kt = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mKt, self.sKt_layout, self.mma_tiler_dSKt, tiled_mma_dSKt, cta_shape
                )
            else:
                tma_atom_Q = tma_tensor_Q = tma_atom_K = tma_tensor_K = tma_atom_Kt = tma_tensor_Kt = None

            atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
            thr_layout_r2g = cute.make_layout((64, 2), stride=(1, 64))
            tiled_copy_dQv_r2g = cute.make_tiled_copy_tv(
                atom=atom_r2g,
                thr_layout=thr_layout_r2g,
                val_layout=cute.make_layout((1, self.hdimv // self.num_hdimv_splits // self.cta_group_size)),
            )
            tiled_copy_dQr_r2g = (
                cute.make_tiled_copy_tv(
                    atom=atom_r2g,
                    thr_layout=thr_layout_r2g,
                    val_layout=cute.make_layout((1, self.hdim // self.cta_group_size)),
                )
                if const_expr(self.has_qk)
                else None
            )

            SharedStorage = self._get_shared_storage_cls()

            batch_for_sched = (
                cute.size(mQv.shape[3]) if const_expr(mCuSeqlensQ is None) else cute.size(mCuSeqlensQ.shape[0] - 1)
            )
            num_m_blocks = cute.ceil_div(cute.size(mQv.shape[0]), self.cluster_tile_m)
            tile_sched_args = TileSchedulerArguments(
                num_block=num_m_blocks,
                num_head=cute.size(mQv.shape[2]),
                num_batch=batch_for_sched,
                num_splits=1,
                seqlen_k=cute.size(mV.shape[0]),
                headdim=self.hdim,
                headdim_v=self.hdimv,
                total_q=(
                    cute.size(mQv.shape[0])
                    if const_expr(mCuSeqlensQ is not None)
                    else cute.size(mQv.shape[0]) * cute.size(mQv.shape[3])
                ),
                tile_shape_mn=(self.cta_tile_m, self.tile_n),
                mCuSeqlensQ=mCuSeqlensQ,
                mSeqUsedQ=None,
                qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                element_size=self.dtype_ab.width // 8,
                is_persistent=False,
                lpt=False,
                is_split_kv=False,
                cluster_shape_mn=self.cluster_shape_mn,
                use_cluster_idx=True,
            )
            tile_sched_params = self.TileScheduler.to_underlying_arguments(
                tile_sched_args, scheduling_mode=self.scheduling_mode
            )
            grid_dim = self.TileScheduler.get_grid_shape(tile_sched_params)

            self.compute_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_compute_threads)
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_compute_threads + 32)

            self.kernel(
                tma_tensor_Q,
                tma_tensor_Qv,
                tma_tensor_K,
                tma_tensor_Kt,
                tma_tensor_V,
                tma_tensor_Vt,
                tma_tensor_dO,
                mLSE,
                mdPsum,
                mdQ,
                mdQv,
                mCuSeqlensQ,
                mCuSeqlensK,
                tma_atom_Q,
                tma_atom_Qv,
                tma_atom_K,
                tma_atom_Kt,
                tma_atom_V,
                tma_atom_Vt,
                tma_atom_dO,
                tiled_mma_QK,
                tiled_mma_QvV,
                tiled_mma_dSKt,
                tiled_mma_dSVt,
                tiled_copy_dQv_r2g,
                tiled_copy_dQr_r2g,
                self.sQ_layout_staged,
                self.sQv_layout_staged,
                self.sdO_layout_staged,
                self.sK_layout_staged,
                self.sKt_layout_staged,
                self.sV_layout_staged,
                self.sVt_layout_staged,
                self.sdS_layout_staged,
                cta_layout_vmnk,
                tile_sched_params,
                SharedStorage,
                softmax_scale,
                Float32(softmax_scale * _LOG2_E),
                Int32(num_m_blocks),
            ).launch(
                grid=grid_dim,
                block=[self.num_threads, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mQ: Optional[cute.Tensor],
            mQv: cute.Tensor,
            mK: Optional[cute.Tensor],
            mKt: Optional[cute.Tensor],
            mV: cute.Tensor,
            mVt: cute.Tensor,
            mdO: cute.Tensor,
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdQ: Optional[cute.Tensor],
            mdQv: cute.Tensor,
            mCuSeqlensQ: Optional[cute.Tensor],
            mCuSeqlensK: Optional[cute.Tensor],
            tma_atom_Q: Optional[cute.CopyAtom],
            tma_atom_Qv: cute.CopyAtom,
            tma_atom_K: Optional[cute.CopyAtom],
            tma_atom_Kt: Optional[cute.CopyAtom],
            tma_atom_V: cute.CopyAtom,
            tma_atom_Vt: cute.CopyAtom,
            tma_atom_dO: cute.CopyAtom,
            tiled_mma_QK: Optional[cute.TiledMma],
            tiled_mma_QvV: cute.TiledMma,
            tiled_mma_dSKt: Optional[cute.TiledMma],
            tiled_mma_dSVt: cute.TiledMma,
            tiled_copy_dQv_r2g: cute.TiledCopy,
            tiled_copy_dQr_r2g: Optional[cute.TiledCopy],
            sQ_layout_staged: Optional[cute.ComposedLayout],
            sQv_layout_staged: cute.ComposedLayout,
            sdO_layout_staged: cute.ComposedLayout,
            sK_layout_staged: Optional[cute.ComposedLayout],
            sKt_layout_staged: Optional[cute.ComposedLayout],
            sV_layout_staged: cute.ComposedLayout,
            sVt_layout_staged: cute.ComposedLayout,
            sdS_layout_staged: cute.ComposedLayout,
            cta_layout_vmnk: cute.Layout,
            tile_sched_params,
            SharedStorage: cutlass.Constexpr,
            softmax_scale: Float32,
            softmax_scale_log2: Float32,
            num_m_blocks_dense: Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank_in_cluster == 0
            mma_tile_coord_v = cta_rank_in_cluster % cute.size(tiled_mma_QvV.thr_id.shape)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tmem = cutlass.utils.TmemAllocator(
                storage.tmem_holding_buf,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
            )

            if warp_idx == self.load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_Qv)
                cpasync.prefetch_descriptor(tma_atom_dO)
                cpasync.prefetch_descriptor(tma_atom_V)
                cpasync.prefetch_descriptor(tma_atom_Vt)
                if const_expr(self.has_qk):
                    cpasync.prefetch_descriptor(tma_atom_Q)
                    cpasync.prefetch_descriptor(tma_atom_K)
                    cpasync.prefetch_descriptor(tma_atom_Kt)

            tma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            mma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            comp_cluster = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_compute_threads * self.cta_group_size
            )

            def mk_pipe(cls, ptr, n, prod, cons, tx=None):
                return cls.create(
                    barrier_storage=ptr.data_ptr(),
                    num_stages=n,
                    producer_group=prod,
                    consumer_group=cons,
                    defer_sync=True,
                    cta_layout_vmnk=cta_layout_vmnk,
                    **({"tx_count": tx} if tx is not None else {}),
                )

            TmaUmma = pipeline.PipelineTmaUmma
            UmmaAsync = pipeline.PipelineUmmaAsync
            AsyncUmma = pipeline.PipelineAsyncUmma

            pipe_Q = (
                mk_pipe(TmaUmma, storage.mbar_Q, self.num_stages_Q, tma_grp, mma_grp, self.tma_bytes_Q)
                if const_expr(self.has_qk)
                else None
            )
            pipe_Qv = mk_pipe(TmaUmma, storage.mbar_Qv, self.num_stages_Qv, tma_grp, mma_grp, self.tma_bytes_Qv)
            pipe_dO = mk_pipe(TmaUmma, storage.mbar_dO, self.num_stages_dO, tma_grp, mma_grp, self.tma_bytes_dO)
            pipe_K = (
                mk_pipe(TmaUmma, storage.mbar_K, self.num_stages_K, tma_grp, mma_grp, self.tma_bytes_K)
                if const_expr(self.has_qk)
                else None
            )
            pipe_V = mk_pipe(TmaUmma, storage.mbar_V, self.num_stages_V, tma_grp, mma_grp, self.tma_bytes_V)
            pipe_S = mk_pipe(UmmaAsync, storage.mbar_S, self.num_stages_S, mma_grp, comp_cluster)
            pipe_dP = mk_pipe(UmmaAsync, storage.mbar_dP, self.num_stages_dP, mma_grp, comp_cluster)
            pipe_dS = mk_pipe(AsyncUmma, storage.mbar_dS, self.num_stages_dS, comp_cluster, mma_grp)
            pipe_dQ = mk_pipe(UmmaAsync, storage.mbar_dQ, self.num_stages_dQ, mma_grp, comp_cluster)

            pipeline.pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

            sQv = storage.sQv.get_tensor(sQv_layout_staged.outer, swizzle=sQv_layout_staged.inner)
            sdO = storage.sdO.get_tensor(sdO_layout_staged.outer, swizzle=sdO_layout_staged.inner)
            sV = storage.sV.get_tensor(sV_layout_staged.outer, swizzle=sV_layout_staged.inner)
            sVt = storage.sV.get_tensor(sVt_layout_staged.outer, swizzle=sVt_layout_staged.inner)
            sdS = storage.sdS.get_tensor(sdS_layout_staged.outer, swizzle=sdS_layout_staged.inner)
            if const_expr(self.has_qk):
                sQ = storage.sQ.get_tensor(sQ_layout_staged.outer, swizzle=sQ_layout_staged.inner)
                sK = storage.sK.get_tensor(sK_layout_staged.outer, swizzle=sK_layout_staged.inner)
                sKt = storage.sK.get_tensor(sKt_layout_staged.outer, swizzle=sKt_layout_staged.inner)
            else:
                sQ = sK = sKt = None
            sLSE = storage.sLSE.get_tensor(cute.make_layout((self.cta_tile_m,)))
            sdPsum = storage.sdPsum.get_tensor(cute.make_layout((self.cta_tile_m,)))

            thr_mma_QvV = tiled_mma_QvV.get_slice(mma_tile_coord_v)
            thr_mma_dSVt = tiled_mma_dSVt.get_slice(mma_tile_coord_v)
            thr_mma_QK = tiled_mma_QK.get_slice(mma_tile_coord_v) if const_expr(self.has_qk) else None
            thr_mma_dSKt = tiled_mma_dSKt.get_slice(mma_tile_coord_v) if const_expr(self.has_qk) else None

            tStS_fake = thr_mma_QvV.make_fragment_C(thr_mma_QvV.partition_shape_C(self.mma_tiler_QvV[:2]))
            tDQv_fake = thr_mma_dSVt.make_fragment_C(thr_mma_dSVt.partition_shape_C(self.mma_tiler_dSVt[:2]))
            tDQr_fake = (
                thr_mma_dSKt.make_fragment_C(thr_mma_dSKt.partition_shape_C(self.mma_tiler_dSKt[:2]))
                if const_expr(self.has_qk)
                else None
            )

            block_info = BlockInfo(
                self.cluster_tile_m,
                self.tile_n,
                is_causal=self.is_causal,
                qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            )
            SeqlenInfoCls = partial(
                SeqlenInfoQK.create,
                seqlen_q_static=mQv.shape[0] if const_expr(not self.pack_gqa) else mQv.shape[0][1],
                seqlen_k_static=mV.shape[0],
                tile_m=self.cta_tile_m,
                tile_n=self.tile_n,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mSeqUsedQ=None,
                mSeqUsedK=None,
            )
            tile_scheduler = self.TileScheduler.create(tile_sched_params)
            assert isinstance(tile_scheduler, TileSchedulerProtocol)

            pipeline.pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

            if warp_idx == self.load_warp_id:
                cute.arch.setmaxregister_decrease(64)
                Producer = pipeline.PipelineUserType.Producer
                st_Q = pipeline.make_pipeline_state(Producer, stages=self.num_stages_Q) if const_expr(self.has_qk) else None
                st_Qv = pipeline.make_pipeline_state(Producer, stages=self.num_stages_Qv)
                st_dO = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dO)
                st_K = pipeline.make_pipeline_state(Producer, stages=self.num_stages_K) if const_expr(self.has_qk) else None
                st_V = pipeline.make_pipeline_state(Producer, stages=self.num_stages_V)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    raw_m_block, head_idx, batch_idx, _ = work_tile.tile_idx
                    cluster_m_block = (
                        num_m_blocks_dense - 1 - raw_m_block
                        if const_expr(self.is_causal and not self.has_cu_seqlens_q)
                        else raw_m_block
                    )
                    head_idx_kv = head_idx if const_expr(self.pack_gqa) else head_idx // self.qhead_per_kvhead
                    seqlen = SeqlenInfoCls(batch_idx)
                    n_min, n_max = block_info.get_n_block_min_max(seqlen, cluster_m_block)
                    num_n = n_max - n_min

                    if num_n > 0:
                        if const_expr(self.has_qk):
                            mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
                            gQ = cute.local_tile(mQ_cur, (self.mma_tiler_QK[0], self.mma_tiler_QK[2]), (cluster_m_block, 0))
                            tQsQ, tQgQ = cpasync.tma_partition(
                                tma_atom_Q, 0, cute.make_layout(1),
                                cute.group_modes(sQ, 0, 3), cute.group_modes(thr_mma_QK.partition_A(gQ), 0, 3),
                            )
                            pipe_Q.producer_acquire(st_Q)
                            cute.copy(tma_atom_Q, tQgQ, tQsQ[None, st_Q.index], tma_bar_ptr=pipe_Q.producer_get_barrier(st_Q))
                            st_Q.advance()

                        mQv_cur = seqlen.offset_batch_Q(mQv, batch_idx, dim=3)[None, None, head_idx]
                        gQv = cute.local_tile(mQv_cur, (self.mma_tiler_QvV[0], self.mma_tiler_QvV[2]), (cluster_m_block, None))
                        tQvsQv, tQvgQv = cpasync.tma_partition(
                            tma_atom_Qv, 0, cute.make_layout(1),
                            cute.group_modes(sQv, 0, 3), cute.group_modes(thr_mma_QvV.partition_A(gQv), 0, 3),
                        )
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_Qv.producer_acquire(st_Qv)
                            cute.copy(tma_atom_Qv, tQvgQv[None, split], tQvsQv[None, st_Qv.index], tma_bar_ptr=pipe_Qv.producer_get_barrier(st_Qv))
                            st_Qv.advance()

                        mdO_cur = seqlen.offset_batch_Q(mdO, batch_idx, dim=3)[None, None, head_idx]
                        gdO = cute.local_tile(mdO_cur, (self.mma_tiler_QvV[0], self.mma_tiler_QvV[2]), (cluster_m_block, None))
                        tdOsdO, tdOgdO = cpasync.tma_partition(
                            tma_atom_dO, 0, cute.make_layout(1),
                            cute.group_modes(sdO, 0, 3), cute.group_modes(thr_mma_QvV.partition_A(gdO), 0, 3),
                        )
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_dO.producer_acquire(st_dO)
                            cute.copy(tma_atom_dO, tdOgdO[None, split], tdOsdO[None, st_dO.index], tma_bar_ptr=pipe_dO.producer_get_barrier(st_dO))
                            st_dO.advance()

                        if const_expr(self.has_qk):
                            mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, head_idx_kv]
                            gK = cute.local_tile(mK_cur, (self.mma_tiler_QK[1], self.mma_tiler_QK[2]), (None, 0))
                            tKsK, tKgK = cpasync.tma_partition(
                                tma_atom_K, 0, cute.make_layout(1),
                                cute.group_modes(sK, 0, 3), cute.group_modes(thr_mma_QK.partition_B(gK), 0, 3),
                            )
                            if const_expr(not seqlen.has_cu_seqlens_k):
                                mKt_cur = mKt[None, None, head_idx_kv, batch_idx]
                            else:
                                mKt_cur = cute.domain_offset((0, seqlen.offset_k), mKt[None, None, head_idx_kv])
                            gKt = cute.local_tile(mKt_cur, (self.mma_tiler_dSKt[1], self.mma_tiler_dSKt[2]), (0, None))
                            tKtsKt, tKtgKt = cpasync.tma_partition(
                                tma_atom_Kt, 0, cute.make_layout(1),
                                cute.group_modes(sKt, 0, 3), cute.group_modes(thr_mma_dSKt.partition_B(gKt), 0, 3),
                            )

                        mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx_kv]
                        gV = cute.local_tile(mV_cur, (self.mma_tiler_QvV[1], self.mma_tiler_QvV[2]), (None, None))
                        gV = cute.make_tensor(gV.iterator, cute.select(gV.layout, mode=[0, 1, 3, 2]))
                        tVsV, tVgV = cpasync.tma_partition(
                            tma_atom_V, 0, cute.make_layout(1),
                            cute.group_modes(sV, 0, 3), cute.group_modes(thr_mma_QvV.partition_B(gV), 0, 3),
                        )
                        if const_expr(not seqlen.has_cu_seqlens_k):
                            mVt_cur = mVt[None, None, head_idx_kv, batch_idx]
                        else:
                            mVt_cur = cute.domain_offset((0, seqlen.offset_k), mVt[None, None, head_idx_kv])
                        gVt = cute.local_tile(mVt_cur, (self.mma_tiler_dSVt[1], self.mma_tiler_dSVt[2]), (None, None))
                        tVtsVt, tVtgVt = cpasync.tma_partition(
                            tma_atom_Vt, 0, cute.make_layout(1),
                            cute.group_modes(sVt, 0, 3), cute.group_modes(thr_mma_dSVt.partition_B(gVt), 0, 3),
                        )

                        # Software-pipelined prologue: K(n_min), V(n_min)
                        if const_expr(self.has_qk):
                            pipe_K.producer_acquire(st_K)
                            cute.copy(tma_atom_K, tKgK[None, n_min], tKsK[None, st_K.index], tma_bar_ptr=pipe_K.producer_get_barrier(st_K))
                            st_K.advance()
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_V.producer_acquire(st_V)
                            cute.copy(tma_atom_V, tVgV[None, split, n_min], tVsV[None, st_V.index], tma_bar_ptr=pipe_V.producer_get_barrier(st_V))
                            st_V.advance()

                        for nb_idx in cutlass.range(num_n - 1, unroll=1):
                            nb = n_min + nb_idx
                            nb_next = nb + 1
                            if const_expr(self.has_qk):
                                pipe_K.producer_acquire(st_K)
                                cute.copy(tma_atom_K, tKgK[None, nb_next], tKsK[None, st_K.index], tma_bar_ptr=pipe_K.producer_get_barrier(st_K))
                                st_K.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_V.producer_acquire(st_V)
                                cute.copy(tma_atom_V, tVgV[None, split, nb_next], tVsV[None, st_V.index], tma_bar_ptr=pipe_V.producer_get_barrier(st_V))
                                st_V.advance()
                            if const_expr(self.has_qk):
                                pipe_K.producer_acquire(st_K)
                                cute.copy(tma_atom_Kt, tKtgKt[None, nb], tKtsKt[None, st_K.index], tma_bar_ptr=pipe_K.producer_get_barrier(st_K))
                                st_K.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_V.producer_acquire(st_V)
                                cute.copy(tma_atom_Vt, tVtgVt[None, split, nb], tVtsVt[None, st_V.index], tma_bar_ptr=pipe_V.producer_get_barrier(st_V))
                                st_V.advance()

                        nb_last = n_max - 1
                        if const_expr(self.has_qk):
                            pipe_K.producer_acquire(st_K)
                            cute.copy(tma_atom_Kt, tKtgKt[None, nb_last], tKtsKt[None, st_K.index], tma_bar_ptr=pipe_K.producer_get_barrier(st_K))
                            st_K.advance()
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_V.producer_acquire(st_V)
                            cute.copy(tma_atom_Vt, tVtgVt[None, split, nb_last], tVtsVt[None, st_V.index], tma_bar_ptr=pipe_V.producer_get_barrier(st_V))
                            st_V.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                if const_expr(self.has_qk):
                    pipe_Q.producer_tail(st_Q)
                    pipe_K.producer_tail(st_K)
                pipe_Qv.producer_tail(st_Qv)
                pipe_dO.producer_tail(st_dO)
                pipe_V.producer_tail(st_V)

            if warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(64)
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)

                tSrQv = tiled_mma_QvV.make_fragment_A(sQv)
                tSrdO = tiled_mma_QvV.make_fragment_A(sdO)
                tSrV = tiled_mma_QvV.make_fragment_B(sV)
                tDQrdS = tiled_mma_dSVt.make_fragment_A(sdS)
                tDQrVt = tiled_mma_dSVt.make_fragment_B(sVt)
                if const_expr(self.has_qk):
                    tSrQ = tiled_mma_QK.make_fragment_A(sQ)
                    tSrK = tiled_mma_QK.make_fragment_B(sK)
                    tDQrdS_k = tiled_mma_dSKt.make_fragment_A(sdS)
                    tDQrKt = tiled_mma_dSKt.make_fragment_B(sKt)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_Q = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_Q) if const_expr(self.has_qk) else None
                cs_Qv = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_Qv)
                cs_dO = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dO)
                cs_K = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_K) if const_expr(self.has_qk) else None
                cs_V = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_V)
                ps_S = pipeline.make_pipeline_state(Producer, stages=self.num_stages_S)
                ps_dP = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dP)
                cs_dS = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dS)
                ps_dQ = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dQ)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    raw_m_block, head_idx, batch_idx, _ = work_tile.tile_idx
                    cluster_m_block = (
                        num_m_blocks_dense - 1 - raw_m_block
                        if const_expr(self.is_causal and not self.has_cu_seqlens_q)
                        else raw_m_block
                    )
                    seqlen = SeqlenInfoCls(batch_idx)
                    n_min, n_max = block_info.get_n_block_min_max(seqlen, cluster_m_block)
                    num_n = n_max - n_min

                    if is_leader_cta:
                        pipe_dQ.producer_acquire(ps_dQ)
                        if num_n > 0:
                            if const_expr(self.has_qk):
                                pipe_Q.consumer_wait(cs_Q)
                            w_qv = cs_Qv.clone()
                            w_do = cs_dO.clone()
                            for _ in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_Qv.consumer_wait(w_qv)
                                w_qv.advance()
                                pipe_dO.consumer_wait(w_do)
                                w_do.advance()

                            # Prologue S(0), dP(0)
                            pipe_S.producer_acquire(ps_S)
                            pipe_dP.producer_acquire(ps_dP)
                            s_is_0 = ps_S.index == 0
                            if const_expr(self.has_qk):
                                pipe_K.consumer_wait(cs_K)
                                if s_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_S0,
                                        tSrQ[None, None, None, cs_Q.index], tSrK[None, None, None, cs_K.index],
                                        sQ[None, None, None, cs_Q.index], sK[None, None, None, cs_K.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QK.op, self.tmem_offset_S1,
                                        tSrQ[None, None, None, cs_Q.index], tSrK[None, None, None, cs_K.index],
                                        sQ[None, None, None, cs_Q.index], sK[None, None, None, cs_K.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                pipe_K.consumer_release(cs_K)
                                cs_K.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_V.consumer_wait(cs_V)
                                if s_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QvV.op, self.tmem_offset_S0,
                                        tSrQv[None, None, None, split], tSrV[None, None, None, cs_V.index],
                                        sQv[None, None, None, split], sV[None, None, None, cs_V.index],
                                        zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QvV.op, self.tmem_offset_S1,
                                        tSrQv[None, None, None, split], tSrV[None, None, None, cs_V.index],
                                        sQv[None, None, None, split], sV[None, None, None, cs_V.index],
                                        zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                    )
                                if const_expr(split == 1):
                                    pipe_S.producer_commit(ps_S)
                                    ps_S.advance()
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_QvV.op, self.tmem_offset_dP,
                                    tSrdO[None, None, None, split], tSrV[None, None, None, cs_V.index],
                                    sdO[None, None, None, split], sV[None, None, None, cs_V.index],
                                    zero_init=(split == 0), cta_group=self.cta_group_size,
                                )
                                if const_expr(split == 1):
                                    pipe_dP.producer_commit(ps_dP)
                                    ps_dP.advance()
                                pipe_V.consumer_release(cs_V)
                                cs_V.advance()

                            # Mainloop: S(t+1), dP(t+1) overlap Compute(t), then dQ(t)
                            for nb_idx in cutlass.range(num_n - 1, unroll=1):
                                is_first = nb_idx == 0
                                pipe_S.producer_acquire(ps_S)
                                s_is_0 = ps_S.index == 0
                                if const_expr(self.has_qk):
                                    pipe_K.consumer_wait(cs_K)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S0,
                                            tSrQ[None, None, None, cs_Q.index], tSrK[None, None, None, cs_K.index],
                                            sQ[None, None, None, cs_Q.index], sK[None, None, None, cs_K.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QK.op, self.tmem_offset_S1,
                                            tSrQ[None, None, None, cs_Q.index], tSrK[None, None, None, cs_K.index],
                                            sQ[None, None, None, cs_Q.index], sK[None, None, None, cs_K.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    pipe_K.consumer_release(cs_K)
                                    cs_K.advance()
                                pipe_dP.producer_acquire(ps_dP)
                                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                    pipe_V.consumer_wait(cs_V)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QvV.op, self.tmem_offset_S0,
                                            tSrQv[None, None, None, split], tSrV[None, None, None, cs_V.index],
                                            sQv[None, None, None, split], sV[None, None, None, cs_V.index],
                                            zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_QvV.op, self.tmem_offset_S1,
                                            tSrQv[None, None, None, split], tSrV[None, None, None, cs_V.index],
                                            sQv[None, None, None, split], sV[None, None, None, cs_V.index],
                                            zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                        )
                                    if const_expr(split == 1):
                                        pipe_S.producer_commit(ps_S)
                                        ps_S.advance()
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_QvV.op, self.tmem_offset_dP,
                                        tSrdO[None, None, None, split], tSrV[None, None, None, cs_V.index],
                                        sdO[None, None, None, split], sV[None, None, None, cs_V.index],
                                        zero_init=(split == 0), cta_group=self.cta_group_size,
                                    )
                                    if const_expr(split == 1):
                                        pipe_dP.producer_commit(ps_dP)
                                        ps_dP.advance()
                                    pipe_V.consumer_release(cs_V)
                                    cs_V.advance()

                                pipe_dS.consumer_wait(cs_dS)
                                if const_expr(self.has_qk):
                                    pipe_K.consumer_wait(cs_K)
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_dSKt.op, self.tmem_offset_dQr,
                                        tDQrdS_k[None, None, None, cs_dS.index], tDQrKt[None, None, None, cs_K.index],
                                        sdS[None, None, None, cs_dS.index], sKt[None, None, None, cs_K.index],
                                        zero_init=is_first, cta_group=self.cta_group_size,
                                    )
                                    pipe_K.consumer_release(cs_K)
                                    cs_K.advance()
                                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                    tmem_dq = self.tmem_offset_dQv0 if const_expr(split == 0) else self.tmem_offset_dQv1
                                    pipe_V.consumer_wait(cs_V)
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_dSVt.op, tmem_dq,
                                        tDQrdS[None, None, None, cs_dS.index], tDQrVt[None, None, None, cs_V.index],
                                        sdS[None, None, None, cs_dS.index], sVt[None, None, None, cs_V.index],
                                        zero_init=is_first, cta_group=self.cta_group_size,
                                    )
                                    pipe_V.consumer_release(cs_V)
                                    cs_V.advance()
                                pipe_dS.consumer_release(cs_dS)
                                cs_dS.advance()

                            # Epilogue accumulation for last block
                            last_zero_init = num_n == 1
                            pipe_dS.consumer_wait(cs_dS)
                            if const_expr(self.has_qk):
                                pipe_K.consumer_wait(cs_K)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_dSKt.op, self.tmem_offset_dQr,
                                    tDQrdS_k[None, None, None, cs_dS.index], tDQrKt[None, None, None, cs_K.index],
                                    sdS[None, None, None, cs_dS.index], sKt[None, None, None, cs_K.index],
                                    zero_init=last_zero_init, cta_group=self.cta_group_size,
                                )
                                pipe_K.consumer_release(cs_K)
                                cs_K.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                tmem_dq = self.tmem_offset_dQv0 if const_expr(split == 0) else self.tmem_offset_dQv1
                                pipe_V.consumer_wait(cs_V)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_dSVt.op, tmem_dq,
                                    tDQrdS[None, None, None, cs_dS.index], tDQrVt[None, None, None, cs_V.index],
                                    sdS[None, None, None, cs_dS.index], sVt[None, None, None, cs_V.index],
                                    zero_init=last_zero_init, cta_group=self.cta_group_size,
                                )
                                pipe_V.consumer_release(cs_V)
                                cs_V.advance()
                            pipe_dS.consumer_release(cs_dS)
                            cs_dS.advance()

                            if const_expr(self.has_qk):
                                pipe_Q.consumer_release(cs_Q)
                                cs_Q.advance()
                            for _ in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_Qv.consumer_release(cs_Qv)
                                cs_Qv.advance()
                                pipe_dO.consumer_release(cs_dO)
                                cs_dO.advance()

                        pipe_dQ.producer_commit(ps_dQ)
                        ps_dQ.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                if is_leader_cta:
                    pipe_S.producer_tail(ps_S)
                    pipe_dP.producer_tail(ps_dP)
                    pipe_dQ.producer_tail(ps_dQ)
                tmem.relinquish_alloc_permit()
                self.tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr)

            if warp_idx < 4:
                cute.arch.setmaxregister_increase(232)
                tidx = cute.arch.thread_idx()[0]
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)
                tStS0 = cute.make_tensor(tmem_ptr + self.tmem_offset_S0, tStS_fake.layout)
                tStS1 = cute.make_tensor(tmem_ptr + self.tmem_offset_S1, tStS_fake.layout)
                tStDP = cute.make_tensor(tmem_ptr + self.tmem_offset_dP, tStS_fake.layout)
                tDQv0 = cute.make_tensor(tmem_ptr + self.tmem_offset_dQv0, tDQv_fake.layout)
                tDQv1 = cute.make_tensor(tmem_ptr + self.tmem_offset_dQv1, tDQv_fake.layout)
                tDQr = cute.make_tensor(tmem_ptr + self.tmem_offset_dQr, tDQr_fake.layout) if const_expr(self.has_qk) else None

                tS0Acc = tStS0[(None, None), 0, 0]
                tS1Acc = tStS1[(None, None), 0, 0]
                tDPAcc = tStDP[(None, None), 0, 0]
                cS = cute.make_identity_tensor(self.mma_tiler_QvV[:2])
                tScS = thr_mma_QvV.partition_C(cS)[(None, None), 0, 0]

                tmem_load_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.dtype_acc
                )
                tmem_load_S = tcgen05.make_tmem_copy(tmem_load_atom, tS0Acc)
                thr_tmem_S = tmem_load_S.get_slice(tidx)
                tStS0_t2r = thr_tmem_S.partition_S(tS0Acc)
                tStS1_t2r = thr_tmem_S.partition_S(tS1Acc)
                tStDP_t2r = thr_tmem_S.partition_S(tDPAcc)
                tScS_t2r = thr_tmem_S.partition_D(tScS)
                tSrS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrDP = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrdS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_ab)

                smem_store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
                smem_store_dS = cute.make_tiled_copy_D(smem_store_atom, tmem_load_S)
                thr_store_dS = smem_store_dS.get_slice(tidx)
                sdS_mnp = cute.composition(
                    sdS, cute.make_ordered_layout((self.cta_tile_m, self.tile_n, self.num_stages_dS), order=(0, 1, 2))
                )
                sdS_view = thr_store_dS.partition_D(sdS_mnp)
                rdS_view = thr_store_dS.retile(tSrdS)

                tDQv0_acc = tDQv0[(None, None), 0, 0]
                tDQv1_acc = tDQv1[(None, None), 0, 0]
                cDQvi = cute.make_identity_tensor(self.mma_tiler_dSVt[:2])
                tmem_load_dQv = tcgen05.make_tmem_copy(tmem_load_atom, tDQv0_acc)
                thr_tmem_dQv = tmem_load_dQv.get_slice(tidx)
                tDQv0_t2r = thr_tmem_dQv.partition_S(tDQv0_acc)
                tDQv1_t2r = thr_tmem_dQv.partition_S(tDQv1_acc)
                tDQvc_t2r = thr_tmem_dQv.partition_D(thr_mma_dSVt.partition_C(cDQvi)[(None, None), 0, 0])
                thr_r2g_dQv = tiled_copy_dQv_r2g.get_slice(tidx)
                tDQvr_f32 = cute.make_rmem_tensor(tDQvc_t2r.shape, self.dtype_acc)
                tDQvr_r2g_f32 = thr_r2g_dQv.retile(tDQvr_f32)
                tDQvr_r2g = cute.make_rmem_tensor_like(tDQvr_r2g_f32, self.dtype_ab)

                if const_expr(self.has_qk):
                    tDQr_acc = tDQr[(None, None), 0, 0]
                    cDQr = cute.make_identity_tensor(self.mma_tiler_dSKt[:2])
                    tmem_load_dQr = tcgen05.make_tmem_copy(tmem_load_atom, tDQr_acc)
                    thr_tmem_dQr = tmem_load_dQr.get_slice(tidx)
                    tDQr_t2r = thr_tmem_dQr.partition_S(tDQr_acc)
                    tDQrc_t2r = thr_tmem_dQr.partition_D(thr_mma_dSKt.partition_C(cDQr)[(None, None), 0, 0])
                    thr_r2g_dQr = tiled_copy_dQr_r2g.get_slice(tidx)
                    tDQrr_f32 = cute.make_rmem_tensor(tDQrc_t2r.shape, self.dtype_acc)
                    tDQrr_r2g_f32 = thr_r2g_dQr.retile(tDQrr_f32)
                    tDQrr_r2g = cute.make_rmem_tensor_like(tDQrr_r2g_f32, self.dtype_ab)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_S = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_S)
                cs_dP = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dP)
                ps_dS = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dS)
                cs_dQ = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dQ)

                row_local = tidx % self.cta_tile_m
                ncol = const_expr(cute.size(tScS_t2r.shape))

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    raw_m_block, head_idx, batch_idx, _ = work_tile.tile_idx
                    cluster_m_block = (
                        num_m_blocks_dense - 1 - raw_m_block
                        if const_expr(self.is_causal and not self.has_cu_seqlens_q)
                        else raw_m_block
                    )
                    cta_m_block = cluster_m_block * self.cta_group_size + cta_rank_in_cluster
                    seqlen = SeqlenInfoCls(batch_idx)
                    n_min, n_max = block_info.get_n_block_min_max(seqlen, cluster_m_block)
                    num_n = n_max - n_min
                    seqlen_q_packed = (
                        seqlen.seqlen_q * self.qhead_per_kvhead if const_expr(self.pack_gqa) else seqlen.seqlen_q
                    )

                    if const_expr(not seqlen.has_cu_seqlens_q):
                        mLSE_cur = mLSE[None, head_idx, batch_idx]
                        mdPsum_cur = mdPsum[None, head_idx, batch_idx]
                    else:
                        q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                        mLSE_cur = cute.domain_offset((q_off,), mLSE[None, head_idx])
                        mdPsum_cur = cute.domain_offset((q_off,), mdPsum[None, head_idx])
                    gLSE = cute.local_tile(mLSE_cur, (self.cta_tile_m,), (cta_m_block,))
                    gdPsum = cute.local_tile(mdPsum_cur, (self.cta_tile_m,), (cta_m_block,))
                    if tidx < self.cta_tile_m:
                        r_abs = cta_m_block * self.cta_tile_m + tidx
                        if r_abs < seqlen_q_packed:
                            sLSE[tidx] = gLSE[tidx] * Float32(_LOG2_E)
                            sdPsum[tidx] = gdPsum[tidx]
                        else:
                            sLSE[tidx] = Float32(0.0)
                            sdPsum[tidx] = Float32(0.0)
                    self.compute_barrier.arrive_and_wait()

                    lse_log2_row = sLSE[row_local]
                    dpsum_row = sdPsum[row_local]
                    row_packed_abs = cta_m_block * self.cta_tile_m + row_local
                    q_pos = row_packed_abs // self.qhead_per_kvhead if const_expr(self.pack_gqa) else row_packed_abs
                    row_valid = row_packed_abs < seqlen_q_packed and lse_log2_row > Float32(-1.0e30)
                    k_causal_limit = q_pos + 1 if const_expr(self.is_causal) else seqlen.seqlen_k
                    k_limit = min(seqlen.seqlen_k, k_causal_limit)

                    for nb_idx in cutlass.range(num_n, unroll=1):
                        nb = n_min + nb_idx
                        k_base = nb * self.tile_n

                        pipe_S.consumer_wait(cs_S)
                        if cs_S.index == 0:
                            cute.copy(thr_tmem_S, tStS0_t2r, tSrS)
                        else:
                            cute.copy(thr_tmem_S, tStS1_t2r, tSrS)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_S.consumer_release(cs_S)
                        cs_S.advance()

                        pipe_dP.consumer_wait(cs_dP)
                        cute.copy(thr_tmem_S, tStDP_t2r, tSrDP)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_dP.consumer_release(cs_dP)
                        cs_dP.advance()

                        if row_valid and (k_base + self.tile_n <= k_limit):
                            for i in cutlass.range_constexpr(ncol):
                                p_val = cute.math.exp2(
                                    tSrS[i] * softmax_scale_log2 - lse_log2_row, fastmath=True
                                )
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - dpsum_row)
                        else:
                            for i in cutlass.range_constexpr(ncol):
                                k_pos = k_base + tScS_t2r[i][1]
                                valid = row_valid and (k_pos < k_limit)
                                s_val = tSrS[i] * softmax_scale_log2 - lse_log2_row
                                p_val = cute.math.exp2(s_val, fastmath=True) if valid else Float32(0.0)
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - dpsum_row)
                        tSrdS.store(tSrDP.load().to(self.dtype_ab))

                        pipe_dS.producer_acquire(ps_dS)
                        cute.copy(thr_store_dS, rdS_view, sdS_view[None, None, None, ps_dS.index])
                        cute.arch.fence_view_async_shared()
                        pipe_dS.producer_commit(ps_dS)
                        ps_dS.advance()

                    pipe_dQ.consumer_wait(cs_dQ)
                    mdQv_cur = seqlen.offset_batch_Q(mdQv, batch_idx, dim=3)[None, None, head_idx]
                    gdQv = cute.local_tile(
                        mdQv_cur, (self.cta_tile_m, self.hdimv // self.num_hdimv_splits), (cta_m_block, None)
                    )
                    tgdQv = thr_r2g_dQv.partition_D(gdQv)
                    row_out_valid = row_packed_abs < seqlen_q_packed

                    for split in cutlass.range_constexpr(self.num_hdimv_splits):
                        t_src = tDQv0_t2r if const_expr(split == 0) else tDQv1_t2r
                        if num_n > 0:
                            cute.copy(thr_tmem_dQv, t_src, tDQvr_f32)
                        else:
                            tDQvr_f32.fill(0.0)
                        tDQvr_r2g.store(tDQvr_r2g_f32.load().to(self.dtype_ab))
                        if row_out_valid:
                            cute.copy(thr_r2g_dQv, tDQvr_r2g, tgdQv[None, None, None, split])

                    if const_expr(self.has_qk):
                        mdQ_cur = seqlen.offset_batch_Q(mdQ, batch_idx, dim=3)[None, None, head_idx]
                        gdQ = cute.local_tile(mdQ_cur, (self.cta_tile_m, self.hdim), (cta_m_block, 0))
                        tgdQ = thr_r2g_dQr.partition_D(gdQ)
                        if num_n > 0:
                            cute.copy(thr_tmem_dQr, tDQr_t2r, tDQrr_f32)
                        else:
                            tDQrr_f32.fill(0.0)
                        tDQrr_r2g.store(tDQrr_r2g_f32.load().to(self.dtype_ab))
                        if row_out_valid:
                            cute.copy(thr_r2g_dQr, tDQrr_r2g, tgdQ)

                    cute.arch.fence_view_async_tmem_load()
                    pipe_dQ.consumer_release(cs_dQ)
                    cs_dQ.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                pipe_dS.producer_tail(ps_dS)
                self.tmem_alloc_barrier.arrive()

            if warp_idx >= 6:
                cute.arch.setmaxregister_decrease(24)

    class _MLABackwardDKDVSm100:
        """General atomic-free 2CTA SM100/SM103 fused MLA backward dK_rope + dV kernel (software-pipelined)."""

        ptxas_options = "--ptxas-options=-O2"

        def __init__(
            self,
            *,
            is_causal: bool = True,
            pack_gqa: bool = True,
            qhead_per_kvhead: int = 8,
            nheads_kv: int = 2,
            hdim: int = 128,
            hdimv: int = 512,
            has_cu_seqlens_k: bool = False,
            has_qk: bool = True,
        ):
            self.is_causal = is_causal
            self.pack_gqa = pack_gqa and qhead_per_kvhead > 1
            self.qhead_per_kvhead = qhead_per_kvhead
            self.nheads_kv = nheads_kv
            self.hdim = hdim
            self.hdimv = hdimv
            self.has_cu_seqlens_k = has_cu_seqlens_k
            self.has_qk = has_qk

            self.cta_group = tcgen05.CtaGroup.TWO
            self.cta_group_size = 2
            self.cluster_shape_mn = (2, 1)
            self.cluster_shape_mnk = (2, 1, 1)

            self.cta_tile_n = _BWD_CTA_TILE
            self.cluster_tile_n = _BWD_CLUSTER_TILE
            self.tile_m = _BWD_TILE_K
            self.num_hdimv_splits = 2
            assert not self.pack_gqa or self.tile_m % self.qhead_per_kvhead == 0

            self.TileScheduler = SingleTileVarlenScheduler if has_cu_seqlens_k else SingleTileScheduler
            self.scheduling_mode = SchedulingMode.STATIC

            self.num_compute_threads = 128
            self.load_warp_id = 4
            self.mma_warp_id = 5
            self.num_threads = 256

            self.mma_tiler_KQ = (self.cluster_tile_n, self.tile_m, self.hdim)
            self.mma_tiler_VQv = (self.cluster_tile_n, self.tile_m, self.hdimv // self.num_hdimv_splits)
            self.mma_tiler_PdOt = (self.cluster_tile_n, self.hdimv // self.num_hdimv_splits, self.tile_m)
            self.mma_tiler_dSQt = (self.cluster_tile_n, self.hdim, self.tile_m)

            self.num_stages_K = 1
            self.num_stages_V = 2
            self.num_stages_Q = 2
            self.num_stages_QdO = 2
            self.num_stages_S = 2
            self.num_stages_dP = 1
            self.num_stages_P = 1
            self.num_stages_dS = 1
            self.num_stages_dKV = 1

            self.dtype_acc = Float32
            self.tmem_alloc_cols = 512
            self.tmem_cols_dVi = (self.hdimv // self.num_hdimv_splits) // self.cta_group_size
            self.tmem_cols_dKr = (self.hdim // self.cta_group_size) if self.has_qk else 0
            self.tmem_cols_S = self.tile_m // self.cta_group_size
            self.tmem_offset_dV0 = 0
            self.tmem_offset_dV1 = self.tmem_cols_dVi
            self.tmem_offset_dKr = 2 * self.tmem_cols_dVi
            self.tmem_offset_S0 = self.tmem_offset_dKr + self.tmem_cols_dKr
            self.tmem_offset_S1 = self.tmem_offset_S0 + self.tmem_cols_S
            self.tmem_offset_dP = self.tmem_offset_S1 + self.tmem_cols_S
            assert self.tmem_offset_dP + self.tmem_cols_S <= self.tmem_alloc_cols

        def _get_shared_storage_cls(self):
            align = 128

            def smem_range(dtype, layout, disabled=False):
                if disabled:
                    return cute.struct.MemRange[dtype, 0]
                return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], align]

            def mbar(n):
                return cute.struct.MemRange[Int64, 2 * n]

            sK_s = smem_range(self.dtype_ab, self.sK_layout_staged, not self.has_qk)
            sV_s = smem_range(self.dtype_ab, self.sV_layout_staged)
            sQ_s = smem_range(self.dtype_ab, self.sQ_layout_staged, not self.has_qk)
            sQdO_s = smem_range(self.dtype_ab, self.sQdO_layout_staged)
            sP_s = smem_range(self.dtype_ab, self.sP_layout_staged)
            sdS_s = smem_range(self.dtype_ab, self.sdS_layout_staged)
            sStats_s = cute.struct.MemRange[Float32, 2 * self.tile_m]

            mbar_K_s = mbar(self.num_stages_K)
            mbar_V_s = mbar(self.num_stages_V)
            mbar_Q_s = mbar(self.num_stages_Q)
            mbar_QdO_s = mbar(self.num_stages_QdO)
            mbar_S_s = mbar(self.num_stages_S)
            mbar_dP_s = mbar(self.num_stages_dP)
            mbar_P_s = mbar(self.num_stages_P)
            mbar_dS_s = mbar(self.num_stages_dS)
            mbar_dKV_s = mbar(self.num_stages_dKV)

            @cute.struct
            class SharedStorage:
                mbar_K: mbar_K_s
                mbar_V: mbar_V_s
                mbar_Q: mbar_Q_s
                mbar_QdO: mbar_QdO_s
                mbar_S: mbar_S_s
                mbar_dP: mbar_dP_s
                mbar_P: mbar_P_s
                mbar_dS: mbar_dS_s
                mbar_dKV: mbar_dKV_s
                tmem_dealloc_mbar: Int64
                tmem_holding_buf: Int32
                sLSE: sStats_s
                sdPsum: sStats_s
                sV: sV_s
                sK: sK_s
                sQdO: sQdO_s
                sQ: sQ_s
                sP: sP_s
                sdS: sdS_s

            return SharedStorage

        @cute.jit
        def __call__(
            self,
            mQ: Optional[cute.Tensor],
            mQv: cute.Tensor,
            mK: Optional[cute.Tensor],
            mV: cute.Tensor,
            mdO: cute.Tensor,
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdK: Optional[cute.Tensor],
            mdV: cute.Tensor,
            softmax_scale: Float32,
            mCuSeqlensQ: Optional[cute.Tensor] = None,
            mCuSeqlensK: Optional[cute.Tensor] = None,
            stream: cuda.CUstream = None,
        ):
            self.dtype_ab = mV.element_type
            def new_stride(t):
                return (
                    *(cute.assume(s, divby=128 // t.element_type.width) for s in t.stride[:-1]),
                    t.stride[-1],
                )
            mQ, mQv, mK, mV, mdO, mdK, mdV = [
                cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=new_stride(t)))
                if t is not None
                else None
                for t in (mQ, mQv, mK, mV, mdO, mdK, mdV)
            ]

            qo_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
            kv_perm = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
            lse_perm = [1, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 1]
            t_perm = [1, 0, 2, 3] if const_expr(mCuSeqlensQ is None) else [1, 0, 2]

            mQ, mQv, mdO = [
                cute.make_tensor(t.iterator, cute.select(t.layout, mode=qo_perm)) if t is not None else None
                for t in (mQ, mQv, mdO)
            ]
            mK, mV, mdK, mdV = [
                cute.make_tensor(t.iterator, cute.select(t.layout, mode=kv_perm)) if t is not None else None
                for t in (mK, mV, mdK, mdV)
            ]
            mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=lse_perm))
            mdPsum = cute.make_tensor(mdPsum.iterator, cute.select(mdPsum.layout, mode=lse_perm))

            if const_expr(self.pack_gqa):
                mQ, mQv, mdO = [
                    pack_gqa_layout(t, self.qhead_per_kvhead, self.nheads_kv, head_idx=2) if t is not None else None
                    for t in (mQ, mQv, mdO)
                ]
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)
                mdPsum = pack_gqa_layout(mdPsum, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)

            mQt = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=t_perm)) if mQ is not None else None
            mQvt = cute.make_tensor(mQv.iterator, cute.select(mQv.layout, mode=t_perm))
            mdOt = cute.make_tensor(mdO.iterator, cute.select(mdO.layout, mode=t_perm))

            K_maj = cute.nvgpu.OperandMajorMode.K
            MN_maj = cute.nvgpu.OperandMajorMode.MN
            SMEM = tcgen05.OperandSource.SMEM

            tiled_mma_KQ = (
                sm100_utils.make_trivial_tiled_mma(
                    self.dtype_ab, self.dtype_ab, K_maj, K_maj, self.dtype_acc, self.cta_group, self.mma_tiler_KQ[:2], SMEM
                )
                if const_expr(self.has_qk)
                else None
            )
            tiled_mma_VQv = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, K_maj, self.dtype_acc, self.cta_group, self.mma_tiler_VQv[:2], SMEM
            )
            tiled_mma_PdOt = sm100_utils.make_trivial_tiled_mma(
                self.dtype_ab, self.dtype_ab, K_maj, MN_maj, self.dtype_acc, self.cta_group, self.mma_tiler_PdOt[:2], SMEM
            )
            tiled_mma_dSQt = (
                sm100_utils.make_trivial_tiled_mma(
                    self.dtype_ab, self.dtype_ab, K_maj, MN_maj, self.dtype_acc, self.cta_group, self.mma_tiler_dSQt[:2], SMEM
                )
                if const_expr(self.has_qk)
                else None
            )

            self.sV_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_VQv, mma_tiler_mnk=self.mma_tiler_VQv, a_dtype=self.dtype_ab, num_stages=self.num_stages_V
            )
            self.sV_layout = cute.select(self.sV_layout_staged, mode=[0, 1, 2])
            self.sQdO_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_VQv, mma_tiler_mnk=self.mma_tiler_VQv, b_dtype=self.dtype_ab, num_stages=self.num_stages_QdO
            )
            self.sQdO_layout = cute.select(self.sQdO_layout_staged, mode=[0, 1, 2])
            self.sQdOt_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma=tiled_mma_PdOt, mma_tiler_mnk=self.mma_tiler_PdOt, b_dtype=self.dtype_ab, num_stages=self.num_stages_QdO
            )
            self.sQdOt_layout = cute.select(self.sQdOt_layout_staged, mode=[0, 1, 2])
            self.sP_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_PdOt, mma_tiler_mnk=self.mma_tiler_PdOt, a_dtype=self.dtype_ab, num_stages=self.num_stages_P
            )
            self.sdS_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma=tiled_mma_PdOt, mma_tiler_mnk=self.mma_tiler_PdOt, a_dtype=self.dtype_ab, num_stages=self.num_stages_dS
            )

            if const_expr(self.has_qk):
                self.sK_layout_staged = sm100_utils.make_smem_layout_a(
                    tiled_mma=tiled_mma_KQ, mma_tiler_mnk=self.mma_tiler_KQ, a_dtype=self.dtype_ab, num_stages=self.num_stages_K
                )
                self.sK_layout = cute.select(self.sK_layout_staged, mode=[0, 1, 2])
                self.sQ_layout_staged = sm100_utils.make_smem_layout_b(
                    tiled_mma=tiled_mma_KQ, mma_tiler_mnk=self.mma_tiler_KQ, b_dtype=self.dtype_ab, num_stages=self.num_stages_Q
                )
                self.sQ_layout = cute.select(self.sQ_layout_staged, mode=[0, 1, 2])
                self.sQt_layout_staged = sm100_utils.make_smem_layout_b(
                    tiled_mma=tiled_mma_dSQt, mma_tiler_mnk=self.mma_tiler_dSQt, b_dtype=self.dtype_ab, num_stages=self.num_stages_Q
                )
                self.sQt_layout = cute.select(self.sQt_layout_staged, mode=[0, 1, 2])
                self.tma_bytes_K = cute.size_in_bytes(self.dtype_ab, self.sK_layout) * self.cta_group_size
                self.tma_bytes_Q = cute.size_in_bytes(self.dtype_ab, self.sQ_layout) * self.cta_group_size
            else:
                self.sK_layout_staged = self.sQ_layout_staged = self.sQt_layout_staged = None
                self.sK_layout = self.sQ_layout = self.sQt_layout = None
                self.tma_bytes_K = self.tma_bytes_Q = 0

            self.tma_bytes_V = cute.size_in_bytes(self.dtype_ab, self.sV_layout) * self.cta_group_size
            self.tma_bytes_QdO = cute.size_in_bytes(self.dtype_ab, self.sQdO_layout) * self.cta_group_size

            tma_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
            cta_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.cluster_shape_mnk), (tiled_mma_VQv.thr_id.shape,)
            )
            cta_shape = cta_layout_vmnk.shape

            tma_atom_V, tma_tensor_V = cute.nvgpu.make_tiled_tma_atom_A(
                tma_op, mV, self.sV_layout, self.mma_tiler_VQv, tiled_mma_VQv, cta_shape
            )
            tma_atom_Qv, tma_tensor_Qv = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQv, self.sQdO_layout, self.mma_tiler_VQv, tiled_mma_VQv, cta_shape
            )
            tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mdO, self.sQdO_layout, self.mma_tiler_VQv, tiled_mma_VQv, cta_shape
            )
            tma_atom_dOt, tma_tensor_dOt = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mdOt, self.sQdOt_layout, self.mma_tiler_PdOt, tiled_mma_PdOt, cta_shape
            )
            tma_atom_Qvt, tma_tensor_Qvt = cute.nvgpu.make_tiled_tma_atom_B(
                tma_op, mQvt, self.sQdOt_layout, self.mma_tiler_PdOt, tiled_mma_PdOt, cta_shape
            )
            if const_expr(self.has_qk):
                tma_atom_K, tma_tensor_K = cute.nvgpu.make_tiled_tma_atom_A(
                    tma_op, mK, self.sK_layout, self.mma_tiler_KQ, tiled_mma_KQ, cta_shape
                )
                tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mQ, self.sQ_layout, self.mma_tiler_KQ, tiled_mma_KQ, cta_shape
                )
                tma_atom_Qt, tma_tensor_Qt = cute.nvgpu.make_tiled_tma_atom_B(
                    tma_op, mQt, self.sQt_layout, self.mma_tiler_dSQt, tiled_mma_dSQt, cta_shape
                )
            else:
                tma_atom_K = tma_tensor_K = tma_atom_Q = tma_tensor_Q = tma_atom_Qt = tma_tensor_Qt = None

            atom_r2g = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
            thr_layout_r2g = cute.make_layout((64, 2), stride=(1, 64))
            tiled_copy_dV_r2g = cute.make_tiled_copy_tv(
                atom=atom_r2g,
                thr_layout=thr_layout_r2g,
                val_layout=cute.make_layout((1, self.hdimv // self.num_hdimv_splits // self.cta_group_size)),
            )
            tiled_copy_dKr_r2g = (
                cute.make_tiled_copy_tv(
                    atom=atom_r2g,
                    thr_layout=thr_layout_r2g,
                    val_layout=cute.make_layout((1, self.hdim // self.cta_group_size)),
                )
                if const_expr(self.has_qk)
                else None
            )

            SharedStorage = self._get_shared_storage_cls()

            batch_for_sched = (
                cute.size(mV.shape[3]) if const_expr(mCuSeqlensK is None) else cute.size(mCuSeqlensK.shape[0] - 1)
            )
            num_n_blocks = cute.ceil_div(cute.size(mV.shape[0]), self.cluster_tile_n)
            tile_sched_args = TileSchedulerArguments(
                num_block=num_n_blocks,
                num_head=cute.size(mV.shape[2]),
                num_batch=batch_for_sched,
                num_splits=1,
                seqlen_k=cute.size(mQv.shape[0]),
                headdim=self.hdim,
                headdim_v=self.hdimv,
                total_q=(
                    cute.size(mV.shape[0])
                    if const_expr(mCuSeqlensK is not None)
                    else cute.size(mV.shape[0]) * cute.size(mV.shape[3])
                ),
                tile_shape_mn=(self.cta_tile_n, self.tile_m),
                mCuSeqlensQ=mCuSeqlensK,
                mSeqUsedQ=None,
                qhead_per_kvhead_packgqa=1,
                element_size=self.dtype_ab.width // 8,
                is_persistent=False,
                lpt=False,
                is_split_kv=False,
                cluster_shape_mn=self.cluster_shape_mn,
                use_cluster_idx=True,
            )
            tile_sched_params = self.TileScheduler.to_underlying_arguments(
                tile_sched_args, scheduling_mode=self.scheduling_mode
            )
            grid_dim = self.TileScheduler.get_grid_shape(tile_sched_params)

            self.compute_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.num_compute_threads)
            self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_compute_threads + 32)

            self.kernel(
                tma_tensor_Q,
                tma_tensor_Qt,
                tma_tensor_Qv,
                tma_tensor_Qvt,
                tma_tensor_K,
                tma_tensor_V,
                tma_tensor_dO,
                tma_tensor_dOt,
                mLSE,
                mdPsum,
                mdK,
                mdV,
                mCuSeqlensQ,
                mCuSeqlensK,
                tma_atom_Q,
                tma_atom_Qt,
                tma_atom_Qv,
                tma_atom_Qvt,
                tma_atom_K,
                tma_atom_V,
                tma_atom_dO,
                tma_atom_dOt,
                tiled_mma_KQ,
                tiled_mma_VQv,
                tiled_mma_PdOt,
                tiled_mma_dSQt,
                tiled_copy_dV_r2g,
                tiled_copy_dKr_r2g,
                self.sK_layout_staged,
                self.sV_layout_staged,
                self.sQ_layout_staged,
                self.sQt_layout_staged,
                self.sQdO_layout_staged,
                self.sQdOt_layout_staged,
                self.sP_layout_staged,
                self.sdS_layout_staged,
                cta_layout_vmnk,
                tile_sched_params,
                SharedStorage,
                softmax_scale,
                Float32(softmax_scale * _LOG2_E),
            ).launch(
                grid=grid_dim,
                block=[self.num_threads, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mQ: Optional[cute.Tensor],
            mQt: Optional[cute.Tensor],
            mQv: cute.Tensor,
            mQvt: cute.Tensor,
            mK: Optional[cute.Tensor],
            mV: cute.Tensor,
            mdO: cute.Tensor,
            mdOt: cute.Tensor,
            mLSE: cute.Tensor,
            mdPsum: cute.Tensor,
            mdK: Optional[cute.Tensor],
            mdV: cute.Tensor,
            mCuSeqlensQ: Optional[cute.Tensor],
            mCuSeqlensK: Optional[cute.Tensor],
            tma_atom_Q: Optional[cute.CopyAtom],
            tma_atom_Qt: Optional[cute.CopyAtom],
            tma_atom_Qv: cute.CopyAtom,
            tma_atom_Qvt: cute.CopyAtom,
            tma_atom_K: Optional[cute.CopyAtom],
            tma_atom_V: cute.CopyAtom,
            tma_atom_dO: cute.CopyAtom,
            tma_atom_dOt: cute.CopyAtom,
            tiled_mma_KQ: Optional[cute.TiledMma],
            tiled_mma_VQv: cute.TiledMma,
            tiled_mma_PdOt: cute.TiledMma,
            tiled_mma_dSQt: Optional[cute.TiledMma],
            tiled_copy_dV_r2g: cute.TiledCopy,
            tiled_copy_dKr_r2g: Optional[cute.TiledCopy],
            sK_layout_staged: Optional[cute.ComposedLayout],
            sV_layout_staged: cute.ComposedLayout,
            sQ_layout_staged: Optional[cute.ComposedLayout],
            sQt_layout_staged: Optional[cute.ComposedLayout],
            sQdO_layout_staged: cute.ComposedLayout,
            sQdOt_layout_staged: cute.ComposedLayout,
            sP_layout_staged: cute.ComposedLayout,
            sdS_layout_staged: cute.ComposedLayout,
            cta_layout_vmnk: cute.Layout,
            tile_sched_params,
            SharedStorage: cutlass.Constexpr,
            softmax_scale: Float32,
            softmax_scale_log2: Float32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            is_leader_cta = cta_rank_in_cluster == 0
            mma_tile_coord_v = cta_rank_in_cluster % cute.size(tiled_mma_VQv.thr_id.shape)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            tmem = cutlass.utils.TmemAllocator(
                storage.tmem_holding_buf,
                barrier_for_retrieve=self.tmem_alloc_barrier,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
            )

            if warp_idx == self.load_warp_id:
                cpasync.prefetch_descriptor(tma_atom_V)
                cpasync.prefetch_descriptor(tma_atom_Qv)
                cpasync.prefetch_descriptor(tma_atom_dO)
                cpasync.prefetch_descriptor(tma_atom_dOt)
                cpasync.prefetch_descriptor(tma_atom_Qvt)
                if const_expr(self.has_qk):
                    cpasync.prefetch_descriptor(tma_atom_K)
                    cpasync.prefetch_descriptor(tma_atom_Q)
                    cpasync.prefetch_descriptor(tma_atom_Qt)

            tma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            mma_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            comp_cluster = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_compute_threads * self.cta_group_size
            )

            def mk_pipe(cls, ptr, n, prod, cons, tx=None):
                return cls.create(
                    barrier_storage=ptr.data_ptr(),
                    num_stages=n,
                    producer_group=prod,
                    consumer_group=cons,
                    defer_sync=True,
                    cta_layout_vmnk=cta_layout_vmnk,
                    **({"tx_count": tx} if tx is not None else {}),
                )

            TmaUmma = pipeline.PipelineTmaUmma
            UmmaAsync = pipeline.PipelineUmmaAsync
            AsyncUmma = pipeline.PipelineAsyncUmma

            pipe_K = (
                mk_pipe(TmaUmma, storage.mbar_K, self.num_stages_K, tma_grp, mma_grp, self.tma_bytes_K)
                if const_expr(self.has_qk)
                else None
            )
            pipe_V = mk_pipe(TmaUmma, storage.mbar_V, self.num_stages_V, tma_grp, mma_grp, self.tma_bytes_V)
            pipe_Q = (
                mk_pipe(TmaUmma, storage.mbar_Q, self.num_stages_Q, tma_grp, mma_grp, self.tma_bytes_Q)
                if const_expr(self.has_qk)
                else None
            )
            pipe_QdO = mk_pipe(TmaUmma, storage.mbar_QdO, self.num_stages_QdO, tma_grp, mma_grp, self.tma_bytes_QdO)
            pipe_S = mk_pipe(UmmaAsync, storage.mbar_S, self.num_stages_S, mma_grp, comp_cluster)
            pipe_dP = mk_pipe(UmmaAsync, storage.mbar_dP, self.num_stages_dP, mma_grp, comp_cluster)
            pipe_P = mk_pipe(AsyncUmma, storage.mbar_P, self.num_stages_P, comp_cluster, mma_grp)
            pipe_dS = mk_pipe(AsyncUmma, storage.mbar_dS, self.num_stages_dS, comp_cluster, mma_grp)
            pipe_dKV = mk_pipe(UmmaAsync, storage.mbar_dKV, self.num_stages_dKV, mma_grp, comp_cluster)

            pipeline.pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

            sV = storage.sV.get_tensor(sV_layout_staged.outer, swizzle=sV_layout_staged.inner)
            sQdO = storage.sQdO.get_tensor(sQdO_layout_staged.outer, swizzle=sQdO_layout_staged.inner)
            sQdOt = storage.sQdO.get_tensor(sQdOt_layout_staged.outer, swizzle=sQdOt_layout_staged.inner)
            sP = storage.sP.get_tensor(sP_layout_staged.outer, swizzle=sP_layout_staged.inner)
            sdS = storage.sdS.get_tensor(sdS_layout_staged.outer, swizzle=sdS_layout_staged.inner)
            if const_expr(self.has_qk):
                sK = storage.sK.get_tensor(sK_layout_staged.outer, swizzle=sK_layout_staged.inner)
                sQ = storage.sQ.get_tensor(sQ_layout_staged.outer, swizzle=sQ_layout_staged.inner)
                sQt = storage.sQ.get_tensor(sQt_layout_staged.outer, swizzle=sQt_layout_staged.inner)
            else:
                sK = sQ = sQt = None
            sLSE = storage.sLSE.get_tensor(cute.make_layout((self.tile_m, 2)))
            sdPsum = storage.sdPsum.get_tensor(cute.make_layout((self.tile_m, 2)))

            thr_mma_VQv = tiled_mma_VQv.get_slice(mma_tile_coord_v)
            thr_mma_PdOt = tiled_mma_PdOt.get_slice(mma_tile_coord_v)
            thr_mma_KQ = tiled_mma_KQ.get_slice(mma_tile_coord_v) if const_expr(self.has_qk) else None
            thr_mma_dSQt = tiled_mma_dSQt.get_slice(mma_tile_coord_v) if const_expr(self.has_qk) else None

            tStS_fake = thr_mma_VQv.make_fragment_C(thr_mma_VQv.partition_shape_C(self.mma_tiler_VQv[:2]))
            tDV_fake = thr_mma_PdOt.make_fragment_C(thr_mma_PdOt.partition_shape_C(self.mma_tiler_PdOt[:2]))
            tDKr_fake = (
                thr_mma_dSQt.make_fragment_C(thr_mma_dSQt.partition_shape_C(self.mma_tiler_dSQt[:2]))
                if const_expr(self.has_qk)
                else None
            )

            SeqlenInfoCls = partial(
                SeqlenInfoQK.create,
                seqlen_q_static=mQv.shape[0] if const_expr(not self.pack_gqa) else mQv.shape[0][1],
                seqlen_k_static=mV.shape[0],
                tile_m=self.cta_tile_n,
                tile_n=self.tile_m,
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mSeqUsedQ=None,
                mSeqUsedK=None,
            )
            tile_scheduler = self.TileScheduler.create(tile_sched_params)
            assert isinstance(tile_scheduler, TileSchedulerProtocol)

            pipeline.pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

            pack_factor = self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1

            if warp_idx == self.load_warp_id:
                cute.arch.setmaxregister_decrease(64)
                Producer = pipeline.PipelineUserType.Producer
                st_K = pipeline.make_pipeline_state(Producer, stages=self.num_stages_K) if const_expr(self.has_qk) else None
                st_V = pipeline.make_pipeline_state(Producer, stages=self.num_stages_V)
                st_Q = pipeline.make_pipeline_state(Producer, stages=self.num_stages_Q) if const_expr(self.has_qk) else None
                st_QdO = pipeline.make_pipeline_state(Producer, stages=self.num_stages_QdO)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    cluster_n_block, head_idx_kv, batch_idx, _ = work_tile.tile_idx
                    seqlen = SeqlenInfoCls(batch_idx)
                    seqlen_q_packed = seqlen.seqlen_q * pack_factor
                    m_max = cute.ceil_div(seqlen_q_packed, self.tile_m)
                    k_start = cluster_n_block * self.cluster_tile_n
                    m_min = (k_start * pack_factor) // self.tile_m if const_expr(self.is_causal) else Int32(0)
                    num_m = m_max - m_min if m_max > m_min else Int32(0)

                    if num_m > 0:
                        if const_expr(self.has_qk):
                            mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, head_idx_kv]
                            gK = cute.local_tile(mK_cur, (self.mma_tiler_KQ[0], self.mma_tiler_KQ[2]), (cluster_n_block, 0))
                            tKsK, tKgK = cpasync.tma_partition(
                                tma_atom_K, 0, cute.make_layout(1),
                                cute.group_modes(sK, 0, 3), cute.group_modes(thr_mma_KQ.partition_A(gK), 0, 3),
                            )
                            pipe_K.producer_acquire(st_K)
                            cute.copy(tma_atom_K, tKgK, tKsK[None, st_K.index], tma_bar_ptr=pipe_K.producer_get_barrier(st_K))
                            st_K.advance()

                        mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx_kv]
                        gV = cute.local_tile(mV_cur, (self.mma_tiler_VQv[0], self.mma_tiler_VQv[2]), (cluster_n_block, None))
                        tVsV, tVgV = cpasync.tma_partition(
                            tma_atom_V, 0, cute.make_layout(1),
                            cute.group_modes(sV, 0, 3), cute.group_modes(thr_mma_VQv.partition_A(gV), 0, 3),
                        )
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_V.producer_acquire(st_V)
                            cute.copy(tma_atom_V, tVgV[None, split], tVsV[None, st_V.index], tma_bar_ptr=pipe_V.producer_get_barrier(st_V))
                            st_V.advance()

                        if const_expr(self.has_qk):
                            mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx_kv]
                            gQ = cute.local_tile(mQ_cur, (self.mma_tiler_KQ[1], self.mma_tiler_KQ[2]), (None, 0))
                            tQsQ, tQgQ = cpasync.tma_partition(
                                tma_atom_Q, 0, cute.make_layout(1),
                                cute.group_modes(sQ, 0, 3), cute.group_modes(thr_mma_KQ.partition_B(gQ), 0, 3),
                            )
                            if const_expr(not seqlen.has_cu_seqlens_q):
                                mQt_cur = mQt[None, None, head_idx_kv, batch_idx]
                            else:
                                q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                                mQt_cur = cute.domain_offset((0, q_off), mQt[None, None, head_idx_kv])
                            gQt = cute.local_tile(mQt_cur, (self.mma_tiler_dSQt[1], self.mma_tiler_dSQt[2]), (0, None))
                            tQtsQt, tQtgQt = cpasync.tma_partition(
                                tma_atom_Qt, 0, cute.make_layout(1),
                                cute.group_modes(sQt, 0, 3), cute.group_modes(thr_mma_dSQt.partition_B(gQt), 0, 3),
                            )

                        mQv_cur = seqlen.offset_batch_Q(mQv, batch_idx, dim=3)[None, None, head_idx_kv]
                        gQv = cute.local_tile(mQv_cur, (self.mma_tiler_VQv[1], self.mma_tiler_VQv[2]), (None, None))
                        gQv = cute.make_tensor(gQv.iterator, cute.select(gQv.layout, mode=[0, 1, 3, 2]))
                        tQvsQv, tQvgQv = cpasync.tma_partition(
                            tma_atom_Qv, 0, cute.make_layout(1),
                            cute.group_modes(sQdO, 0, 3), cute.group_modes(thr_mma_VQv.partition_B(gQv), 0, 3),
                        )

                        mdO_cur = seqlen.offset_batch_Q(mdO, batch_idx, dim=3)[None, None, head_idx_kv]
                        gdO = cute.local_tile(mdO_cur, (self.mma_tiler_VQv[1], self.mma_tiler_VQv[2]), (None, None))
                        gdO = cute.make_tensor(gdO.iterator, cute.select(gdO.layout, mode=[0, 1, 3, 2]))
                        tdOsdO, tdOgdO = cpasync.tma_partition(
                            tma_atom_dO, 0, cute.make_layout(1),
                            cute.group_modes(sQdO, 0, 3), cute.group_modes(thr_mma_VQv.partition_B(gdO), 0, 3),
                        )

                        if const_expr(not seqlen.has_cu_seqlens_q):
                            mdOt_cur = mdOt[None, None, head_idx_kv, batch_idx]
                            mQvt_cur = mQvt[None, None, head_idx_kv, batch_idx]
                        else:
                            q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                            mdOt_cur = cute.domain_offset((0, q_off), mdOt[None, None, head_idx_kv])
                            mQvt_cur = cute.domain_offset((0, q_off), mQvt[None, None, head_idx_kv])
                        gdOt = cute.local_tile(mdOt_cur, (self.mma_tiler_PdOt[1], self.mma_tiler_PdOt[2]), (None, None))
                        tdOtsdOt, tdOtgdOt = cpasync.tma_partition(
                            tma_atom_dOt, 0, cute.make_layout(1),
                            cute.group_modes(sQdOt, 0, 3), cute.group_modes(thr_mma_PdOt.partition_B(gdOt), 0, 3),
                        )
                        gQvt = cute.local_tile(mQvt_cur, (self.mma_tiler_PdOt[1], self.mma_tiler_PdOt[2]), (None, None))
                        tQvtsQvt, tQvtgQvt = cpasync.tma_partition(
                            tma_atom_Qvt, 0, cute.make_layout(1),
                            cute.group_modes(sQdOt, 0, 3), cute.group_modes(thr_mma_PdOt.partition_B(gQvt), 0, 3),
                        )

                        # Software-pipelined prologue: Q(m_min), Qv(m_min), dO(m_min)
                        if const_expr(self.has_qk):
                            pipe_Q.producer_acquire(st_Q)
                            cute.copy(tma_atom_Q, tQgQ[None, m_min], tQsQ[None, st_Q.index], tma_bar_ptr=pipe_Q.producer_get_barrier(st_Q))
                            st_Q.advance()
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_QdO.producer_acquire(st_QdO)
                            cute.copy(tma_atom_Qv, tQvgQv[None, split, m_min], tQvsQv[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                            st_QdO.advance()
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_QdO.producer_acquire(st_QdO)
                            cute.copy(tma_atom_dO, tdOgdO[None, split, m_min], tdOsdO[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                            st_QdO.advance()

                        for mb_idx in cutlass.range(num_m - 1, unroll=1):
                            mb = m_min + mb_idx
                            mb_next = mb + 1
                            if const_expr(self.has_qk):
                                pipe_Q.producer_acquire(st_Q)
                                cute.copy(tma_atom_Q, tQgQ[None, mb_next], tQsQ[None, st_Q.index], tma_bar_ptr=pipe_Q.producer_get_barrier(st_Q))
                                st_Q.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_QdO.producer_acquire(st_QdO)
                                cute.copy(tma_atom_Qv, tQvgQv[None, split, mb_next], tQvsQv[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                                st_QdO.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_QdO.producer_acquire(st_QdO)
                                cute.copy(tma_atom_dO, tdOgdO[None, split, mb_next], tdOsdO[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                                st_QdO.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_QdO.producer_acquire(st_QdO)
                                cute.copy(tma_atom_dOt, tdOtgdOt[None, split, mb], tdOtsdOt[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                                st_QdO.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_QdO.producer_acquire(st_QdO)
                                cute.copy(tma_atom_Qvt, tQvtgQvt[None, split, mb], tQvtsQvt[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                                st_QdO.advance()
                            if const_expr(self.has_qk):
                                pipe_Q.producer_acquire(st_Q)
                                cute.copy(tma_atom_Qt, tQtgQt[None, mb], tQtsQt[None, st_Q.index], tma_bar_ptr=pipe_Q.producer_get_barrier(st_Q))
                                st_Q.advance()

                        mb_last = m_max - 1
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_QdO.producer_acquire(st_QdO)
                            cute.copy(tma_atom_dOt, tdOtgdOt[None, split, mb_last], tdOtsdOt[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                            st_QdO.advance()
                        for split in cutlass.range_constexpr(self.num_hdimv_splits):
                            pipe_QdO.producer_acquire(st_QdO)
                            cute.copy(tma_atom_Qvt, tQvtgQvt[None, split, mb_last], tQvtsQvt[None, st_QdO.index], tma_bar_ptr=pipe_QdO.producer_get_barrier(st_QdO))
                            st_QdO.advance()
                        if const_expr(self.has_qk):
                            pipe_Q.producer_acquire(st_Q)
                            cute.copy(tma_atom_Qt, tQtgQt[None, mb_last], tQtsQt[None, st_Q.index], tma_bar_ptr=pipe_Q.producer_get_barrier(st_Q))
                            st_Q.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                if const_expr(self.has_qk):
                    pipe_K.producer_tail(st_K)
                    pipe_Q.producer_tail(st_Q)
                pipe_V.producer_tail(st_V)
                pipe_QdO.producer_tail(st_QdO)

            if warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(64)
                tmem.allocate(self.tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)

                tSrV = tiled_mma_VQv.make_fragment_A(sV)
                tSrQdO = tiled_mma_VQv.make_fragment_B(sQdO)
                tDVrP = tiled_mma_PdOt.make_fragment_A(sP)
                tDVrdS = tiled_mma_PdOt.make_fragment_A(sdS)
                tDVrQdOt = tiled_mma_PdOt.make_fragment_B(sQdOt)
                if const_expr(self.has_qk):
                    tSrK = tiled_mma_KQ.make_fragment_A(sK)
                    tSrQ = tiled_mma_KQ.make_fragment_B(sQ)
                    tDKrdS = tiled_mma_dSQt.make_fragment_A(sdS)
                    tDKrQt = tiled_mma_dSQt.make_fragment_B(sQt)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_K = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_K) if const_expr(self.has_qk) else None
                cs_V = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_V)
                cs_Q = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_Q) if const_expr(self.has_qk) else None
                cs_QdO = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_QdO)
                ps_S = pipeline.make_pipeline_state(Producer, stages=self.num_stages_S)
                ps_dP = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dP)
                cs_P = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_P)
                cs_dS = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dS)
                ps_dKV = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dKV)

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    cluster_n_block, head_idx_kv, batch_idx, _ = work_tile.tile_idx
                    seqlen = SeqlenInfoCls(batch_idx)
                    seqlen_q_packed = seqlen.seqlen_q * pack_factor
                    m_max = cute.ceil_div(seqlen_q_packed, self.tile_m)
                    k_start = cluster_n_block * self.cluster_tile_n
                    m_min = (k_start * pack_factor) // self.tile_m if const_expr(self.is_causal) else Int32(0)
                    num_m = m_max - m_min if m_max > m_min else Int32(0)

                    if is_leader_cta:
                        pipe_dKV.producer_acquire(ps_dKV)
                        if num_m > 0:
                            if const_expr(self.has_qk):
                                pipe_K.consumer_wait(cs_K)
                            w_v = cs_V.clone()
                            for _ in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_V.consumer_wait(w_v)
                                w_v.advance()

                            # Prologue S(0), dP(0)
                            pipe_S.producer_acquire(ps_S)
                            s_is_0 = ps_S.index == 0
                            if const_expr(self.has_qk):
                                pipe_Q.consumer_wait(cs_Q)
                                if s_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_KQ.op, self.tmem_offset_S0,
                                        tSrK[None, None, None, cs_K.index], tSrQ[None, None, None, cs_Q.index],
                                        sK[None, None, None, cs_K.index], sQ[None, None, None, cs_Q.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_KQ.op, self.tmem_offset_S1,
                                        tSrK[None, None, None, cs_K.index], tSrQ[None, None, None, cs_Q.index],
                                        sK[None, None, None, cs_K.index], sQ[None, None, None, cs_Q.index],
                                        zero_init=True, cta_group=self.cta_group_size,
                                    )
                                pipe_Q.consumer_release(cs_Q)
                                cs_Q.advance()
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_QdO.consumer_wait(cs_QdO)
                                if s_is_0:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_VQv.op, self.tmem_offset_S0,
                                        tSrV[None, None, None, split], tSrQdO[None, None, None, cs_QdO.index],
                                        sV[None, None, None, split], sQdO[None, None, None, cs_QdO.index],
                                        zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                    )
                                else:
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_VQv.op, self.tmem_offset_S1,
                                        tSrV[None, None, None, split], tSrQdO[None, None, None, cs_QdO.index],
                                        sV[None, None, None, split], sQdO[None, None, None, cs_QdO.index],
                                        zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                    )
                                pipe_QdO.consumer_release(cs_QdO)
                                cs_QdO.advance()
                            pipe_S.producer_commit(ps_S)
                            ps_S.advance()

                            pipe_dP.producer_acquire(ps_dP)
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_QdO.consumer_wait(cs_QdO)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_VQv.op, self.tmem_offset_dP,
                                    tSrV[None, None, None, split], tSrQdO[None, None, None, cs_QdO.index],
                                    sV[None, None, None, split], sQdO[None, None, None, cs_QdO.index],
                                    zero_init=(split == 0), cta_group=self.cta_group_size,
                                )
                                pipe_QdO.consumer_release(cs_QdO)
                                cs_QdO.advance()
                            pipe_dP.producer_commit(ps_dP)
                            ps_dP.advance()

                            # Mainloop: S(t+1), dP(t+1) overlap Compute(t), then dV(t), dK(t)
                            for mb_idx in cutlass.range(num_m - 1, unroll=1):
                                is_first = mb_idx == 0

                                pipe_S.producer_acquire(ps_S)
                                s_is_0 = ps_S.index == 0
                                if const_expr(self.has_qk):
                                    pipe_Q.consumer_wait(cs_Q)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_KQ.op, self.tmem_offset_S0,
                                            tSrK[None, None, None, cs_K.index], tSrQ[None, None, None, cs_Q.index],
                                            sK[None, None, None, cs_K.index], sQ[None, None, None, cs_Q.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_KQ.op, self.tmem_offset_S1,
                                            tSrK[None, None, None, cs_K.index], tSrQ[None, None, None, cs_Q.index],
                                            sK[None, None, None, cs_K.index], sQ[None, None, None, cs_Q.index],
                                            zero_init=True, cta_group=self.cta_group_size,
                                        )
                                    pipe_Q.consumer_release(cs_Q)
                                    cs_Q.advance()
                                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                    pipe_QdO.consumer_wait(cs_QdO)
                                    if s_is_0:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_VQv.op, self.tmem_offset_S0,
                                            tSrV[None, None, None, split], tSrQdO[None, None, None, cs_QdO.index],
                                            sV[None, None, None, split], sQdO[None, None, None, cs_QdO.index],
                                            zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                        )
                                    else:
                                        fa_sm100_utils.gemm_ptx_partial(
                                            tiled_mma_VQv.op, self.tmem_offset_S1,
                                            tSrV[None, None, None, split], tSrQdO[None, None, None, cs_QdO.index],
                                            sV[None, None, None, split], sQdO[None, None, None, cs_QdO.index],
                                            zero_init=(split == 0 and not self.has_qk), cta_group=self.cta_group_size,
                                        )
                                    pipe_QdO.consumer_release(cs_QdO)
                                    cs_QdO.advance()
                                pipe_S.producer_commit(ps_S)
                                ps_S.advance()

                                pipe_dP.producer_acquire(ps_dP)
                                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                    pipe_QdO.consumer_wait(cs_QdO)
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_VQv.op, self.tmem_offset_dP,
                                        tSrV[None, None, None, split], tSrQdO[None, None, None, cs_QdO.index],
                                        sV[None, None, None, split], sQdO[None, None, None, cs_QdO.index],
                                        zero_init=(split == 0), cta_group=self.cta_group_size,
                                    )
                                    pipe_QdO.consumer_release(cs_QdO)
                                    cs_QdO.advance()
                                pipe_dP.producer_commit(ps_dP)
                                ps_dP.advance()

                                pipe_P.consumer_wait(cs_P)
                                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                    tmem_dv = self.tmem_offset_dV0 if const_expr(split == 0) else self.tmem_offset_dV1
                                    pipe_QdO.consumer_wait(cs_QdO)
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_PdOt.op, tmem_dv,
                                        tDVrP[None, None, None, cs_P.index], tDVrQdOt[None, None, None, cs_QdO.index],
                                        sP[None, None, None, cs_P.index], sQdOt[None, None, None, cs_QdO.index],
                                        zero_init=is_first, cta_group=self.cta_group_size,
                                    )
                                    pipe_QdO.consumer_release(cs_QdO)
                                    cs_QdO.advance()
                                pipe_P.consumer_release(cs_P)
                                cs_P.advance()

                                pipe_dS.consumer_wait(cs_dS)
                                for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                    tmem_dv = self.tmem_offset_dV0 if const_expr(split == 0) else self.tmem_offset_dV1
                                    pipe_QdO.consumer_wait(cs_QdO)
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_PdOt.op, tmem_dv,
                                        tDVrdS[None, None, None, cs_dS.index], tDVrQdOt[None, None, None, cs_QdO.index],
                                        sdS[None, None, None, cs_dS.index], sQdOt[None, None, None, cs_QdO.index],
                                        zero_init=False, cta_group=self.cta_group_size,
                                    )
                                    pipe_QdO.consumer_release(cs_QdO)
                                    cs_QdO.advance()
                                if const_expr(self.has_qk):
                                    pipe_Q.consumer_wait(cs_Q)
                                    fa_sm100_utils.gemm_ptx_partial(
                                        tiled_mma_dSQt.op, self.tmem_offset_dKr,
                                        tDKrdS[None, None, None, cs_dS.index], tDKrQt[None, None, None, cs_Q.index],
                                        sdS[None, None, None, cs_dS.index], sQt[None, None, None, cs_Q.index],
                                        zero_init=is_first, cta_group=self.cta_group_size,
                                    )
                                    pipe_Q.consumer_release(cs_Q)
                                    cs_Q.advance()
                                pipe_dS.consumer_release(cs_dS)
                                cs_dS.advance()

                            # Epilogue: last m_block
                            last_zero_init = num_m == 1
                            pipe_P.consumer_wait(cs_P)
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                tmem_dv = self.tmem_offset_dV0 if const_expr(split == 0) else self.tmem_offset_dV1
                                pipe_QdO.consumer_wait(cs_QdO)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_PdOt.op, tmem_dv,
                                    tDVrP[None, None, None, cs_P.index], tDVrQdOt[None, None, None, cs_QdO.index],
                                    sP[None, None, None, cs_P.index], sQdOt[None, None, None, cs_QdO.index],
                                    zero_init=last_zero_init, cta_group=self.cta_group_size,
                                )
                                pipe_QdO.consumer_release(cs_QdO)
                                cs_QdO.advance()
                            pipe_P.consumer_release(cs_P)
                            cs_P.advance()

                            pipe_dS.consumer_wait(cs_dS)
                            for split in cutlass.range_constexpr(self.num_hdimv_splits):
                                tmem_dv = self.tmem_offset_dV0 if const_expr(split == 0) else self.tmem_offset_dV1
                                pipe_QdO.consumer_wait(cs_QdO)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_PdOt.op, tmem_dv,
                                    tDVrdS[None, None, None, cs_dS.index], tDVrQdOt[None, None, None, cs_QdO.index],
                                    sdS[None, None, None, cs_dS.index], sQdOt[None, None, None, cs_QdO.index],
                                    zero_init=False, cta_group=self.cta_group_size,
                                )
                                pipe_QdO.consumer_release(cs_QdO)
                                cs_QdO.advance()
                            if const_expr(self.has_qk):
                                pipe_Q.consumer_wait(cs_Q)
                                fa_sm100_utils.gemm_ptx_partial(
                                    tiled_mma_dSQt.op, self.tmem_offset_dKr,
                                    tDKrdS[None, None, None, cs_dS.index], tDKrQt[None, None, None, cs_Q.index],
                                    sdS[None, None, None, cs_dS.index], sQt[None, None, None, cs_Q.index],
                                    zero_init=last_zero_init, cta_group=self.cta_group_size,
                                )
                                pipe_Q.consumer_release(cs_Q)
                                cs_Q.advance()
                            pipe_dS.consumer_release(cs_dS)
                            cs_dS.advance()

                            if const_expr(self.has_qk):
                                pipe_K.consumer_release(cs_K)
                                cs_K.advance()
                            for _ in cutlass.range_constexpr(self.num_hdimv_splits):
                                pipe_V.consumer_release(cs_V)
                                cs_V.advance()

                        pipe_dKV.producer_commit(ps_dKV)
                        ps_dKV.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                if is_leader_cta:
                    pipe_S.producer_tail(ps_S)
                    pipe_dP.producer_tail(ps_dP)
                    pipe_dKV.producer_tail(ps_dKV)
                tmem.relinquish_alloc_permit()
                self.tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr)

            if warp_idx < 4:
                cute.arch.setmaxregister_increase(232)
                tidx = cute.arch.thread_idx()[0]
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.dtype_acc)
                tStS0 = cute.make_tensor(tmem_ptr + self.tmem_offset_S0, tStS_fake.layout)
                tStS1 = cute.make_tensor(tmem_ptr + self.tmem_offset_S1, tStS_fake.layout)
                tStDP = cute.make_tensor(tmem_ptr + self.tmem_offset_dP, tStS_fake.layout)
                tDV0 = cute.make_tensor(tmem_ptr + self.tmem_offset_dV0, tDV_fake.layout)
                tDV1 = cute.make_tensor(tmem_ptr + self.tmem_offset_dV1, tDV_fake.layout)
                tDKr = cute.make_tensor(tmem_ptr + self.tmem_offset_dKr, tDKr_fake.layout) if const_expr(self.has_qk) else None

                tS0Acc = tStS0[(None, None), 0, 0]
                tS1Acc = tStS1[(None, None), 0, 0]
                tDPAcc = tStDP[(None, None), 0, 0]
                cS = cute.make_identity_tensor(self.mma_tiler_VQv[:2])
                tScS = thr_mma_VQv.partition_C(cS)[(None, None), 0, 0]

                tmem_load_atom = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.dtype_acc
                )
                tmem_load_S = tcgen05.make_tmem_copy(tmem_load_atom, tS0Acc)
                thr_tmem_S = tmem_load_S.get_slice(tidx)
                tStS0_t2r = thr_tmem_S.partition_S(tS0Acc)
                tStS1_t2r = thr_tmem_S.partition_S(tS1Acc)
                tStDP_t2r = thr_tmem_S.partition_S(tDPAcc)
                tScS_t2r = thr_tmem_S.partition_D(tScS)
                tSrS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrDP = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_acc)
                tSrP = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_ab)
                tSrdS = cute.make_rmem_tensor(tScS_t2r.shape, self.dtype_ab)

                smem_store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype_ab, num_bits_per_copy=128)
                smem_store_P = cute.make_tiled_copy_D(smem_store_atom, tmem_load_S)
                thr_store_P = smem_store_P.get_slice(tidx)
                sP_mnp = cute.composition(
                    sP, cute.make_ordered_layout((self.cta_tile_n, self.tile_m, self.num_stages_P), order=(0, 1, 2))
                )
                sdS_mnp = cute.composition(
                    sdS, cute.make_ordered_layout((self.cta_tile_n, self.tile_m, self.num_stages_dS), order=(0, 1, 2))
                )
                sP_view = thr_store_P.partition_D(sP_mnp)
                sdS_view = thr_store_P.partition_D(sdS_mnp)
                rP_view = thr_store_P.retile(tSrP)
                rdS_view = thr_store_P.retile(tSrdS)

                tDV0_acc = tDV0[(None, None), 0, 0]
                tDV1_acc = tDV1[(None, None), 0, 0]
                cDVi = cute.make_identity_tensor(self.mma_tiler_PdOt[:2])
                tmem_load_dV = tcgen05.make_tmem_copy(tmem_load_atom, tDV0_acc)
                thr_tmem_dV = tmem_load_dV.get_slice(tidx)
                tDV0_t2r = thr_tmem_dV.partition_S(tDV0_acc)
                tDV1_t2r = thr_tmem_dV.partition_S(tDV1_acc)
                tDVc_t2r = thr_tmem_dV.partition_D(thr_mma_PdOt.partition_C(cDVi)[(None, None), 0, 0])
                thr_r2g_dV = tiled_copy_dV_r2g.get_slice(tidx)
                tDVr_f32 = cute.make_rmem_tensor(tDVc_t2r.shape, self.dtype_acc)
                tDVr_r2g_f32 = thr_r2g_dV.retile(tDVr_f32)
                tDVr_r2g = cute.make_rmem_tensor_like(tDVr_r2g_f32, self.dtype_ab)

                if const_expr(self.has_qk):
                    tDKr_acc = tDKr[(None, None), 0, 0]
                    cDKr = cute.make_identity_tensor(self.mma_tiler_dSQt[:2])
                    tmem_load_dKr = tcgen05.make_tmem_copy(tmem_load_atom, tDKr_acc)
                    thr_tmem_dKr = tmem_load_dKr.get_slice(tidx)
                    tDKr_t2r = thr_tmem_dKr.partition_S(tDKr_acc)
                    tDKrc_t2r = thr_tmem_dKr.partition_D(thr_mma_dSQt.partition_C(cDKr)[(None, None), 0, 0])
                    thr_r2g_dKr = tiled_copy_dKr_r2g.get_slice(tidx)
                    tDKrr_f32 = cute.make_rmem_tensor(tDKrc_t2r.shape, self.dtype_acc)
                    tDKrr_r2g_f32 = thr_r2g_dKr.retile(tDKrr_f32)
                    tDKrr_r2g = cute.make_rmem_tensor_like(tDKrr_r2g_f32, self.dtype_ab)

                Consumer, Producer = pipeline.PipelineUserType.Consumer, pipeline.PipelineUserType.Producer
                cs_S = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_S)
                cs_dP = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dP)
                ps_P = pipeline.make_pipeline_state(Producer, stages=self.num_stages_P)
                ps_dS = pipeline.make_pipeline_state(Producer, stages=self.num_stages_dS)
                cs_dKV = pipeline.make_pipeline_state(Consumer, stages=self.num_stages_dKV)

                row_local = tidx % self.cta_tile_n
                ncol = const_expr(cute.size(tScS_t2r.shape))

                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    cluster_n_block, head_idx_kv, batch_idx, _ = work_tile.tile_idx
                    cta_n_block = cluster_n_block * self.cta_group_size + cta_rank_in_cluster
                    seqlen = SeqlenInfoCls(batch_idx)
                    seqlen_q_packed = seqlen.seqlen_q * pack_factor
                    m_max = cute.ceil_div(seqlen_q_packed, self.tile_m)
                    k_start = cluster_n_block * self.cluster_tile_n
                    m_min = (k_start * pack_factor) // self.tile_m if const_expr(self.is_causal) else Int32(0)
                    num_m = m_max - m_min if m_max > m_min else Int32(0)

                    k_pos = cta_n_block * self.cta_tile_n + row_local
                    k_valid = k_pos < seqlen.seqlen_k
                    k_packed_lo = k_pos * pack_factor

                    if const_expr(not seqlen.has_cu_seqlens_q):
                        mLSE_cur = mLSE[None, head_idx_kv, batch_idx]
                        mdPsum_cur = mdPsum[None, head_idx_kv, batch_idx]
                    else:
                        q_off = seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                        mLSE_cur = cute.domain_offset((q_off,), mLSE[None, head_idx_kv])
                        mdPsum_cur = cute.domain_offset((q_off,), mdPsum[None, head_idx_kv])

                    for mb_idx in cutlass.range(num_m, unroll=1):
                        mb = m_min + mb_idx
                        m_base = mb * self.tile_m
                        stat_stage = mb_idx & 1

                        gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (mb,))
                        gdPsum = cute.local_tile(mdPsum_cur, (self.tile_m,), (mb,))
                        m_abs_thr = m_base + tidx
                        if m_abs_thr < seqlen_q_packed:
                            sLSE[tidx, stat_stage] = gLSE[tidx] * Float32(_LOG2_E)
                            sdPsum[tidx, stat_stage] = gdPsum[tidx]
                        else:
                            sLSE[tidx, stat_stage] = Float32(0.0)
                            sdPsum[tidx, stat_stage] = Float32(0.0)
                        self.compute_barrier.arrive_and_wait()

                        pipe_S.consumer_wait(cs_S)
                        if cs_S.index == 0:
                            cute.copy(thr_tmem_S, tStS0_t2r, tSrS)
                        else:
                            cute.copy(thr_tmem_S, tStS1_t2r, tSrS)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_S.consumer_release(cs_S)
                        cs_S.advance()

                        pipe_dP.consumer_wait(cs_dP)
                        cute.copy(thr_tmem_S, tStDP_t2r, tSrDP)
                        cute.arch.fence_view_async_tmem_load()
                        pipe_dP.consumer_release(cs_dP)
                        cs_dP.advance()

                        causal_full = (k_packed_lo <= m_base) if const_expr(self.is_causal) else True
                        if k_valid and (m_base + self.tile_m <= seqlen_q_packed) and causal_full:
                            for i in cutlass.range_constexpr(ncol):
                                c_idx = tScS_t2r[i][1]
                                p_val = cute.math.exp2(
                                    tSrS[i] * softmax_scale_log2 - sLSE[c_idx, stat_stage], fastmath=True
                                )
                                tSrS[i] = p_val
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - sdPsum[c_idx, stat_stage])
                        else:
                            for i in cutlass.range_constexpr(ncol):
                                c_idx = tScS_t2r[i][1]
                                m_packed = m_base + c_idx
                                q_pos = m_packed // pack_factor if const_expr(self.pack_gqa) else m_packed
                                lse_log2_col = sLSE[c_idx, stat_stage]
                                dpsum_col = sdPsum[c_idx, stat_stage]
                                valid = (
                                    k_valid
                                    and (m_packed < seqlen_q_packed)
                                    and (lse_log2_col > Float32(-1.0e30))
                                )
                                if const_expr(self.is_causal):
                                    valid = valid and (k_pos <= q_pos)
                                s_val = tSrS[i] * softmax_scale_log2 - lse_log2_col
                                p_val = cute.math.exp2(s_val, fastmath=True) if valid else Float32(0.0)
                                tSrS[i] = p_val
                                tSrDP[i] = softmax_scale * p_val * (tSrDP[i] - dpsum_col)
                        tSrP.store(tSrS.load().to(self.dtype_ab))
                        tSrdS.store(tSrDP.load().to(self.dtype_ab))

                        pipe_P.producer_acquire(ps_P)
                        cute.copy(thr_store_P, rP_view, sP_view[None, None, None, ps_P.index])
                        cute.arch.fence_view_async_shared()
                        pipe_P.producer_commit(ps_P)
                        ps_P.advance()

                        pipe_dS.producer_acquire(ps_dS)
                        cute.copy(thr_store_P, rdS_view, sdS_view[None, None, None, ps_dS.index])
                        cute.arch.fence_view_async_shared()
                        pipe_dS.producer_commit(ps_dS)
                        ps_dS.advance()

                    pipe_dKV.consumer_wait(cs_dKV)
                    mdV_cur = seqlen.offset_batch_K(mdV, batch_idx, dim=3)[None, None, head_idx_kv]
                    gdV = cute.local_tile(
                        mdV_cur, (self.cta_tile_n, self.hdimv // self.num_hdimv_splits), (cta_n_block, None)
                    )
                    tgdV = thr_r2g_dV.partition_D(gdV)

                    for split in cutlass.range_constexpr(self.num_hdimv_splits):
                        t_src = tDV0_t2r if const_expr(split == 0) else tDV1_t2r
                        if num_m > 0:
                            cute.copy(thr_tmem_dV, t_src, tDVr_f32)
                        else:
                            tDVr_f32.fill(0.0)
                        tDVr_r2g.store(tDVr_r2g_f32.load().to(self.dtype_ab))
                        if k_valid:
                            cute.copy(thr_r2g_dV, tDVr_r2g, tgdV[None, None, None, split])

                    if const_expr(self.has_qk):
                        mdK_cur = seqlen.offset_batch_K(mdK, batch_idx, dim=3)[None, None, head_idx_kv]
                        gdK = cute.local_tile(mdK_cur, (self.cta_tile_n, self.hdim), (cta_n_block, 0))
                        tgdK = thr_r2g_dKr.partition_D(gdK)
                        if num_m > 0:
                            cute.copy(thr_tmem_dKr, tDKr_t2r, tDKrr_f32)
                        else:
                            tDKrr_f32.fill(0.0)
                        tDKrr_r2g.store(tDKrr_r2g_f32.load().to(self.dtype_ab))
                        if k_valid:
                            cute.copy(thr_r2g_dKr, tDKrr_r2g, tgdK)

                    cute.arch.fence_view_async_tmem_load()
                    pipe_dKV.consumer_release(cs_dKV)
                    cs_dKV.advance()

                    work_tile = tile_scheduler.advance_to_next_work()

                pipe_P.producer_tail(ps_P)
                pipe_dS.producer_tail(ps_dS)
                self.tmem_alloc_barrier.arrive()

            if warp_idx >= 6:
                cute.arch.setmaxregister_decrease(24)


# ---------------------------------------------------------------------------
# Compilation helpers & launchers
# ---------------------------------------------------------------------------


def _to_cute_nd(t: torch.Tensor, align: int = 16):
    return convert_from_dlpack_leading_static(
        t.detach(), leading_dim=t.ndim - 1, alignment=align, stride_order=t.dim_order()
    )


def _to_cute_lse(t: torch.Tensor):
    return cute.runtime.from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic(leading_dim=t.ndim - 1)


def _to_cute_cu(cu_seqlens: torch.Tensor | None):
    if cu_seqlens is None:
        return None
    return cute.runtime.from_dlpack(cu_seqlens.detach(), assumed_align=4).mark_layout_dynamic()


def _bcast_key(*tensors: torch.Tensor | None) -> tuple:
    return tuple(tuple(d == 1 for d in t.shape[:-1]) if t is not None else None for t in tensors)


def _orders_key(*tensors: torch.Tensor | None) -> tuple:
    return tuple(t.dim_order() if t is not None else None for t in tensors)


def _mla_forward_bshd(
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    qv: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_varlen = cu_seqlens is not None
    has_qk = q_rope is not None
    h_q = qv.shape[1] if is_varlen else qv.shape[2]
    h_kv = v.shape[1] if is_varlen else v.shape[2]
    qhead_per_kvhead = h_q // h_kv
    hdim = q_rope.shape[-1] if has_qk else 64
    hdimv = v.shape[-1]
    pack_gqa = qhead_per_kvhead > 1 and (_BWD_CLUSTER_TILE % qhead_per_kvhead == 0)

    out = torch.empty_like(qv)
    lse = torch.empty(qv.shape[:-1], dtype=torch.float32, device=qv.device)

    key = (
        qv.dtype,
        h_q,
        h_kv,
        hdim if has_qk else 0,
        hdimv,
        is_varlen,
        pack_gqa,
        _bcast_key(q_rope, qv, k_rope, v, out, lse),
        _orders_key(q_rope, qv, k_rope, v, out, lse),
    )
    exe = _mla_fwd_cache.get(key)
    if exe is None:
        num_stages_V = 3 if (has_qk and hdim > 64) else 4
        obj = _FlashAttentionMLAForwardSm100D128(
            is_causal=True,
            use_cpasync_load_KV=False,
            is_topk_gather=False,
            pack_gqa=pack_gqa,
            qhead_per_kvhead=qhead_per_kvhead,
            nheads_kv=h_kv,
            hdim=hdim,
            hdimv=hdimv,
            has_cu_seqlens_q=is_varlen,
            use_clc_scheduler=not is_varlen,
            has_qk=has_qk,
            rescale_threshold=0.0,
            num_stages_V=num_stages_V,
        )
        cu_c = _to_cute_cu(cu_seqlens)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        exe = cute.compile(
            obj,
            _to_cute_nd(q_rope, 16) if has_qk else None,
            _to_cute_nd(qv, 16),
            _to_cute_nd(k_rope, 16) if has_qk else None,
            _to_cute_nd(v, 16),
            _to_cute_nd(out, 32),
            _to_cute_lse(lse),
            cutlass.Float32(scale),
            None,
            None,
            cu_c,
            cu_c,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            stream,
            options="--enable-tvm-ffi --ptxas-options=-O2",
        )
        _mla_fwd_cache[key] = exe

    exe(
        q_rope.detach() if has_qk else None,
        qv.detach(),
        k_rope.detach() if has_qk else None,
        v.detach(),
        out,
        lse,
        float(scale),
        None,
        None,
        cu_seqlens,
        cu_seqlens,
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
    return out, lse


def _compute_dpsum(out: torch.Tensor, dout: torch.Tensor) -> torch.Tensor:
    dpsum = torch.empty(out.shape[:-1], dtype=torch.float32, device=out.device)
    if out.ndim == 4:
        b, s, h, d = out.shape
        out_3d = out.reshape(b * s, h, d)
        do_3d = dout.reshape(b * s, h, d)
        dp_2d = dpsum.view(b * s, h)
    else:
        total, h, d = out.shape
        out_3d, do_3d, dp_2d = out, dout, dpsum
    total_rows = out_3d.shape[0]
    _mla_dpsum_kernel[(total_rows, h)](
        out_3d,
        do_3d,
        dp_2d,
        total_rows,
        h,
        out_3d.stride(0),
        out_3d.stride(1),
        do_3d.stride(0),
        do_3d.stride(1),
        dp_2d.stride(0),
        D=d,
        num_warps=4,
    )
    return dpsum


def _d512_backward_dq_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    dpsum: torch.Tensor,
    *,
    scale: float,
    cu_seqlens: torch.Tensor | None,
    shared_kv_hi: bool = False,
) -> torch.Tensor:
    is_varlen = cu_seqlens is not None
    h_q = q.shape[1] if is_varlen else q.shape[2]
    h_kv = k.shape[1] if is_varlen else k.shape[2]
    qhead_per_kvhead = h_q // h_kv
    pack_gqa = qhead_per_kvhead > 1 and (_BWD_CLUSTER_TILE % qhead_per_kvhead == 0)

    dq = torch.empty_like(q)
    key = (
        q.dtype,
        h_q,
        h_kv,
        is_varlen,
        pack_gqa,
        shared_kv_hi,
        _bcast_key(q, k, v, dout, lse, dpsum, dq),
        _orders_key(q, k, v, dout, lse, dpsum, dq),
    )
    exe = _d512_bwd_dq_cache.get(key)
    if exe is None:
        obj = _D512BackwardDQSm100(
            is_causal=True,
            pack_gqa=pack_gqa,
            qhead_per_kvhead=qhead_per_kvhead,
            nheads_kv=h_kv,
            hdim=512,
            has_cu_seqlens_q=is_varlen,
            shared_kv_hi=shared_kv_hi,
        )
        cu_c = _to_cute_cu(cu_seqlens)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        exe = cute.compile(
            obj,
            _to_cute_nd(q, 16),
            _to_cute_nd(k, 16),
            _to_cute_nd(v, 16),
            _to_cute_nd(dout, 16),
            _to_cute_lse(lse),
            _to_cute_lse(dpsum),
            _to_cute_nd(dq, 16),
            cutlass.Float32(scale),
            cu_c,
            cu_c,
            stream,
            options=f"--enable-tvm-ffi {obj.ptxas_options}",
        )
        _d512_bwd_dq_cache[key] = exe

    exe(
        q.detach(),
        k.detach(),
        v.detach(),
        dout.detach(),
        lse,
        dpsum,
        dq,
        float(scale),
        cu_seqlens,
        cu_seqlens,
    )
    return dq


def _gemma4_backward_dkdv_bshd(
    q_eff: torch.Tensor,
    k_eff: torch.Tensor,
    v_perm: torch.Tensor,
    do_perm: torch.Tensor,
    lse: torch.Tensor,
    dpsum: torch.Tensor,
    *,
    scale: float,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_varlen = cu_seqlens is not None
    h_q = q_eff.shape[1] if is_varlen else q_eff.shape[2]
    h_kv = v_perm.shape[1] if is_varlen else v_perm.shape[2]
    qhead_per_kvhead = h_q // h_kv
    pack_gqa = qhead_per_kvhead > 1 and (_BWD_CLUSTER_TILE % qhead_per_kvhead == 0)

    dkr = torch.empty((*v_perm.shape[:-1], 128), dtype=v_perm.dtype, device=v_perm.device)
    dv = torch.empty_like(v_perm)
    key = (
        v_perm.dtype,
        h_q,
        h_kv,
        is_varlen,
        pack_gqa,
        _bcast_key(q_eff, k_eff, v_perm, do_perm, lse, dpsum, dkr, dv),
        _orders_key(q_eff, k_eff, v_perm, do_perm, lse, dpsum, dkr, dv),
    )
    exe = _gemma4_bwd_dkdv_cache.get(key)
    if exe is None:
        obj = _D512Gemma4BackwardDKDVSm100(
            is_causal=True,
            pack_gqa=pack_gqa,
            qhead_per_kvhead=qhead_per_kvhead,
            nheads_kv=h_kv,
            has_cu_seqlens_k=is_varlen,
        )
        cu_c = _to_cute_cu(cu_seqlens)
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        exe = cute.compile(
            obj,
            _to_cute_nd(q_eff, 16),
            _to_cute_nd(k_eff, 16),
            _to_cute_nd(v_perm, 16),
            _to_cute_nd(do_perm, 16),
            _to_cute_lse(lse),
            _to_cute_lse(dpsum),
            _to_cute_nd(dkr, 16),
            _to_cute_nd(dv, 16),
            cutlass.Float32(scale),
            cu_c,
            cu_c,
            stream,
            options=f"--enable-tvm-ffi {obj.ptxas_options}",
        )
        _gemma4_bwd_dkdv_cache[key] = exe

    exe(
        q_eff.detach(),
        k_eff.detach(),
        v_perm.detach(),
        do_perm.detach(),
        lse,
        dpsum,
        dkr,
        dv,
        float(scale),
        cu_seqlens,
        cu_seqlens,
    )
    return dkr, dv


def _mla_backward_bshd(
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    qv: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    cu_seqlens: torch.Tensor | None,
    needs_q: bool,
    needs_k: bool,
    needs_qv: bool,
    needs_v: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    is_varlen = cu_seqlens is not None
    has_qk = q_rope is not None
    h_q = qv.shape[1] if is_varlen else qv.shape[2]
    h_kv = v.shape[1] if is_varlen else v.shape[2]
    qhead_per_kvhead = h_q // h_kv
    hdim = q_rope.shape[-1] if has_qk else 0
    hdimv = v.shape[-1]
    pack_gqa = qhead_per_kvhead > 1 and (_BWD_CLUSTER_TILE % qhead_per_kvhead == 0)

    out_c = out if out.is_contiguous() else out.contiguous()
    do_c = dout if dout.is_contiguous() else dout.contiguous()
    lse_c = lse if lse.is_contiguous() else lse.contiguous()
    dpsum = _compute_dpsum(out_c, do_c)

    dq_rope = None
    dqv = None
    if needs_q or needs_qv:
        dqv = torch.empty_like(qv)
        dq_rope = torch.empty_like(q_rope) if has_qk else None
        dq_key = (
            qv.dtype,
            h_q,
            h_kv,
            hdim,
            hdimv,
            is_varlen,
            pack_gqa,
            _bcast_key(q_rope, qv, k_rope, v, do_c, lse_c, dpsum, dq_rope, dqv),
            _orders_key(q_rope, qv, k_rope, v, do_c, lse_c, dpsum, dq_rope, dqv),
        )
        exe_dq = _mla_bwd_dq_cache.get(dq_key)
        if exe_dq is None:
            obj_dq = _MLABackwardDQSm100(
                is_causal=True,
                pack_gqa=pack_gqa,
                qhead_per_kvhead=qhead_per_kvhead,
                nheads_kv=h_kv,
                hdim=hdim if has_qk else 64,
                hdimv=hdimv,
                has_cu_seqlens_q=is_varlen,
                has_qk=has_qk,
            )
            cu_c = _to_cute_cu(cu_seqlens)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            exe_dq = cute.compile(
                obj_dq,
                _to_cute_nd(q_rope, 16) if has_qk else None,
                _to_cute_nd(qv, 16),
                _to_cute_nd(k_rope, 16) if has_qk else None,
                _to_cute_nd(v, 16),
                _to_cute_nd(do_c, 16),
                _to_cute_lse(lse_c),
                _to_cute_lse(dpsum),
                _to_cute_nd(dq_rope, 16) if has_qk else None,
                _to_cute_nd(dqv, 16),
                cutlass.Float32(scale),
                cu_c,
                cu_c,
                stream,
                options=f"--enable-tvm-ffi {obj_dq.ptxas_options}",
            )
            _mla_bwd_dq_cache[dq_key] = exe_dq
        exe_dq(
            q_rope.detach() if has_qk else None,
            qv.detach(),
            k_rope.detach() if has_qk else None,
            v.detach(),
            do_c.detach(),
            lse_c,
            dpsum,
            dq_rope,
            dqv,
            float(scale),
            cu_seqlens,
            cu_seqlens,
        )

    dk_rope = None
    dv = None
    if needs_k or needs_v:
        dv = torch.empty_like(v)
        dk_rope = torch.empty_like(k_rope) if has_qk else None
        dkdv_key = (
            v.dtype,
            h_q,
            h_kv,
            hdim,
            hdimv,
            is_varlen,
            pack_gqa,
            _bcast_key(q_rope, qv, k_rope, v, do_c, lse_c, dpsum, dk_rope, dv),
            _orders_key(q_rope, qv, k_rope, v, do_c, lse_c, dpsum, dk_rope, dv),
        )
        exe_dkdv = _mla_bwd_dkdv_cache.get(dkdv_key)
        if exe_dkdv is None:
            obj_dkdv = _MLABackwardDKDVSm100(
                is_causal=True,
                pack_gqa=pack_gqa,
                qhead_per_kvhead=qhead_per_kvhead,
                nheads_kv=h_kv,
                hdim=hdim if has_qk else 64,
                hdimv=hdimv,
                has_cu_seqlens_k=is_varlen,
                has_qk=has_qk,
            )
            cu_c = _to_cute_cu(cu_seqlens)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            exe_dkdv = cute.compile(
                obj_dkdv,
                _to_cute_nd(q_rope, 16) if has_qk else None,
                _to_cute_nd(qv, 16),
                _to_cute_nd(k_rope, 16) if has_qk else None,
                _to_cute_nd(v, 16),
                _to_cute_nd(do_c, 16),
                _to_cute_lse(lse_c),
                _to_cute_lse(dpsum),
                _to_cute_nd(dk_rope, 16) if has_qk else None,
                _to_cute_nd(dv, 16),
                cutlass.Float32(scale),
                cu_c,
                cu_c,
                stream,
                options=f"--enable-tvm-ffi {obj_dkdv.ptxas_options}",
            )
            _mla_bwd_dkdv_cache[dkdv_key] = exe_dkdv
        exe_dkdv(
            q_rope.detach() if has_qk else None,
            qv.detach(),
            k_rope.detach() if has_qk else None,
            v.detach(),
            do_c.detach(),
            lse_c,
            dpsum,
            dk_rope,
            dv,
            float(scale),
            cu_seqlens,
            cu_seqlens,
        )

    return (
        dq_rope if (has_qk and needs_q) else None,
        dk_rope if (has_qk and needs_k) else None,
        dqv if needs_qv else None,
        dv if needs_v else None,
    )


# ---------------------------------------------------------------------------
# Validation, autograd Functions, and public entry points
# ---------------------------------------------------------------------------


def cute_d512_mla_unsupported(
    dtype: torch.dtype,
    device: torch.device,
    head_dim_v: int,
    heads: int,
    kv_heads: int,
    *,
    head_dim_qk: int = 128,
    is_varlen: bool = False,
) -> str | None:
    """Why the Blackwell SM100/SM103 fused 2CTA MLA D=512 kernel cannot run this config, else ``None``."""
    del is_varlen
    if dtype not in SUPPORTED_DTYPES:
        return f"cute_d512_mla takes bf16 or fp16 tensors, got {dtype}"
    if head_dim_v != SUPPORTED_V_DIM:
        return f"cute_d512_mla requires head_dim_v={SUPPORTED_V_DIM}, got {head_dim_v}"
    if head_dim_qk not in SUPPORTED_QK_DIMS:
        return f"cute_d512_mla requires head_dim_qk in {SUPPORTED_QK_DIMS}, got {head_dim_qk}"
    if kv_heads < 1 or heads % kv_heads:
        return f"{heads} query heads do not group over {kv_heads} K/V heads"
    gqa = heads // kv_heads
    if gqa > 1 and (_BWD_CLUSTER_TILE % gqa != 0):
        return f"cute_d512_mla requires GQA ratio dividing {_BWD_CLUSTER_TILE}, got {gqa}"
    if device.type != "cuda" or not torch.cuda.is_available():
        return f"cute_d512_mla needs a CUDA device, got {device}"
    index = device.index if device.index is not None else torch.cuda.current_device()
    if _device_sm_major(index) not in (10, 11):
        return f"cute_d512_mla requires Blackwell SM100/SM103, got SM{_device_sm_major(index)}x"
    if not _cute_mla_stack_available():
        return "cute_d512_mla requires flash_attn.cute and cutlass.cute"
    return None


def _require_cu_seqlens(cu_seqlens: torch.Tensor | None, max_seqlen: int | None, device: torch.device) -> None:
    if cu_seqlens is None:
        return
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.device != device:
        raise ValueError(
            f"cute_d512_mla cu_seqlens must be a 1D tensor of length >= 2 on {device}, got "
            f"shape={tuple(cu_seqlens.shape)} device={cu_seqlens.device}"
        )
    if max_seqlen is None or max_seqlen < 0:
        raise ValueError(f"cute_d512_mla requires a non-negative max_seqlen with cu_seqlens, got {max_seqlen}")


def _prep_cu_seqlens(cu_seqlens: torch.Tensor | None) -> torch.Tensor | None:
    if cu_seqlens is None:
        return None
    if cu_seqlens.dtype != torch.int32:
        cu_seqlens = cu_seqlens.to(torch.int32)
    return cu_seqlens if cu_seqlens.is_contiguous() else cu_seqlens.contiguous()


class _CuteD512MLAAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_rope, k_rope, qv, v, scale: float, cu_seqlens, max_seqlen: int):
        is_varlen = cu_seqlens is not None
        cu_c = _prep_cu_seqlens(cu_seqlens)
        has_qk = q_rope is not None

        b, s, h_q, d_v = qv.shape
        h_kv = v.shape[2]
        d_qk = q_rope.shape[-1] if has_qk else 0
        span = max_seqlen if is_varlen else s
        z_dim = (cu_c.numel() - 1) if is_varlen else b

        qv_c = qv.contiguous()
        v_c = v.contiguous()
        qr_c = q_rope.contiguous() if has_qk else None
        kr_c = k_rope.contiguous() if has_qk else None

        if s == 0 or span == 0 or z_dim == 0:
            out = torch.zeros((b, s, h_q, d_v), dtype=qv.dtype, device=qv.device)
            lse = torch.empty((b, s, h_q), dtype=torch.float32, device=qv.device)
        else:
            if is_varlen:
                qr_in = qr_c.view(b * s, h_q, d_qk) if has_qk else None
                kr_in = kr_c.view(b * s, h_kv, d_qk) if has_qk else None
                qv_in = qv_c.view(b * s, h_q, d_v)
                v_in = v_c.view(b * s, h_kv, d_v)
            else:
                qr_in, kr_in, qv_in, v_in = qr_c, kr_c, qv_c, v_c
            out_raw, lse_raw = _mla_forward_bshd(qr_in, kr_in, qv_in, v_in, scale=scale, cu_seqlens=cu_c)
            out = out_raw.view(b, s, h_q, d_v)
            lse = lse_raw.view(b, s, h_q)

        if any(ctx.needs_input_grad[:4]):
            ctx.save_for_backward(qr_c, kr_c, qv_c, v_c, out, lse, cu_c)
            ctx.scale = scale
            ctx.max_seqlen = max_seqlen
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        needs_q, needs_k, needs_qv, needs_v = ctx.needs_input_grad[:4]
        if not (needs_q or needs_k or needs_qv or needs_v):
            return None, None, None, None, None, None, None

        qr_c, kr_c, qv_c, v_c, out, lse, cu_c = ctx.saved_tensors
        is_varlen = cu_c is not None
        has_qk = qr_c is not None
        b, s, h_q, d_v = qv_c.shape
        h_kv = v_c.shape[2]
        d_qk = qr_c.shape[-1] if has_qk else 0
        span = ctx.max_seqlen if is_varlen else s
        z_dim = (cu_c.numel() - 1) if is_varlen else b

        if s == 0 or span == 0 or z_dim == 0:
            dq = torch.zeros_like(qr_c) if (has_qk and needs_q) else None
            dk = torch.zeros_like(kr_c) if (has_qk and needs_k) else None
            dqv = torch.zeros_like(qv_c) if needs_qv else None
            dv = torch.zeros_like(v_c) if needs_v else None
            return dq, dk, dqv, dv, None, None, None

        do_c = grad_output.contiguous()
        if is_varlen:
            qr_in = qr_c.view(b * s, h_q, d_qk) if has_qk else None
            kr_in = kr_c.view(b * s, h_kv, d_qk) if has_qk else None
            qv_in = qv_c.view(b * s, h_q, d_v)
            v_in = v_c.view(b * s, h_kv, d_v)
            o_in = out.view(b * s, h_q, d_v)
            do_in = do_c.view(b * s, h_q, d_v)
            lse_in = lse.view(b * s, h_q)
        else:
            qr_in, kr_in, qv_in, v_in, o_in, do_in, lse_in = qr_c, kr_c, qv_c, v_c, out, do_c, lse

        dq, dk, dqv, dv = _mla_backward_bshd(
            qr_in,
            kr_in,
            qv_in,
            v_in,
            o_in,
            do_in,
            lse_in,
            scale=ctx.scale,
            cu_seqlens=cu_c,
            needs_q=needs_q,
            needs_k=needs_k,
            needs_qv=needs_qv,
            needs_v=needs_v,
        )
        if dq is not None:
            dq = dq.view(b, s, h_q, d_qk)
        if dk is not None:
            dk = dk.view(b, s, h_kv, d_qk)
        if dqv is not None:
            dqv = dqv.view(b, s, h_q, d_v)
        if dv is not None:
            dv = dv.view(b, s, h_kv, d_v)
        return dq, dk, dqv, dv, None, None, None


class _CuteD512Gemma4MLAAttention(torch.autograd.Function):
    """Exact algebraic Gemma 4 ``D=512`` global attention via fused 2CTA SM100/SM103 MLA forward
    and zero-wasted-FLOP software-pipelined 2CTA backward (1,536 + 2,048 = 3,584 D-units)."""

    @staticmethod
    def forward(ctx, query, key, value, k_norm_weight, scale: float, rotary_dim: int, cu_seqlens, max_seqlen: int):
        is_varlen = cu_seqlens is not None
        cu_c = _prep_cu_seqlens(cu_seqlens)
        b, h_q, s, dim = query.shape
        h_kv = key.shape[1]
        half_rot = rotary_dim // 2
        half_dim = dim // 2
        span = max_seqlen if is_varlen else s
        z_dim = (cu_c.numel() - 1) if is_varlen else b

        q_c = query if query.stride(-1) == 1 else query.contiguous()
        k_c = key if key.stride(-1) == 1 else key.contiguous()
        v_c = value if value.stride(-1) == 1 else value.contiguous()
        w_c = k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous()

        if s == 0 or span == 0 or z_dim == 0:
            out = torch.zeros((b, s, h_q, dim), dtype=query.dtype, device=query.device)
            lse = torch.empty((b, s, h_q), dtype=torch.float32, device=query.device)
        else:
            q_rope = torch.empty((b, s, h_q, rotary_dim), dtype=query.dtype, device=query.device)
            qv = torch.empty((b, s, h_q, dim), dtype=query.dtype, device=query.device)
            k_rope = torch.empty((b, s, h_kv, rotary_dim), dtype=query.dtype, device=query.device)
            v_bshd = torch.empty((b, s, h_kv, dim), dtype=query.dtype, device=query.device)
            _gemma4_mla_prep_fwd_kernel[(triton.cdiv(s, _PREP_BLOCK_S), h_q + h_kv, b)](
                q_c,
                k_c,
                v_c,
                w_c,
                q_rope,
                qv,
                k_rope,
                v_bshd,
                s,
                h_q,
                h_kv,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                q_rope.stride(0),
                q_rope.stride(1),
                q_rope.stride(2),
                qv.stride(0),
                qv.stride(1),
                qv.stride(2),
                k_rope.stride(0),
                k_rope.stride(1),
                k_rope.stride(2),
                v_bshd.stride(0),
                v_bshd.stride(1),
                v_bshd.stride(2),
                HALF_ROT=half_rot,
                HALF_DIM=half_dim,
                DIM=dim,
                BLOCK_S=_PREP_BLOCK_S,
                num_warps=4,
            )
            if is_varlen:
                out_raw, lse_raw = _mla_forward_bshd(
                    q_rope.view(b * s, h_q, rotary_dim),
                    k_rope.view(b * s, h_kv, rotary_dim),
                    qv.view(b * s, h_q, dim),
                    v_bshd.view(b * s, h_kv, dim),
                    scale=scale,
                    cu_seqlens=cu_c,
                )
                out = out_raw.view(b, s, h_q, dim)
                lse = lse_raw.view(b, s, h_q)
            else:
                out, lse = _mla_forward_bshd(q_rope, k_rope, qv, v_bshd, scale=scale, cu_seqlens=None)

        if any(ctx.needs_input_grad[:4]):
            # Save only inputs + out + lse (zero extra intermediate activations!)
            ctx.save_for_backward(q_c, k_c, v_c, w_c, out, lse, cu_c)
            ctx.scale = scale
            ctx.rotary_dim = rotary_dim
            ctx.max_seqlen = max_seqlen
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        needs_q, needs_k, needs_v, needs_w = ctx.needs_input_grad[:4]
        if not (needs_q or needs_k or needs_v or needs_w):
            return None, None, None, None, None, None, None, None

        q_c, k_c, v_c, w_c, out, lse, cu_c = ctx.saved_tensors
        is_varlen = cu_c is not None
        b, h_q, s, dim = q_c.shape
        h_kv = k_c.shape[1]
        rotary_dim = ctx.rotary_dim
        half_rot = rotary_dim // 2
        half_dim = dim // 2
        span = ctx.max_seqlen if is_varlen else s
        z_dim = (cu_c.numel() - 1) if is_varlen else b

        if s == 0 or span == 0 or z_dim == 0:
            gq = torch.zeros_like(q_c) if needs_q else None
            gk = torch.zeros_like(k_c) if needs_k else None
            gv = torch.zeros_like(v_c) if needs_v else None
            gw = torch.zeros_like(w_c) if needs_w else None
            return gq, gk, gv, gw, None, None, None, None

        do_c = grad_output if grad_output.stride(-1) == 1 else grad_output.contiguous()
        lse_c = lse if lse.is_contiguous() else lse.contiguous()

        # Fused single-pass backward prep: permuted [rope(128), nope(384)] Q_eff, K_eff, V_perm, dO_perm + dPsum
        q_eff = torch.empty((b, s, h_q, dim), dtype=q_c.dtype, device=q_c.device)
        k_eff = torch.empty((b, s, h_kv, dim), dtype=q_c.dtype, device=q_c.device)
        v_perm = torch.empty((b, s, h_kv, dim), dtype=q_c.dtype, device=q_c.device)
        do_perm = torch.empty((b, s, h_q, dim), dtype=q_c.dtype, device=q_c.device)
        dpsum = torch.empty((b, s, h_q), dtype=torch.float32, device=q_c.device)
        _gemma4_mla_prep_bwd_kernel[(triton.cdiv(s, _PREP_BLOCK_S), h_q + h_kv, b)](
            q_c,
            k_c,
            v_c,
            out,
            do_c,
            w_c,
            q_eff,
            k_eff,
            v_perm,
            do_perm,
            dpsum,
            s,
            h_q,
            h_kv,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            q_eff.stride(0),
            q_eff.stride(1),
            q_eff.stride(2),
            k_eff.stride(0),
            k_eff.stride(1),
            k_eff.stride(2),
            dpsum.stride(0),
            dpsum.stride(1),
            HALF_ROT=half_rot,
            HALF_DIM=half_dim,
            DIM=dim,
            BLOCK_S=_PREP_BLOCK_S,
            num_warps=4,
        )

        if is_varlen:
            qe_in = q_eff.view(b * s, h_q, dim)
            ke_in = k_eff.view(b * s, h_kv, dim)
            vp_in = v_perm.view(b * s, h_kv, dim)
            dop_in = do_perm.view(b * s, h_q, dim)
            lse_in = lse_c.view(b * s, h_q)
            dp_in = dpsum.view(b * s, h_q)
        else:
            qe_in, ke_in, vp_in, dop_in, lse_in, dp_in = q_eff, k_eff, v_perm, do_perm, lse_c, dpsum

        grad_q = None
        grad_w = None
        if needs_q or needs_w:
            dq_eff = _d512_backward_dq_bshd(
                qe_in, ke_in, vp_in, dop_in, lse_in, dp_in, scale=ctx.scale, cu_seqlens=cu_c, shared_kv_hi=True
            ).view(b, s, h_q, dim)
            grad_q = torch.empty((b, h_q, s, dim), dtype=q_c.dtype, device=q_c.device) if needs_q else q_c
            num_s_tiles = triton.cdiv(s, _POST_Q_BLOCK_S)
            num_tiles = b * h_q * num_s_tiles
            dev_idx = q_c.device.index if q_c.device.index is not None else torch.cuda.current_device()
            num_ctas = min(num_tiles, _sm_count(dev_idx) * _DW_CTAS_PER_SM)
            dw_partial = torch.empty((num_ctas, dim), dtype=torch.float32, device=q_c.device) if needs_w else q_c
            _gemma4_mla_post_bwd_q_perm_kernel[(num_ctas,)](
                q_c,
                w_c,
                dq_eff,
                grad_q,
                dw_partial,
                num_tiles,
                num_s_tiles,
                s,
                h_q,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                dq_eff.stride(0),
                dq_eff.stride(1),
                dq_eff.stride(2),
                grad_q.stride(0),
                grad_q.stride(1),
                grad_q.stride(2),
                NEEDS_Q=needs_q,
                NEEDS_W=needs_w,
                HALF_ROT=half_rot,
                HALF_DIM=half_dim,
                DIM=dim,
                BLOCK_S=_POST_Q_BLOCK_S,
                num_warps=4,
            )
            if needs_w:
                grad_w = torch.empty((dim,), dtype=w_c.dtype, device=w_c.device)
                _reduce_dw_deterministic_kernel[(dim // _REDUCE_DW_BLOCK_D,)](
                    dw_partial,
                    grad_w,
                    num_ctas,
                    HALF_ROT=half_rot,
                    HALF_DIM=half_dim,
                    DIM=dim,
                    BLOCK_D=_REDUCE_DW_BLOCK_D,
                    BLOCK_R=_REDUCE_DW_BLOCK_R,
                    num_warps=2,
                )
            if not needs_q:
                grad_q = None

        grad_k = None
        grad_v = None
        if needs_k or needs_v:
            dk_r, dv_p = _gemma4_backward_dkdv_bshd(
                qe_in, ke_in, vp_in, dop_in, lse_in, dp_in, scale=ctx.scale, cu_seqlens=cu_c
            )
            dk_r = dk_r.view(b, s, h_kv, rotary_dim)
            dv_p = dv_p.view(b, s, h_kv, dim)
            grad_k = torch.empty((b, h_kv, s, dim), dtype=q_c.dtype, device=q_c.device) if needs_k else q_c
            grad_v = torch.empty((b, h_kv, s, dim), dtype=q_c.dtype, device=q_c.device) if needs_v else q_c
            _gemma4_mla_post_bwd_kv_perm_kernel[(triton.cdiv(s, _POST_KV_BLOCK_S), h_kv, b)](
                dk_r,
                dv_p,
                grad_k,
                grad_v,
                s,
                dk_r.stride(0),
                dk_r.stride(1),
                dk_r.stride(2),
                dv_p.stride(0),
                dv_p.stride(1),
                dv_p.stride(2),
                grad_k.stride(0),
                grad_k.stride(1),
                grad_k.stride(2),
                grad_v.stride(0),
                grad_v.stride(1),
                grad_v.stride(2),
                NEEDS_K=needs_k,
                NEEDS_V=needs_v,
                HALF_ROT=half_rot,
                HALF_DIM=half_dim,
                DIM=dim,
                BLOCK_S=_POST_KV_BLOCK_S,
                num_warps=4,
            )
            if not needs_k:
                grad_k = None
            if not needs_v:
                grad_v = None

        return grad_q, grad_k, grad_v, grad_w, None, None, None, None


def cute_d512_mla_attention(
    q_rope: torch.Tensor | None,
    k_rope: torch.Tensor | None,
    qv: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
) -> torch.Tensor:
    """Blackwell SM100/SM103 fused 2CTA causal MLA attention computing
    ``softmax(scale * (q_rope @ k_rope^T + qv @ v^T)) @ v`` for ``[B, S, H, D]`` tensors
    (``D_v = 512``, ``D_qk in {0, 64, 128}``). Atomic-free and bitwise deterministic in both
    directions across dense and packed-document (``cu_seqlens``) inputs."""
    if (q_rope is None) != (k_rope is None):
        raise ValueError("cute_d512_mla_attention requires q_rope and k_rope to be both provided or both None")
    if qv.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"cute_d512_mla_attention takes 4D [batch, seq, heads, dim] tensors, got {tuple(qv.shape)} and {tuple(v.shape)}"
        )
    b, s, h_q, d_v = qv.shape
    h_kv = v.shape[2]
    if v.shape[0] != b or v.shape[1] != s or v.shape[3] != d_v:
        raise ValueError(f"v shape {tuple(v.shape)} does not match qv shape {tuple(qv.shape)}")
    if qv.dtype != v.dtype:
        raise ValueError(f"cute_d512_mla_attention requires matching dtypes, got {qv.dtype} and {v.dtype}")
    d_qk = 0
    if q_rope is not None:
        if q_rope.ndim != 4 or k_rope.ndim != 4:
            raise ValueError(
                f"q_rope and k_rope must be 4D [batch, seq, heads, d_qk], got {tuple(q_rope.shape)}, {tuple(k_rope.shape)}"
            )
        d_qk = q_rope.shape[3]
        if q_rope.shape[:3] != (b, s, h_q) or k_rope.shape != (b, s, h_kv, d_qk):
            raise ValueError(
                f"q_rope {tuple(q_rope.shape)} / k_rope {tuple(k_rope.shape)} do not match qv {tuple(qv.shape)} / v {tuple(v.shape)}"
            )
        if not (q_rope.dtype == k_rope.dtype == qv.dtype):
            raise ValueError(
                f"cute_d512_mla_attention requires one dtype, got {q_rope.dtype}, {k_rope.dtype}, {qv.dtype}"
            )
    _require_cu_seqlens(cu_seqlens, max_seqlen, qv.device)
    reason = cute_d512_mla_unsupported(
        qv.dtype, qv.device, d_v, h_q, h_kv, head_dim_qk=d_qk, is_varlen=cu_seqlens is not None
    )
    if reason is not None:
        raise ValueError(reason)
    return _CuteD512MLAAttention.apply(
        q_rope,
        k_rope,
        qv,
        v,
        float(scale),
        cu_seqlens,
        0 if max_seqlen is None else int(max_seqlen),
    )


def cute_d512_gemma4_mla_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    scale: float,
    rotary_dim: int = 128,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
) -> torch.Tensor:
    """Exact Blackwell SM100/SM103 fused 2CTA MLA attention for Gemma 4 ``D=512`` global layers
    (``query`` ``[B, H_q, S, 512]``, ``key``/``value`` ``[B, H_kv, S, 512]``, ``k_norm_weight`` ``[512]``),
    returning ``[B, S, H_q, 512]``.

    Requires Gemma 4's ``attention_k_eq_v=True`` proportional-RoPE invariant (``rotary_dim=128``): ``key``
    and ``value`` share the same pre-weight normalized hidden states, with ``[0:64] U [256:320]`` rotated
    and all remaining 384 channels equal to ``value * k_norm_weight``. Atomic-free and bitwise deterministic
    in both directions across dense and varlen (``cu_seqlens``) inputs, composing directly with
    :func:`halo.kernels.qk_norm_rope.fused_qkv_norm_rope`."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"cute_d512_gemma4_mla_attention takes 4D [B, H, S, D] tensors, got "
            f"{tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    b, h_q, s, dim = query.shape
    h_kv = key.shape[1]
    if key.shape != value.shape or key.shape[0] != b or key.shape[2:] != (s, dim):
        raise ValueError(
            f"key/value shapes {tuple(key.shape)}, {tuple(value.shape)} do not match query {tuple(query.shape)}"
        )
    if k_norm_weight.ndim != 1 or k_norm_weight.shape[0] != dim:
        raise ValueError(f"k_norm_weight must have shape ({dim},), got {tuple(k_norm_weight.shape)}")
    if not (query.dtype == key.dtype == value.dtype == k_norm_weight.dtype):
        raise ValueError(
            f"cute_d512_gemma4_mla_attention requires one dtype, got "
            f"{query.dtype}, {key.dtype}, {value.dtype}, {k_norm_weight.dtype}"
        )
    if rotary_dim != 128:
        raise ValueError(f"cute_d512_gemma4_mla_attention requires rotary_dim=128, got {rotary_dim}")
    _require_cu_seqlens(cu_seqlens, max_seqlen, query.device)
    reason = cute_d512_mla_unsupported(
        query.dtype, query.device, dim, h_q, h_kv, head_dim_qk=rotary_dim, is_varlen=cu_seqlens is not None
    )
    if reason is not None:
        raise ValueError(reason)
    return _CuteD512Gemma4MLAAttention.apply(
        query,
        key,
        value,
        k_norm_weight,
        float(scale),
        int(rotary_dim),
        cu_seqlens,
        0 if max_seqlen is None else int(max_seqlen),
    )


def warm_cute_d512_mla_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    *,
    head_dim_qk: int = 128,
    head_dim_v: int = 512,
) -> None:
    """Precompile dense (B=1 and B>1) and varlen forward + backward CuTe MLA and Gemma 4 kernels so no rank
    compiles mid-run."""
    reason = cute_d512_mla_unsupported(dtype, device, head_dim_v, heads, kv_heads, head_dim_qk=head_dim_qk)
    if reason is not None:
        raise ValueError(reason)
    length = 256
    cu_seqlens = torch.tensor([0, length // 2, length], dtype=torch.int32, device=device)
    for batch, is_varlen in ((1, False), (2, False), (1, True)):
        cu = cu_seqlens if is_varlen else None
        ms = length - length // 2 if is_varlen else None
        if head_dim_qk == 128:
            q = torch.zeros((batch, heads, length, head_dim_v), dtype=dtype, device=device, requires_grad=True)
            k = torch.zeros((batch, kv_heads, length, head_dim_v), dtype=dtype, device=device, requires_grad=True)
            v = torch.zeros((batch, kv_heads, length, head_dim_v), dtype=dtype, device=device, requires_grad=True)
            w = torch.ones((head_dim_v,), dtype=dtype, device=device, requires_grad=True)
            out = cute_d512_gemma4_mla_attention(q, k, v, w, scale=1.0, rotary_dim=128, cu_seqlens=cu, max_seqlen=ms)
            out.backward(torch.zeros_like(out))
        qv = torch.zeros((batch, length, heads, head_dim_v), dtype=dtype, device=device, requires_grad=True)
        v_m = torch.zeros((batch, length, kv_heads, head_dim_v), dtype=dtype, device=device, requires_grad=True)
        qr = (
            torch.zeros((batch, length, heads, head_dim_qk), dtype=dtype, device=device, requires_grad=True)
            if head_dim_qk > 0
            else None
        )
        kr = (
            torch.zeros((batch, length, kv_heads, head_dim_qk), dtype=dtype, device=device, requires_grad=True)
            if head_dim_qk > 0
            else None
        )
        out_m = cute_d512_mla_attention(qr, kr, qv, v_m, scale=1.0, cu_seqlens=cu, max_seqlen=ms)
        out_m.backward(torch.zeros_like(out_m))
    torch.cuda.synchronize(device)
