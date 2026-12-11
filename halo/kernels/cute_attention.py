"""Blackwell SM100/SM103 FlashAttention for wide heads: 2CTA CuTe DSL for head_dim=256 (causal and sliding window)
and MLA CuTe forward paired with GQA-folded tiled tcgen05 FP32-score backward for head_dim=512 (causal).
Both paths are atomic-free and bitwise deterministic across dense and packed-document (``cu_seqlens``) inputs."""

from __future__ import annotations

import ctypes
import functools
import logging
import os
from collections.abc import Callable
from typing import Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, const_expr
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import tcgen05
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.pipeline import PipelineAsync
    from flash_attn.cute import barrier, copy_utils, pipeline
    from flash_attn.cute import flash_bwd_sm100 as _fa_bwd_sm100
    from flash_attn.cute.block_info import BlockInfo
    from flash_attn.cute.block_sparsity import BlockSparseTensors
    from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
    from flash_attn.cute.flash_bwd_preprocess import PackGQA
    from flash_attn.cute.flash_bwd_sm100 import FlashAttentionBackwardSm100
    from flash_attn.cute.flash_fwd_sm100 import FlashAttentionForwardSm100
    from flash_attn.cute.interface import (
        BIN_BATCH_SEARCH_THRESH,
        _bwd_preprocess,
        _compile_bwd_postprocess,
        _compile_bwd_preprocess,
        _compute_tile_cumsum,
        _flash_attn_fwd,
        get_broadcast_dims,
        to_cute_tensor,
        torch2cute_dtype_map,
    )
    from flash_attn.cute.seqlen_info import sequence_row_offset
    from flash_attn.cute.sm100_hd256_2cta_fmha_backward_dkdvkernel import (
        BlackwellFusedMultiHeadAttentionBackwardDKDVKernel,
    )
    from flash_attn.cute.sm100_hd256_2cta_fmha_backward_dqkernel import (
        BlackwellFusedMultiHeadAttentionBackwardDQKernel,
    )
    from flash_attn.cute.utils import (
        AuxData,
        as_bshkrd_tensor,
        as_shhb_tensor,
        convert_from_dlpack_leading_static,
    )

    _CUTE_IMPORT_OK = True
except ImportError:
    _CUTE_IMPORT_OK = False

logger = logging.getLogger(__name__)

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_HEAD_DIMS = (256, 512)
_LOG2_E = 1.4426950408889634
_TL_LOG2_E = tl.constexpr(_LOG2_E)
_TL_INV_LOG2_E = tl.constexpr(1.0 / _LOG2_E)
_HD256_M_BLOCK = 128
_HD256_N_BLOCK = 64
_HD256_FUSED_CLUSTER_SIZE = 2
_HD256_FUSED_CAUSAL_MAX_SEQ = 4096
_D512_SCRATCH_BUDGET_BYTES = 384 * 1024 * 1024
_D512_FUSED_BLOCK_M = 4
_D512_FUSED_BLOCK_N = 1024
_D512_FWD_SOFTMAX_BLOCK_N = 512

# cuBLAS constants for cublasGemmStridedBatchedEx (BF16/FP16 inputs -> FP32 output/accumulate).
_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1
_CUDA_R_32F = 0
_CUDA_R_16F = 2
_CUDA_R_16BF = 14
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
_CUBLAS_LIB_CANDIDATES = ("libcublas.so.13", "libcublas.so.12", "libcublas.so")

# Compiled CuTe DSL executables: dense forward, backward preprocess/postprocess, split 2CTA fallback, and fused SM100.
_hd256_fwd_cache: dict[tuple, Any] = {}
_hd256_pre_cache: dict[tuple, Any] = {}
_hd256_post_cache: dict[tuple, Any] = {}
_hd256_bwd_cache: dict[tuple, Any] = {}
_hd256_fused_bwd_cache: dict[tuple, Any] = {}
_DENSE_BHSD_TRANSPOSED_ORDER = (0, 2, 1, 3)
_DENSE_BSHD_ORDER = (0, 1, 2, 3)
_DENSE_FWD_STD_ORDERS = (
    _DENSE_BHSD_TRANSPOSED_ORDER,
    _DENSE_BHSD_TRANSPOSED_ORDER,
    _DENSE_BHSD_TRANSPOSED_ORDER,
)
_DENSE_FUSED_BWD_ORDERS = (
    _DENSE_BHSD_TRANSPOSED_ORDER,
    _DENSE_BHSD_TRANSPOSED_ORDER,
    _DENSE_BHSD_TRANSPOSED_ORDER,
    _DENSE_BSHD_ORDER,
    _DENSE_BHSD_TRANSPOSED_ORDER,
    _DENSE_BHSD_TRANSPOSED_ORDER,
)
if _CUTE_IMPORT_OK:
    _EMPTY_AUX_DATA = AuxData(None, None)
    _HD256_DQ_ACCUM_ORDER = FlashAttentionBackwardSm100.accum_tile_orders(True, _HD256_N_BLOCK)[0]
else:
    _EMPTY_AUX_DATA = None
    _HD256_DQ_ACCUM_ORDER = None


@functools.lru_cache(maxsize=16)
def _device_sm_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


@functools.lru_cache(maxsize=16)
def _device_arch(device_index: int) -> int:
    major, minor = torch.cuda.get_device_capability(device_index)
    return major * 10 + minor


@functools.lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _cute_stack_available() -> bool:
    return _CUTE_IMPORT_OK


@functools.lru_cache(maxsize=1)
def _load_cublas_strided_batched_ex():
    for name in _CUBLAS_LIB_CANDIDATES:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        fn = lib.cublasGemmStridedBatchedEx
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        return fn
    return None


def _cuda_dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return _CUDA_R_16BF
    if dtype == torch.float16:
        return _CUDA_R_16F
    if dtype == torch.float32:
        return _CUDA_R_32F
    raise ValueError(f"Unsupported cuBLAS GEMM dtype: {dtype}")


def _bmm_fp32_out(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> None:
    """Row-major batched GEMM ``c = alpha * op(a) @ op(b) + beta * c`` via ``cublasGemmStridedBatchedEx`` with FP32
    accumulation and FP32 output."""
    fn = _load_cublas_strided_batched_ex()
    if fn is None:
        raise RuntimeError("libcublas is unavailable; cannot launch cublasGemmStridedBatchedEx")
    handle = torch.cuda.current_blas_handle()
    batch, m_dim, n_dim = c.shape
    k_dim = a.shape[1] if trans_a else a.shape[2]
    alpha_c = ctypes.c_float(alpha)
    beta_c = ctypes.c_float(beta)
    # Row-major C[M, N] = op(A) @ op(B) maps to col-major C^T[N, M] = op(B)^T @ op(A)^T.
    status = fn(
        ctypes.c_void_p(handle),
        _CUBLAS_OP_T if trans_b else _CUBLAS_OP_N,
        _CUBLAS_OP_T if trans_a else _CUBLAS_OP_N,
        n_dim,
        m_dim,
        k_dim,
        ctypes.byref(alpha_c),
        ctypes.c_void_p(b.data_ptr()),
        _cuda_dtype_code(b.dtype),
        b.stride(1),
        b.stride(0),
        ctypes.c_void_p(a.data_ptr()),
        _cuda_dtype_code(a.dtype),
        a.stride(1),
        a.stride(0),
        ctypes.byref(beta_c),
        ctypes.c_void_p(c.data_ptr()),
        _cuda_dtype_code(c.dtype),
        c.stride(1),
        c.stride(0),
        batch,
        _CUBLAS_COMPUTE_32F,
        _CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    if status != 0:
        raise RuntimeError(f"cublasGemmStridedBatchedEx failed with cuBLAS status {status}")


def _is_shared_kv(key: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        key.data_ptr() == value.data_ptr()
        and key.shape == value.shape
        and key.stride() == value.stride()
        and key.dtype == value.dtype
    )


def _select_d512_tiles(batch_kv: int, gqa_group: int, seq_len: int) -> tuple[int, int]:
    """Pick ``(C_m, C_n)`` tile sizes that saturate B300 tcgen05 while bounding FP32/BF16 scratch buffers."""
    # Scratch buffers hold S (4B) + dP (4B) + P (2B) + dS (2B) = 12 bytes per score element.
    bytes_per_mn = batch_kv * gqa_group * 12
    for c_m, c_n in ((1024, 2048), (1024, 1024), (512, 1024), (512, 512), (256, 512)):
        eff_m = min(c_m, seq_len)
        eff_n = min(c_n, seq_len)
        if bytes_per_mn * eff_m * eff_n <= _D512_SCRATCH_BUDGET_BYTES:
            return c_m, c_n
    return 256, 256


# ---------------------------------------------------------------------------
# D=512 Triton helper kernels (delta+LSE, fused P/dS, online softmax, tile pack/unpack)
# ---------------------------------------------------------------------------


@triton.jit
def _delta_lse_kernel(
    O_ptr,  # noqa: N803
    DO_ptr,  # noqa: N803
    LSE_ptr,  # noqa: N803
    DELTA_ptr,  # noqa: N803
    LSE_OUT_ptr,  # noqa: N803
    seq_len,
    h_kv,
    gqa_group,
    o_s0,
    o_s1,
    o_s2,
    o_s3,
    do_s0,
    do_s1,
    do_s2,
    do_s3,
    lse_s0,
    lse_s1,
    lse_s2,
    D: tl.constexpr,  # noqa: N803
):
    sg = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // h_kv
    hk = bh % h_kv
    s = sg // gqa_group
    g = sg % gqa_group
    hq = hk * gqa_group + g
    offs_d = tl.arange(0, D)
    o_off = b.to(tl.int64) * o_s0 + s.to(tl.int64) * o_s1 + hq.to(tl.int64) * o_s2 + offs_d * o_s3
    do_off = b.to(tl.int64) * do_s0 + s.to(tl.int64) * do_s1 + hq.to(tl.int64) * do_s2 + offs_d * do_s3
    o_v = tl.load(O_ptr + o_off).to(tl.float32)
    do_v = tl.load(DO_ptr + do_off).to(tl.float32)
    delta = tl.sum(o_v * do_v, axis=0)
    out_idx = bh.to(tl.int64) * (seq_len * gqa_group) + sg
    tl.store(DELTA_ptr + out_idx, delta)
    lse_off = b.to(tl.int64) * lse_s0 + s.to(tl.int64) * lse_s1 + hq.to(tl.int64) * lse_s2
    lse_v = tl.load(LSE_ptr + lse_off) * _TL_LOG2_E
    tl.store(LSE_OUT_ptr + out_idx, lse_v)


@triton.jit
def _fused_p_ds_kernel(
    S_ptr,  # noqa: N803
    DP_ptr,  # noqa: N803
    LSE_ptr,  # noqa: N803
    DELTA_ptr,  # noqa: N803
    P_ptr,  # noqa: N803
    DS_ptr,  # noqa: N803
    m_eff,
    gqa_group,
    n_blk,
    q_start,
    k_start,
    scale_log2_e,
    s_b_stride,
    s_r_stride,
    lse_b_stride,
    IS_DIAG: tl.constexpr,  # noqa: N803
    BLOCK_M: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    pid_n = tl.program_id(2)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < m_eff
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_mask = cols < n_blk
    rc_mask = r_mask[:, None] & c_mask[None, :]

    base = bh.to(tl.int64) * s_b_stride + rows[:, None].to(tl.int64) * s_r_stride + cols[None, :]
    s_val = tl.load(S_ptr + base, mask=rc_mask, other=-1.0e20)
    dp_val = tl.load(DP_ptr + base, mask=rc_mask, other=0.0)

    lse_off = bh.to(tl.int64) * lse_b_stride + rows.to(tl.int64)
    lse = tl.load(LSE_ptr + lse_off, mask=r_mask, other=0.0)
    delta = tl.load(DELTA_ptr + lse_off, mask=r_mask, other=0.0)

    probs = tl.exp2(s_val * scale_log2_e - lse[:, None])
    if IS_DIAG:
        q_pos = q_start + (rows // gqa_group)
        k_pos = k_start + cols
        valid = rc_mask & (k_pos[None, :] <= q_pos[:, None])
        probs = tl.where(valid, probs, 0.0)
    ds = probs * (dp_val - delta[:, None])

    tl.store(P_ptr + base, probs.to(P_ptr.dtype.element_ty), mask=rc_mask)
    tl.store(DS_ptr + base, ds.to(DS_ptr.dtype.element_ty), mask=rc_mask)


@triton.jit
def _pack_q_do_tile_kernel(
    Q_ptr,  # noqa: N803
    DO_ptr,  # noqa: N803
    Q_OUT_ptr,  # noqa: N803
    DO_OUT_ptr,  # noqa: N803
    gqa_group,
    q0,
    q_s0,
    q_s1,
    q_s2,
    do_s0,
    do_s1,
    do_s2,
    out_b_stride,
    out_r_stride,
    h_kv,
    D: tl.constexpr,  # noqa: N803
):
    mg = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // h_kv
    hk = bh % h_kv
    m = mg // gqa_group
    g = mg % gqa_group
    hq = hk * gqa_group + g
    offs_d = tl.arange(0, D)
    s = q0 + m
    q_v = tl.load(Q_ptr + b.to(tl.int64) * q_s0 + hq.to(tl.int64) * q_s1 + s.to(tl.int64) * q_s2 + offs_d)
    do_v = tl.load(DO_ptr + b.to(tl.int64) * do_s0 + s.to(tl.int64) * do_s1 + hq.to(tl.int64) * do_s2 + offs_d)
    out_off = bh.to(tl.int64) * out_b_stride + mg.to(tl.int64) * out_r_stride + offs_d
    tl.store(Q_OUT_ptr + out_off, q_v)
    tl.store(DO_OUT_ptr + out_off, do_v)


@triton.jit
def _pack_q_tile_kernel(
    Q_ptr,  # noqa: N803
    Q_OUT_ptr,  # noqa: N803
    gqa_group,
    q0,
    q_s0,
    q_s1,
    q_s2,
    out_b_stride,
    out_r_stride,
    h_kv,
    D: tl.constexpr,  # noqa: N803
):
    mg = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // h_kv
    hk = bh % h_kv
    m = mg // gqa_group
    g = mg % gqa_group
    hq = hk * gqa_group + g
    offs_d = tl.arange(0, D)
    s = q0 + m
    q_v = tl.load(Q_ptr + b.to(tl.int64) * q_s0 + hq.to(tl.int64) * q_s1 + s.to(tl.int64) * q_s2 + offs_d)
    out_off = bh.to(tl.int64) * out_b_stride + mg.to(tl.int64) * out_r_stride + offs_d
    tl.store(Q_OUT_ptr + out_off, q_v)


@triton.jit
def _unpack_dq_tile_kernel(
    SRC_ptr,  # noqa: N803
    DST_ptr,  # noqa: N803
    gqa_group,
    q0,
    src_b_stride,
    src_r_stride,
    dst_b_stride,
    dst_h_stride,
    dst_s_stride,
    h_kv,
    D: tl.constexpr,  # noqa: N803
):
    mg = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // h_kv
    hk = bh % h_kv
    m = mg // gqa_group
    g = mg % gqa_group
    hq = hk * gqa_group + g
    offs_d = tl.arange(0, D)
    v = tl.load(SRC_ptr + bh.to(tl.int64) * src_b_stride + mg.to(tl.int64) * src_r_stride + offs_d)
    dst_off = (
        b.to(tl.int64) * dst_b_stride
        + hq.to(tl.int64) * dst_h_stride
        + (q0 + m).to(tl.int64) * dst_s_stride
        + offs_d
    )
    tl.store(DST_ptr + dst_off, v.to(DST_ptr.dtype.element_ty))


@triton.jit
def _fwd_online_softmax_kernel(
    S_ptr,  # noqa: N803
    P_ptr,  # noqa: N803
    M_ptr,  # noqa: N803
    L_ptr,  # noqa: N803
    DECAY_ptr,  # noqa: N803
    m_eff,
    gqa_group,
    n_blk,
    q_start,
    k_start,
    scale_log2_e,
    s_b_stride,
    s_r_stride,
    IS_DIAG: tl.constexpr,  # noqa: N803
    IS_FIRST: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(0)
    bh = tl.program_id(1)
    q_pos = q_start + (row // gqa_group)
    base_row = bh.to(tl.int64) * s_b_stride + row.to(tl.int64) * s_r_stride
    stat_idx = bh.to(tl.int64) * m_eff + row

    row_max = tl.full((), -1.0e30, dtype=tl.float32)
    for n0 in range(0, n_blk, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        c_mask = cols < n_blk
        s = tl.load(S_ptr + base_row + cols, mask=c_mask, other=-1.0e30)
        if IS_DIAG:
            valid = c_mask & ((k_start + cols) <= q_pos)
            s = tl.where(valid, s, -1.0e30)
        row_max = tl.maximum(row_max, tl.max(s, axis=0))

    row_max_scaled = row_max * scale_log2_e
    if IS_FIRST:
        new_max = row_max_scaled
        decay = 0.0
        old_l = 0.0
    else:
        old_max = tl.load(M_ptr + stat_idx)
        new_max = tl.maximum(old_max, row_max_scaled)
        decay = tl.exp2(old_max - new_max)
        old_l = tl.load(L_ptr + stat_idx)

    sum_p = tl.zeros((), dtype=tl.float32)
    for n0 in range(0, n_blk, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        c_mask = cols < n_blk
        s = tl.load(S_ptr + base_row + cols, mask=c_mask, other=-1.0e30)
        p = tl.exp2(s * scale_log2_e - new_max)
        if IS_DIAG:
            valid = c_mask & ((k_start + cols) <= q_pos)
            p = tl.where(valid, p, 0.0)
        else:
            p = tl.where(c_mask, p, 0.0)
        sum_p += tl.sum(p, axis=0)
        tl.store(P_ptr + base_row + cols, p.to(P_ptr.dtype.element_ty), mask=c_mask)

    tl.store(M_ptr + stat_idx, new_max)
    tl.store(L_ptr + stat_idx, old_l * decay + sum_p)
    tl.store(DECAY_ptr + stat_idx, decay)


@triton.jit
def _scale_o_acc_kernel(
    O_ptr,  # noqa: N803
    DECAY_ptr,  # noqa: N803
    m_eff,
    o_b_stride,
    o_r_stride,
    D: tl.constexpr,  # noqa: N803
):
    row = tl.program_id(0)
    bh = tl.program_id(1)
    decay = tl.load(DECAY_ptr + bh.to(tl.int64) * m_eff + row)
    offs_d = tl.arange(0, D)
    off = bh.to(tl.int64) * o_b_stride + row.to(tl.int64) * o_r_stride + offs_d
    tl.store(O_ptr + off, tl.load(O_ptr + off) * decay)


@triton.jit
def _finalize_o_lse_tile_kernel(
    O_ACC_ptr,  # noqa: N803
    M_ptr,  # noqa: N803
    L_ptr,  # noqa: N803
    O_DST_ptr,  # noqa: N803
    LSE_DST_ptr,  # noqa: N803
    m_eff,
    gqa_group,
    q0,
    h_kv,
    o_acc_b_stride,
    o_acc_r_stride,
    o_dst_s0,
    o_dst_s1,
    o_dst_s2,
    lse_dst_s0,
    lse_dst_s1,
    lse_dst_s2,
    D: tl.constexpr,  # noqa: N803
):
    mg = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // h_kv
    hk = bh % h_kv
    m = mg // gqa_group
    g = mg % gqa_group
    hq = hk * gqa_group + g
    stat_idx = bh.to(tl.int64) * m_eff + mg
    m_val = tl.load(M_ptr + stat_idx)
    l_val = tl.load(L_ptr + stat_idx)
    inv_l = tl.where(l_val > 0.0, 1.0 / l_val, 0.0)
    offs_d = tl.arange(0, D)
    o_acc = tl.load(O_ACC_ptr + bh.to(tl.int64) * o_acc_b_stride + mg.to(tl.int64) * o_acc_r_stride + offs_d)
    o_norm = o_acc * inv_l
    s = q0 + m
    o_off = b.to(tl.int64) * o_dst_s0 + s.to(tl.int64) * o_dst_s1 + hq.to(tl.int64) * o_dst_s2 + offs_d
    tl.store(O_DST_ptr + o_off, o_norm.to(O_DST_ptr.dtype.element_ty))
    # Store natural-log LSE to match FlashAttentionMLAForwardSm100's LSE convention.
    lse_nat = (m_val + tl.log2(l_val)) * _TL_INV_LOG2_E
    lse_off = b.to(tl.int64) * lse_dst_s0 + s.to(tl.int64) * lse_dst_s1 + hq.to(tl.int64) * lse_dst_s2
    tl.store(LSE_DST_ptr + lse_off, lse_nat)


# ---------------------------------------------------------------------------
# D=256 SM100/SM103 2CTA CuTe DSL forward + local/causal backward
# ---------------------------------------------------------------------------


if _CUTE_IMPORT_OK:

    class _HD256TwoCtaBackward:
        """Thin CuTe host launcher for SM100/SM103 2CTA head_dim=256 dQ + dKdV supporting sliding windows."""

        def __init__(self, causal: bool, wl: int | None, wr: int | None):
            self.dq_kernel = BlackwellFusedMultiHeadAttentionBackwardDQKernel(
                cutlass.Float32,
                (128, 128, 256),
                causal,
                wl,
                wr,
                False,
                False,
                use_clc_scheduler=False,
            )
            self.dkdv_kernel = BlackwellFusedMultiHeadAttentionBackwardDKDVKernel(
                cutlass.Float32,
                (128, 64, 256),
                causal,
                wl,
                wr,
                use_clc_scheduler=False,
            )

        @cute.jit
        def __call__(
            self,
            Q: cute.Tensor,  # noqa: N803
            K: cute.Tensor,  # noqa: N803
            V: cute.Tensor,  # noqa: N803
            dO: cute.Tensor,  # noqa: N803
            lse_log2_t: cute.Tensor,
            dpsum_t: cute.Tensor,
            dQ: cute.Tensor,  # noqa: N803
            dK: cute.Tensor,  # noqa: N803
            dV: cute.Tensor,  # noqa: N803
            scale_softmax: cutlass.Float32,
            cumulative_s_q: cute.Tensor | None,
            cumulative_s_k: cute.Tensor | None,
            max_seqlen_q: Int32 | None = None,
            max_seqlen_k: Int32 | None = None,
            stream: cuda.CUstream = None,
        ):
            varlen = cumulative_s_q is not None or cumulative_s_k is not None
            q_rank = cute.rank(Q.layout)
            k_rank = cute.rank(K.layout)
            h_q = Q.shape[2] if cutlass.const_expr(q_rank == 4) else Q.shape[1]
            h_k = K.shape[2] if cutlass.const_expr(k_rank == 4) else K.shape[1]
            h_r = h_q // h_k
            b = cumulative_s_q.shape[0] - 1 if cutlass.const_expr(cumulative_s_q is not None) else Q.shape[0]

            Q, K, V, dQ, dK, dV, dO = [assume_tensor_aligned(t) for t in (Q, K, V, dQ, dK, dV, dO)]
            Q = as_bshkrd_tensor(Q, h_k, h_r, varlen)
            K = as_bshkrd_tensor(K, h_k, 1, varlen)
            V = as_bshkrd_tensor(V, h_k, 1, varlen)
            dQ = as_bshkrd_tensor(dQ, h_k, h_r, varlen)
            dK = as_bshkrd_tensor(dK, h_k, 1, varlen)
            dV = as_bshkrd_tensor(dV, h_k, 1, varlen)
            dO = as_bshkrd_tensor(dO, h_k, h_r, varlen)
            scaled_lse = as_shhb_tensor(lse_log2_t, h_k, h_r, b, varlen)
            sum_odo = as_shhb_tensor(dpsum_t, h_k, h_r, b, varlen)

            self.dq_kernel(
                Q, K, V, dQ, dO, scaled_lse, sum_odo,
                cumulative_s_q, cumulative_s_k, None, None,
                scale_softmax, max_seqlen_q, stream,
            )  # fmt: skip
            self.dkdv_kernel(
                Q, K, V, dK, dV, dO, scaled_lse, sum_odo,
                cumulative_s_q, cumulative_s_k, None, None,
                scale_softmax, max_seqlen_k, stream,
            )  # fmt: skip


def _build_hd256_bwd_executable(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    lse_log2: torch.Tensor,
    dpsum: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    *,
    is_causal: bool,
    window_size_left: int | None,
    window_size_right: int | None,
    scale: float,
):
    def to_cute_nd(t: torch.Tensor, align: int):
        return convert_from_dlpack_leading_static(
            t.detach(), leading_dim=t.ndim - 1, alignment=align, stride_order=t.dim_order()
        )

    def to_cute_dynamic(t: torch.Tensor, align: int):
        # LSE / dpsum have sequence length on the leading dim, so every mode must stay dynamic across seq lengths.
        return cute.runtime.from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=t.ndim - 1)

    is_varlen = cu_seqlens is not None
    # 1D cu_seqlens must keep dim 0 dynamic so batch count (shape[0] - 1) stays dynamic in MLIR.
    cu_cute = cute.runtime.from_dlpack(cu_seqlens.detach(), assumed_align=4).mark_layout_dynamic() if is_varlen else None
    max_s_cute = cutlass.Int32(0) if is_varlen else None
    current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    obj = _HD256TwoCtaBackward(is_causal, window_size_left, window_size_right)
    return cute.compile(
        obj,
        to_cute_nd(q, 16),
        to_cute_nd(k, 16),
        to_cute_nd(v, 16),
        to_cute_nd(dout, 16),
        to_cute_dynamic(lse_log2, 4),
        to_cute_dynamic(dpsum, 4),
        to_cute_nd(dq, 16),
        to_cute_nd(dk, 16),
        to_cute_nd(dv, 16),
        cutlass.Float32(scale),
        cu_cute,
        cu_cute,
        max_s_cute,
        max_s_cute,
        current_stream,
        options="--enable-tvm-ffi",
    )


if _CUTE_IMPORT_OK:

    @dsl_user_op
    def _cpasync_bulk_s2g(
        smem_ptr: cute.Pointer,
        gmem_ptr: cute.Pointer,
        store_bytes: int | Int32,
        *,
        loc=None,
        ip=None,
    ):
        """Plain TMA bulk store (overwrite) used by the first deterministic ``dQ`` writer (``lock_value == 0``),
        avoiding both ``dQ_accum`` zeroing in preprocess and read-modify-write traffic on the first tile."""
        smem_ptr_i32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
        llvm.inline_asm(
            None,
            [gmem_ptr.llvm_ptr, smem_ptr_i32, Int32(store_bytes).ir_value()],
            "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;",
            "l,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    class _HD256FusedBackwardSm100(FlashAttentionBackwardSm100):
        """Fused SM100 2CTA head_dim=256 backward (64-row KV tile, serial schedule) with:

        1. Non-overlapping 512-column TMEM map (``dV[0..128), dK[128..256), S[256..320), dP[320..384), dQ[384..512)``),
           decoupling ``S``/``dP``/``dQ`` MMA waits so ``S(t)`` and ``dP(t)`` fire back-to-back and ``dQ(t-1)``
           drain hides behind ``S(t)+dP(t)+dK(t)+dV(t)``.
        2. Delayed deterministic semaphore release (safe because ``acc_m64=True`` has ``xchg_aliases_dQaccum=False``).
        3. First-writer TMA bulk overwrite on ``lock_value == 0`` (eliminating ``dQ_accum`` zeroing in preprocess)."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert self.acc_m64 and self.tile_hdim == 256 and self.tile_hdimv == 256, (
                "_HD256FusedBackwardSm100 requires 2CTA acc_m64 head_dim=256"
            )
            self.tmem_dP_offset = self.tmem_S_offset + self.tmem_cols_S
            self.tmem_dS_offset = self.tmem_dP_offset
            assert self.tmem_dP_offset + self.tmem_cols_dP <= self.tmem_dQ_offset

        @cute.jit
        def mma(
            self,
            tiled_mma_S,  # noqa: N803
            tiled_mma_dP,  # noqa: N803
            tiled_mma_dV,  # noqa: N803
            tiled_mma_dK,  # noqa: N803
            tiled_mma_dQ,  # noqa: N803
            sQ,  # noqa: N803
            sQt,  # noqa: N803
            sK,  # noqa: N803
            sKt,  # noqa: N803
            sV,  # noqa: N803
            sdO,  # noqa: N803
            sdOt,  # noqa: N803
            tP,  # noqa: N803
            sdSt,  # noqa: N803
            sdS,  # noqa: N803
            tdS,  # noqa: N803
            sP,  # noqa: N803
            sdS_dK,  # noqa: N803
            tStS,  # noqa: N803
            tdPtdP,  # noqa: N803
            tdVtdV,  # noqa: N803
            tdKtdK,  # noqa: N803
            tdQtdQ,  # noqa: N803
            dS_cluster_full_mbar_ptr,  # noqa: N803
            dS_cluster_empty_mbar_ptr,  # noqa: N803
            dS_cluster_leader_mbar_ptr,  # noqa: N803
            pipeline_Q,  # noqa: N803
            pipeline_Qt,  # noqa: N803
            pipeline_Kt,  # noqa: N803
            pipeline_dO,  # noqa: N803
            pipeline_S_P,  # noqa: N803
            pipeline_dS,  # noqa: N803
            pipeline_dKV,  # noqa: N803
            pipeline_dP,  # noqa: N803
            pipeline_dQ,  # noqa: N803
            pipeline_P,  # noqa: N803
            block_info,
            SeqlenInfoCls,  # noqa: N803
            TileSchedulerCls,  # noqa: N803
            is_leader_cta,
            blocksparse_tensors=None,
        ):
            del (
                pipeline_Qt,
                pipeline_Kt,
                pipeline_P,
                tP,
                sdSt,
                tdS,
                dS_cluster_full_mbar_ptr,
                dS_cluster_empty_mbar_ptr,
                blocksparse_tensors,
            )
            tSrK = tiled_mma_S.make_fragment_A(sK)
            tSrQ = tiled_mma_S.make_fragment_B(sQ)
            tdPrV = tiled_mma_dP.make_fragment_A(sV)
            tdPrdOt = tiled_mma_dP.make_fragment_B(sdOt)
            tdKrdS = tiled_mma_dK.make_fragment_A(sdS_dK)
            tdKrQ = tiled_mma_dK.make_fragment_B(sQt)
            tdQrdS = tiled_mma_dQ.make_fragment_A(sdS)
            tdQrK = tiled_mma_dQ.make_fragment_B(sKt)
            tdVrdO = tiled_mma_dV.make_fragment_B(sdO)
            tdVrP = tiled_mma_dV.make_fragment_A(sP)

            mma_qk_fn = functools.partial(
                _fa_bwd_sm100.gemm_ptx_w_idx,
                tiled_mma_S,
                tStS,
                tSrK,
                tSrQ,
                sA=sK,
                sB=sQ,
                zero_init=True,
                cta_group=self.cta_group_size,
            )
            mma_dov_fn = functools.partial(
                _fa_bwd_sm100.gemm_ptx_w_idx,
                tiled_mma_dP,
                tdPtdP,
                tdPrV,
                tdPrdOt,
                sA=sV,
                sB=sdOt,
                zero_init=True,
                cta_group=self.cta_group_size,
            )
            mma_pdo_fn = functools.partial(
                _fa_bwd_sm100.gemm_ptx_w_idx,
                tiled_mma_dV,
                tdVtdV,
                tdVrP,
                tdVrdO,
                sA=sP,
                sB=sdO,
                tA_addr=None,
                cta_group=self.cta_group_size,
            )
            mma_dsk_fn = functools.partial(
                _fa_bwd_sm100.gemm_w_idx,
                tiled_mma_dQ,
                tdQtdQ,
                tdQrdS,
                tdQrK,
                zero_init=True,
                num_unroll_groups=2,
            )
            mma_dsq_fn = functools.partial(
                _fa_bwd_sm100.gemm_ptx_w_idx,
                tiled_mma_dK,
                tdKtdK,
                tdKrdS,
                tdKrQ,
                sA=sdS_dK,
                sB=sQt,
                cta_group=self.cta_group_size,
            )

            consumer_state_Q = cutlass.pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage
            )
            consumer_state_dO = cutlass.pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Consumer, self.dO_stage
            )
            consumer_state_dS = cutlass.pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, 1)
            producer_phase_S = Int32(1)
            producer_phase_dP = Int32(0)
            producer_phase_dQ = Int32(1)
            producer_phase_dKV = Int32(1)
            dS_cluster_phase = Int32(0)
            cta_group = pipeline_S_P.cta_group

            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            while work_tile.is_valid_tile:
                n_block, _, batch_idx, _ = work_tile.tile_idx
                seqlen = SeqlenInfoCls(batch_idx)
                m_block_min, m_block_max = block_info.get_m_block_min_max(seqlen, n_block // self.cluster_shape_mnk[0])
                block_iter_count = m_block_max - m_block_min
                process_tile = const_expr(not self.is_local and not self.is_varlen_q) or m_block_min < m_block_max

                if is_leader_cta and process_tile:
                    accumulate_dK = False
                    accumulate_dV = False
                    for _ in cutlass.range(block_iter_count, unroll=1):
                        # 1) S.T = K @ Q.T (S does not overlap dQ; no wait on dQ_empty)
                        pipeline_Q.consumer_wait(consumer_state_Q)
                        pipeline_S_P.sync_object_empty.wait(0, producer_phase_S)
                        mma_qk_fn(B_idx=consumer_state_Q.index)
                        pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)
                        pipeline_Q.consumer_release(consumer_state_Q)
                        consumer_state_Q.advance()
                        producer_phase_S ^= 1

                        # 2) dP.T = V @ dO.T (dP does not overlap S; fires immediately after S)
                        pipeline_dO.consumer_wait(consumer_state_dO)
                        mma_dov_fn(B_idx=consumer_state_dO.index)
                        pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)
                        pipeline_dO.consumer_release(consumer_state_dO)
                        consumer_state_dO.advance()

                        # 3) dK = dS.T @ Q (waits for dP consumed and sdS_dK ready)
                        pipeline_Q.consumer_wait(consumer_state_Q)
                        pipeline_dP.sync_object_empty.wait(0, producer_phase_dP)
                        mma_dsq_fn(B_idx=consumer_state_Q.index, zero_init=not accumulate_dK)
                        pipeline_Q.consumer_release(consumer_state_Q)
                        consumer_state_Q.advance()
                        producer_phase_dP ^= 1
                        accumulate_dK = True

                        # 4) dV = P.T @ dO
                        pipeline_dO.consumer_wait(consumer_state_dO)
                        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=not accumulate_dV)
                        pipeline_dO.consumer_release(consumer_state_dO)
                        consumer_state_dO.advance()
                        accumulate_dV = True

                        # 5) dQ = dS @ K (dQ_empty hidden behind S + dP + dK + dV)
                        pipeline_dS.consumer_wait(consumer_state_dS)
                        cute.arch.mbarrier_wait(dS_cluster_leader_mbar_ptr, phase=dS_cluster_phase)
                        pipeline_dQ.sync_object_empty.wait(0, producer_phase_dQ)
                        mma_dsk_fn()
                        pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
                        pipeline_dS.consumer_release(consumer_state_dS)
                        consumer_state_dS.advance()
                        dS_cluster_phase ^= 1
                        producer_phase_dQ ^= 1

                    pipeline_dKV.sync_object_empty.wait(0, producer_phase_dKV)
                    pipeline_dKV.sync_object_full.arrive(0, pipeline_dKV.producer_mask, cta_group)
                    pipeline_dKV.sync_object_empty.wait(1, producer_phase_dKV)
                    pipeline_dKV.sync_object_full.arrive(1, pipeline_dKV.producer_mask, cta_group)
                    producer_phase_dKV ^= 1

                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()

        def dQacc_reduce(self, *args, **kwargs):  # noqa: N802
            if not self.deterministic:
                return FlashAttentionBackwardSm100.dQacc_reduce(self, *args, **kwargs)
            return self._dQacc_reduce_deterministic(*args, **kwargs)

        @cute.jit
        def _dQacc_reduce_deterministic(  # noqa: N802
            self,
            mdQaccum: cute.Tensor,  # noqa: N803
            sdQaccum: cute.Tensor,  # noqa: N803
            thr_mma_dQ: cute.ThrMma,  # noqa: N803
            tdQtdQ: cute.Tensor,  # noqa: N803
            pipeline_dQ: PipelineAsync,  # noqa: N803
            dQaccum_empty_mbar_ptr: cute.Pointer | None,  # noqa: N803
            block_info: BlockInfo,
            SeqlenInfoCls: Callable,  # noqa: N803
            TileSchedulerCls: Callable,  # noqa: N803
            mdQ_semaphore: cute.Tensor | None,  # noqa: N803
            blocksparse_tensors: BlockSparseTensors | None = None,
        ):
            assert (
                self.deterministic
                and self.spt
                and not self.xchg_aliases_dQaccum
                and not self.use_block_sparsity
                and self.sdQaccum_stage == 2
            ), "_HD256FusedBackwardSm100 requires deterministic SPT non-sparse hd256 with sdQaccum_stage=2"
            del dQaccum_empty_mbar_ptr, blocksparse_tensors

            num_reduce_threads = cute.arch.WARP_SIZE * len(self.reduce_warp_ids)
            tidx = cute.arch.thread_idx()[0] % num_reduce_threads
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx() % len(self.reduce_warp_ids))
            is_tma_warp = warp_idx == 0
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(self.dQ_reduce_ncol_t2r)), Float32
            )
            thr_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ).get_slice(tidx)
            tdQtdQ_t2r = thr_copy_t2r.partition_S(tdQtdQ)
            tdQcdQ = thr_mma_dQ.partition_C(cute.make_identity_tensor(self.mma_tiler_dsk[:2]))
            tdQrdQ_t2r_shape = thr_copy_t2r.partition_D(tdQcdQ).shape
            expected_reduce_stages_t2r = self.dQaccum_reduce_stage_t2r // self.cta_group_size
            assert cute.size(tdQrdQ_t2r_shape, mode=[1]) == expected_reduce_stages_t2r, (
                "dQaccum t2r reduce stage mismatch"
            )
            expected_reduce_stages = self.dQaccum_reduce_stage // self.cta_group_size
            stage_offset = (
                expected_reduce_stages * cta_rank_in_cluster if const_expr(self.use_2cta_instrs) else 0
            )

            thr_copy_dQaccum_r2s = copy_utils.tiled_copy_1d(
                self.dqaccum_dtype, num_reduce_threads, num_copy_elems=128 // self.dqaccum_dtype.width
            ).get_slice(tidx)
            tdQsdQ = thr_copy_dQaccum_r2s.partition_D(sdQaccum)

            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            dQ_consumer_state = pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Consumer, 1
            )
            dQ_tma_store_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.sdQaccum_stage
            )
            while work_tile.is_valid_tile:
                n_block, head_idx, batch_idx, _ = work_tile.tile_idx
                n_block_cta_group = n_block // self.cta_group_size
                seqlen = SeqlenInfoCls(batch_idx)
                m_block_min, m_block_max = block_info.get_m_block_min_max(seqlen, n_block_cta_group)
                if const_expr(not seqlen.has_cu_seqlens_q):
                    mdQaccum_cur = mdQaccum[None, head_idx, batch_idx]
                else:
                    row_offset = sequence_row_offset(
                        seqlen.offset_q, batch_idx, self.pack_factor, self.tile_m
                    )
                    mdQaccum_cur = cute.domain_offset(
                        (row_offset * self.tile_hdim,), mdQaccum[None, head_idx]
                    )
                gdQaccum_ = cute.local_tile(mdQaccum_cur, (self.tile_m * self.tile_hdim,), (None,))
                gdQaccum = cute.flat_divide(
                    gdQaccum_, (self.tile_m * self.tile_hdim // self.dQaccum_reduce_stage,)
                )

                assert mdQ_semaphore is not None
                mdQ_semaphore_cur = mdQ_semaphore[None, None, head_idx, batch_idx]

                loop_count = m_block_max - m_block_min
                process_tile = (
                    const_expr(not self.is_local and not self.is_varlen_q) or m_block_min < m_block_max
                )
                for iter_idx in cutlass.range(loop_count, unroll=1):
                    m_block = m_block_min + iter_idx
                    pipeline_dQ.consumer_wait(dQ_consumer_state)
                    tdQrdQ_t2r = cute.make_rmem_tensor(tdQrdQ_t2r_shape, Float32)
                    cute.copy(thr_copy_t2r, tdQtdQ_t2r, tdQrdQ_t2r)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipeline_dQ.consumer_release(dQ_consumer_state)
                    dQ_consumer_state.advance()

                    if m_block_max > 0:
                        m_block = cutlass.min(m_block, m_block_max - 1)
                    gdQaccum_cur = gdQaccum[None, None, m_block]
                    tdQrdQ_shape = (
                        self.dQ_reduce_ncol,
                        self.tile_hdim // self.cta_group_size // self.dQ_reduce_ncol,
                    )
                    tdQrdQ = cute.make_tensor(tdQrdQ_t2r.iterator, tdQrdQ_shape)

                    lock_value = self._dq_semaphore_lock_value(
                        iter_idx,
                        Int32(0),
                        None,
                        None,
                        None,
                        block_info,
                        seqlen,
                        m_block,
                        n_block_cta_group,
                    )
                    is_first_writer = lock_value == Int32(0)

                    for stage in cutlass.range_constexpr(cute.size(tdQrdQ, mode=[1])):
                        smem_idx = dQ_tma_store_producer_state.index
                        tdQsdQ_r2s = tdQsdQ[None, None, smem_idx]
                        tdQrdQ_r2s = cute.make_tensor(tdQrdQ[None, stage].iterator, tdQsdQ_r2s.shape)
                        cute.copy(thr_copy_dQaccum_r2s, tdQrdQ_r2s, tdQsdQ_r2s)
                        cute.arch.fence_view_async_shared()
                        if const_expr(stage == 0):  # noqa: SIM102
                            if not is_first_writer:
                                barrier.wait_eq(
                                    mdQ_semaphore_cur[(m_block, None)].iterator,
                                    tidx,
                                    cta_rank_in_cluster,
                                    lock_value,
                                )
                        self.reduce_sync_barrier.arrive_and_wait()
                        if is_tma_warp:
                            with cute.arch.elect_one():
                                if is_first_writer:
                                    _cpasync_bulk_s2g(
                                        sdQaccum[None, smem_idx].iterator,
                                        gdQaccum_cur[None, stage + stage_offset].iterator,
                                        self.tma_copy_bytes["dQ"],
                                    )
                                else:
                                    copy_utils.cpasync_reduce_bulk_add_f32(
                                        sdQaccum[None, smem_idx].iterator,
                                        gdQaccum_cur[None, stage + stage_offset].iterator,
                                        self.tma_copy_bytes["dQ"],
                                    )
                            cute.arch.cp_async_bulk_commit_group()
                            # read=False waits for global visibility of the older stage (including m_block - 1's last
                            # stage when stage == 0 here) before m_block - 1's semaphore is released below.
                            cute.arch.cp_async_bulk_wait_group(self.sdQaccum_stage - 1, read=False)
                        self.reduce_sync_barrier.arrive_and_wait()
                        dQ_tma_store_producer_state.advance()

                        if const_expr(stage == 0):  # noqa: SIM102
                            if m_block > m_block_min:
                                barrier.arrive_inc(
                                    mdQ_semaphore_cur[(m_block - 1, None)].iterator,
                                    tidx,
                                    cta_rank_in_cluster,
                                    1,
                                )

                if process_tile:
                    if is_tma_warp:
                        cute.arch.cp_async_bulk_wait_group(0, read=False)
                    self.reduce_sync_barrier.arrive_and_wait()
                    barrier.arrive_inc(
                        mdQ_semaphore_cur[(m_block_max - 1, None)].iterator,
                        tidx,
                        cta_rank_in_cluster,
                        1,
                    )

                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()


def _use_hd256_fused_bwd(
    heads: int,
    kv_heads: int,
    seq: int,
    *,
    window_size: int | None,
    is_varlen: bool,
    max_seqlen: int | None,
) -> bool:
    """Route head_dim=256 backward to fused SM100 2CTA (``_HD256FusedBackwardSm100``) for packable GQA
    (``qhead_per_kvhead >= 2`` dividing ``_HD256_M_BLOCK``) on sliding-window layers and short causal runs up to
    ``_HD256_FUSED_CAUSAL_MAX_SEQ``. Packing keeps ``dK/dV`` in TMEM (zero fp32 dKV postprocess) and advances
    ``m_block_min`` by ``>= 2`` per KV cluster so delayed semaphore release stays stall-free. MHA
    (``qhead_per_kvhead == 1``), non-packable GQA, and long full-causal runs keep the atomic-free split 2CTA path."""
    qhead_per_kvhead = heads // kv_heads
    if qhead_per_kvhead <= 1 or _HD256_M_BLOCK % qhead_per_kvhead != 0:
        return False
    if window_size is not None:
        return True
    span = max_seqlen if (is_varlen and max_seqlen is not None) else seq
    return span <= _HD256_FUSED_CAUSAL_MAX_SEQ


def _hd256_fused_bwd_deterministic() -> bool:
    """Whether ``_HD256FusedBackwardSm100`` runs in semaphore-ordered deterministic mode.

    Standard runs (``full_determinism=False``) use the semaphore-free parallel TMA reduce-add path (matching FA4's
    default ``deterministic=False``); deterministic runs (``torch.use_deterministic_algorithms(True)``,
    ``FLASH_ATTENTION_DETERMINISTIC=1``, or ``HALO_CUTE_ATTN_DETERMINISTIC=1``) keep the bitwise-deterministic
    SPT + first-writer-overwrite path."""
    return (
        torch.are_deterministic_algorithms_enabled()
        or os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"
        or env_flag("HALO_CUTE_ATTN_DETERMINISTIC", False)
    )


def _build_hd256_fused_bwd_executable(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    lse_log2: torch.Tensor,
    dpsum: torch.Tensor,
    dq_accum: torch.Tensor,
    dq_semaphore: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_total_m_blocks_k: torch.Tensor | None,
    bwd_tensormap_workspace: torch.Tensor | None,
    *,
    qhead_per_kvhead: int,
    pack_gqa: bool,
    is_causal: bool,
    is_local: bool,
    window_size_left: int | None,
    window_size_right: int | None,
    scale: float,
    deterministic: bool,
):
    current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    fa_bwd_obj = _HD256FusedBackwardSm100(
        256,
        256,
        is_causal=is_causal,
        is_local=is_local,
        qhead_per_kvhead=qhead_per_kvhead,
        tile_m=_HD256_M_BLOCK,
        tile_n=_HD256_N_BLOCK,
        cluster_size=_HD256_FUSED_CLUSTER_SIZE,
        use_2cta_instrs=True,
        deterministic=deterministic,
        spt=deterministic,
        pack_gqa=pack_gqa,
    )
    q_t, k_t, v_t, do_t, dk_t, dv_t = (to_cute_tensor(t) for t in (q, k, v, dout, dk, dv))
    lse_t, dpsum_t, dq_acc_t = (to_cute_tensor(t) for t in (lse_log2, dpsum, dq_accum))
    cu_t = to_cute_tensor(cu_seqlens, assumed_align=4) if cu_seqlens is not None else None
    cu_m_t = to_cute_tensor(cu_total_m_blocks_k, assumed_align=4) if cu_total_m_blocks_k is not None else None
    sem_t = (
        convert_from_dlpack_leading_static(
            dq_semaphore.detach(), leading_dim=3, alignment=4, stride_order=dq_semaphore.dim_order()
        )
        if dq_semaphore is not None
        else None
    )
    tmap_t = (
        to_cute_tensor(bwd_tensormap_workspace, assumed_align=128, leading_dim=2)
        if bwd_tensormap_workspace is not None
        else None
    )
    return cute.compile(
        fa_bwd_obj,
        q_t,
        k_t,
        v_t,
        do_t,
        lse_t,
        dpsum_t,
        dq_acc_t,
        dk_t,
        dv_t,
        float(scale),
        cu_t,
        cu_t,
        None,
        None,
        window_size_left,
        window_size_right,
        sem_t,
        None,
        None,
        AuxData(None, None),
        None,
        cu_m_t,
        tmap_t,
        current_stream,
        options="--enable-tvm-ffi",
    )


def _bshd_view_or_contiguous(tensor: torch.Tensor, *, need_contiguous: bool) -> torch.Tensor:
    """View ``[B, H, S, D]`` as ``[B, S, H, D]`` with zero copy when ``D`` stays contiguous, copying only when
    ``need_contiguous`` is required (e.g. flattening ``B * S`` for varlen with ``B > 1``) or ``stride(-1) != 1``."""
    bshd = tensor.transpose(1, 2)
    if need_contiguous or bshd.stride(-1) != 1:
        return bshd.contiguous()
    return bshd


def _hd256_qkv_view(tensor: torch.Tensor, *, is_varlen: bool) -> torch.Tensor:
    """View ``[B, H, S, D]`` as ``[B, S, H, D]`` (dense) or ``[B * S, H, D]`` (varlen), avoiding any copy when
    ``D`` is contiguous and either dense or single-row packed varlen (``B == 1``)."""
    batch, heads, seq, dim = tensor.shape
    if is_varlen:
        if batch == 1 and tensor.stride(-1) == 1:
            return tensor.squeeze(0).transpose(0, 1)
        return tensor.transpose(1, 2).contiguous().view(batch * seq, heads, dim)
    return _bshd_view_or_contiguous(tensor, need_contiguous=False)


def _hd256_bshd_view(tensor: torch.Tensor, *, is_varlen: bool) -> torch.Tensor:
    """View ``[B, S, H, D]`` as ``[B, S, H, D]`` (dense) or ``[B * S, H, D]`` (varlen) with zero copy when ``B == 1``
    and ``stride(-1) == 1``."""
    batch, seq, heads, dim = tensor.shape
    if is_varlen:
        if batch == 1 and tensor.stride(-1) == 1:
            return tensor.squeeze(0)
        return tensor.contiguous().view(batch * seq, heads, dim)
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _build_hd256_fwd_executable(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    qhead_per_kvhead: int,
    pack_gqa: bool,
    is_causal: bool,
    is_local: bool,
    window_size_left: int | None,
    window_size_right: int | None,
    scale: float,
    max_seqlen_q: int,
):
    current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    fa_fwd = FlashAttentionForwardSm100(
        256,
        256,
        qhead_per_kvhead=qhead_per_kvhead,
        is_causal=is_causal,
        is_local=is_local,
        is_split_kv=False,
        pack_gqa=pack_gqa,
        m_block_size=128,
        n_block_size=128,
        q_stage=1,
        is_static_persistent=False,
        score_mod=None,
        mask_mod=None,
        has_aux_tensors=False,
        paged_kv_non_tma=False,
        is_varlen_q=False,
        q_subtile_factor=1,
        kv_subtile_factor=1,
        use_2cta_instrs=True,
        use_clc_scheduler=False,
        seqlen_k_per_split=None,
        has_tile_count_semaphore=False,
        use_s_ping_pong=True,
    )
    return cute.compile(
        fa_fwd,
        to_cute_tensor(q),
        to_cute_tensor(k),
        to_cute_tensor(v),
        to_cute_tensor(out, assumed_align=16),
        to_cute_tensor(lse, assumed_align=4),
        float(scale),
        None,
        None,
        None,
        None,
        None,
        window_size_left,
        window_size_right,
        None,
        None,
        None,
        _EMPTY_AUX_DATA,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        max_seqlen_q,
        None,
        current_stream,
        options="--enable-tvm-ffi",
    )


def _hd256_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    window_size: int | None,
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, seq, dim = query.shape
    is_varlen = cu_seqlens is not None
    eff_local = window_size is not None and (is_varlen or seq > window_size)
    wl = (window_size - 1) if eff_local else None
    wr = 0 if eff_local else None

    # Direct cached SM100/SM103 2CTA executable for dense calls past one Q-tile (avoids _flash_attn_fwd's ~30us
    # per-call Python validation & config heuristics on short shapes like 1024x1).
    if not is_varlen and seq > 128:
        kv_heads = key.shape[1]
        qhead_per_kvhead = heads // kv_heads
        pack_gqa = qhead_per_kvhead > 1 and (128 % qhead_per_kvhead == 0)
        device = query.device
        device_idx = device.index if device.index is not None else torch.cuda.current_device()
        arch = _device_arch(device_idx)
        dtype = query.dtype
        out = torch.empty((batch, seq, heads, dim), dtype=dtype, device=device)
        lse = torch.empty((batch, heads, seq), dtype=torch.float32, device=device)
        if query.is_contiguous() and key.is_contiguous() and value.is_contiguous():
            q_in = query.detach().transpose(1, 2)
            k_in = key.detach().transpose(1, 2)
            v_in = value.detach().transpose(1, 2)
            orders = _DENSE_FWD_STD_ORDERS
        else:
            q_in = _bshd_view_or_contiguous(query.detach(), need_contiguous=False)
            k_in = _bshd_view_or_contiguous(key.detach(), need_contiguous=False)
            v_in = _bshd_view_or_contiguous(value.detach(), need_contiguous=False)
            orders = (q_in.dim_order(), k_in.dim_order(), v_in.dim_order())
        cache_key = (
            arch,
            dtype,
            qhead_per_kvhead,
            pack_gqa,
            not eff_local,
            eff_local,
            (batch == 1, heads == 1, kv_heads == 1),
            orders,
        )
        exe = _hd256_fwd_cache.get(cache_key)
        if exe is None:
            exe = _build_hd256_fwd_executable(
                q_in,
                k_in,
                v_in,
                out,
                lse,
                qhead_per_kvhead=qhead_per_kvhead,
                pack_gqa=pack_gqa,
                is_causal=not eff_local,
                is_local=eff_local,
                window_size_left=wl,
                window_size_right=wr,
                scale=scale,
                max_seqlen_q=seq,
            )
            _hd256_fwd_cache[cache_key] = exe
        exe(
            q_in,
            k_in,
            v_in,
            out,
            lse,
            float(scale),
            None,
            None,
            None,
            None,
            None,
            wl,
            wr,
            None,
            None,
            None,
            _EMPTY_AUX_DATA,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            seq,
            None,
        )
        return out, lse

    q_in = _hd256_qkv_view(query, is_varlen=is_varlen)
    k_in = _hd256_qkv_view(key, is_varlen=is_varlen)
    v_in = _hd256_qkv_view(value, is_varlen=is_varlen)
    out, lse = _flash_attn_fwd(
        q_in,
        k_in,
        v_in,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen if is_varlen else None,
        max_seqlen_k=max_seqlen if is_varlen else None,
        softmax_scale=scale,
        causal=not eff_local,
        window_size_left=wl,
        window_size_right=wr,
        return_lse=True,
    )[:2]
    return out.view(batch, seq, heads, dim), lse


def _hd256_fused_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    grad_output: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    window_size: int | None,
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | None,
    needs_q: bool,
    needs_k: bool,
    needs_v: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    qhead_per_kvhead = heads // kv_heads
    pack_gqa = qhead_per_kvhead > 1
    scratch_heads = kv_heads if pack_gqa else heads
    rows_per_token = qhead_per_kvhead if pack_gqa else 1
    is_varlen = cu_seqlens is not None
    deterministic = _hd256_fused_bwd_deterministic()
    device = query.device
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    arch = _device_arch(device_idx)
    dtype = query.dtype
    cute_dtype = torch2cute_dtype_map[dtype]

    std_dense = (
        not is_varlen
        and query.is_contiguous()
        and key.is_contiguous()
        and value.is_contiguous()
        and grad_output.is_contiguous()
    )
    if std_dense:
        q_in = query.detach().transpose(1, 2)
        k_in = key.detach().transpose(1, 2)
        v_in = value.detach().transpose(1, 2)
        o_in = output.detach() if output.stride(-1) == 1 else output.detach().contiguous()
        do_in = grad_output.detach()
    else:
        q_in = _hd256_qkv_view(query.detach(), is_varlen=is_varlen)
        k_in = _hd256_qkv_view(key.detach(), is_varlen=is_varlen)
        v_in = _hd256_qkv_view(value.detach(), is_varlen=is_varlen)
        o_in = _hd256_bshd_view(output.detach(), is_varlen=is_varlen)
        do_in = _hd256_bshd_view(grad_output.detach(), is_varlen=is_varlen)

    if is_varlen:
        total = batch * seq
        num_seqs = int(cu_seqlens.shape[0] - 1)
        span = int(max_seqlen) if max_seqlen is not None else total
        if batch == 1:
            dq_out = torch.empty(1, heads, seq, dim, dtype=dtype, device=device) if needs_q else None
            dk_out = torch.empty(1, kv_heads, seq, dim, dtype=dtype, device=device)
            dv_out = torch.empty(1, kv_heads, seq, dim, dtype=dtype, device=device)
            dq_in = dq_out.squeeze(0).transpose(0, 1) if dq_out is not None else None
            dk_in = dk_out.squeeze(0).transpose(0, 1)
            dv_in = dv_out.squeeze(0).transpose(0, 1)
        else:
            dq_out = dk_out = dv_out = None
            dq_in = torch.empty(total, heads, dim, dtype=dtype, device=device) if needs_q else None
            dk_in = torch.empty(total, kv_heads, dim, dtype=dtype, device=device)
            dv_in = torch.empty(total, kv_heads, dim, dtype=dtype, device=device)
        total_q_rows_padded = (
            (total * rows_per_token + cu_seqlens.shape[0] * _HD256_M_BLOCK - 1) // _HD256_M_BLOCK * _HD256_M_BLOCK
        )
        scratch_shape = (scratch_heads, total_q_rows_padded)
        seqlen_q_rows_rounded = (span * rows_per_token + _HD256_M_BLOCK - 1) // _HD256_M_BLOCK * _HD256_M_BLOCK
        seqlen_k_rounded = (span + _HD256_N_BLOCK - 1) // _HD256_N_BLOCK * _HD256_N_BLOCK
        if (seqlen_k_rounded // _HD256_N_BLOCK) % _HD256_FUSED_CLUSTER_SIZE != 0:
            seqlen_k_rounded += _HD256_N_BLOCK
        n_blocks_bound = total // _HD256_N_BLOCK + 2 * num_seqs + 1
        n_ctas = max(n_blocks_bound * heads * 2, 2 * _device_sm_count(device_idx)) + 8
        bwd_tensormap_workspace = torch.empty((n_ctas, 3, 16), dtype=torch.int64, device=device)
    else:
        num_seqs = batch
        dq_out = torch.empty(batch, heads, seq, dim, dtype=dtype, device=device) if needs_q else None
        dk_out = torch.empty(batch, kv_heads, seq, dim, dtype=dtype, device=device)
        dv_out = torch.empty(batch, kv_heads, seq, dim, dtype=dtype, device=device)
        dq_in = dq_out.transpose(1, 2) if dq_out is not None else None
        dk_in = dk_out.transpose(1, 2)
        dv_in = dv_out.transpose(1, 2)
        seqlen_q_rows_rounded = (seq * rows_per_token + _HD256_M_BLOCK - 1) // _HD256_M_BLOCK * _HD256_M_BLOCK
        seqlen_k_rounded = (seq + _HD256_N_BLOCK - 1) // _HD256_N_BLOCK * _HD256_N_BLOCK
        if (seqlen_k_rounded // _HD256_N_BLOCK) % _HD256_FUSED_CLUSTER_SIZE != 0:
            seqlen_k_rounded += _HD256_N_BLOCK
        scratch_shape = (batch, scratch_heads, seqlen_q_rows_rounded)
        bwd_tensormap_workspace = None

    dq_accum = torch.empty(*scratch_shape[:-1], scratch_shape[-1] * dim, dtype=torch.float32, device=device)
    dpsum = torch.empty(*scratch_shape, dtype=torch.float32, device=device)
    lse_log2 = torch.empty(*scratch_shape, dtype=torch.float32, device=device)
    dq_semaphore = (
        torch.zeros(
            num_seqs,
            scratch_heads,
            seqlen_q_rows_rounded // _HD256_M_BLOCK,
            _HD256_FUSED_CLUSTER_SIZE,
            dtype=torch.int32,
            device=device,
        )
        if deterministic
        else None
    )

    cu_total_m_blocks_q = None
    cu_total_m_blocks_k = None
    if is_varlen and num_seqs > BIN_BATCH_SEARCH_THRESH:
        cu_total_m_blocks_q, _ = _compute_tile_cumsum(
            cu_seqlens=cu_seqlens,
            tile_size=_HD256_M_BLOCK,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=pack_gqa,
        )
        cu_total_m_blocks_k, _ = _compute_tile_cumsum(
            cu_seqlens=cu_seqlens,
            tile_size=_HD256_N_BLOCK,
            cluster_shape_m=_HD256_FUSED_CLUSTER_SIZE,
        )

    # Deterministic mode skips dq_accum zeroing via first-writer TMA overwrite on lock_value == 0;
    # non-deterministic mode zeroes dq_accum in preprocess for parallel semaphore-free TMA reduce-add.
    pre_has_dq_accum = not deterministic
    has_cu_m_q = cu_total_m_blocks_q is not None
    pre_key = (cute_dtype, is_varlen, pack_gqa, qhead_per_kvhead, kv_heads, has_cu_m_q, pre_has_dq_accum)
    pre_exe = _hd256_pre_cache.get(pre_key)
    if pre_exe is None:
        pre_exe = _compile_bwd_preprocess(
            cute_dtype,
            dim,
            dim,
            _HD256_M_BLOCK,
            is_varlen,
            False,
            False,
            pre_has_dq_accum,
            False,
            True,
            True,
            False,
            PackGQA.PACKED_ROW_OUTPUTS if pack_gqa else PackGQA.OFF,
            qhead_per_kvhead if pack_gqa else 1,
            kv_heads if pack_gqa else 1,
            has_cu_m_q,
            32,
            False,
        )
        _hd256_pre_cache[pre_key] = pre_exe
    pre_exe(
        o_in,
        do_in,
        dpsum,
        lse,
        lse_log2,
        dq_accum if pre_has_dq_accum else None,
        cu_seqlens,
        None,
        None,
        None,
        None,
        1.0,
        cu_total_m_blocks_q,
        None,
    )

    eff_local = window_size is not None and (is_varlen or seq > window_size)
    is_causal = not eff_local
    wl = (window_size - 1) if eff_local else None
    wr = 0 if eff_local else None

    single_q_block = (seqlen_q_rows_rounded // _HD256_M_BLOCK) == 1
    single_k_block = (seqlen_k_rounded // _HD256_N_BLOCK) == 1
    if std_dense:
        orders = _DENSE_FUSED_BWD_ORDERS
        b1, s1, h1, hk1 = batch == 1, seq == 1, heads == 1, kv_heads == 1
        q_bcast = (b1, s1, h1, False)
        k_bcast = (b1, s1, hk1, False)
        bcast = (
            (q_bcast, k_bcast, k_bcast, q_bcast, (b1, hk1, single_q_block, False))
            if deterministic
            else (q_bcast, k_bcast, k_bcast, q_bcast)
        )
    else:
        orders = tuple(t.dim_order() for t in (q_in, k_in, v_in, do_in, dk_in, dv_in))
        bcast_tensors = (q_in, k_in, v_in, do_in, dq_semaphore) if deterministic else (q_in, k_in, v_in, do_in)
        bcast = tuple(get_broadcast_dims(t) for t in bcast_tensors)
    cache_key = (
        arch,
        dtype,
        qhead_per_kvhead,
        pack_gqa,
        is_causal,
        eff_local,
        is_varlen,
        deterministic,
        single_q_block,
        single_k_block,
        cu_total_m_blocks_k is not None,
        bcast,
        orders,
    )
    exe = _hd256_fused_bwd_cache.get(cache_key)
    if exe is None:
        exe = _build_hd256_fused_bwd_executable(
            q_in,
            k_in,
            v_in,
            do_in,
            dk_in,
            dv_in,
            lse_log2,
            dpsum,
            dq_accum,
            dq_semaphore,
            cu_seqlens,
            cu_total_m_blocks_k,
            bwd_tensormap_workspace,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=pack_gqa,
            is_causal=is_causal,
            is_local=eff_local,
            window_size_left=wl,
            window_size_right=wr,
            scale=scale,
            deterministic=deterministic,
        )
        _hd256_fused_bwd_cache[cache_key] = exe

    exe(
        q_in,
        k_in,
        v_in,
        do_in,
        lse_log2,
        dpsum,
        dq_accum,
        dk_in,
        dv_in,
        float(scale),
        cu_seqlens,
        cu_seqlens,
        None,
        None,
        wl,
        wr,
        dq_semaphore,
        None,
        None,
        _EMPTY_AUX_DATA,
        None,
        cu_total_m_blocks_k,
        bwd_tensormap_workspace,
    )

    if needs_q:
        post_key = (arch, cute_dtype, is_varlen, has_cu_m_q, rows_per_token)
        post_exe = _hd256_post_cache.get(post_key)
        if post_exe is None:
            post_exe = _compile_bwd_postprocess(
                cute_dtype,
                dim,
                _HD256_M_BLOCK,
                128,
                1,
                False,
                is_varlen,
                False,
                True,
                1,
                arch,
                has_cu_m_q,
                None,
                32,
                _HD256_DQ_ACCUM_ORDER,
                rows_per_token,
            )
            _hd256_post_cache[post_key] = post_exe
        post_exe(
            dq_accum,
            dq_in,
            float(scale),
            cu_seqlens,
            None,
            None,
            cu_total_m_blocks_q,
        )

    if is_varlen and batch > 1:
        grad_q = dq_in.view(batch, seq, heads, dim).transpose(1, 2).contiguous() if needs_q else None
        grad_k = dk_in.view(batch, seq, kv_heads, dim).transpose(1, 2).contiguous() if needs_k else None
        grad_v = dv_in.view(batch, seq, kv_heads, dim).transpose(1, 2).contiguous() if needs_v else None
    else:
        grad_q = dq_out if needs_q else None
        grad_k = dk_out if needs_k else None
        grad_v = dv_out if needs_v else None
    return grad_q, grad_k, grad_v


def _hd256_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    grad_output: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    window_size: int | None,
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | None,
    needs_q: bool,
    needs_k: bool,
    needs_v: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    is_varlen = cu_seqlens is not None

    if _use_hd256_fused_bwd(
        heads, kv_heads, seq, window_size=window_size, is_varlen=is_varlen, max_seqlen=max_seqlen
    ):
        return _hd256_fused_backward(
            query,
            key,
            value,
            output,
            grad_output,
            lse,
            scale=scale,
            window_size=window_size,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            needs_q=needs_q,
            needs_k=needs_k,
            needs_v=needs_v,
        )

    q_in = _hd256_qkv_view(query, is_varlen=is_varlen)
    k_in = _hd256_qkv_view(key, is_varlen=is_varlen)
    v_in = _hd256_qkv_view(value, is_varlen=is_varlen)
    o_in = _hd256_bshd_view(output, is_varlen=is_varlen)
    do_in = _hd256_bshd_view(grad_output, is_varlen=is_varlen)

    if is_varlen:
        total = batch * seq
        if batch == 1:
            dq_out = torch.empty(1, heads, seq, dim, dtype=query.dtype, device=query.device)
            dk_out = torch.empty(1, kv_heads, seq, dim, dtype=key.dtype, device=key.device)
            dv_out = torch.empty(1, kv_heads, seq, dim, dtype=value.dtype, device=value.device)
            dq_in = dq_out.squeeze(0).transpose(0, 1)
            dk_in = dk_out.squeeze(0).transpose(0, 1)
            dv_in = dv_out.squeeze(0).transpose(0, 1)
        else:
            dq_in = torch.empty_like(q_in)
            dk_in = torch.empty_like(k_in)
            dv_in = torch.empty_like(v_in)
            dq_out = dk_out = dv_out = None
        num_docs = cu_seqlens.shape[0] - 1
        total_padded = total + num_docs * _HD256_M_BLOCK
        dpsum = torch.empty(heads, total_padded, dtype=torch.float32, device=query.device)
        lse_log2 = torch.empty(heads, total_padded, dtype=torch.float32, device=query.device)
    else:
        # Allocate directly in [B, H, S, D] so the kernel writes the final grad layout with zero transpose copy.
        dq_out = torch.empty(batch, heads, seq, dim, dtype=query.dtype, device=query.device)
        dk_out = torch.empty(batch, kv_heads, seq, dim, dtype=key.dtype, device=key.device)
        dv_out = torch.empty(batch, kv_heads, seq, dim, dtype=value.dtype, device=value.device)
        dq_in = dq_out.transpose(1, 2)
        dk_in = dk_out.transpose(1, 2)
        dv_in = dv_out.transpose(1, 2)
        seq_rounded = ((seq + _HD256_M_BLOCK - 1) // _HD256_M_BLOCK) * _HD256_M_BLOCK
        dpsum = torch.empty(batch, heads, seq_rounded, dtype=torch.float32, device=query.device)
        lse_log2 = torch.empty(batch, heads, seq_rounded, dtype=torch.float32, device=query.device)

    _bwd_preprocess(
        o_in,
        do_in,
        dpsum,
        lse,
        lse_log2,
        None,
        cu_seqlens,
        None,
        None,
        torch2cute_dtype_map[query.dtype],
        dim,
        dim,
        _HD256_M_BLOCK,
        fake_mode=False,
    )

    eff_local = window_size is not None and (is_varlen or seq > window_size)
    is_causal = not eff_local
    wl = (window_size - 1) if eff_local else None
    wr = 0 if eff_local else None

    bcast = tuple(tuple(d == 1 for d in t.shape[:-1]) for t in (q_in, k_in))
    orders = tuple(t.dim_order() for t in (q_in, k_in, v_in, do_in, dq_in, dk_in, dv_in))
    cache_key = (query.dtype, is_causal, wl, wr, is_varlen, bcast, orders)
    exe = _hd256_bwd_cache.get(cache_key)
    if exe is None:
        exe = _build_hd256_bwd_executable(
            q_in,
            k_in,
            v_in,
            do_in,
            dq_in,
            dk_in,
            dv_in,
            lse_log2,
            dpsum,
            cu_seqlens,
            is_causal=is_causal,
            window_size_left=wl,
            window_size_right=wr,
            scale=scale,
        )
        _hd256_bwd_cache[cache_key] = exe

    exe(
        q_in.detach(),
        k_in.detach(),
        v_in.detach(),
        do_in.detach(),
        lse_log2,
        dpsum,
        dq_in,
        dk_in,
        dv_in,
        float(scale),
        cu_seqlens,
        cu_seqlens,
        max_seqlen if is_varlen else None,
        max_seqlen if is_varlen else None,
    )

    if is_varlen and batch > 1:
        grad_q = dq_in.view(batch, seq, heads, dim).transpose(1, 2).contiguous() if needs_q else None
        grad_k = dk_in.view(batch, seq, kv_heads, dim).transpose(1, 2).contiguous() if needs_k else None
        grad_v = dv_in.view(batch, seq, kv_heads, dim).transpose(1, 2).contiguous() if needs_v else None
    else:
        grad_q = dq_out if needs_q else None
        grad_k = dk_out if needs_k else None
        grad_v = dv_out if needs_v else None
    return grad_q, grad_k, grad_v


# ---------------------------------------------------------------------------
# D=512 SM100/SM103 causal forward (MLA when K==V, tiled tcgen05 when K!=V)
# and low-VRAM GQA-folded tiled tcgen05 FP32-score backward
# ---------------------------------------------------------------------------


def _d512_tiled_forward_dense(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal D=512 forward for general K != V via tiled GQA-folded FP32-score tcgen05 GEMMs."""
    batch, heads, seq, dim = q_bhsd.shape
    kv_heads = k_bhsd.shape[1]
    gqa_group = heads // kv_heads
    bh_kv = batch * kv_heads
    dtype = q_bhsd.dtype
    device = q_bhsd.device

    q_c = q_bhsd.contiguous()
    k_s = k_bhsd.contiguous().view(bh_kv, seq, dim)
    v_s = v_bhsd.contiguous().view(bh_kv, seq, dim)

    out_bshd = torch.empty(batch, seq, heads, dim, dtype=dtype, device=device)
    lse_bsh = torch.empty(batch, seq, heads, dtype=torch.float32, device=device)

    c_m, c_n = _select_d512_tiles(bh_kv, gqa_group, seq)
    max_m, max_n = min(c_m, seq), min(c_n, seq)
    s_buf = torch.empty(bh_kv, max_m * gqa_group, max_n, dtype=torch.float32, device=device)
    p_buf = torch.empty(bh_kv, max_m * gqa_group, max_n, dtype=dtype, device=device)
    q_blk_buf = torch.empty(bh_kv, max_m * gqa_group, dim, dtype=dtype, device=device)
    o_acc_buf = torch.empty(bh_kv, max_m * gqa_group, dim, dtype=torch.float32, device=device)
    m_buf = torch.empty(bh_kv, max_m * gqa_group, dtype=torch.float32, device=device)
    l_buf = torch.empty(bh_kv, max_m * gqa_group, dtype=torch.float32, device=device)
    decay_buf = torch.empty(bh_kv, max_m * gqa_group, dtype=torch.float32, device=device)

    scale_log2_e = float(scale * _LOG2_E)
    for q0 in range(0, seq, c_m):
        q1 = min(q0 + c_m, seq)
        m_eff = (q1 - q0) * gqa_group
        q_blk = q_blk_buf[:, :m_eff, :]
        o_acc = o_acc_buf[:, :m_eff, :]
        _pack_q_tile_kernel[(m_eff, bh_kv)](
            q_c, q_blk, gqa_group, q0,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            q_blk.stride(0), q_blk.stride(1),
            kv_heads, D=dim, num_warps=4,
        )  # fmt: skip
        first_k = True
        for k0 in range(0, q1, c_n):
            k1 = min(k0 + c_n, q1)
            n_blk = k1 - k0
            s_cur = s_buf[:, :m_eff, :n_blk]
            p_cur = p_buf[:, :m_eff, :n_blk]
            _bmm_fp32_out(q_blk, k_s[:, k0:k1, :], s_cur, trans_b=True, alpha=1.0, beta=0.0)
            _fwd_online_softmax_kernel[(m_eff, bh_kv)](
                s_cur, p_cur, m_buf, l_buf, decay_buf,
                m_eff, gqa_group, n_blk, q0, k0, scale_log2_e,
                s_cur.stride(0), s_cur.stride(1),
                IS_DIAG=(k1 > q0), IS_FIRST=first_k,
                BLOCK_N=_D512_FWD_SOFTMAX_BLOCK_N, num_warps=4,
            )  # fmt: skip
            if not first_k:
                _scale_o_acc_kernel[(m_eff, bh_kv)](
                    o_acc, decay_buf, m_eff, o_acc.stride(0), o_acc.stride(1), D=dim, num_warps=4
                )
            _bmm_fp32_out(p_cur, v_s[:, k0:k1, :], o_acc, alpha=1.0, beta=0.0 if first_k else 1.0)
            first_k = False

        _finalize_o_lse_tile_kernel[(m_eff, bh_kv)](
            o_acc, m_buf, l_buf, out_bshd, lse_bsh,
            m_eff, gqa_group, q0, kv_heads,
            o_acc.stride(0), o_acc.stride(1),
            out_bshd.stride(0), out_bshd.stride(1), out_bshd.stride(2),
            lse_bsh.stride(0), lse_bsh.stride(1), lse_bsh.stride(2),
            D=dim, num_warps=4,
        )  # fmt: skip

    return out_bshd, lse_bsh


def _d512_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    is_varlen = cu_seqlens is not None

    if _is_shared_kv(key, value):
        q_bshd = _bshd_view_or_contiguous(query, need_contiguous=is_varlen)
        v_bshd = _bshd_view_or_contiguous(value, need_contiguous=is_varlen)
        if is_varlen:
            q_in = q_bshd.view(batch * seq, heads, dim)
            v_in = v_bshd.view(batch * seq, kv_heads, dim)
        else:
            q_in, v_in = q_bshd, v_bshd
        out, lse = _flash_attn_fwd(
            q=None,
            k=None,
            v=v_in,
            qv=q_in,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen if is_varlen else None,
            max_seqlen_k=max_seqlen if is_varlen else None,
            softmax_scale=scale,
            causal=True,
            return_lse=True,
        )[:2]
        return out.view(batch, seq, heads, dim), lse.view(batch, seq, heads)

    if not is_varlen:
        return _d512_tiled_forward_dense(query, key, value, scale=scale)

    # Varlen K != V: run each packed document independently through the tiled dense path.
    out_bshd = torch.zeros(batch, seq, heads, dim, dtype=query.dtype, device=query.device)
    lse_bsh = torch.zeros(batch, seq, heads, dtype=torch.float32, device=query.device)
    q_flat = query.transpose(1, 2).contiguous().view(batch * seq, heads, dim)
    k_flat = key.transpose(1, 2).contiguous().view(batch * seq, kv_heads, dim)
    v_flat = value.transpose(1, 2).contiguous().view(batch * seq, kv_heads, dim)
    out_flat = out_bshd.view(batch * seq, heads, dim)
    lse_flat = lse_bsh.view(batch * seq, heads)
    offsets = cu_seqlens.tolist()
    for i in range(len(offsets) - 1):
        a, b = offsets[i], offsets[i + 1]
        if b <= a:
            continue
        q_doc = q_flat[a:b].transpose(0, 1).unsqueeze(0).contiguous()
        k_doc = k_flat[a:b].transpose(0, 1).unsqueeze(0).contiguous()
        v_doc = v_flat[a:b].transpose(0, 1).unsqueeze(0).contiguous()
        o_doc, l_doc = _d512_tiled_forward_dense(q_doc, k_doc, v_doc, scale=scale)
        out_flat[a:b] = o_doc.squeeze(0)
        lse_flat[a:b] = l_doc.squeeze(0)
    return out_bshd, lse_bsh


def _d512_tiled_backward_dense(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    out_bshd: torch.Tensor,
    do_bshd: torch.Tensor,
    lse_bsh: torch.Tensor,
    *,
    scale: float,
    needs_q: bool,
    needs_k: bool,
    needs_v: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    batch, heads, seq, dim = q_bhsd.shape
    kv_heads = k_bhsd.shape[1]
    gqa_group = heads // kv_heads
    bh_kv = batch * kv_heads
    dtype = q_bhsd.dtype
    device = q_bhsd.device

    out_c = out_bshd.contiguous()
    do_c = do_bshd.contiguous()
    lse_c = lse_bsh.contiguous()
    delta_sg = torch.empty(bh_kv, seq * gqa_group, dtype=torch.float32, device=device)
    lse_log2_sg = torch.empty(bh_kv, seq * gqa_group, dtype=torch.float32, device=device)
    _delta_lse_kernel[(seq * gqa_group, bh_kv)](
        out_c, do_c, lse_c, delta_sg, lse_log2_sg,
        seq, kv_heads, gqa_group,
        out_c.stride(0), out_c.stride(1), out_c.stride(2), out_c.stride(3),
        do_c.stride(0), do_c.stride(1), do_c.stride(2), do_c.stride(3),
        lse_c.stride(0), lse_c.stride(1), lse_c.stride(2),
        D=dim, num_warps=4,
    )  # fmt: skip

    q_c = q_bhsd.contiguous()
    k_s = k_bhsd.contiguous().view(bh_kv, seq, dim)
    v_s = v_bhsd.contiguous().view(bh_kv, seq, dim)

    dq_bhsd = torch.empty(batch, heads, seq, dim, dtype=dtype, device=device) if needs_q else None
    dk_fp32 = torch.zeros(bh_kv, seq, dim, dtype=torch.float32, device=device) if needs_k else None
    dv_fp32 = torch.zeros(bh_kv, seq, dim, dtype=torch.float32, device=device) if needs_v else None

    c_m, c_n = _select_d512_tiles(bh_kv, gqa_group, seq)
    max_m, max_n = min(c_m, seq), min(c_n, seq)
    s_buf = torch.empty(bh_kv, max_m * gqa_group, max_n, dtype=torch.float32, device=device)
    dp_buf = torch.empty(bh_kv, max_m * gqa_group, max_n, dtype=torch.float32, device=device)
    p_buf = torch.empty(bh_kv, max_m * gqa_group, max_n, dtype=dtype, device=device)
    ds_buf = torch.empty(bh_kv, max_m * gqa_group, max_n, dtype=dtype, device=device)
    q_blk_buf = torch.empty(bh_kv, max_m * gqa_group, dim, dtype=dtype, device=device)
    do_blk_buf = torch.empty(bh_kv, max_m * gqa_group, dim, dtype=dtype, device=device)
    dq_blk_fp32 = torch.empty(bh_kv, max_m * gqa_group, dim, dtype=torch.float32, device=device) if needs_q else None

    scale_log2_e = float(scale * _LOG2_E)
    for q0 in range(0, seq, c_m):
        q1 = min(q0 + c_m, seq)
        m_eff = (q1 - q0) * gqa_group
        q_blk = q_blk_buf[:, :m_eff, :]
        do_blk = do_blk_buf[:, :m_eff, :]
        _pack_q_do_tile_kernel[(m_eff, bh_kv)](
            q_c, do_c, q_blk, do_blk,
            gqa_group, q0,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            do_c.stride(0), do_c.stride(1), do_c.stride(2),
            q_blk.stride(0), q_blk.stride(1),
            kv_heads, D=dim, num_warps=4,
        )  # fmt: skip
        lse_blk = lse_log2_sg[:, q0 * gqa_group : q1 * gqa_group]
        delta_blk = delta_sg[:, q0 * gqa_group : q1 * gqa_group]
        dq_cur = dq_blk_fp32[:, :m_eff, :] if needs_q else None

        first_k = True
        for k0 in range(0, q1, c_n):
            k1 = min(k0 + c_n, q1)
            n_blk = k1 - k0
            k_blk = k_s[:, k0:k1, :]
            v_blk = v_s[:, k0:k1, :]
            s_cur = s_buf[:, :m_eff, :n_blk]
            dp_cur = dp_buf[:, :m_eff, :n_blk]
            p_cur = p_buf[:, :m_eff, :n_blk]
            ds_cur = ds_buf[:, :m_eff, :n_blk]

            _bmm_fp32_out(q_blk, k_blk, s_cur, trans_b=True, alpha=1.0, beta=0.0)
            _bmm_fp32_out(do_blk, v_blk, dp_cur, trans_b=True, alpha=1.0, beta=0.0)
            _fused_p_ds_kernel[
                (triton.cdiv(m_eff, _D512_FUSED_BLOCK_M), bh_kv, triton.cdiv(n_blk, _D512_FUSED_BLOCK_N))
            ](
                s_cur, dp_cur, lse_blk, delta_blk, p_cur, ds_cur,
                m_eff, gqa_group, n_blk, q0, k0, scale_log2_e,
                s_cur.stride(0), s_cur.stride(1), lse_blk.stride(0),
                IS_DIAG=(k1 > q0),
                BLOCK_M=_D512_FUSED_BLOCK_M,
                BLOCK_N=_D512_FUSED_BLOCK_N,
                num_warps=8,
            )  # fmt: skip
            if needs_q:
                _bmm_fp32_out(ds_cur, k_blk, dq_cur, alpha=scale, beta=0.0 if first_k else 1.0)
            first_k = False
            if needs_k:
                _bmm_fp32_out(ds_cur, q_blk, dk_fp32[:, k0:k1, :], trans_a=True, alpha=scale, beta=1.0)
            if needs_v:
                _bmm_fp32_out(p_cur, do_blk, dv_fp32[:, k0:k1, :], trans_a=True, alpha=1.0, beta=1.0)

        if needs_q:
            _unpack_dq_tile_kernel[(m_eff, bh_kv)](
                dq_cur, dq_bhsd,
                gqa_group, q0,
                dq_cur.stride(0), dq_cur.stride(1),
                dq_bhsd.stride(0), dq_bhsd.stride(1), dq_bhsd.stride(2),
                kv_heads, D=dim, num_warps=4,
            )  # fmt: skip

    grad_k = dk_fp32.to(dtype).view(batch, kv_heads, seq, dim) if needs_k else None
    grad_v = dv_fp32.to(dtype).view(batch, kv_heads, seq, dim) if needs_v else None
    return dq_bhsd, grad_k, grad_v


def _d512_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    grad_output: torch.Tensor,
    lse: torch.Tensor,
    *,
    scale: float,
    cu_seqlens: torch.Tensor | None,
    needs_q: bool,
    needs_k: bool,
    needs_v: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if cu_seqlens is None:
        return _d512_tiled_backward_dense(
            query,
            key,
            value,
            output,
            grad_output,
            lse,
            scale=scale,
            needs_q=needs_q,
            needs_k=needs_k,
            needs_v=needs_v,
        )

    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    dtype = query.dtype
    device = query.device

    grad_q_flat = torch.zeros(batch * seq, heads, dim, dtype=dtype, device=device) if needs_q else None
    grad_k_flat = torch.zeros(batch * seq, kv_heads, dim, dtype=dtype, device=device) if needs_k else None
    grad_v_flat = torch.zeros(batch * seq, kv_heads, dim, dtype=dtype, device=device) if needs_v else None

    q_flat = query.transpose(1, 2).contiguous().view(batch * seq, heads, dim)
    k_flat = key.transpose(1, 2).contiguous().view(batch * seq, kv_heads, dim)
    v_flat = value.transpose(1, 2).contiguous().view(batch * seq, kv_heads, dim)
    o_flat = output.contiguous().view(batch * seq, heads, dim)
    do_flat = grad_output.contiguous().view(batch * seq, heads, dim)
    lse_flat = lse.contiguous().view(batch * seq, heads)

    offsets = cu_seqlens.tolist()
    for i in range(len(offsets) - 1):
        a, b = offsets[i], offsets[i + 1]
        if b <= a:
            continue
        q_doc = q_flat[a:b].transpose(0, 1).unsqueeze(0).contiguous()
        k_doc = k_flat[a:b].transpose(0, 1).unsqueeze(0).contiguous()
        v_doc = v_flat[a:b].transpose(0, 1).unsqueeze(0).contiguous()
        o_doc = o_flat[a:b].unsqueeze(0)
        do_doc = do_flat[a:b].unsqueeze(0)
        lse_doc = lse_flat[a:b].unsqueeze(0)
        dq_d, dk_d, dv_d = _d512_tiled_backward_dense(
            q_doc,
            k_doc,
            v_doc,
            o_doc,
            do_doc,
            lse_doc,
            scale=scale,
            needs_q=needs_q,
            needs_k=needs_k,
            needs_v=needs_v,
        )
        if needs_q:
            grad_q_flat[a:b] = dq_d.squeeze(0).transpose(0, 1)
        if needs_k:
            grad_k_flat[a:b] = dk_d.squeeze(0).transpose(0, 1)
        if needs_v:
            grad_v_flat[a:b] = dv_d.squeeze(0).transpose(0, 1)

    grad_q = grad_q_flat.view(batch, seq, heads, dim).transpose(1, 2).contiguous() if needs_q else None
    grad_k = grad_k_flat.view(batch, seq, kv_heads, dim).transpose(1, 2).contiguous() if needs_k else None
    grad_v = grad_v_flat.view(batch, seq, kv_heads, dim).transpose(1, 2).contiguous() if needs_v else None
    return grad_q, grad_k, grad_v


# ---------------------------------------------------------------------------
# Input validation, autograd Function, and public entry points
# ---------------------------------------------------------------------------


def cute_attention_unsupported(
    dtype: torch.dtype,
    device: torch.device,
    head_dim: int,
    heads: int,
    kv_heads: int,
    *,
    window_size: int | None = None,
    is_varlen: bool = False,
) -> str | None:
    """Why the Blackwell CuTe/tcgen05 attention kernel cannot run this configuration, else ``None``."""
    del is_varlen
    if dtype not in SUPPORTED_DTYPES:
        return f"cute_attention takes bf16 or fp16 Q/K/V, got {dtype}"
    if head_dim not in SUPPORTED_HEAD_DIMS:
        return f"cute_attention takes head_dim in {SUPPORTED_HEAD_DIMS}, got {head_dim}"
    if kv_heads < 1 or heads % kv_heads:
        return f"{heads} query heads do not group over {kv_heads} K/V heads"
    if window_size is not None:
        if window_size < 1:
            return f"cute_attention window_size must be positive or None, got {window_size}"
        if head_dim == 512:
            return "cute_attention head_dim=512 supports causal attention only (window_size=None)"
        if window_size == 1:
            return "cute_attention head_dim=256 requires window_size >= 2 or None"
    if device.type != "cuda" or not torch.cuda.is_available():
        return f"cute_attention needs a CUDA device, got {device}"
    index = device.index if device.index is not None else torch.cuda.current_device()
    if _device_sm_major(index) not in (10, 11):
        return f"cute_attention requires Blackwell SM100/SM103, got SM{_device_sm_major(index)}x"
    if not _cute_stack_available():
        return "cute_attention requires flash_attn.cute and cutlass.cute"
    if head_dim == 512 and _load_cublas_strided_batched_ex() is None:
        return "cute_attention head_dim=512 requires libcublas for FP32-score batched GEMMs"
    return None


def _require_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window_size: int | None,
    cu_seqlens: torch.Tensor | None,
    max_seqlen: int | None,
) -> None:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"cute_attention takes 4D [batch, heads, seq, dim] tensors, got "
            f"{tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    batch, heads, seq, dim = query.shape
    if key.shape != value.shape or key.shape[0] != batch or key.shape[2:] != (seq, dim):
        raise ValueError(
            f"cute_attention takes key/value [batch, kv_heads, seq, dim] matching query {tuple(query.shape)}, "
            f"got {tuple(key.shape)} and {tuple(value.shape)}"
        )
    if not (query.dtype == key.dtype == value.dtype):
        raise ValueError(f"cute_attention takes one dtype for Q/K/V, got {query.dtype}, {key.dtype}, {value.dtype}")
    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.device != query.device:
            raise ValueError(
                f"cute_attention cu_seqlens must be a 1D tensor of length >= 2 on {query.device}, got "
                f"shape={tuple(cu_seqlens.shape)} device={cu_seqlens.device}"
            )
        if max_seqlen is None or max_seqlen < 0:
            raise ValueError(f"cute_attention requires a non-negative max_seqlen with cu_seqlens, got {max_seqlen}")
    reason = cute_attention_unsupported(
        query.dtype,
        query.device,
        dim,
        heads,
        key.shape[1],
        window_size=window_size,
        is_varlen=cu_seqlens is not None,
    )
    if reason is not None:
        raise ValueError(reason)


class _CuteAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float, window_size: int, cu_seqlens, max_seqlen: int):
        batch, heads, seq, dim = query.shape
        is_varlen = cu_seqlens is not None
        if is_varlen:
            if cu_seqlens.dtype != torch.int32:
                cu_seqlens = cu_seqlens.to(torch.int32)
            if not cu_seqlens.is_contiguous():
                cu_seqlens = cu_seqlens.contiguous()

        span = max_seqlen if is_varlen else seq
        z_dim = (cu_seqlens.numel() - 1) if is_varlen else batch
        win = None if window_size == 0 else window_size
        if seq == 0 or span == 0 or z_dim == 0:
            output = torch.zeros((batch, seq, heads, dim), dtype=query.dtype, device=query.device)
            lse = torch.empty((batch, seq, heads), dtype=torch.float32, device=query.device)
        elif dim == 256:
            output, lse = _hd256_forward(
                query, key, value, scale=scale, window_size=win, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
            )
        else:
            output, lse = _d512_forward(
                query, key, value, scale=scale, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
            )

        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, output, lse, cu_seqlens)
            ctx.scale = scale
            ctx.window_size = window_size
            ctx.max_seqlen = max_seqlen
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        if not (needs_q or needs_k or needs_v):
            return None, None, None, None, None, None, None

        query, key, value, output, lse, cu_seqlens = ctx.saved_tensors
        batch, _, seq, dim = query.shape
        is_varlen = cu_seqlens is not None
        span = ctx.max_seqlen if is_varlen else seq
        z_dim = (cu_seqlens.numel() - 1) if is_varlen else batch

        if seq == 0 or span == 0 or z_dim == 0:
            grad_q = torch.zeros_like(query) if needs_q else None
            grad_k = torch.zeros_like(key) if needs_k else None
            grad_v = torch.zeros_like(value) if needs_v else None
            return grad_q, grad_k, grad_v, None, None, None, None

        win = None if ctx.window_size == 0 else ctx.window_size
        if dim == 256:
            grad_q, grad_k, grad_v = _hd256_backward(
                query,
                key,
                value,
                output,
                grad_output,
                lse,
                scale=ctx.scale,
                window_size=win,
                cu_seqlens=cu_seqlens,
                max_seqlen=ctx.max_seqlen,
                needs_q=needs_q,
                needs_k=needs_k,
                needs_v=needs_v,
            )
        else:
            grad_q, grad_k, grad_v = _d512_backward(
                query,
                key,
                value,
                output,
                grad_output,
                lse,
                scale=ctx.scale,
                cu_seqlens=cu_seqlens,
                needs_q=needs_q,
                needs_k=needs_k,
                needs_v=needs_v,
            )
        return grad_q, grad_k, grad_v, None, None, None, None


def _cute_attention_unchecked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    window_size: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
) -> torch.Tensor:
    """Fast internal entry point for callers that already validated shapes, dtypes, and ``cute_attention_unsupported``."""
    return _CuteAttention.apply(
        query,
        key,
        value,
        float(scale),
        0 if window_size is None else int(window_size),
        cu_seqlens,
        0 if max_seqlen is None else int(max_seqlen),
    )


def cute_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    window_size: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
) -> torch.Tensor:
    """Blackwell SM100/SM103 FlashAttention for ``query`` ``[B, H_q, S, D]`` and ``key``/``value``
    ``[B, H_kv, S, D]`` (``D in {256, 512}``), returning ``[B, S, H_q, D]``. Drop-in replacement for
    :func:`halo.kernels.split_head_attention.split_head_attention`: raises ``ValueError`` when
    :func:`cute_attention_unsupported` gives a reason."""
    _require_inputs(query, key, value, window_size, cu_seqlens, max_seqlen)
    return _cute_attention_unchecked(
        query,
        key,
        value,
        scale=scale,
        window_size=window_size,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )


def warm_cute_attention_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    window_size: int | None = None,
) -> None:
    """Precompile dense and varlen forward + backward kernels for this head layout so no rank compiles mid-run."""
    reason = cute_attention_unsupported(dtype, device, head_dim, heads, kv_heads, window_size=window_size)
    if reason is not None:
        raise ValueError(reason)
    has_window = window_size is not None and window_size > 0
    # Warm both the windowed kernel (S > window) and the windowless causal kernel (S <= window, routed here for hd256).
    win_specs = [(window_size, max(256, window_size + 128))] if has_window else [(None, 256)]
    if head_dim == 256 and has_window:
        win_specs.append((None, 256))
    for warm_win, length in win_specs:
        cu_seqlens = torch.tensor([0, length // 2, length], dtype=torch.int32, device=device)
        for is_varlen in (False, True):
            q = torch.zeros((1, heads, length, head_dim), dtype=dtype, device=device, requires_grad=True)
            k = torch.zeros((1, kv_heads, length, head_dim), dtype=dtype, device=device, requires_grad=True)
            kv_pairs = [(k, k)]
            if head_dim == 512:
                v = torch.zeros((1, kv_heads, length, head_dim), dtype=dtype, device=device, requires_grad=True)
                kv_pairs.append((k, v))
            for k_in, v_in in kv_pairs:
                out = cute_attention(
                    q,
                    k_in,
                    v_in,
                    scale=head_dim**-0.5,
                    window_size=warm_win,
                    cu_seqlens=cu_seqlens if is_varlen else None,
                    max_seqlen=length - length // 2 if is_varlen else None,
                )
                out.backward(torch.zeros_like(out))
    torch.cuda.synchronize(device)
