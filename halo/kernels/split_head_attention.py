"""Causal and sliding-window FlashAttention in Triton, CUDA only, splitting wide heads (512) into 256-wide output
halves across CTAs so every kernel keeps a single 256-wide accumulator (<= 320 TMEM columns on Blackwell SM100/SM103)
and fits shared memory and registers. The backward runs atomic-free dK/dV (split into dedicated dK and dV passes for
512-wide heads) and dQ kernels, making it deterministic across both dense and packed-document (``cu_seqlens``) rows."""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.log import warn_once

logger = logging.getLogger(__name__)

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_HEAD_DIMS = (64, 128, 256, 512)
_SPLIT_THRESHOLD = 256
# 16-element alignment (32 B in bf16/fp16) keeps vectorized loads and avoids Triton's ==1 stride specialization.
_STRIDE_ALIGNMENT = 16
_LOG2_E = 1.4426950408889634
_NO_SOFTMAX = tl.constexpr(-1.0e20)
_DELTA_BLOCK_M = 64

# Threshold below which GQA dK/dV launches one CTA per query head and reduces over the group in fp32, avoiding causal
# tail under-utilization across Blackwell's 148 SMs while capping transient buffer memory at long lengths.
_GQA_SPLIT_CTA_FLOOR = 2048
_GQA_SPLIT_MAX_BYTES = 1 << 30


class KernelTile(NamedTuple):
    block_m: int
    block_n: int
    warps: int
    stages: int


class AttentionTiles(NamedTuple):
    fwd: KernelTile
    bwd_dkdv: KernelTile
    bwd_dq: KernelTile
    bwd_dv: KernelTile | None = None


# Per (SM major, head_dim); tuned for Blackwell's 228 KiB opt-in SMEM, 256 KiB register file and 512-column TMEM.
# For D=512 each CTA owns one 256-wide output half (pid_d in {0, 1}), capping TMEM at <= 320 columns across fwd/bwd:
#   fwd    (128x64, 1 stage): 256 (acc) + 64 (qk) = 320 TMEM cols, 176 KiB live SMEM, full 128-lane tcgen05.
#   bwd_dv (64x128, 1 stage): 256 (dv)  + 64 (qk_t) = 320 TMEM cols, 176 KiB live SMEM, full 128-lane tcgen05.
#   bwd_dk (64x64,  1 stage): 256 (dk)  + 64 (qk_t/dp_t) = 320 TMEM cols, 192 KiB live SMEM, full 64x64 tcgen05.
#   bwd_dq (64x64,  1 stage): 256 (dq)  + 64 (qk/dp) = 320 TMEM cols, 192 KiB live SMEM, full 64x64 tcgen05.
LAUNCH_CONFIGS: dict[tuple[int, int], AttentionTiles] = {
    (10, 512): AttentionTiles(
        fwd=KernelTile(block_m=128, block_n=64, warps=8, stages=1),
        bwd_dkdv=KernelTile(block_m=64, block_n=64, warps=8, stages=1),
        bwd_dq=KernelTile(block_m=64, block_n=64, warps=8, stages=1),
        bwd_dv=KernelTile(block_m=64, block_n=128, warps=8, stages=1),
    ),
    (10, 256): AttentionTiles(
        fwd=KernelTile(block_m=128, block_n=64, warps=8, stages=2),
        bwd_dkdv=KernelTile(block_m=64, block_n=64, warps=8, stages=1),
        bwd_dq=KernelTile(block_m=128, block_n=64, warps=8, stages=1),
    ),
    (10, 128): AttentionTiles(
        fwd=KernelTile(block_m=128, block_n=64, warps=8, stages=3),
        bwd_dkdv=KernelTile(block_m=64, block_n=64, warps=8, stages=2),
        bwd_dq=KernelTile(block_m=64, block_n=64, warps=8, stages=2),
    ),
    (10, 64): AttentionTiles(
        fwd=KernelTile(block_m=128, block_n=64, warps=4, stages=3),
        bwd_dkdv=KernelTile(block_m=64, block_n=64, warps=4, stages=3),
        bwd_dq=KernelTile(block_m=64, block_n=64, warps=4, stages=3),
    ),
}

DEFAULT_LAUNCH_CONFIGS: dict[int, AttentionTiles] = {
    512: AttentionTiles(
        fwd=KernelTile(block_m=32, block_n=32, warps=4, stages=1),
        bwd_dkdv=KernelTile(block_m=32, block_n=32, warps=4, stages=1),
        bwd_dq=KernelTile(block_m=32, block_n=32, warps=4, stages=1),
        bwd_dv=KernelTile(block_m=32, block_n=32, warps=4, stages=1),
    ),
    256: AttentionTiles(
        fwd=KernelTile(block_m=64, block_n=32, warps=4, stages=2),
        bwd_dkdv=KernelTile(block_m=32, block_n=32, warps=4, stages=2),
        bwd_dq=KernelTile(block_m=32, block_n=32, warps=4, stages=2),
    ),
    128: AttentionTiles(
        fwd=KernelTile(block_m=64, block_n=64, warps=4, stages=2),
        bwd_dkdv=KernelTile(block_m=64, block_n=32, warps=4, stages=2),
        bwd_dq=KernelTile(block_m=64, block_n=32, warps=4, stages=2),
    ),
    64: AttentionTiles(
        fwd=KernelTile(block_m=64, block_n=64, warps=4, stages=2),
        bwd_dkdv=KernelTile(block_m=64, block_n=64, warps=4, stages=2),
        bwd_dq=KernelTile(block_m=64, block_n=64, warps=4, stages=2),
    ),
}

# (dtype, device, head_dim, gqa_group, has_window, is_varlen) of every binary compiled or warmed.
_compiled_variants: set[tuple] = set()


def compiled_variants() -> frozenset[tuple]:
    return frozenset(_compiled_variants)


@functools.lru_cache(maxsize=16)
def _sm_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


def launch_configs(device: torch.device, head_dim: int) -> AttentionTiles:
    index = device.index if device.index is not None else torch.cuda.current_device()
    return LAUNCH_CONFIGS.get((_sm_major(index), head_dim), DEFAULT_LAUNCH_CONFIGS[head_dim])


def split_head_unsupported(
    dtype: torch.dtype, device: torch.device, head_dim: int, heads: int, kv_heads: int
) -> str | None:
    """Why the kernel cannot run this dtype, device or head geometry, else ``None``."""
    if dtype not in SUPPORTED_DTYPES:
        return f"split_head_attention takes bf16 or fp16 Q/K/V, got {dtype}"
    if head_dim not in SUPPORTED_HEAD_DIMS:
        return f"split_head_attention takes head_dim in {SUPPORTED_HEAD_DIMS}, got {head_dim}"
    if kv_heads < 1 or heads % kv_heads:
        return f"{heads} query heads do not group over {kv_heads} K/V heads"
    if device.type != "cuda" or not torch.cuda.is_available():
        return f"split_head_attention needs a CUDA device, got {device}"
    return None


def _kernel_layout(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``, or a contiguous copy where its pointer or non-singleton stride is off the 16-element alignment
    Triton specializes on, which would otherwise compile a second binary or drop vectorized loads."""
    aligned = tensor.stride(-1) == 1 and all(
        tensor.stride(i) % _STRIDE_ALIGNMENT == 0 for i in range(3) if tensor.shape[i] > 1
    )
    if aligned and tensor.data_ptr() % (_STRIDE_ALIGNMENT * tensor.element_size()) == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _aligned_strides(tensor: torch.Tensor) -> tuple[int, int, int]:
    """``(s0, s1, s2)`` each >= 16 and divisible by 16 so Triton compiles one vectorized binary across singleton and
    batched dims alike; a size-1 dim is only ever indexed at 0."""
    return (
        tensor.stride(0) if tensor.shape[0] > 1 else _STRIDE_ALIGNMENT,
        tensor.stride(1) if tensor.shape[1] > 1 else _STRIDE_ALIGNMENT,
        tensor.stride(2) if tensor.shape[2] > 1 else _STRIDE_ALIGNMENT,
    )


def _lse_stride(seq_len: int) -> int:
    return max(_STRIDE_ALIGNMENT, triton.cdiv(seq_len, _STRIDE_ALIGNMENT) * _STRIDE_ALIGNMENT)


def variant_key(
    dtype: torch.dtype, device: torch.device, head_dim: int, gqa_group: int, has_window: bool, is_varlen: bool
) -> tuple:
    return dtype, device, head_dim, gqa_group, has_window, is_varlen


def _note_variant(variant: tuple) -> None:
    warn_once(
        logger,
        _compiled_variants,
        variant,
        "split_head_attention compiles variant %s, which load-time warm-up did not cover; this rank compiles it now "
        "and stalls its peers at the next collective.",
        variant,
    )


@triton.jit(do_not_specialize=["seq_len"])
def _bwd_preprocess_delta_kernel(
    O,  # noqa: E741
    DO,
    DELTA,
    seq_len,
    lse_stride,
    os0,
    os1,
    os2,
    dos0,
    dos1,
    dos2,
    D_CHUNK: tl.constexpr,
    SPLIT_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    batch_idx = tl.program_id(2).to(tl.int64)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    m_mask = offs_m < seq_len
    offs_d = tl.arange(0, D_CHUNK)
    o_base = O + batch_idx * os0 + head_idx * os1 + offs_m[:, None] * os2
    do_base = DO + batch_idx * dos0 + head_idx * dos1 + offs_m[:, None] * dos2
    o0 = tl.load(o_base + offs_d[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    do0 = tl.load(do_base + offs_d[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o0 * do0, axis=1)
    if SPLIT_D:
        o1 = tl.load(o_base + D_CHUNK + offs_d[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        do1 = tl.load(do_base + D_CHUNK + offs_d[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        delta += tl.sum(o1 * do1, axis=1)
    num_heads = tl.num_programs(1).to(tl.int64)
    tl.store(DELTA + (batch_idx * num_heads + head_idx) * lse_stride + offs_m, delta, mask=m_mask)


@triton.jit
def _fwd_tile(
    q0,
    q1,
    k_base,
    v_base,
    ks2,
    vs2,
    kv_start,
    offs_m,
    offs_n,
    offs_d,
    doc_len,
    window_size,
    qk_scale,
    acc,
    running_max,
    running_sum,
    D_CHUNK: tl.constexpr,
    SPLIT_D: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    MASKED: tl.constexpr,
):
    k_idx = kv_start + offs_n
    k_ptrs = k_base + k_idx[:, None].to(tl.int64) * ks2 + offs_d[None, :]
    v_ptrs = v_base + k_idx[:, None].to(tl.int64) * vs2 + offs_d[None, :]
    if MASKED:
        k_in_bounds = k_idx < doc_len
        k0 = tl.load(k_ptrs, mask=k_in_bounds[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        if SPLIT_D:
            k1 = tl.load(k_ptrs + D_CHUNK, mask=k_in_bounds[:, None], other=0.0)
            qk = tl.dot(q1, tl.trans(k1), acc=qk)
    else:
        k0 = tl.load(k_ptrs)
        qk = tl.dot(q0, tl.trans(k0))
        if SPLIT_D:
            k1 = tl.load(k_ptrs + D_CHUNK)
            qk = tl.dot(q1, tl.trans(k1), acc=qk)
    scores = qk * qk_scale
    if MASKED:
        valid = (k_idx[None, :] < doc_len) & (k_idx[None, :] <= offs_m[:, None])
        if HAS_WINDOW:
            valid &= (offs_m[:, None] - k_idx[None, :]) < window_size
        scores = tl.where(valid, scores, _NO_SOFTMAX)
    new_max = tl.maximum(running_max, tl.max(scores, axis=1))
    decay = tl.exp2(running_max - new_max)
    probs = tl.exp2(scores - new_max[:, None])
    if MASKED:
        probs = tl.where(valid, probs, 0.0)
    acc *= decay[:, None]
    p_cast = probs.to(q0.dtype)
    if MASKED:
        v = tl.load(v_ptrs, mask=k_in_bounds[:, None], other=0.0)
        acc = tl.dot(p_cast, v, acc=acc)
    else:
        v = tl.load(v_ptrs)
        acc = tl.dot(p_cast, v, acc=acc)
    running_sum = running_sum * decay + tl.sum(probs, axis=1)
    return acc, new_max, running_sum


@triton.jit(do_not_specialize=["seq_len", "window_size"])
def _split_head_fwd_kernel(
    Q,
    K,
    V,
    O,  # noqa: E741
    LSE,
    CU_SEQLENS,
    seq_len,
    lse_stride,
    window_size,
    qk_scale,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    os0,
    os1,
    os2,
    GQA_GROUP: tl.constexpr,
    D_CHUNK: tl.constexpr,
    SPLIT_D: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Longest-job-first: causal tails (high pid_m) have the most KV tiles, so launching them first avoids tail waves.
    pid_m = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    pid_hd = tl.program_id(1).to(tl.int64)
    pid_bd = tl.program_id(2).to(tl.int64)
    if SPLIT_D:
        q_head = pid_hd // 2
        pid_d = pid_hd % 2
        d_own = pid_d * D_CHUNK
        num_q_heads = tl.num_programs(1).to(tl.int64) // 2
    else:
        q_head = pid_hd
        pid_d = 0
        d_own = 0
        num_q_heads = tl.num_programs(1).to(tl.int64)
    kv_head = q_head // GQA_GROUP
    if IS_VARLEN:
        doc_start = tl.load(CU_SEQLENS + pid_bd).to(tl.int64)
        doc_end = tl.load(CU_SEQLENS + pid_bd + 1).to(tl.int64)
        doc_len = (doc_end - doc_start).to(tl.int32)
        batch_idx = doc_start // seq_len
        row_start = doc_start - batch_idx * seq_len
    else:
        doc_len = seq_len
        batch_idx = pid_bd
        row_start = 0

    q_lo = (pid_m * BLOCK_M).to(tl.int32)
    if q_lo >= doc_len:
        return
    q_hi = tl.minimum(q_lo + BLOCK_M, doc_len)
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_CHUNK)
    q_valid = offs_m < doc_len

    q_row_ptrs = Q + batch_idx * qs0 + q_head * qs1 + (row_start + offs_m.to(tl.int64))[:, None] * qs2
    q0 = tl.load(q_row_ptrs + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    q1 = q0
    if SPLIT_D:
        q1 = tl.load(q_row_ptrs + D_CHUNK + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    acc = tl.zeros((BLOCK_M, D_CHUNK), dtype=tl.float32)

    running_max = tl.full((BLOCK_M,), _NO_SOFTMAX, dtype=tl.float32)
    running_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    k_base = K + batch_idx * ks0 + kv_head * ks1 + row_start * ks2
    v_base = V + batch_idx * vs0 + kv_head * vs1 + row_start * vs2 + d_own

    if HAS_WINDOW:
        kv_min = tl.maximum(0, q_lo - window_size + 1)
        kv_start_tile = (kv_min // BLOCK_N) * BLOCK_N
        full_min = tl.maximum(0, q_hi - window_size)
        full_lo = kv_start_tile + ((tl.maximum(full_min - kv_start_tile, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        full_hi = tl.where(
            q_lo + 1 > kv_start_tile,
            kv_start_tile + ((q_lo + 1 - kv_start_tile) // BLOCK_N) * BLOCK_N,
            kv_start_tile,
        )
        has_full = full_lo < full_hi
        left_end = tl.where(has_full, full_lo, q_hi)
        mid_end = tl.where(has_full, full_hi, full_lo)
        right_start = tl.where(has_full, full_hi, q_hi)
        for kv_start in range(kv_start_tile, left_end, BLOCK_N):
            acc, running_max, running_sum = _fwd_tile(
                q0, q1, k_base, v_base, ks2, vs2, kv_start, offs_m, offs_n, offs_d,
                doc_len, window_size, qk_scale, acc, running_max, running_sum,
                D_CHUNK, SPLIT_D, HAS_WINDOW, True,
            )  # fmt: skip
        for kv_start in range(full_lo, mid_end, BLOCK_N):
            acc, running_max, running_sum = _fwd_tile(
                q0, q1, k_base, v_base, ks2, vs2, kv_start, offs_m, offs_n, offs_d,
                doc_len, window_size, qk_scale, acc, running_max, running_sum,
                D_CHUNK, SPLIT_D, HAS_WINDOW, False,
            )  # fmt: skip
        for kv_start in range(right_start, q_hi, BLOCK_N):
            acc, running_max, running_sum = _fwd_tile(
                q0, q1, k_base, v_base, ks2, vs2, kv_start, offs_m, offs_n, offs_d,
                doc_len, window_size, qk_scale, acc, running_max, running_sum,
                D_CHUNK, SPLIT_D, HAS_WINDOW, True,
            )  # fmt: skip
    else:
        full_hi = ((q_lo + 1) // BLOCK_N) * BLOCK_N
        for kv_start in range(0, full_hi, BLOCK_N):
            acc, running_max, running_sum = _fwd_tile(
                q0, q1, k_base, v_base, ks2, vs2, kv_start, offs_m, offs_n, offs_d,
                doc_len, window_size, qk_scale, acc, running_max, running_sum,
                D_CHUNK, SPLIT_D, HAS_WINDOW, False,
            )  # fmt: skip
        for kv_start in range(full_hi, q_hi, BLOCK_N):
            acc, running_max, running_sum = _fwd_tile(
                q0, q1, k_base, v_base, ks2, vs2, kv_start, offs_m, offs_n, offs_d,
                doc_len, window_size, qk_scale, acc, running_max, running_sum,
                D_CHUNK, SPLIT_D, HAS_WINDOW, True,
            )  # fmt: skip

    inv_sum = 1.0 / tl.maximum(running_sum, 1.0e-20)
    o_row_ptrs = O + batch_idx * os0 + q_head * os1 + (row_start + offs_m.to(tl.int64))[:, None] * os2 + d_own
    tl.store(o_row_ptrs + offs_d[None, :], (acc * inv_sum[:, None]).to(O.dtype.element_ty), mask=q_valid[:, None])
    lse = tl.where(running_sum > 0.0, running_max + tl.log2(running_sum), -_NO_SOFTMAX)
    lse_mask = q_valid
    if SPLIT_D:
        lse_mask = q_valid & (pid_d == 0)
    tl.store(
        LSE + (batch_idx * num_q_heads + q_head) * lse_stride + row_start + offs_m.to(tl.int64),
        lse,
        mask=lse_mask,
    )


@triton.jit
def _bwd_dkdv_tile(
    k0,
    v0,
    q_base,
    do_base,
    lse_base,
    delta_base,
    qs2,
    dos2,
    q_start,
    offs_m,
    offs_n,
    offs_d,
    doc_len,
    window_size,
    qk_scale,
    dk0,
    dv0,
    HAS_WINDOW: tl.constexpr,
    MASKED: tl.constexpr,
):
    q_idx = q_start + offs_m
    q_ptrs = q_base + q_idx[:, None].to(tl.int64) * qs2 + offs_d[None, :]
    do_ptrs = do_base + q_idx[:, None].to(tl.int64) * dos2 + offs_d[None, :]
    if MASKED:
        q_in_bounds = q_idx < doc_len
        q0 = tl.load(q_ptrs, mask=q_in_bounds[:, None], other=0.0)
        qk = tl.dot(q0, tl.trans(k0))
        lse = tl.load(lse_base + q_idx.to(tl.int64), mask=q_in_bounds, other=0.0)
        valid = q_in_bounds[:, None] & (offs_n[None, :] < doc_len) & (offs_n[None, :] <= q_idx[:, None])
        if HAS_WINDOW:
            valid &= (q_idx[:, None] - offs_n[None, :]) < window_size
        probs = tl.exp2(tl.where(valid, qk * qk_scale - lse[:, None], _NO_SOFTMAX))
        do0 = tl.load(do_ptrs, mask=q_in_bounds[:, None], other=0.0)
        dp = tl.dot(do0, tl.trans(v0))
        delta = tl.load(delta_base + q_idx.to(tl.int64), mask=q_in_bounds, other=0.0)
    else:
        q0 = tl.load(q_ptrs)
        qk = tl.dot(q0, tl.trans(k0))
        lse = tl.load(lse_base + q_idx.to(tl.int64))
        probs = tl.exp2(qk * qk_scale - lse[:, None])
        do0 = tl.load(do_ptrs)
        dp = tl.dot(do0, tl.trans(v0))
        delta = tl.load(delta_base + q_idx.to(tl.int64))
    ds = (probs * (dp - delta[:, None])).to(q0.dtype)
    dv0 = tl.dot(tl.trans(probs.to(q0.dtype)), do0, acc=dv0)
    dk0 = tl.dot(tl.trans(ds), q0, acc=dk0)
    return dk0, dv0


@triton.jit(do_not_specialize=["seq_len", "window_size", "g_count"])
def _split_head_bwd_dkdv_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DK,
    DV,
    CU_SEQLENS,
    seq_len,
    lse_stride,
    window_size,
    g_count,
    scale,
    qk_scale,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    dos0,
    dos1,
    dos2,
    dks0,
    dks1,
    dks2,
    dvs0,
    dvs1,
    dvs2,
    GQA_GROUP: tl.constexpr,
    D_CHUNK: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_bd = tl.program_id(2).to(tl.int64)
    num_q_heads = tl.num_programs(1).to(tl.int64) * g_count
    q_head_start = pid_h * g_count
    kv_head = q_head_start // GQA_GROUP

    if IS_VARLEN:
        doc_start = tl.load(CU_SEQLENS + pid_bd).to(tl.int64)
        doc_end = tl.load(CU_SEQLENS + pid_bd + 1).to(tl.int64)
        doc_len = (doc_end - doc_start).to(tl.int32)
        batch_idx = doc_start // seq_len
        row_start = doc_start - batch_idx * seq_len
    else:
        doc_len = seq_len
        batch_idx = pid_bd
        row_start = 0

    kv_lo = (pid_n * BLOCK_N).to(tl.int32)
    if kv_lo >= doc_len:
        return
    kv_hi = tl.minimum(kv_lo + BLOCK_N, doc_len)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = kv_lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_CHUNK)
    k_valid = offs_n < doc_len

    k_row_ptrs = K + batch_idx * ks0 + kv_head * ks1 + (row_start + offs_n.to(tl.int64))[:, None] * ks2
    v_row_ptrs = V + batch_idx * vs0 + kv_head * vs1 + (row_start + offs_n.to(tl.int64))[:, None] * vs2
    k0 = tl.load(k_row_ptrs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    v0 = tl.load(v_row_ptrs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    dk0 = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)
    dv0 = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)

    q_start_tile = (kv_lo // BLOCK_M) * BLOCK_M
    if HAS_WINDOW:
        q_end = tl.minimum(doc_len, kv_hi - 1 + window_size)
        full_hi_bound = tl.minimum(doc_len, kv_lo + window_size)
    else:
        q_end = doc_len
        full_hi_bound = doc_len
    full_lo = q_start_tile + ((kv_hi - 1 - q_start_tile + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    full_hi = tl.where(
        full_hi_bound > q_start_tile,
        q_start_tile + ((full_hi_bound - q_start_tile) // BLOCK_M) * BLOCK_M,
        q_start_tile,
    )
    has_full = (kv_lo + BLOCK_N <= doc_len) & (full_lo < full_hi)
    left_end = tl.where(has_full, full_lo, q_end)
    mid_end = tl.where(has_full, full_hi, full_lo)
    right_start = tl.where(has_full, full_hi, q_end)

    for g in range(0, g_count):
        q_head = q_head_start + g
        q_base = Q + batch_idx * qs0 + q_head * qs1 + row_start * qs2
        do_base = DO + batch_idx * dos0 + q_head * dos1 + row_start * dos2
        lse_base = LSE + (batch_idx * num_q_heads + q_head) * lse_stride + row_start
        delta_base = DELTA + (batch_idx * num_q_heads + q_head) * lse_stride + row_start
        for q_start in range(q_start_tile, left_end, BLOCK_M):
            dk0, dv0 = _bwd_dkdv_tile(
                k0, v0, q_base, do_base, lse_base, delta_base, qs2, dos2,
                q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dk0, dv0, HAS_WINDOW, True,
            )  # fmt: skip
        for q_start in range(full_lo, mid_end, BLOCK_M):
            dk0, dv0 = _bwd_dkdv_tile(
                k0, v0, q_base, do_base, lse_base, delta_base, qs2, dos2,
                q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dk0, dv0, HAS_WINDOW, False,
            )  # fmt: skip
        for q_start in range(right_start, q_end, BLOCK_M):
            dk0, dv0 = _bwd_dkdv_tile(
                k0, v0, q_base, do_base, lse_base, delta_base, qs2, dos2,
                q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dk0, dv0, HAS_WINDOW, True,
            )  # fmt: skip

    dk0 *= scale
    dk_row_ptrs = DK + batch_idx * dks0 + pid_h * dks1 + (row_start + offs_n.to(tl.int64))[:, None] * dks2
    dv_row_ptrs = DV + batch_idx * dvs0 + pid_h * dvs1 + (row_start + offs_n.to(tl.int64))[:, None] * dvs2
    tl.store(dk_row_ptrs + offs_d[None, :], dk0.to(DK.dtype.element_ty), mask=k_valid[:, None])
    tl.store(dv_row_ptrs + offs_d[None, :], dv0.to(DV.dtype.element_ty), mask=k_valid[:, None])


@triton.jit
def _bwd_dv_tile(
    k0,
    k1,
    q_base,
    do_base,
    lse_base,
    qs2,
    dos2,
    q_start,
    offs_m,
    offs_n,
    offs_d,
    doc_len,
    window_size,
    qk_scale,
    dv,
    D_CHUNK: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    MASKED: tl.constexpr,
):
    q_idx = q_start + offs_m
    q_ptrs = q_base + q_idx[:, None].to(tl.int64) * qs2 + offs_d[None, :]
    do_ptrs = do_base + q_idx[:, None].to(tl.int64) * dos2 + offs_d[None, :]
    if MASKED:
        q_in_bounds = q_idx < doc_len
        q0 = tl.load(q_ptrs, mask=q_in_bounds[:, None], other=0.0)
        qk_t = tl.dot(k0, tl.trans(q0))
        q1 = tl.load(q_ptrs + D_CHUNK, mask=q_in_bounds[:, None], other=0.0)
        qk_t = tl.dot(k1, tl.trans(q1), acc=qk_t)
        lse = tl.load(lse_base + q_idx.to(tl.int64), mask=q_in_bounds, other=0.0)
        valid = q_in_bounds[None, :] & (offs_n[:, None] < doc_len) & (offs_n[:, None] <= q_idx[None, :])
        if HAS_WINDOW:
            valid &= (q_idx[None, :] - offs_n[:, None]) < window_size
        probs_t = tl.exp2(tl.where(valid, qk_t * qk_scale - lse[None, :], _NO_SOFTMAX))
        do_own = tl.load(do_ptrs, mask=q_in_bounds[:, None], other=0.0)
    else:
        q0 = tl.load(q_ptrs)
        qk_t = tl.dot(k0, tl.trans(q0))
        q1 = tl.load(q_ptrs + D_CHUNK)
        qk_t = tl.dot(k1, tl.trans(q1), acc=qk_t)
        lse = tl.load(lse_base + q_idx.to(tl.int64))
        probs_t = tl.exp2(qk_t * qk_scale - lse[None, :])
        do_own = tl.load(do_ptrs)
    dv = tl.dot(probs_t.to(k0.dtype), do_own, acc=dv)
    return dv


@triton.jit(do_not_specialize=["seq_len", "window_size", "g_count"])
def _split_head_bwd_dv_kernel(
    Q,
    K,
    DO,
    LSE,
    DV,
    CU_SEQLENS,
    seq_len,
    lse_stride,
    window_size,
    g_count,
    qk_scale,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    dos0,
    dos1,
    dos2,
    dvs0,
    dvs1,
    dvs2,
    GQA_GROUP: tl.constexpr,
    D_CHUNK: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_hd = tl.program_id(1).to(tl.int64)
    pid_bd = tl.program_id(2).to(tl.int64)
    pid_h = pid_hd // 2
    pid_d = pid_hd % 2
    d_own = pid_d * D_CHUNK
    num_q_heads = (tl.num_programs(1).to(tl.int64) // 2) * g_count
    q_head_start = pid_h * g_count
    kv_head = q_head_start // GQA_GROUP

    if IS_VARLEN:
        doc_start = tl.load(CU_SEQLENS + pid_bd).to(tl.int64)
        doc_end = tl.load(CU_SEQLENS + pid_bd + 1).to(tl.int64)
        doc_len = (doc_end - doc_start).to(tl.int32)
        batch_idx = doc_start // seq_len
        row_start = doc_start - batch_idx * seq_len
    else:
        doc_len = seq_len
        batch_idx = pid_bd
        row_start = 0

    kv_lo = (pid_n * BLOCK_N).to(tl.int32)
    if kv_lo >= doc_len:
        return
    kv_hi = tl.minimum(kv_lo + BLOCK_N, doc_len)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = kv_lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_CHUNK)
    k_valid = offs_n < doc_len

    k_row_ptrs = K + batch_idx * ks0 + kv_head * ks1 + (row_start + offs_n.to(tl.int64))[:, None] * ks2
    k0 = tl.load(k_row_ptrs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    k1 = tl.load(k_row_ptrs + D_CHUNK + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    dv = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)

    q_start_tile = (kv_lo // BLOCK_M) * BLOCK_M
    if HAS_WINDOW:
        q_end = tl.minimum(doc_len, kv_hi - 1 + window_size)
        full_hi_bound = tl.minimum(doc_len, kv_lo + window_size)
    else:
        q_end = doc_len
        full_hi_bound = doc_len
    full_lo = q_start_tile + ((kv_hi - 1 - q_start_tile + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    full_hi = tl.where(
        full_hi_bound > q_start_tile,
        q_start_tile + ((full_hi_bound - q_start_tile) // BLOCK_M) * BLOCK_M,
        q_start_tile,
    )
    has_full = (kv_lo + BLOCK_N <= doc_len) & (full_lo < full_hi)
    left_end = tl.where(has_full, full_lo, q_end)
    mid_end = tl.where(has_full, full_hi, full_lo)
    right_start = tl.where(has_full, full_hi, q_end)

    for g in range(0, g_count):
        q_head = q_head_start + g
        q_base = Q + batch_idx * qs0 + q_head * qs1 + row_start * qs2
        do_base = DO + batch_idx * dos0 + q_head * dos1 + row_start * dos2 + d_own
        lse_base = LSE + (batch_idx * num_q_heads + q_head) * lse_stride + row_start
        for q_start in range(q_start_tile, left_end, BLOCK_M):
            dv = _bwd_dv_tile(
                k0, k1, q_base, do_base, lse_base, qs2, dos2,
                q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dv, D_CHUNK, HAS_WINDOW, True,
            )  # fmt: skip
        for q_start in range(full_lo, mid_end, BLOCK_M):
            dv = _bwd_dv_tile(
                k0, k1, q_base, do_base, lse_base, qs2, dos2,
                q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dv, D_CHUNK, HAS_WINDOW, False,
            )  # fmt: skip
        for q_start in range(right_start, q_end, BLOCK_M):
            dv = _bwd_dv_tile(
                k0, k1, q_base, do_base, lse_base, qs2, dos2,
                q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dv, D_CHUNK, HAS_WINDOW, True,
            )  # fmt: skip

    dv_row_ptrs = DV + batch_idx * dvs0 + pid_h * dvs1 + (row_start + offs_n.to(tl.int64))[:, None] * dvs2 + d_own
    tl.store(dv_row_ptrs + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=k_valid[:, None])


@triton.jit
def _bwd_dk_tile(
    k_own,
    k_other,
    v0,
    v1,
    q_own_base,
    q_other_base,
    do_base,
    lse_base,
    delta_base,
    qs2,
    dos2,
    q_start,
    offs_m,
    offs_n,
    offs_d,
    doc_len,
    window_size,
    qk_scale,
    dk,
    D_CHUNK: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    MASKED: tl.constexpr,
):
    q_idx = q_start + offs_m
    q_offset = q_idx[:, None].to(tl.int64) * qs2 + offs_d[None, :]
    do_ptrs = do_base + q_idx[:, None].to(tl.int64) * dos2 + offs_d[None, :]
    if MASKED:
        q_in_bounds = q_idx < doc_len
        q_other = tl.load(q_other_base + q_offset, mask=q_in_bounds[:, None], other=0.0)
        qk_t = tl.dot(k_other, tl.trans(q_other))
        q_own = tl.load(q_own_base + q_offset, mask=q_in_bounds[:, None], other=0.0)
        qk_t = tl.dot(k_own, tl.trans(q_own), acc=qk_t)
        lse = tl.load(lse_base + q_idx.to(tl.int64), mask=q_in_bounds, other=0.0)
        valid = q_in_bounds[None, :] & (offs_n[:, None] < doc_len) & (offs_n[:, None] <= q_idx[None, :])
        if HAS_WINDOW:
            valid &= (q_idx[None, :] - offs_n[:, None]) < window_size
        probs_t = tl.exp2(tl.where(valid, qk_t * qk_scale - lse[None, :], _NO_SOFTMAX))
        do0 = tl.load(do_ptrs, mask=q_in_bounds[:, None], other=0.0)
        dp_t = tl.dot(v0, tl.trans(do0))
        do1 = tl.load(do_ptrs + D_CHUNK, mask=q_in_bounds[:, None], other=0.0)
        dp_t = tl.dot(v1, tl.trans(do1), acc=dp_t)
        delta = tl.load(delta_base + q_idx.to(tl.int64), mask=q_in_bounds, other=0.0)
    else:
        q_other = tl.load(q_other_base + q_offset)
        qk_t = tl.dot(k_other, tl.trans(q_other))
        q_own = tl.load(q_own_base + q_offset)
        qk_t = tl.dot(k_own, tl.trans(q_own), acc=qk_t)
        lse = tl.load(lse_base + q_idx.to(tl.int64))
        probs_t = tl.exp2(qk_t * qk_scale - lse[None, :])
        do0 = tl.load(do_ptrs)
        dp_t = tl.dot(v0, tl.trans(do0))
        do1 = tl.load(do_ptrs + D_CHUNK)
        dp_t = tl.dot(v1, tl.trans(do1), acc=dp_t)
        delta = tl.load(delta_base + q_idx.to(tl.int64))
    ds_t = (probs_t * (dp_t - delta[None, :])).to(q_own.dtype)
    dk = tl.dot(ds_t, q_own, acc=dk)
    return dk


@triton.jit(do_not_specialize=["seq_len", "window_size", "g_count"])
def _split_head_bwd_dk_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DK,
    CU_SEQLENS,
    seq_len,
    lse_stride,
    window_size,
    g_count,
    scale,
    qk_scale,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    dos0,
    dos1,
    dos2,
    dks0,
    dks1,
    dks2,
    GQA_GROUP: tl.constexpr,
    D_CHUNK: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_hd = tl.program_id(1).to(tl.int64)
    pid_bd = tl.program_id(2).to(tl.int64)
    pid_h = pid_hd // 2
    pid_d = pid_hd % 2
    d_own = pid_d * D_CHUNK
    d_other = (1 - pid_d) * D_CHUNK
    num_q_heads = (tl.num_programs(1).to(tl.int64) // 2) * g_count
    q_head_start = pid_h * g_count
    kv_head = q_head_start // GQA_GROUP

    if IS_VARLEN:
        doc_start = tl.load(CU_SEQLENS + pid_bd).to(tl.int64)
        doc_end = tl.load(CU_SEQLENS + pid_bd + 1).to(tl.int64)
        doc_len = (doc_end - doc_start).to(tl.int32)
        batch_idx = doc_start // seq_len
        row_start = doc_start - batch_idx * seq_len
    else:
        doc_len = seq_len
        batch_idx = pid_bd
        row_start = 0

    kv_lo = (pid_n * BLOCK_N).to(tl.int32)
    if kv_lo >= doc_len:
        return
    kv_hi = tl.minimum(kv_lo + BLOCK_N, doc_len)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = kv_lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_CHUNK)
    k_valid = offs_n < doc_len

    k_row_ptrs = K + batch_idx * ks0 + kv_head * ks1 + (row_start + offs_n.to(tl.int64))[:, None] * ks2
    v_row_ptrs = V + batch_idx * vs0 + kv_head * vs1 + (row_start + offs_n.to(tl.int64))[:, None] * vs2
    k_own = tl.load(k_row_ptrs + d_own + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    k_other = tl.load(k_row_ptrs + d_other + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    v0 = tl.load(v_row_ptrs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    v1 = tl.load(v_row_ptrs + D_CHUNK + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    dk = tl.zeros((BLOCK_N, D_CHUNK), dtype=tl.float32)

    q_start_tile = (kv_lo // BLOCK_M) * BLOCK_M
    if HAS_WINDOW:
        q_end = tl.minimum(doc_len, kv_hi - 1 + window_size)
        full_hi_bound = tl.minimum(doc_len, kv_lo + window_size)
    else:
        q_end = doc_len
        full_hi_bound = doc_len
    full_lo = q_start_tile + ((kv_hi - 1 - q_start_tile + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    full_hi = tl.where(
        full_hi_bound > q_start_tile,
        q_start_tile + ((full_hi_bound - q_start_tile) // BLOCK_M) * BLOCK_M,
        q_start_tile,
    )
    has_full = (kv_lo + BLOCK_N <= doc_len) & (full_lo < full_hi)
    left_end = tl.where(has_full, full_lo, q_end)
    mid_end = tl.where(has_full, full_hi, full_lo)
    right_start = tl.where(has_full, full_hi, q_end)

    for g in range(0, g_count):
        q_head = q_head_start + g
        q_head_base = Q + batch_idx * qs0 + q_head * qs1 + row_start * qs2
        q_own_base = q_head_base + d_own
        q_other_base = q_head_base + d_other
        do_base = DO + batch_idx * dos0 + q_head * dos1 + row_start * dos2
        lse_base = LSE + (batch_idx * num_q_heads + q_head) * lse_stride + row_start
        delta_base = DELTA + (batch_idx * num_q_heads + q_head) * lse_stride + row_start
        for q_start in range(q_start_tile, left_end, BLOCK_M):
            dk = _bwd_dk_tile(
                k_own, k_other, v0, v1, q_own_base, q_other_base, do_base, lse_base, delta_base,
                qs2, dos2, q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dk, D_CHUNK, HAS_WINDOW, True,
            )  # fmt: skip
        for q_start in range(full_lo, mid_end, BLOCK_M):
            dk = _bwd_dk_tile(
                k_own, k_other, v0, v1, q_own_base, q_other_base, do_base, lse_base, delta_base,
                qs2, dos2, q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dk, D_CHUNK, HAS_WINDOW, False,
            )  # fmt: skip
        for q_start in range(right_start, q_end, BLOCK_M):
            dk = _bwd_dk_tile(
                k_own, k_other, v0, v1, q_own_base, q_other_base, do_base, lse_base, delta_base,
                qs2, dos2, q_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale,
                dk, D_CHUNK, HAS_WINDOW, True,
            )  # fmt: skip

    dk *= scale
    dk_row_ptrs = DK + batch_idx * dks0 + pid_h * dks1 + (row_start + offs_n.to(tl.int64))[:, None] * dks2 + d_own
    tl.store(dk_row_ptrs + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=k_valid[:, None])


@triton.jit
def _bwd_dq_tile(
    q_own,
    q_other,
    do0,
    do1,
    lse,
    delta,
    k_own_base,
    k_other_base,
    v_base,
    ks2,
    vs2,
    kv_start,
    offs_m,
    offs_n,
    offs_d,
    doc_len,
    window_size,
    qk_scale,
    dq,
    D_CHUNK: tl.constexpr,
    SPLIT_D: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    MASKED: tl.constexpr,
):
    k_idx = kv_start + offs_n
    k_offset = k_idx[:, None].to(tl.int64) * ks2 + offs_d[None, :]
    v_ptrs = v_base + k_idx[:, None].to(tl.int64) * vs2 + offs_d[None, :]
    if MASKED:
        k_in_bounds = k_idx < doc_len
        if SPLIT_D:
            k_other = tl.load(k_other_base + k_offset, mask=k_in_bounds[:, None], other=0.0)
            qk = tl.dot(q_other, tl.trans(k_other))
            k_own = tl.load(k_own_base + k_offset, mask=k_in_bounds[:, None], other=0.0)
            qk = tl.dot(q_own, tl.trans(k_own), acc=qk)
        else:
            k_own = tl.load(k_own_base + k_offset, mask=k_in_bounds[:, None], other=0.0)
            qk = tl.dot(q_own, tl.trans(k_own))
        valid = (k_idx[None, :] < doc_len) & (k_idx[None, :] <= offs_m[:, None])
        if HAS_WINDOW:
            valid &= (offs_m[:, None] - k_idx[None, :]) < window_size
        probs = tl.exp2(tl.where(valid, qk * qk_scale - lse[:, None], _NO_SOFTMAX))
        v0 = tl.load(v_ptrs, mask=k_in_bounds[:, None], other=0.0)
        dp = tl.dot(do0, tl.trans(v0))
        if SPLIT_D:
            v1 = tl.load(v_ptrs + D_CHUNK, mask=k_in_bounds[:, None], other=0.0)
            dp = tl.dot(do1, tl.trans(v1), acc=dp)
    else:
        if SPLIT_D:
            k_other = tl.load(k_other_base + k_offset)
            qk = tl.dot(q_other, tl.trans(k_other))
            k_own = tl.load(k_own_base + k_offset)
            qk = tl.dot(q_own, tl.trans(k_own), acc=qk)
        else:
            k_own = tl.load(k_own_base + k_offset)
            qk = tl.dot(q_own, tl.trans(k_own))
        probs = tl.exp2(qk * qk_scale - lse[:, None])
        v0 = tl.load(v_ptrs)
        dp = tl.dot(do0, tl.trans(v0))
        if SPLIT_D:
            v1 = tl.load(v_ptrs + D_CHUNK)
            dp = tl.dot(do1, tl.trans(v1), acc=dp)
    ds = (probs * (dp - delta[:, None])).to(q_own.dtype)
    dq = tl.dot(ds, k_own, acc=dq)
    return dq


@triton.jit(do_not_specialize=["seq_len", "window_size"])
def _split_head_bwd_dq_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    DQ,
    CU_SEQLENS,
    seq_len,
    lse_stride,
    window_size,
    scale,
    qk_scale,
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    vs0,
    vs1,
    vs2,
    dos0,
    dos1,
    dos2,
    dqs0,
    dqs1,
    dqs2,
    GQA_GROUP: tl.constexpr,
    D_CHUNK: tl.constexpr,
    SPLIT_D: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Longest-job-first: causal tails (high pid_m) have the most KV tiles, so launching them first avoids tail waves.
    pid_m = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    pid_hd = tl.program_id(1).to(tl.int64)
    pid_bd = tl.program_id(2).to(tl.int64)
    if SPLIT_D:
        q_head = pid_hd // 2
        pid_d = pid_hd % 2
        d_own = pid_d * D_CHUNK
        d_other = (1 - pid_d) * D_CHUNK
        num_q_heads = tl.num_programs(1).to(tl.int64) // 2
    else:
        q_head = pid_hd
        d_own = 0
        d_other = 0
        num_q_heads = tl.num_programs(1).to(tl.int64)
    kv_head = q_head // GQA_GROUP
    if IS_VARLEN:
        doc_start = tl.load(CU_SEQLENS + pid_bd).to(tl.int64)
        doc_end = tl.load(CU_SEQLENS + pid_bd + 1).to(tl.int64)
        doc_len = (doc_end - doc_start).to(tl.int32)
        batch_idx = doc_start // seq_len
        row_start = doc_start - batch_idx * seq_len
    else:
        doc_len = seq_len
        batch_idx = pid_bd
        row_start = 0

    q_lo = (pid_m * BLOCK_M).to(tl.int32)
    if q_lo >= doc_len:
        return
    q_hi = tl.minimum(q_lo + BLOCK_M, doc_len)
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_CHUNK)
    q_valid = offs_m < doc_len

    q_row_ptrs = Q + batch_idx * qs0 + q_head * qs1 + (row_start + offs_m.to(tl.int64))[:, None] * qs2
    do_row_ptrs = DO + batch_idx * dos0 + q_head * dos1 + (row_start + offs_m.to(tl.int64))[:, None] * dos2
    stat_ptrs = (batch_idx * num_q_heads + q_head) * lse_stride + row_start + offs_m.to(tl.int64)
    q_own = tl.load(q_row_ptrs + d_own + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    do0 = tl.load(do_row_ptrs + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    lse = tl.load(LSE + stat_ptrs, mask=q_valid, other=0.0)
    delta = tl.load(DELTA + stat_ptrs, mask=q_valid, other=0.0)
    dq = tl.zeros((BLOCK_M, D_CHUNK), dtype=tl.float32)
    if SPLIT_D:
        q_other = tl.load(q_row_ptrs + d_other + offs_d[None, :], mask=q_valid[:, None], other=0.0)
        do1 = tl.load(do_row_ptrs + D_CHUNK + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    else:
        q_other = q_own
        do1 = do0

    k_head_base = K + batch_idx * ks0 + kv_head * ks1 + row_start * ks2
    k_own_base = k_head_base + d_own
    k_other_base = k_head_base + d_other
    v_base = V + batch_idx * vs0 + kv_head * vs1 + row_start * vs2

    if HAS_WINDOW:
        kv_min = tl.maximum(0, q_lo - window_size + 1)
        kv_start_tile = (kv_min // BLOCK_N) * BLOCK_N
        full_min = tl.maximum(0, q_hi - window_size)
        full_lo = kv_start_tile + ((tl.maximum(full_min - kv_start_tile, 0) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        full_hi = tl.where(
            q_lo + 1 > kv_start_tile,
            kv_start_tile + ((q_lo + 1 - kv_start_tile) // BLOCK_N) * BLOCK_N,
            kv_start_tile,
        )
        has_full = full_lo < full_hi
        left_end = tl.where(has_full, full_lo, q_hi)
        mid_end = tl.where(has_full, full_hi, full_lo)
        right_start = tl.where(has_full, full_hi, q_hi)
        for kv_start in range(kv_start_tile, left_end, BLOCK_N):
            dq = _bwd_dq_tile(
                q_own, q_other, do0, do1, lse, delta, k_own_base, k_other_base, v_base, ks2, vs2,
                kv_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale, dq,
                D_CHUNK, SPLIT_D, HAS_WINDOW, True,
            )  # fmt: skip
        for kv_start in range(full_lo, mid_end, BLOCK_N):
            dq = _bwd_dq_tile(
                q_own, q_other, do0, do1, lse, delta, k_own_base, k_other_base, v_base, ks2, vs2,
                kv_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale, dq,
                D_CHUNK, SPLIT_D, HAS_WINDOW, False,
            )  # fmt: skip
        for kv_start in range(right_start, q_hi, BLOCK_N):
            dq = _bwd_dq_tile(
                q_own, q_other, do0, do1, lse, delta, k_own_base, k_other_base, v_base, ks2, vs2,
                kv_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale, dq,
                D_CHUNK, SPLIT_D, HAS_WINDOW, True,
            )  # fmt: skip
    else:
        full_hi = ((q_lo + 1) // BLOCK_N) * BLOCK_N
        for kv_start in range(0, full_hi, BLOCK_N):
            dq = _bwd_dq_tile(
                q_own, q_other, do0, do1, lse, delta, k_own_base, k_other_base, v_base, ks2, vs2,
                kv_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale, dq,
                D_CHUNK, SPLIT_D, HAS_WINDOW, False,
            )  # fmt: skip
        for kv_start in range(full_hi, q_hi, BLOCK_N):
            dq = _bwd_dq_tile(
                q_own, q_other, do0, do1, lse, delta, k_own_base, k_other_base, v_base, ks2, vs2,
                kv_start, offs_m, offs_n, offs_d, doc_len, window_size, qk_scale, dq,
                D_CHUNK, SPLIT_D, HAS_WINDOW, True,
            )  # fmt: skip

    dq *= scale
    dq_row_ptrs = DQ + batch_idx * dqs0 + q_head * dqs1 + (row_start + offs_m.to(tl.int64))[:, None] * dqs2 + d_own
    tl.store(dq_row_ptrs + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=q_valid[:, None])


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
            f"split_head_attention takes 4D [batch, heads, seq, dim] tensors, got "
            f"{tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    batch, heads, seq, dim = query.shape
    if key.shape != value.shape or key.shape[0] != batch or key.shape[2:] != (seq, dim):
        raise ValueError(
            f"split_head_attention takes key/value [batch, kv_heads, seq, dim] matching query {tuple(query.shape)}, "
            f"got {tuple(key.shape)} and {tuple(value.shape)}"
        )
    if not (query.dtype == key.dtype == value.dtype):
        raise ValueError(
            f"split_head_attention takes one dtype for Q/K/V, got {query.dtype}, {key.dtype}, {value.dtype}"
        )
    if window_size is not None and window_size < 1:
        raise ValueError(f"split_head_attention window_size must be positive or None, got {window_size}")
    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.device != query.device:
            raise ValueError(
                f"split_head_attention cu_seqlens must be a 1D tensor of length >= 2 on {query.device}, got "
                f"shape={tuple(cu_seqlens.shape)} device={cu_seqlens.device}"
            )
        if max_seqlen is None or max_seqlen < 0:
            raise ValueError(
                f"split_head_attention requires a non-negative max_seqlen with cu_seqlens, got {max_seqlen}"
            )
    reason = split_head_unsupported(query.dtype, query.device, dim, heads, key.shape[1])
    if reason is not None:
        raise ValueError(reason)


class _SplitHeadAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float, window_size: int, cu_seqlens, max_seqlen: int):
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        gqa_group = heads // kv_heads
        is_varlen = cu_seqlens is not None
        has_window = window_size > 0
        split_d = dim > _SPLIT_THRESHOLD
        d_chunk = dim // 2 if split_d else dim
        d_splits = 2 if split_d else 1

        query, key, value = (_kernel_layout(t) for t in (query, key, value))
        if is_varlen:
            if cu_seqlens.dtype != torch.int32:
                cu_seqlens = cu_seqlens.to(torch.int32)
            if not cu_seqlens.is_contiguous() or cu_seqlens.data_ptr() % 16 != 0:
                cu_seqlens = cu_seqlens.clone(memory_format=torch.contiguous_format)

        # [B, S, H, D] storage directly, matching transformers' attention output layout with zero transpose copy.
        alloc = torch.zeros if is_varlen else torch.empty
        output = alloc((batch, seq, heads, dim), dtype=query.dtype, device=query.device)
        output_bhsd = output.transpose(1, 2)
        lse_s = _lse_stride(seq)
        lse = torch.empty((batch, heads, lse_s), dtype=torch.float32, device=query.device)

        tiles = launch_configs(query.device, dim)
        fwd_cfg = tiles.fwd
        _note_variant(variant_key(query.dtype, query.device, dim, gqa_group, has_window, is_varlen))

        span = max_seqlen if is_varlen else seq
        z_dim = (cu_seqlens.numel() - 1) if is_varlen else batch
        if seq > 0 and span > 0 and z_dim > 0:
            grid = (triton.cdiv(span, fwd_cfg.block_m), heads * d_splits, z_dim)
            _split_head_fwd_kernel[grid](
                query, key, value, output_bhsd, lse, cu_seqlens,
                seq, lse_s, window_size, scale * _LOG2_E,
                *_aligned_strides(query), *_aligned_strides(key),
                *_aligned_strides(value), *_aligned_strides(output_bhsd),
                GQA_GROUP=gqa_group, D_CHUNK=d_chunk, SPLIT_D=split_d,
                HAS_WINDOW=has_window, IS_VARLEN=is_varlen,
                BLOCK_M=fwd_cfg.block_m, BLOCK_N=fwd_cfg.block_n,
                num_warps=fwd_cfg.warps, num_stages=fwd_cfg.stages,
            )  # fmt: skip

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
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        gqa_group = heads // kv_heads
        is_varlen = cu_seqlens is not None
        has_window = ctx.window_size > 0
        split_d = dim > _SPLIT_THRESHOLD
        d_chunk = dim // 2 if split_d else dim
        d_splits = 2 if split_d else 1
        scale = ctx.scale
        qk_scale = scale * _LOG2_E
        lse_s = lse.shape[-1]

        output_bhsd = output.transpose(1, 2)
        do_bhsd = _kernel_layout(grad_output.transpose(1, 2))
        span = ctx.max_seqlen if is_varlen else seq
        z_dim = (cu_seqlens.numel() - 1) if is_varlen else batch

        alloc = torch.zeros if is_varlen else torch.empty
        grad_query = alloc(query.shape, dtype=query.dtype, device=query.device) if needs_q else None
        grad_key: torch.Tensor | None = None
        grad_value: torch.Tensor | None = None

        if seq == 0 or span == 0 or z_dim == 0:
            if needs_k:
                grad_key = torch.zeros(key.shape, dtype=key.dtype, device=key.device)
            if needs_v:
                grad_value = torch.zeros(value.shape, dtype=value.dtype, device=value.device)
            return grad_query, grad_key, grad_value, None, None, None, None

        delta: torch.Tensor | None = None
        if needs_q or needs_k or not split_d:
            delta = torch.empty_like(lse)
            _bwd_preprocess_delta_kernel[(triton.cdiv(seq, _DELTA_BLOCK_M), heads, batch)](
                output_bhsd, do_bhsd, delta, seq, lse_s,
                *_aligned_strides(output_bhsd), *_aligned_strides(do_bhsd),
                D_CHUNK=d_chunk, SPLIT_D=split_d, BLOCK_M=_DELTA_BLOCK_M,
                num_warps=8 if split_d else 4,
            )  # fmt: skip

        tiles = launch_configs(query.device, dim)
        q_strides = _aligned_strides(query)
        k_strides = _aligned_strides(key)
        v_strides = _aligned_strides(value)
        do_strides = _aligned_strides(do_bhsd)

        if needs_k or needs_v:
            if split_d:
                if needs_k:
                    dk_cfg = tiles.bwd_dkdv
                    n_kv_blocks = triton.cdiv(span, dk_cfg.block_n)
                    kv_ctas = n_kv_blocks * kv_heads * d_splits * z_dim
                    partial_bytes = batch * heads * seq * dim * key.element_size()
                    split_gqa = (
                        gqa_group > 1 and kv_ctas < _GQA_SPLIT_CTA_FLOOR and partial_bytes <= _GQA_SPLIT_MAX_BYTES
                    )
                    if split_gqa:
                        dk_buf = alloc((batch, heads, seq, dim), dtype=key.dtype, device=key.device)
                        g_count, grid_h = 1, heads
                    else:
                        dk_buf = alloc(key.shape, dtype=key.dtype, device=key.device)
                        g_count, grid_h = gqa_group, kv_heads
                    _split_head_bwd_dk_kernel[(n_kv_blocks, grid_h * d_splits, z_dim)](
                        query, key, value, do_bhsd, lse, delta, dk_buf, cu_seqlens,
                        seq, lse_s, ctx.window_size, g_count, scale, qk_scale,
                        *q_strides, *k_strides, *v_strides, *do_strides,
                        *_aligned_strides(dk_buf),
                        GQA_GROUP=gqa_group, D_CHUNK=d_chunk,
                        HAS_WINDOW=has_window, IS_VARLEN=is_varlen,
                        BLOCK_M=dk_cfg.block_m, BLOCK_N=dk_cfg.block_n,
                        num_warps=dk_cfg.warps, num_stages=dk_cfg.stages,
                    )  # fmt: skip
                    if split_gqa:
                        grad_key = (
                            dk_buf.view(batch, kv_heads, gqa_group, seq, dim)
                            .sum(dim=2, dtype=torch.float32)
                            .to(key.dtype)
                        )
                        del dk_buf
                    else:
                        grad_key = dk_buf
                if needs_v:
                    dv_cfg = tiles.bwd_dv or tiles.bwd_dkdv
                    n_kv_blocks = triton.cdiv(span, dv_cfg.block_n)
                    kv_ctas = n_kv_blocks * kv_heads * d_splits * z_dim
                    partial_bytes = batch * heads * seq * dim * value.element_size()
                    split_gqa = (
                        gqa_group > 1 and kv_ctas < _GQA_SPLIT_CTA_FLOOR and partial_bytes <= _GQA_SPLIT_MAX_BYTES
                    )
                    if split_gqa:
                        dv_buf = alloc((batch, heads, seq, dim), dtype=value.dtype, device=value.device)
                        g_count, grid_h = 1, heads
                    else:
                        dv_buf = alloc(value.shape, dtype=value.dtype, device=value.device)
                        g_count, grid_h = gqa_group, kv_heads
                    _split_head_bwd_dv_kernel[(n_kv_blocks, grid_h * d_splits, z_dim)](
                        query, key, do_bhsd, lse, dv_buf, cu_seqlens,
                        seq, lse_s, ctx.window_size, g_count, qk_scale,
                        *q_strides, *k_strides, *do_strides,
                        *_aligned_strides(dv_buf),
                        GQA_GROUP=gqa_group, D_CHUNK=d_chunk,
                        HAS_WINDOW=has_window, IS_VARLEN=is_varlen,
                        BLOCK_M=dv_cfg.block_m, BLOCK_N=dv_cfg.block_n,
                        num_warps=dv_cfg.warps, num_stages=dv_cfg.stages,
                    )  # fmt: skip
                    if split_gqa:
                        grad_value = (
                            dv_buf.view(batch, kv_heads, gqa_group, seq, dim)
                            .sum(dim=2, dtype=torch.float32)
                            .to(value.dtype)
                        )
                        del dv_buf
                    else:
                        grad_value = dv_buf
            else:
                dkdv_cfg = tiles.bwd_dkdv
                n_kv_blocks = triton.cdiv(span, dkdv_cfg.block_n)
                kv_ctas = n_kv_blocks * kv_heads * z_dim
                partial_bytes = 2 * batch * heads * seq * dim * key.element_size()
                split_gqa = gqa_group > 1 and kv_ctas < _GQA_SPLIT_CTA_FLOOR and partial_bytes <= _GQA_SPLIT_MAX_BYTES
                if split_gqa:
                    dk_buf = alloc((batch, heads, seq, dim), dtype=key.dtype, device=key.device)
                    dv_buf = alloc((batch, heads, seq, dim), dtype=value.dtype, device=value.device)
                    g_count, grid_h = 1, heads
                else:
                    dk_buf = alloc(key.shape, dtype=key.dtype, device=key.device)
                    dv_buf = alloc(value.shape, dtype=value.dtype, device=value.device)
                    g_count, grid_h = gqa_group, kv_heads
                _split_head_bwd_dkdv_kernel[(n_kv_blocks, grid_h, z_dim)](
                    query, key, value, do_bhsd, lse, delta, dk_buf, dv_buf, cu_seqlens,
                    seq, lse_s, ctx.window_size, g_count, scale, qk_scale,
                    *q_strides, *k_strides, *v_strides, *do_strides,
                    *_aligned_strides(dk_buf), *_aligned_strides(dv_buf),
                    GQA_GROUP=gqa_group, D_CHUNK=d_chunk,
                    HAS_WINDOW=has_window, IS_VARLEN=is_varlen,
                    BLOCK_M=dkdv_cfg.block_m, BLOCK_N=dkdv_cfg.block_n,
                    num_warps=dkdv_cfg.warps, num_stages=dkdv_cfg.stages,
                )  # fmt: skip
                if split_gqa:
                    if needs_k:
                        grad_key = (
                            dk_buf.view(batch, kv_heads, gqa_group, seq, dim)
                            .sum(dim=2, dtype=torch.float32)
                            .to(key.dtype)
                        )
                    if needs_v:
                        grad_value = (
                            dv_buf.view(batch, kv_heads, gqa_group, seq, dim)
                            .sum(dim=2, dtype=torch.float32)
                            .to(value.dtype)
                        )
                else:
                    grad_key = dk_buf if needs_k else None
                    grad_value = dv_buf if needs_v else None

        if needs_q:
            dq_cfg = tiles.bwd_dq
            _split_head_bwd_dq_kernel[(triton.cdiv(span, dq_cfg.block_m), heads * d_splits, z_dim)](
                query, key, value, do_bhsd, lse, delta, grad_query, cu_seqlens,
                seq, lse_s, ctx.window_size, scale, qk_scale,
                *q_strides, *k_strides, *v_strides, *do_strides, *_aligned_strides(grad_query),
                GQA_GROUP=gqa_group, D_CHUNK=d_chunk, SPLIT_D=split_d,
                HAS_WINDOW=has_window, IS_VARLEN=is_varlen,
                BLOCK_M=dq_cfg.block_m, BLOCK_N=dq_cfg.block_n,
                num_warps=dq_cfg.warps, num_stages=dq_cfg.stages,
            )  # fmt: skip

        return grad_query, grad_key, grad_value, None, None, None, None


def split_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float,
    window_size: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    max_seqlen: int | None = None,
) -> torch.Tensor:
    """Causal or sliding-window FlashAttention for ``query`` ``[B, H_q, S, D]`` and ``key``/``value``
    ``[B, H_kv, S, D]``, returning ``[B, S, H_q, D]``. With ``cu_seqlens`` (int32 offsets into the flattened ``B * S``
    tokens, each document staying within one batch row) and ``max_seqlen``, attends causally within each document.
    Atomic-free and deterministic in both directions. Raises ``ValueError`` when :func:`split_head_unsupported` gives
    a reason."""
    _require_inputs(query, key, value, window_size, cu_seqlens, max_seqlen)
    return _SplitHeadAttention.apply(
        query,
        key,
        value,
        float(scale),
        0 if window_size is None else int(window_size),
        cu_seqlens,
        0 if max_seqlen is None else int(max_seqlen),
    )


def warm_split_head_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    window_size: int | None = None,
) -> None:
    """Compile dense and varlen forward + backward binaries for this head layout so no rank compiles mid-run.
    Rank-local; the caller fences it."""
    reason = split_head_unsupported(dtype, device, head_dim, heads, kv_heads)
    if reason is not None:
        raise ValueError(reason)
    has_window = window_size is not None and window_size > 0
    gqa_group = heads // kv_heads
    length = 128 if not has_window else max(128, min(window_size + 32, 256))
    cu_seqlens = torch.tensor([0, length // 2, length], dtype=torch.int32, device=device)
    for is_varlen in (False, True):
        _compiled_variants.add(variant_key(dtype, device, head_dim, gqa_group, has_window, is_varlen))
        q = torch.zeros((1, heads, length, head_dim), dtype=dtype, device=device, requires_grad=True)
        k = torch.zeros((1, kv_heads, length, head_dim), dtype=dtype, device=device, requires_grad=True)
        v = torch.zeros((1, kv_heads, length, head_dim), dtype=dtype, device=device, requires_grad=True)
        out = split_head_attention(
            q,
            k,
            v,
            scale=head_dim**-0.5,
            window_size=window_size,
            cu_seqlens=cu_seqlens if is_varlen else None,
            max_seqlen=length - length // 2 if is_varlen else None,
        )
        out.backward(torch.zeros_like(out))
    torch.cuda.synchronize(device)
