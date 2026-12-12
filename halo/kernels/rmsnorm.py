"""Blackwell SM100+ RMSNorm and fused multi-consumer / residual-add RMSNorm kernels (Gemma casting mode).

Routes Gemma-4's ``N = 2816`` weighted norms and fused residual/triple-consumer norms through wave-scaled Triton
kernels with cached ``CompiledKernel.run`` launches; other large Blackwell norms use ``quack.rmsnorm``, and small
shapes, weightless norms, and non-Blackwell devices fall back to ``torch.nn.functional.rms_norm``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu

_QUACK_SUPPORTED_ACT_DTYPES = frozenset({torch.bfloat16, torch.float16})
_QUACK_SUPPORTED_WEIGHT_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})

# Tuned on B300 (148 SMs): PyTorch's GammaBetaBackward launches 88 CTAs (0.30 waves), whereas quack's persistent
# 148-CTA backward has ~90 us fixed launch overhead. Below these floors F.rms_norm is faster (zero 1k*1 regression).
_QUACK_MIN_NUMEL = 24_000_000
_QUACK_SMALL_HEAD_MIN_ROWS = 32_768
_QUACK_SMALL_HEAD_MIN_NUMEL = 8_000_000

# Tuned on B300 (148 SMs) for Gemma 4 hidden width N = 2816:
# Direct CompiledKernel.run Triton beats F.rms_norm and quack from rows >= 8192 (1.3x-1.5x GPU, ~2x lower CPU
# launch overhead; triple-consumer norm+skip fuses 3 norms + 3 residual adds into one pass). Below 8192 rows,
# F.rms_norm avoids Python autograd.Function overhead and preserves exact bf16 router-tie parity at 1k..4k.
_FAST_2816_WIDTH = 2816
_FAST_2816_MIN_ROWS = 8192
_FAST_2816_FWD_WAVES = 6
_FAST_2816_FWD_STAGES = 3
_FAST_2816_TRIPLE_FWD_WAVES = 8
_FAST_2816_TRIPLE_FWD_STAGES = 3
_FAST_2816_BWD_WAVES = 4
_FAST_2816_BWD_STAGES = 3
_FAST_2816_TRIPLE_BWD_WAVES = 2
_FAST_2816_TRIPLE_BWD_STAGES = 3
_FAST_2816_SUM_BLOCK_P = 64
_FAST_2816_SUM_BLOCK_C = 32
_FAST_2816_SUM_BLOCKS = triton.cdiv(_FAST_2816_WIDTH, _FAST_2816_SUM_BLOCK_C)
_FAST_2816_TRIPLE_SUM_BLOCK_C = 64
_FAST_2816_TRIPLE_SUM_BLOCKS = 3 * triton.cdiv(_FAST_2816_WIDTH, _FAST_2816_TRIPLE_SUM_BLOCK_C)


def quack_rms_norm_enabled() -> bool:
    """Whether Blackwell ``quack.rmsnorm`` dispatch is enabled (``HALO_QUACK_RMSNORM``, default on)."""
    return env_flag("HALO_QUACK_RMSNORM", True)


def blackwell_triton_rms_norm_enabled() -> bool:
    """Whether Blackwell high-occupancy Triton RMSNorm / fused residual-add RMSNorm is enabled
    (``HALO_BLACKWELL_TRITON_RMSNORM``, default on)."""
    return env_flag("HALO_BLACKWELL_TRITON_RMSNORM", True)


@functools.lru_cache(maxsize=1)
def _is_blackwell_cuda() -> bool:
    return is_blackwell_gpu()


@functools.lru_cache(maxsize=1)
def _load_quack_rmsnorm() -> Callable | None:
    try:
        from quack.rmsnorm import rmsnorm  # noqa: PLC0415 - optional Blackwell dependency
    except ImportError:
        return None
    return rmsnorm


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# ---------------------------------------------------------------------------
# High-occupancy SM100+ Triton kernels for N = 2816 = 2048 + 512 + 256
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["rows", "eps"], do_not_specialize_on_alignment=["w_ptr"])
def _rmsnorm_fwd_2816_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    rows,
    eps,
    res_ptr,
    b_ptr,
    sum_ptr,
    ADD_RESIDUAL: tl.constexpr,
    PRE_ADD: tl.constexpr,
    PERSISTENT: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    c0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 2048), 8), 8)
    c1 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 512), 8), 8) + 2048
    c2 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 256), 8), 8) + 2560

    if PERSISTENT:
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        w0 = tl.load(w_ptr + c0).to(tl.float32)
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2).to(tl.float32)
        for row in tl.range(pid, rows, n_progs, num_stages=NUM_STAGES):
            base = row * 2816
            x0 = tl.load(x_ptr + base + c0, eviction_policy="evict_first")
            x1 = tl.load(x_ptr + base + c1, eviction_policy="evict_first")
            x2 = tl.load(x_ptr + base + c2, eviction_policy="evict_first")
            if PRE_ADD:
                b0 = tl.load(b_ptr + base + c0, eviction_policy="evict_first")
                b1 = tl.load(b_ptr + base + c1, eviction_policy="evict_first")
                b2 = tl.load(b_ptr + base + c2, eviction_policy="evict_first")
                x0 = x0 + b0
                x1 = x1 + b1
                x2 = x2 + b2
                tl.store(sum_ptr + base + c0, x0, eviction_policy="evict_first")
                tl.store(sum_ptr + base + c1, x1, eviction_policy="evict_first")
                tl.store(sum_ptr + base + c2, x2, eviction_policy="evict_first")

            x0f = x0.to(tl.float32)
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            ss = tl.sum(x0f * x0f, axis=0) + tl.sum(x1f * x1f, axis=0) + tl.sum(x2f * x2f, axis=0)
            inv_rms = tl.rsqrt((ss * (1.0 / 2816.0) + eps).to(tl.float32))

            y0 = (x0f * inv_rms * w0).to(y_ptr.dtype.element_ty)
            y1 = (x1f * inv_rms * w1).to(y_ptr.dtype.element_ty)
            y2 = (x2f * inv_rms * w2).to(y_ptr.dtype.element_ty)

            if ADD_RESIDUAL:
                r0 = tl.load(res_ptr + base + c0, eviction_policy="evict_first")
                r1 = tl.load(res_ptr + base + c1, eviction_policy="evict_first")
                r2 = tl.load(res_ptr + base + c2, eviction_policy="evict_first")
                y0 = r0 + y0
                y1 = r1 + y1
                y2 = r2 + y2

            tl.store(y_ptr + base + c0, y0, eviction_policy="evict_first")
            tl.store(y_ptr + base + c1, y1, eviction_policy="evict_first")
            tl.store(y_ptr + base + c2, y2, eviction_policy="evict_first")
            tl.store(rstd_ptr + row, inv_rms)
    else:
        row = tl.program_id(0).to(tl.int64)
        base = row * 2816
        x0 = tl.load(x_ptr + base + c0, eviction_policy="evict_first")
        x1 = tl.load(x_ptr + base + c1, eviction_policy="evict_first")
        x2 = tl.load(x_ptr + base + c2, eviction_policy="evict_first")
        if PRE_ADD:
            b0 = tl.load(b_ptr + base + c0, eviction_policy="evict_first")
            b1 = tl.load(b_ptr + base + c1, eviction_policy="evict_first")
            b2 = tl.load(b_ptr + base + c2, eviction_policy="evict_first")
            x0 = x0 + b0
            x1 = x1 + b1
            x2 = x2 + b2
            tl.store(sum_ptr + base + c0, x0, eviction_policy="evict_first")
            tl.store(sum_ptr + base + c1, x1, eviction_policy="evict_first")
            tl.store(sum_ptr + base + c2, x2, eviction_policy="evict_first")

        x0f = x0.to(tl.float32)
        x1f = x1.to(tl.float32)
        x2f = x2.to(tl.float32)
        ss = tl.sum(x0f * x0f, axis=0) + tl.sum(x1f * x1f, axis=0) + tl.sum(x2f * x2f, axis=0)
        inv_rms = tl.rsqrt((ss * (1.0 / 2816.0) + eps).to(tl.float32))

        w0 = tl.load(w_ptr + c0).to(tl.float32)
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2).to(tl.float32)

        y0 = (x0f * inv_rms * w0).to(y_ptr.dtype.element_ty)
        y1 = (x1f * inv_rms * w1).to(y_ptr.dtype.element_ty)
        y2 = (x2f * inv_rms * w2).to(y_ptr.dtype.element_ty)

        if ADD_RESIDUAL:
            r0 = tl.load(res_ptr + base + c0, eviction_policy="evict_first")
            r1 = tl.load(res_ptr + base + c1, eviction_policy="evict_first")
            r2 = tl.load(res_ptr + base + c2, eviction_policy="evict_first")
            y0 = r0 + y0
            y1 = r1 + y1
            y2 = r2 + y2

        tl.store(y_ptr + base + c0, y0, eviction_policy="evict_first")
        tl.store(y_ptr + base + c1, y1, eviction_policy="evict_first")
        tl.store(y_ptr + base + c2, y2, eviction_policy="evict_first")
        tl.store(rstd_ptr + row, inv_rms)


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["w_ptr"])
def _rmsnorm_bwd_2816_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    rstd_ptr,
    dx_ptr,
    part_ptr,
    rows,
    WEIGHT_GRAD: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    c0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 2048), 8), 8)
    c1 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 512), 8), 8) + 2048
    c2 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 256), 8), 8) + 2560

    w0 = tl.load(w_ptr + c0).to(tl.float32)
    w1 = tl.load(w_ptr + c1).to(tl.float32)
    w2 = tl.load(w_ptr + c2).to(tl.float32)

    if WEIGHT_GRAD:
        acc0 = tl.zeros([2048], dtype=tl.float32)
        acc1 = tl.zeros([512], dtype=tl.float32)
        acc2 = tl.zeros([256], dtype=tl.float32)

    for row in tl.range(pid, rows, n_progs, num_stages=NUM_STAGES):
        base = row * 2816
        inv_rms = tl.load(rstd_ptr + row)
        x0 = tl.load(x_ptr + base + c0, eviction_policy="evict_first").to(tl.float32) * inv_rms
        x1 = tl.load(x_ptr + base + c1, eviction_policy="evict_first").to(tl.float32) * inv_rms
        x2 = tl.load(x_ptr + base + c2, eviction_policy="evict_first").to(tl.float32) * inv_rms

        dy0 = tl.load(dy_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        dy1 = tl.load(dy_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        dy2 = tl.load(dy_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)

        if WEIGHT_GRAD:
            acc0 += dy0 * x0
            acc1 += dy1 * x1
            acc2 += dy2 * x2

        g0 = dy0 * w0
        g1 = dy1 * w1
        g2 = dy2 * w2
        mean = (tl.sum(g0 * x0, axis=0) + tl.sum(g1 * x1, axis=0) + tl.sum(g2 * x2, axis=0)) * (1.0 / 2816.0)

        tl.store(
            dx_ptr + base + c0,
            ((g0 - x0 * mean) * inv_rms).to(dx_ptr.dtype.element_ty),
            eviction_policy="evict_first",
        )
        tl.store(
            dx_ptr + base + c1,
            ((g1 - x1 * mean) * inv_rms).to(dx_ptr.dtype.element_ty),
            eviction_policy="evict_first",
        )
        tl.store(
            dx_ptr + base + c2,
            ((g2 - x2 * mean) * inv_rms).to(dx_ptr.dtype.element_ty),
            eviction_policy="evict_first",
        )

    if WEIGHT_GRAD:
        pbase = pid * 2816
        tl.store(part_ptr + pbase + c0, acc0)
        tl.store(part_ptr + pbase + c1, acc1)
        tl.store(part_ptr + pbase + c2, acc2)


@triton.jit(
    do_not_specialize=["rows", "eps", "w1_post_scale"],
    do_not_specialize_on_alignment=["w1_ptr", "w2_ptr", "w3_ptr"],
)
def _triple_rmsnorm_fwd_2816_kernel(
    x_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    rstd_ptr,
    rows,
    eps,
    w1_post_scale,
    W1_POST_ROUND: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    c0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 2048), 8), 8)
    c1 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 512), 8), 8) + 2048
    c2 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 256), 8), 8) + 2560

    # Hoist all three weights once per CTA in native dtype to eliminate L1 weight-reload saturation without register spill.
    w10, w11, w12 = tl.load(w1_ptr + c0), tl.load(w1_ptr + c1), tl.load(w1_ptr + c2)
    w20, w21, w22 = tl.load(w2_ptr + c0), tl.load(w2_ptr + c1), tl.load(w2_ptr + c2)
    w30, w31, w32 = tl.load(w3_ptr + c0), tl.load(w3_ptr + c1), tl.load(w3_ptr + c2)
    out_ty = y1_ptr.dtype.element_ty

    for row in tl.range(pid, rows, n_progs, num_stages=NUM_STAGES):
        base = row * 2816
        x0f = tl.load(x_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        x1f = tl.load(x_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        x2f = tl.load(x_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
        ss = tl.sum(x0f * x0f, axis=0) + tl.sum(x1f * x1f, axis=0) + tl.sum(x2f * x2f, axis=0)
        inv_rms = tl.rsqrt((ss * (1.0 / 2816.0) + eps).to(tl.float32))
        tl.store(rstd_ptr + row, inv_rms)

        x0n = x0f * inv_rms
        x1n = x1f * inv_rms
        x2n = x2f * inv_rms

        if W1_POST_ROUND:
            # Match eager ``F.rms_norm(x, None) * w1 * w1_post_scale`` bf16 rounding for Gemma-4's router input.
            y10 = (
                (x0n.to(out_ty, fp_downcast_rounding="rtne").to(tl.float32) * w10.to(tl.float32))
                .to(out_ty, fp_downcast_rounding="rtne")
                .to(tl.float32)
                * w1_post_scale
            ).to(out_ty, fp_downcast_rounding="rtne")
            y11 = (
                (x1n.to(out_ty, fp_downcast_rounding="rtne").to(tl.float32) * w11.to(tl.float32))
                .to(out_ty, fp_downcast_rounding="rtne")
                .to(tl.float32)
                * w1_post_scale
            ).to(out_ty, fp_downcast_rounding="rtne")
            y12 = (
                (x2n.to(out_ty, fp_downcast_rounding="rtne").to(tl.float32) * w12.to(tl.float32))
                .to(out_ty, fp_downcast_rounding="rtne")
                .to(tl.float32)
                * w1_post_scale
            ).to(out_ty, fp_downcast_rounding="rtne")
            tl.store(y1_ptr + base + c0, y10, eviction_policy="evict_first")
            tl.store(y1_ptr + base + c1, y11, eviction_policy="evict_first")
            tl.store(y1_ptr + base + c2, y12, eviction_policy="evict_first")
        else:
            tl.store(y1_ptr + base + c0, (x0n * w10.to(tl.float32)).to(out_ty), eviction_policy="evict_first")
            tl.store(y1_ptr + base + c1, (x1n * w11.to(tl.float32)).to(out_ty), eviction_policy="evict_first")
            tl.store(y1_ptr + base + c2, (x2n * w12.to(tl.float32)).to(out_ty), eviction_policy="evict_first")

        tl.store(y2_ptr + base + c0, (x0n * w20.to(tl.float32)).to(out_ty), eviction_policy="evict_first")
        tl.store(y2_ptr + base + c1, (x1n * w21.to(tl.float32)).to(out_ty), eviction_policy="evict_first")
        tl.store(y2_ptr + base + c2, (x2n * w22.to(tl.float32)).to(out_ty), eviction_policy="evict_first")

        tl.store(y3_ptr + base + c0, (x0n * w30.to(tl.float32)).to(out_ty), eviction_policy="evict_first")
        tl.store(y3_ptr + base + c1, (x1n * w31.to(tl.float32)).to(out_ty), eviction_policy="evict_first")
        tl.store(y3_ptr + base + c2, (x2n * w32.to(tl.float32)).to(out_ty), eviction_policy="evict_first")


@triton.jit(
    do_not_specialize=["rows", "w1_post_scale"],
    do_not_specialize_on_alignment=["w1_ptr", "w2_ptr", "w3_ptr"],
)
def _triple_rmsnorm_bwd_2816_kernel(
    x_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    dskip_ptr,
    rstd_ptr,
    dx_ptr,
    part_ptr,
    rows,
    w1_post_scale,
    HAS_SKIP: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    c0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 2048), 8), 8)
    c1 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 512), 8), 8) + 2048
    c2 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 256), 8), 8) + 2560

    # Keep all three weights hoisted in native dtype across the persistent row loop (1.5x-1.7x faster at 3 stages).
    w10, w11, w12 = tl.load(w1_ptr + c0), tl.load(w1_ptr + c1), tl.load(w1_ptr + c2)
    w20, w21, w22 = tl.load(w2_ptr + c0), tl.load(w2_ptr + c1), tl.load(w2_ptr + c2)
    w30, w31, w32 = tl.load(w3_ptr + c0), tl.load(w3_ptr + c1), tl.load(w3_ptr + c2)

    if WEIGHT_GRAD:
        a10 = tl.zeros([2048], dtype=tl.float32)
        a11 = tl.zeros([512], dtype=tl.float32)
        a12 = tl.zeros([256], dtype=tl.float32)
        a20 = tl.zeros([2048], dtype=tl.float32)
        a21 = tl.zeros([512], dtype=tl.float32)
        a22 = tl.zeros([256], dtype=tl.float32)
        a30 = tl.zeros([2048], dtype=tl.float32)
        a31 = tl.zeros([512], dtype=tl.float32)
        a32 = tl.zeros([256], dtype=tl.float32)

    for row in tl.range(pid, rows, n_progs, num_stages=NUM_STAGES):
        base = row * 2816
        inv_rms = tl.load(rstd_ptr + row)
        x0 = tl.load(x_ptr + base + c0, eviction_policy="evict_first").to(tl.float32) * inv_rms
        x1 = tl.load(x_ptr + base + c1, eviction_policy="evict_first").to(tl.float32) * inv_rms
        x2 = tl.load(x_ptr + base + c2, eviction_policy="evict_first").to(tl.float32) * inv_rms

        d0 = tl.load(dy1_ptr + base + c0, eviction_policy="evict_first").to(tl.float32) * w1_post_scale
        d1 = tl.load(dy1_ptr + base + c1, eviction_policy="evict_first").to(tl.float32) * w1_post_scale
        d2 = tl.load(dy1_ptr + base + c2, eviction_policy="evict_first").to(tl.float32) * w1_post_scale
        if WEIGHT_GRAD:
            a10 += d0 * x0
            a11 += d1 * x1
            a12 += d2 * x2
        g0 = d0 * w10.to(tl.float32)
        g1 = d1 * w11.to(tl.float32)
        g2 = d2 * w12.to(tl.float32)

        d0 = tl.load(dy2_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        d1 = tl.load(dy2_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        d2 = tl.load(dy2_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
        if WEIGHT_GRAD:
            a20 += d0 * x0
            a21 += d1 * x1
            a22 += d2 * x2
        g0 += d0 * w20.to(tl.float32)
        g1 += d1 * w21.to(tl.float32)
        g2 += d2 * w22.to(tl.float32)

        d0 = tl.load(dy3_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
        d1 = tl.load(dy3_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
        d2 = tl.load(dy3_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
        if WEIGHT_GRAD:
            a30 += d0 * x0
            a31 += d1 * x1
            a32 += d2 * x2
        g0 += d0 * w30.to(tl.float32)
        g1 += d1 * w31.to(tl.float32)
        g2 += d2 * w32.to(tl.float32)

        # Linearity of RMSNorm backward: sum_k (g_k - x_n * mean(g_k * x_n)) = g_sum - x_n * mean(g_sum * x_n).
        mean = (tl.sum(g0 * x0, axis=0) + tl.sum(g1 * x1, axis=0) + tl.sum(g2 * x2, axis=0)) * (1.0 / 2816.0)
        dx0 = (g0 - x0 * mean) * inv_rms
        dx1 = (g1 - x1 * mean) * inv_rms
        dx2 = (g2 - x2 * mean) * inv_rms
        if HAS_SKIP:
            dx0 += tl.load(dskip_ptr + base + c0, eviction_policy="evict_first").to(tl.float32)
            dx1 += tl.load(dskip_ptr + base + c1, eviction_policy="evict_first").to(tl.float32)
            dx2 += tl.load(dskip_ptr + base + c2, eviction_policy="evict_first").to(tl.float32)
        out_ty = dx_ptr.dtype.element_ty
        tl.store(dx_ptr + base + c0, dx0.to(out_ty), eviction_policy="evict_first")
        tl.store(dx_ptr + base + c1, dx1.to(out_ty), eviction_policy="evict_first")
        tl.store(dx_ptr + base + c2, dx2.to(out_ty), eviction_policy="evict_first")

    if WEIGHT_GRAD:
        stride_w = n_progs * 2816
        pbase = pid * 2816
        tl.store(part_ptr + pbase + c0, a10)
        tl.store(part_ptr + pbase + c1, a11)
        tl.store(part_ptr + pbase + c2, a12)
        tl.store(part_ptr + stride_w + pbase + c0, a20)
        tl.store(part_ptr + stride_w + pbase + c1, a21)
        tl.store(part_ptr + stride_w + pbase + c2, a22)
        tl.store(part_ptr + 2 * stride_w + pbase + c0, a30)
        tl.store(part_ptr + 2 * stride_w + pbase + c1, a31)
        tl.store(part_ptr + 2 * stride_w + pbase + c2, a32)


@triton.jit(do_not_specialize=["programs"])
def _dw_sum_2816_kernel(
    partials,
    grad_weight,
    programs,
    N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    col = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = col < N
    acc = tl.zeros([BLOCK_P, BLOCK_C], dtype=tl.float32)
    for first in range(0, programs, BLOCK_P):
        part = first + tl.arange(0, BLOCK_P)
        mask = (part < programs)[:, None] & cmask[None, :]
        acc += tl.load(partials + part.to(tl.int64)[:, None] * N + col[None, :], mask=mask, other=0.0)
    tl.store(grad_weight + col, tl.sum(acc, axis=0).to(grad_weight.dtype.element_ty), mask=cmask)


@triton.jit(do_not_specialize=["programs"])
def _dw_sum_triple_2816_kernel(
    partials,
    grad_w1,
    grad_w2,
    grad_w3,
    programs,
    N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    blocks_per_w = N // BLOCK_C
    pid = tl.program_id(0)
    w_idx = pid // blocks_per_w
    c_block = pid % blocks_per_w
    col = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = col < N
    base_w = w_idx.to(tl.int64) * programs.to(tl.int64) * N
    acc = tl.zeros([BLOCK_P, BLOCK_C], dtype=tl.float32)
    for first in range(0, programs, BLOCK_P):
        part = first + tl.arange(0, BLOCK_P)
        mask = (part < programs)[:, None] & cmask[None, :]
        acc += tl.load(partials + base_w + part.to(tl.int64)[:, None] * N + col[None, :], mask=mask, other=0.0)
    out = tl.sum(acc, axis=0)
    if w_idx == 0:
        tl.store(grad_w1 + col, out.to(grad_w1.dtype.element_ty), mask=cmask)
    elif w_idx == 1:
        tl.store(grad_w2 + col, out.to(grad_w2.dtype.element_ty), mask=cmask)
    else:
        tl.store(grad_w3 + col, out.to(grad_w3.dtype.element_ty), mask=cmask)


# Cached compiled-kernel tuples ``(run, function, packed_metadata)`` keyed by ``(device_index, act_dtype, weight_dtype)``
# so hot launches bypass Triton's Python JIT dispatcher (~2x lower CPU launch overhead per norm).
_compiled_2816_cache: dict[tuple[int, torch.dtype, torch.dtype], dict[str, tuple]] = {}
# Stream-local reusable partials scratchpads keyed by ``(device_index, cuda_stream_ptr)``: different streams never
# alias, and launches on the same stream execute FIFO, avoiding 241x 6.7 MB allocations per step.
_partials_2816_cache: dict[tuple[int, int], torch.Tensor] = {}


def _stream_partials_2816(device: torch.device, idx: int, stream_ptr: int, progs: int) -> torch.Tensor:
    key = (idx, stream_ptr)
    buf = _partials_2816_cache.get(key)
    if buf is None or buf.shape[0] < progs:
        buf = torch.empty(progs, _FAST_2816_WIDTH, device=device, dtype=torch.float32)
        _partials_2816_cache[key] = buf
    return buf


def _pack_compiled(ck) -> tuple | None:
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        return (ck.run, ck.function, ck.packed_metadata)
    return None


def _get_or_compile_2816(
    device: torch.device, act_dtype: torch.dtype, weight_dtype: torch.dtype
) -> dict[str, tuple]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, act_dtype, weight_dtype)
    entry = _compiled_2816_cache.get(key)
    if entry is not None:
        return entry

    # Compile all binaries once on small 16-row dummy buffers (all row counts share one binary via do_not_specialize).
    rows = 16
    x = torch.zeros(rows, _FAST_2816_WIDTH, device=device, dtype=act_dtype)
    w = torch.ones(_FAST_2816_WIDTH, device=device, dtype=weight_dtype)
    y = torch.empty_like(x)
    s = torch.empty_like(x)
    rstd = torch.ones(rows, device=device, dtype=torch.float32)
    dx = torch.empty_like(x)
    part = torch.empty(rows, _FAST_2816_WIDTH, device=device, dtype=torch.float32)
    part3 = torch.empty(3 * rows, _FAST_2816_WIDTH, device=device, dtype=torch.float32)
    dw = torch.empty_like(w)

    ck_fwd = _rmsnorm_fwd_2816_kernel[(rows,)](
        x,
        w,
        y,
        rstd,
        rows,
        1e-6,
        x,
        x,
        x,
        ADD_RESIDUAL=False,
        PRE_ADD=False,
        PERSISTENT=True,
        NUM_STAGES=_FAST_2816_FWD_STAGES,
        num_warps=4,
    )
    ck_fwd_res = _rmsnorm_fwd_2816_kernel[(rows,)](
        x,
        w,
        y,
        rstd,
        rows,
        1e-6,
        x,
        x,
        x,
        ADD_RESIDUAL=True,
        PRE_ADD=False,
        PERSISTENT=False,
        NUM_STAGES=1,
        num_warps=4,
    )
    ck_fwd_pre = _rmsnorm_fwd_2816_kernel[(rows,)](
        x,
        w,
        y,
        rstd,
        rows,
        1e-6,
        x,
        x,
        s,
        ADD_RESIDUAL=False,
        PRE_ADD=True,
        PERSISTENT=False,
        NUM_STAGES=1,
        num_warps=4,
    )
    ck_bwd_wg = _rmsnorm_bwd_2816_kernel[(rows,)](
        x, w, x, rstd, dx, part, rows, WEIGHT_GRAD=True, NUM_STAGES=_FAST_2816_BWD_STAGES, num_warps=4
    )
    ck_bwd_nowg = _rmsnorm_bwd_2816_kernel[(rows,)](
        x, w, x, rstd, dx, part, rows, WEIGHT_GRAD=False, NUM_STAGES=_FAST_2816_BWD_STAGES, num_warps=4
    )
    ck_sum = _dw_sum_2816_kernel[(_FAST_2816_SUM_BLOCKS,)](
        part,
        dw,
        rows,
        N=_FAST_2816_WIDTH,
        BLOCK_P=_FAST_2816_SUM_BLOCK_P,
        BLOCK_C=_FAST_2816_SUM_BLOCK_C,
        num_warps=8,
    )
    ck_t_fwd = _triple_rmsnorm_fwd_2816_kernel[(rows,)](
        x,
        w,
        w,
        w,
        y,
        y,
        y,
        rstd,
        rows,
        1e-6,
        1.0,
        W1_POST_ROUND=False,
        NUM_STAGES=_FAST_2816_TRIPLE_FWD_STAGES,
        num_warps=4,
    )
    ck_t_fwd_round = _triple_rmsnorm_fwd_2816_kernel[(rows,)](
        x,
        w,
        w,
        w,
        y,
        y,
        y,
        rstd,
        rows,
        1e-6,
        1.0,
        W1_POST_ROUND=True,
        NUM_STAGES=_FAST_2816_TRIPLE_FWD_STAGES,
        num_warps=4,
    )
    ck_t_bwd_swg = _triple_rmsnorm_bwd_2816_kernel[(rows,)](
        x,
        w,
        w,
        w,
        x,
        x,
        x,
        x,
        rstd,
        dx,
        part3,
        rows,
        1.0,
        HAS_SKIP=True,
        WEIGHT_GRAD=True,
        NUM_STAGES=_FAST_2816_TRIPLE_BWD_STAGES,
        num_warps=4,
    )
    ck_t_bwd_nswg = _triple_rmsnorm_bwd_2816_kernel[(rows,)](
        x,
        w,
        w,
        w,
        x,
        x,
        x,
        x,
        rstd,
        dx,
        part3,
        rows,
        1.0,
        HAS_SKIP=False,
        WEIGHT_GRAD=True,
        NUM_STAGES=_FAST_2816_TRIPLE_BWD_STAGES,
        num_warps=4,
    )
    ck_t_bwd_snowg = _triple_rmsnorm_bwd_2816_kernel[(rows,)](
        x,
        w,
        w,
        w,
        x,
        x,
        x,
        x,
        rstd,
        dx,
        part3,
        rows,
        1.0,
        HAS_SKIP=True,
        WEIGHT_GRAD=False,
        NUM_STAGES=_FAST_2816_TRIPLE_BWD_STAGES,
        num_warps=4,
    )
    ck_t_bwd_nsnowg = _triple_rmsnorm_bwd_2816_kernel[(rows,)](
        x,
        w,
        w,
        w,
        x,
        x,
        x,
        x,
        rstd,
        dx,
        part3,
        rows,
        1.0,
        HAS_SKIP=False,
        WEIGHT_GRAD=False,
        NUM_STAGES=_FAST_2816_TRIPLE_BWD_STAGES,
        num_warps=4,
    )
    ck_t_sum = _dw_sum_triple_2816_kernel[(_FAST_2816_TRIPLE_SUM_BLOCKS,)](
        part3,
        dw,
        dw,
        dw,
        rows,
        N=_FAST_2816_WIDTH,
        BLOCK_P=_FAST_2816_SUM_BLOCK_P,
        BLOCK_C=_FAST_2816_TRIPLE_SUM_BLOCK_C,
        num_warps=4,
    )

    packed = {
        "fwd": _pack_compiled(ck_fwd),
        "fwd_res": _pack_compiled(ck_fwd_res),
        "fwd_pre": _pack_compiled(ck_fwd_pre),
        "bwd_wg": _pack_compiled(ck_bwd_wg),
        "bwd_nowg": _pack_compiled(ck_bwd_nowg),
        "sum": _pack_compiled(ck_sum),
        "triple_fwd": _pack_compiled(ck_t_fwd),
        "triple_fwd_round": _pack_compiled(ck_t_fwd_round),
        "triple_bwd_swg": _pack_compiled(ck_t_bwd_swg),
        "triple_bwd_nswg": _pack_compiled(ck_t_bwd_nswg),
        "triple_bwd_snowg": _pack_compiled(ck_t_bwd_snowg),
        "triple_bwd_nsnowg": _pack_compiled(ck_t_bwd_nsnowg),
        "triple_sum": _pack_compiled(ck_t_sum),
    }
    if all(v is not None for v in packed.values()):
        _compiled_2816_cache[key] = packed  # type: ignore[assignment]
        return packed  # type: ignore[return-value]
    return {}


def warm_blackwell_rmsnorm_kernels(
    device: torch.device,
    act_dtype: torch.dtype = torch.bfloat16,
    weight_dtype: torch.dtype | None = None,
) -> None:
    """Precompile the Blackwell SM100+ ``N=2816`` RMSNorm and fused residual-add+RMSNorm binaries ahead of DeepEP
    dispatch so no collective barrier stalls on Triton compilation."""
    if (
        device.type != "cuda"
        or act_dtype not in _QUACK_SUPPORTED_ACT_DTYPES
        or not _is_blackwell_cuda()
        or not blackwell_triton_rms_norm_enabled()
    ):
        return
    w_dtype = act_dtype if weight_dtype is None else weight_dtype
    if w_dtype not in _QUACK_SUPPORTED_WEIGHT_DTYPES:
        return
    _get_or_compile_2816(device, act_dtype, w_dtype)


def _aligned_2d(tensor: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    out = tensor if (tensor.is_contiguous() and tensor.ndim == 2) else tensor.reshape(rows, width).contiguous()
    return out if out.data_ptr() % 16 == 0 else out.clone()


def _fwd_progs_2816(rows: int, device_index: int, *, waves: int) -> int:
    return max(1, min(rows, _sm_count(device_index) * waves))


def _bwd_progs_2816(rows: int, device_index: int, *, max_waves: int = _FAST_2816_BWD_WAVES) -> int:
    sm = _sm_count(device_index)
    waves = 1 if rows <= 2048 else (2 if rows <= 4096 else max_waves)
    return max(1, min(rows, sm * waves))


def _run_bwd_2816(
    x2: torch.Tensor,
    w: torch.Tensor,
    rstd: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    needs_w: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    rows = x2.shape[0]
    dy2 = _aligned_2d(grad_out, rows, _FAST_2816_WIDTH)
    dx = torch.empty(grad_out.shape, dtype=x2.dtype, device=x2.device)
    dev = x2.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    progs = _bwd_progs_2816(rows, idx, max_waves=_FAST_2816_BWD_WAVES)
    kernels = _get_or_compile_2816(dev, x2.dtype, w.dtype)

    if needs_w:
        st = torch.cuda.current_stream(dev).cuda_stream
        partials = _stream_partials_2816(dev, idx, st, progs)
        dw = torch.empty_like(w)
        if kernels:
            b_run, b_fn, b_meta = kernels["bwd_wg"]
            s_run, s_fn, s_meta = kernels["sum"]
            b_run(progs, 1, 1, st, b_fn, b_meta, None, None, None, x2, w, dy2, rstd, dx, partials, rows)
            s_run(_FAST_2816_SUM_BLOCKS, 1, 1, st, s_fn, s_meta, None, None, None, partials, dw, progs)
        else:
            _rmsnorm_bwd_2816_kernel[(progs,)](
                x2, w, dy2, rstd, dx, partials, rows, WEIGHT_GRAD=True, NUM_STAGES=_FAST_2816_BWD_STAGES, num_warps=4
            )
            _dw_sum_2816_kernel[(_FAST_2816_SUM_BLOCKS,)](
                partials,
                dw,
                progs,
                N=_FAST_2816_WIDTH,
                BLOCK_P=_FAST_2816_SUM_BLOCK_P,
                BLOCK_C=_FAST_2816_SUM_BLOCK_C,
                num_warps=8,
            )
        return dx, dw

    if kernels:
        st = torch.cuda.current_stream(dev).cuda_stream
        b_run, b_fn, b_meta = kernels["bwd_nowg"]
        b_run(progs, 1, 1, st, b_fn, b_meta, None, None, None, x2, w, dy2, rstd, dx, rstd, rows)
    else:
        _rmsnorm_bwd_2816_kernel[(progs,)](
            x2, w, dy2, rstd, dx, rstd, rows, WEIGHT_GRAD=False, NUM_STAGES=_FAST_2816_BWD_STAGES, num_warps=4
        )
    return dx, None


class _FastRMSNorm2816(torch.autograd.Function):
    """High-occupancy SM100+ ``rms_norm_gemma`` for ``N = 2816``."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        rows = hidden_states.numel() // _FAST_2816_WIDTH
        x2 = _aligned_2d(hidden_states, rows, _FAST_2816_WIDTH)
        out = torch.empty(hidden_states.shape, dtype=x2.dtype, device=x2.device)
        rstd = torch.empty(rows, device=x2.device, dtype=torch.float32)
        idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
        progs = _fwd_progs_2816(rows, idx, waves=_FAST_2816_FWD_WAVES)
        kernels = _get_or_compile_2816(x2.device, x2.dtype, weight.dtype)
        if kernels:
            st = torch.cuda.current_stream(x2.device).cuda_stream
            f_run, f_fn, f_meta = kernels["fwd"]
            f_run(progs, 1, 1, st, f_fn, f_meta, None, None, None, x2, weight, out, rstd, rows, eps, x2, x2, x2)
        else:
            _rmsnorm_fwd_2816_kernel[(progs,)](
                x2,
                weight,
                out,
                rstd,
                rows,
                eps,
                x2,
                x2,
                x2,
                ADD_RESIDUAL=False,
                PRE_ADD=False,
                PERSISTENT=True,
                NUM_STAGES=_FAST_2816_FWD_STAGES,
                num_warps=4,
            )
        ctx.save_for_backward(x2, weight, rstd)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        dx, dw = _run_bwd_2816(x2, weight, rstd, grad_out, needs_w=ctx.needs_input_grad[1])
        return dx if ctx.needs_input_grad[0] else None, dw, None


class _FusedRMSNormResidualAdd2816(torch.autograd.Function):
    """Fused ``residual + rms_norm_gemma(hidden_states, weight, eps)`` for ``N = 2816``. Eliminates materializing
    the intermediate normalized tensor in forward and the ``AddBackward`` dispatch in backward (``dL/dresidual = dy``
    directly, zero extra saved VRAM)."""

    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        rows = hidden_states.numel() // _FAST_2816_WIDTH
        x2 = _aligned_2d(hidden_states, rows, _FAST_2816_WIDTH)
        r2 = _aligned_2d(residual, rows, _FAST_2816_WIDTH)
        out = torch.empty(hidden_states.shape, dtype=x2.dtype, device=x2.device)
        rstd = torch.empty(rows, device=x2.device, dtype=torch.float32)
        kernels = _get_or_compile_2816(x2.device, x2.dtype, weight.dtype)
        if kernels:
            st = torch.cuda.current_stream(x2.device).cuda_stream
            f_run, f_fn, f_meta = kernels["fwd_res"]
            f_run(rows, 1, 1, st, f_fn, f_meta, None, None, None, x2, weight, out, rstd, rows, eps, r2, x2, x2)
        else:
            _rmsnorm_fwd_2816_kernel[(rows,)](
                x2,
                weight,
                out,
                rstd,
                rows,
                eps,
                r2,
                x2,
                x2,
                ADD_RESIDUAL=True,
                PRE_ADD=False,
                PERSISTENT=False,
                NUM_STAGES=1,
                num_warps=4,
            )
        ctx.save_for_backward(x2, weight, rstd)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        needs_x, needs_res, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        dx = dw = None
        if needs_x or needs_w:
            dx, dw = _run_bwd_2816(x2, weight, rstd, grad_out, needs_w=needs_w)
        return dx if needs_x else None, grad_out if needs_res else None, dw, None


class _FusedAddRMSNorm2816(torch.autograd.Function):
    """Fused ``rms_norm_gemma(a + b, weight, eps)`` for ``N = 2816``. Eliminates the standalone ``a + b`` kernel and
    one full HBM read in forward while saving the single summed tensor ``s = a + b`` (same VRAM as unfused)."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        rows = a.numel() // _FAST_2816_WIDTH
        a2 = _aligned_2d(a, rows, _FAST_2816_WIDTH)
        b2 = _aligned_2d(b, rows, _FAST_2816_WIDTH)
        s2 = torch.empty_like(a2)
        out = torch.empty(a.shape, dtype=a2.dtype, device=a2.device)
        rstd = torch.empty(rows, device=a2.device, dtype=torch.float32)
        kernels = _get_or_compile_2816(a2.device, a2.dtype, weight.dtype)
        if kernels:
            st = torch.cuda.current_stream(a2.device).cuda_stream
            f_run, f_fn, f_meta = kernels["fwd_pre"]
            f_run(rows, 1, 1, st, f_fn, f_meta, None, None, None, a2, weight, out, rstd, rows, eps, a2, b2, s2)
        else:
            _rmsnorm_fwd_2816_kernel[(rows,)](
                a2,
                weight,
                out,
                rstd,
                rows,
                eps,
                a2,
                b2,
                s2,
                ADD_RESIDUAL=False,
                PRE_ADD=True,
                PERSISTENT=False,
                NUM_STAGES=1,
                num_warps=4,
            )
        ctx.save_for_backward(s2, weight, rstd)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s2, weight, rstd = ctx.saved_tensors
        needs_a, needs_b, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        dx = dw = None
        if needs_a or needs_b or needs_w:
            dx, dw = _run_bwd_2816(s2, weight, rstd, grad_out, needs_w=needs_w)
        return dx if needs_a else None, dx if needs_b else None, dw, None


class _FusedTripleRMSNormWithSkip2816(torch.autograd.Function):
    """Fused 3-consumer ``(rms_norm(x, w1), rms_norm(x, w2), rms_norm(x, w3), x)`` for ``N = 2816``.

    Reads ``x`` and computes ``rstd`` once in forward (saving one ``rstd`` instead of three) and fuses all three
    norm backwards plus the residual skip gradient add into one backward pass and one 1-wave ``dW`` reduction.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w3: torch.Tensor,
        eps: float,
        side_wait_box: dict | None,
        w1_post_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = hidden_states.numel() // _FAST_2816_WIDTH
        x2 = _aligned_2d(hidden_states, rows, _FAST_2816_WIDTH)
        y1 = torch.empty(hidden_states.shape, dtype=x2.dtype, device=x2.device)
        y2 = torch.empty(hidden_states.shape, dtype=x2.dtype, device=x2.device)
        y3 = torch.empty(hidden_states.shape, dtype=x2.dtype, device=x2.device)
        rstd = torch.empty(rows, device=x2.device, dtype=torch.float32)
        idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
        progs = _fwd_progs_2816(rows, idx, waves=_FAST_2816_TRIPLE_FWD_WAVES)
        w1_round = w1_post_scale is not None
        w1_scale_val = 1.0 if w1_post_scale is None else float(w1_post_scale)
        kernels = _get_or_compile_2816(x2.device, x2.dtype, w1.dtype)
        if kernels:
            st = torch.cuda.current_stream(x2.device).cuda_stream
            f_run, f_fn, f_meta = kernels["triple_fwd_round" if w1_round else "triple_fwd"]
            f_run(
                progs, 1, 1, st, f_fn, f_meta, None, None, None,
                x2, w1, w2, w3, y1, y2, y3, rstd, rows, eps, w1_scale_val,
            )  # fmt: skip
        else:
            _triple_rmsnorm_fwd_2816_kernel[(progs,)](
                x2,
                w1,
                w2,
                w3,
                y1,
                y2,
                y3,
                rstd,
                rows,
                eps,
                w1_scale_val,
                W1_POST_ROUND=w1_round,
                NUM_STAGES=_FAST_2816_TRIPLE_FWD_STAGES,
                num_warps=4,
            )
        ctx.save_for_backward(x2, w1, w2, w3, rstd)
        ctx.orig_shape = hidden_states.shape
        ctx.side_wait_box = side_wait_box
        ctx.w1_post_scale = w1_scale_val
        return y1, y2, y3, hidden_states.view_as(hidden_states)

    @staticmethod
    def backward(
        ctx,
        dy1: torch.Tensor | None,
        dy2: torch.Tensor | None,
        dy3: torch.Tensor | None,
        d_skip: torch.Tensor | None,
    ):
        x2, w1, w2, w3, rstd = ctx.saved_tensors
        dev = x2.device
        w1_scale_val = ctx.w1_post_scale
        wait_box = ctx.side_wait_box
        if wait_box is not None:
            wait_stream = wait_box.pop("wait_stream", None)
            if wait_stream is not None:
                torch.cuda.current_stream(dev).wait_stream(wait_stream)

        needs_x, needs_w1, needs_w2, needs_w3 = ctx.needs_input_grad[:4]
        needs_any_w = needs_w1 or needs_w2 or needs_w3
        if not (needs_x or needs_any_w):
            return None, None, None, None, None, None, None

        # Rare partial-gradient fallback (e.g. a downstream consumer received no loss): accumulate per active branch.
        if dy1 is None or dy2 is None or dy3 is None:
            dx_total = d_skip.clone() if (d_skip is not None and needs_x) else None
            dws: list[torch.Tensor | None] = [None, None, None]
            dy1_eff = dy1 * w1_scale_val if (dy1 is not None and w1_scale_val != 1.0) else dy1
            for i, (wi, dyi, nwi) in enumerate(((w1, dy1_eff, needs_w1), (w2, dy2, needs_w2), (w3, dy3, needs_w3))):
                if dyi is None or not (needs_x or nwi):
                    continue
                dxi, dwi = _run_bwd_2816(x2, wi, rstd, dyi, needs_w=nwi)
                if needs_x:
                    dx_total = dxi if dx_total is None else (dx_total + dxi)
                dws[i] = dwi
            return dx_total if needs_x else None, dws[0], dws[1], dws[2], None, None, None

        rows = x2.shape[0]
        dy1_2 = _aligned_2d(dy1, rows, _FAST_2816_WIDTH)
        dy2_2 = _aligned_2d(dy2, rows, _FAST_2816_WIDTH)
        dy3_2 = _aligned_2d(dy3, rows, _FAST_2816_WIDTH)
        has_skip = d_skip is not None
        dskip_2 = _aligned_2d(d_skip, rows, _FAST_2816_WIDTH) if has_skip else x2
        dx = torch.empty(ctx.orig_shape, dtype=x2.dtype, device=dev)

        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        progs = _bwd_progs_2816(rows, idx, max_waves=_FAST_2816_TRIPLE_BWD_WAVES)
        kernels = _get_or_compile_2816(dev, x2.dtype, w1.dtype)
        st = torch.cuda.current_stream(dev).cuda_stream

        dw1 = dw2 = dw3 = None
        if needs_any_w:
            partials = _stream_partials_2816(dev, idx, st, 3 * progs)
            dw1 = torch.empty_like(w1)
            dw2 = torch.empty_like(w2)
            dw3 = torch.empty_like(w3)
            if kernels:
                b_key = "triple_bwd_swg" if has_skip else "triple_bwd_nswg"
                b_run, b_fn, b_meta = kernels[b_key]
                s_run, s_fn, s_meta = kernels["triple_sum"]
                b_run(
                    progs,
                    1,
                    1,
                    st,
                    b_fn,
                    b_meta,
                    None,
                    None,
                    None,
                    x2,
                    w1,
                    w2,
                    w3,
                    dy1_2,
                    dy2_2,
                    dy3_2,
                    dskip_2,
                    rstd,
                    dx,
                    partials,
                    rows,
                    w1_scale_val,
                )
                s_run(
                    _FAST_2816_TRIPLE_SUM_BLOCKS,
                    1,
                    1,
                    st,
                    s_fn,
                    s_meta,
                    None,
                    None,
                    None,
                    partials,
                    dw1,
                    dw2,
                    dw3,
                    progs,
                )
            else:
                _triple_rmsnorm_bwd_2816_kernel[(progs,)](
                    x2,
                    w1,
                    w2,
                    w3,
                    dy1_2,
                    dy2_2,
                    dy3_2,
                    dskip_2,
                    rstd,
                    dx,
                    partials,
                    rows,
                    w1_scale_val,
                    HAS_SKIP=has_skip,
                    WEIGHT_GRAD=True,
                    NUM_STAGES=_FAST_2816_TRIPLE_BWD_STAGES,
                    num_warps=4,
                )
                _dw_sum_triple_2816_kernel[(_FAST_2816_TRIPLE_SUM_BLOCKS,)](
                    partials,
                    dw1,
                    dw2,
                    dw3,
                    progs,
                    N=_FAST_2816_WIDTH,
                    BLOCK_P=_FAST_2816_SUM_BLOCK_P,
                    BLOCK_C=_FAST_2816_TRIPLE_SUM_BLOCK_C,
                    num_warps=4,
                )
        elif kernels:
            b_key = "triple_bwd_snowg" if has_skip else "triple_bwd_nsnowg"
            b_run, b_fn, b_meta = kernels[b_key]
            b_run(
                progs,
                1,
                1,
                st,
                b_fn,
                b_meta,
                None,
                None,
                None,
                x2,
                w1,
                w2,
                w3,
                dy1_2,
                dy2_2,
                dy3_2,
                dskip_2,
                rstd,
                dx,
                rstd,
                rows,
                w1_scale_val,
            )
        else:
            _triple_rmsnorm_bwd_2816_kernel[(progs,)](
                x2,
                w1,
                w2,
                w3,
                dy1_2,
                dy2_2,
                dy3_2,
                dskip_2,
                rstd,
                dx,
                rstd,
                rows,
                w1_scale_val,
                HAS_SKIP=has_skip,
                WEIGHT_GRAD=False,
                NUM_STAGES=_FAST_2816_TRIPLE_BWD_STAGES,
                num_warps=4,
            )

        return (
            dx if needs_x else None,
            dw1 if needs_w1 else None,
            dw2 if needs_w2 else None,
            dw3 if needs_w3 else None,
            None,
            None,
            None,
        )


def _should_use_fast_2816(hidden_states: torch.Tensor, weight: torch.Tensor | None) -> bool:
    if (
        weight is None
        or not hidden_states.is_cuda
        or hidden_states.shape[-1] != _FAST_2816_WIDTH
        or hidden_states.numel() < _FAST_2816_MIN_ROWS * _FAST_2816_WIDTH
    ):
        return False
    return (
        type(hidden_states) is torch.Tensor
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
        and hidden_states.dtype in _QUACK_SUPPORTED_ACT_DTYPES
        and weight.dtype in _QUACK_SUPPORTED_WEIGHT_DTYPES
        and weight.ndim == 1
        and weight.shape[0] == _FAST_2816_WIDTH
        and not torch.compiler.is_compiling()
        and _is_blackwell_cuda()
        and blackwell_triton_rms_norm_enabled()
    )


def _should_use_quack(hidden_states: torch.Tensor, weight: torch.Tensor | None) -> bool:
    # Fast-path out before env/device checks so small shapes (e.g. 1k*1) pay negligible Python overhead.
    if weight is None or not hidden_states.is_cuda:
        return False
    numel = hidden_states.numel()
    if numel < _QUACK_SMALL_HEAD_MIN_NUMEL:
        return False
    if (
        hidden_states.dtype not in _QUACK_SUPPORTED_ACT_DTYPES
        or weight.dtype not in _QUACK_SUPPORTED_WEIGHT_DTYPES
        or weight.ndim != 1
        or weight.shape[0] != hidden_states.shape[-1]
        or not _is_blackwell_cuda()
        or not quack_rms_norm_enabled()
    ):
        return False

    grad_active = torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad)
    if grad_active:
        # When weight is frozen (e.g. LoRA), PyTorch skips GammaBetaBackward and stays faster than quack.
        if not weight.requires_grad:
            return False
        rows = numel // hidden_states.shape[-1]
        return numel >= _QUACK_MIN_NUMEL or rows >= _QUACK_SMALL_HEAD_MIN_ROWS

    # Forward-only (eval / grad-checkpoint outer pass): quack is ~1.3x faster at large hidden sizes.
    return numel >= _QUACK_MIN_NUMEL


def _eager_rms_norm_gemma(hidden_states: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    shape = (hidden_states.shape[-1],)
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, weight, eps)


def rms_norm_gemma(hidden_states: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * w`` with fp32 statistics and fp32 weight multiply (Gemma casting mode).

    Routes large Blackwell (SM100+) ``N=2816`` weighted norms through high-occupancy persistent Triton kernels
    (avoiding quack's 0.50-wave backward and 22-CTA reduction tail), other large Blackwell weighted norms through
    ``quack.rmsnorm``, and all other shapes, dtypes, and devices through ``F.rms_norm``.
    """
    if _should_use_fast_2816(hidden_states, weight):
        assert weight is not None
        return _FastRMSNorm2816.apply(hidden_states, weight, eps)

    if _should_use_quack(hidden_states, weight):
        quack_fn = _load_quack_rmsnorm()
        if quack_fn is not None:
            return quack_fn(hidden_states, weight, eps=eps)

    return _eager_rms_norm_gemma(hidden_states, weight, eps)


def fused_rms_norm_residual_add(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Compute ``residual + rms_norm_gemma(hidden_states, weight, eps)`` in one Blackwell Triton pass for large
    ``N=2816`` weighted norms, falling back to ``residual + rms_norm_gemma(...)`` otherwise."""
    if (
        _should_use_fast_2816(hidden_states, weight)
        and type(residual) is torch.Tensor
        and residual.is_cuda
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
    ):
        assert weight is not None
        return _FusedRMSNormResidualAdd2816.apply(hidden_states, residual, weight, eps)
    return residual + rms_norm_gemma(hidden_states, weight, eps)


def fused_add_rms_norm(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Compute ``rms_norm_gemma(a + b, weight, eps)`` in one Blackwell Triton pass for ``N=2816`` weighted
    norms, falling back to ``rms_norm_gemma(a + b, ...)`` otherwise."""
    if (
        _should_use_fast_2816(a, weight)
        and type(b) is torch.Tensor
        and b.is_cuda
        and b.shape == a.shape
        and b.dtype == a.dtype
    ):
        assert weight is not None
        return _FusedAddRMSNorm2816.apply(a, b, weight, eps)
    return rms_norm_gemma(a + b, weight, eps)


def fused_triple_rms_norm_with_skip(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    eps: float,
    *,
    side_wait_box: dict | None = None,
    w1_post_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(rms_norm_gemma(x, w1), rms_norm_gemma(x, w2), rms_norm_gemma(x, w3), x)`` in one Blackwell Triton
    pass for ``N=2816``, fusing all three norm backwards and the skip-connection gradient add into a single pass.
    When ``w1_post_scale`` is given, branch 1 matches eager ``F.rms_norm(x, None) * w1 * w1_post_scale`` rounding."""
    if (
        _should_use_fast_2816(hidden_states, w1)
        and type(w2) in (torch.Tensor, torch.nn.Parameter)
        and type(w3) in (torch.Tensor, torch.nn.Parameter)
        and w2.is_cuda
        and w3.is_cuda
        and w2.dtype == w1.dtype
        and w3.dtype == w1.dtype
        and w2.ndim == 1
        and w3.ndim == 1
        and w2.shape[0] == _FAST_2816_WIDTH
        and w3.shape[0] == _FAST_2816_WIDTH
    ):
        return _FusedTripleRMSNormWithSkip2816.apply(hidden_states, w1, w2, w3, eps, side_wait_box, w1_post_scale)
    y1 = (
        rms_norm_gemma(hidden_states, None, eps) * w1 * w1_post_scale
        if w1_post_scale is not None
        else rms_norm_gemma(hidden_states, w1, eps)
    )
    return (
        y1,
        rms_norm_gemma(hidden_states, w2, eps),
        rms_norm_gemma(hidden_states, w3, eps),
        hidden_states,
    )
