"""High-occupancy Blackwell Triton RMSNorm and fused residual-add + RMSNorm kernels.

Fuses forward/backward (single-pass split-M ``dx`` + partial ``dweight``, with optional fused residual add and
incoming residual gradient) across ``gemma``, ``llama``, and ``none`` casting modes and arbitrary offsets.
"""

from __future__ import annotations

import functools
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

CastingMode = Literal["gemma", "llama", "none"]

_VALID_CASTING_MODES = frozenset({"gemma", "llama", "none"})
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_FUSED_HIDDEN = 16384
_BWD_WAVES_PER_SM = 3
_DW_REDUCE_BLOCK_M = 64
_DW_REDUCE_BLOCK_N = 32
# Below ~24M elements (~8k tokens at H=2688 / ~6k at H=4096), C++ ATen `F.rms_norm` avoids Python autograd + Triton
# launch overhead; above it, PyTorch's unfused backward (`GammaBetaBackward` Grid=84) dominates and Triton wins 1.7x-4.5x.
_NATIVE_FUSED_MIN_ELEMENTS = 24_000_000


def blackwell_rms_norm_enabled() -> bool:
    """``HALO_BLACKWELL_RMS_NORM=0`` falls back to ``torch.nn.functional.rms_norm`` on CUDA too."""
    return env_flag("HALO_BLACKWELL_RMS_NORM", True)


@functools.lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=64)
def _tile_layout(n_cols: int) -> tuple[bool, int, int, bool]:
    """Return ``(use_split, block_1, block_2, even_last)`` for a hidden width ``n_cols``.

    Non-power-of-two widths up to ``0.75 * next_pow2`` (such as 2688 = 2048 + 640, 3072 = 2048 + 1024,
    5120 = 4096 + 1024) split into a full unmasked power-of-two tile plus a smaller tail tile to avoid
    wasting up to 37.5% of register and lane capacity on masked-out elements.
    """
    next_p2 = triton.next_power_of_2(max(n_cols, 16))
    if n_cols == next_p2:
        return False, next_p2, 0, True
    if next_p2 >= 1024:
        b1 = next_p2 // 2
        rem = n_cols - b1
        b2 = triton.next_power_of_2(max(rem, 16))
        if b1 + b2 < next_p2:
            return True, b1, b2, rem == b2
    return False, next_p2, 0, False


def _fwd_num_warps(eff_width: int) -> int:
    if eff_width <= 512:
        return 2
    if eff_width <= 3072:
        return 4
    if eff_width <= 8192:
        return 8
    return 16


def _bwd_num_warps(eff_width: int, *, compute_dw: bool) -> int:
    if not compute_dw:
        return _fwd_num_warps(eff_width)
    if eff_width <= 3072:
        return 4
    if eff_width <= 8192:
        return 8
    return 16


def _bwd_num_ctas(n_rows: int, device: torch.device) -> int:
    target = _BWD_WAVES_PER_SM * _device_sm_count(device.index or 0)
    return max(1, min(n_rows, target))


def can_use_fused_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Whether the Blackwell Triton RMSNorm handles this input/weight combination."""
    if not hidden_states.is_cuda or hidden_states.ndim == 0:
        return False
    n_cols = hidden_states.shape[-1]
    if n_cols <= 0 or n_cols > _MAX_FUSED_HIDDEN:
        return False
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        return False
    if weight is not None:
        if not weight.is_cuda or weight.ndim != 1 or weight.shape[0] != n_cols:
            return False
        if weight.dtype not in _SUPPORTED_DTYPES:
            return False
    return True


def can_use_fused_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
) -> bool:
    """Whether the Blackwell Triton fused residual-add + RMSNorm handles this input/residual/weight combination."""
    return (
        residual.is_cuda
        and residual.device == hidden_states.device
        and residual.shape == hidden_states.shape
        and residual.dtype == hidden_states.dtype
        and can_use_fused_rms_norm(hidden_states, weight)
    )


def meets_fused_rms_norm_threshold(num_elements: int) -> bool:
    """Whether an activation element count is large enough for Blackwell Triton RMSNorm to beat C++ ATen."""
    return num_elements >= _NATIVE_FUSED_MIN_ELEMENTS


def should_use_fused_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
) -> bool:
    """Whether ``native_rms_norm_forward`` should route to the Blackwell Triton kernel over ``F.rms_norm``."""
    return (
        hidden_states.is_cuda
        and meets_fused_rms_norm_threshold(hidden_states.numel())
        and blackwell_rms_norm_enabled()
        and can_use_fused_rms_norm(hidden_states, weight)
    )


def should_use_fused_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
) -> bool:
    """Whether automatic model routing should fuse residual-add + RMSNorm over eager add + ``F.rms_norm``."""
    return (
        hidden_states.is_cuda
        and meets_fused_rms_norm_threshold(hidden_states.numel())
        and blackwell_rms_norm_enabled()
        and can_use_fused_add_rms_norm(hidden_states, residual, weight)
    )


# ``n_cols`` and row strides stay out of ``do_not_specialize`` so Triton specializes divisibility-by-16 and emits
# 128-bit vectorized loads/stores (``LDG.E.128``/``STG.E.128``) without recompiling per exact hidden size.
@triton.jit(do_not_specialize=["n_rows", "eps", "offset"])
def _rms_norm_fwd_single_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    out_res_ptr,
    rstd_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_res,
    stride_y,
    stride_out_res,
    eps,
    offset,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y
    if not EVEN_N:
        mask = cols < n_cols
    if HAS_RESIDUAL:
        res_row = res_ptr + row * stride_res
        out_res_row = out_res_ptr + row * stride_out_res
        if EVEN_N:
            s = (tl.load(x_row + cols).to(tl.float32) + tl.load(res_row + cols).to(tl.float32)).to(
                out_res_ptr.dtype.element_ty
            )
            tl.store(out_res_row + cols, s)
        else:
            s = (
                tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
                + tl.load(res_row + cols, mask=mask, other=0.0).to(tl.float32)
            ).to(out_res_ptr.dtype.element_ty)
            tl.store(out_res_row + cols, s, mask=mask)
        x = s.to(tl.float32)
    else:
        if EVEN_N:
            x = tl.load(x_row + cols).to(tl.float32)
        else:
            x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    x_hat = x * rstd
    if LLAMA_CAST:
        x_hat = x_hat.to(x_ptr.dtype.element_ty).to(tl.float32)
    if HAS_WEIGHT:
        if EVEN_N:
            w = tl.load(w_ptr + cols).to(tl.float32)
        else:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_OFFSET:
            w = w + offset
        y = x_hat * w
    else:
        y = x_hat
    if EVEN_N:
        tl.store(y_row + cols, y.to(y_ptr.dtype.element_ty))
    else:
        tl.store(y_row + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "eps", "offset"])
def _rms_norm_fwd_split_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    out_res_ptr,
    rstd_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_res,
    stride_y,
    stride_out_res,
    eps,
    offset,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    EVEN_2: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c1 = tl.arange(0, BLOCK_1)
    c2 = BLOCK_1 + tl.arange(0, BLOCK_2)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y
    if not EVEN_2:
        m2 = c2 < n_cols
    if HAS_RESIDUAL:
        res_row = res_ptr + row * stride_res
        out_res_row = out_res_ptr + row * stride_out_res
        s1 = (
            tl.load(x_row + c1, eviction_policy="evict_first").to(tl.float32)
            + tl.load(res_row + c1, eviction_policy="evict_first").to(tl.float32)
        ).to(out_res_ptr.dtype.element_ty)
        tl.store(out_res_row + c1, s1, eviction_policy="evict_first")
        x1 = s1.to(tl.float32)
        if EVEN_2:
            s2 = (
                tl.load(x_row + c2, eviction_policy="evict_first").to(tl.float32)
                + tl.load(res_row + c2, eviction_policy="evict_first").to(tl.float32)
            ).to(out_res_ptr.dtype.element_ty)
            tl.store(out_res_row + c2, s2, eviction_policy="evict_first")
        else:
            s2 = (
                tl.load(x_row + c2, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
                + tl.load(res_row + c2, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            ).to(out_res_ptr.dtype.element_ty)
            tl.store(out_res_row + c2, s2, mask=m2, eviction_policy="evict_first")
        x2 = s2.to(tl.float32)
    else:
        x1 = tl.load(x_row + c1, eviction_policy="evict_first").to(tl.float32)
        if EVEN_2:
            x2 = tl.load(x_row + c2, eviction_policy="evict_first").to(tl.float32)
        else:
            x2 = tl.load(x_row + c2, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    ss = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
    rstd = tl.rsqrt(ss / n_cols + eps)
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    xh1 = x1 * rstd
    xh2 = x2 * rstd
    if LLAMA_CAST:
        xh1 = xh1.to(x_ptr.dtype.element_ty).to(tl.float32)
        xh2 = xh2.to(x_ptr.dtype.element_ty).to(tl.float32)
    if HAS_WEIGHT:
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2).to(tl.float32) if EVEN_2 else tl.load(w_ptr + c2, mask=m2, other=0.0).to(tl.float32)
        if HAS_OFFSET:
            w1 = w1 + offset
            w2 = w2 + offset
        y1 = xh1 * w1
        y2 = xh2 * w2
    else:
        y1 = xh1
        y2 = xh2
    tl.store(y_row + c1, y1.to(y_ptr.dtype.element_ty), eviction_policy="evict_first")
    if EVEN_2:
        tl.store(y_row + c2, y2.to(y_ptr.dtype.element_ty), eviction_policy="evict_first")
    else:
        tl.store(y_row + c2, y2.to(y_ptr.dtype.element_ty), mask=m2, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["n_rows", "offset"])
def _rms_norm_bwd_dx_only_single_kernel(
    x_ptr,
    dy_ptr,
    dres_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dres,
    stride_dx,
    offset,
    HAS_GRAD_RES: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    if EVEN_N:
        x = tl.load(x_ptr + row * stride_x + cols).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols).to(tl.float32)
    else:
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    x_hat = x * rstd
    if HAS_WEIGHT:
        if EVEN_N:
            w = tl.load(w_ptr + cols).to(tl.float32)
        else:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_OFFSET:
            w = w + offset
        m = dy * w
        if LLAMA_CAST:
            m = m.to(x_ptr.dtype.element_ty).to(tl.float32)
    else:
        m = dy
    c = tl.sum(m * x_hat, axis=0) / n_cols
    dx = rstd * (m - x_hat * c)
    if HAS_GRAD_RES:
        if EVEN_N:
            dx = dx + tl.load(dres_ptr + row * stride_dres + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            dx = dx + tl.load(dres_ptr + row * stride_dres + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
    if EVEN_N:
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty))
    else:
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "offset"])
def _rms_norm_bwd_dx_only_split_kernel(
    x_ptr,
    dy_ptr,
    dres_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dres,
    stride_dx,
    offset,
    HAS_GRAD_RES: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    EVEN_2: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c1 = tl.arange(0, BLOCK_1)
    c2 = BLOCK_1 + tl.arange(0, BLOCK_2)
    x_row = x_ptr + row * stride_x
    dy_row = dy_ptr + row * stride_dy
    dx_row = dx_ptr + row * stride_dx
    x1 = tl.load(x_row + c1).to(tl.float32)
    dy1 = tl.load(dy_row + c1).to(tl.float32)
    if EVEN_2:
        x2 = tl.load(x_row + c2).to(tl.float32)
        dy2 = tl.load(dy_row + c2).to(tl.float32)
    else:
        m2 = c2 < n_cols
        x2 = tl.load(x_row + c2, mask=m2, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_row + c2, mask=m2, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row).to(tl.float32)
    xh1 = x1 * rstd
    xh2 = x2 * rstd
    if HAS_WEIGHT:
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2).to(tl.float32) if EVEN_2 else tl.load(w_ptr + c2, mask=m2, other=0.0).to(tl.float32)
        if HAS_OFFSET:
            w1 = w1 + offset
            w2 = w2 + offset
        m1 = dy1 * w1
        mm2 = dy2 * w2
        if LLAMA_CAST:
            m1 = m1.to(x_ptr.dtype.element_ty).to(tl.float32)
            mm2 = mm2.to(x_ptr.dtype.element_ty).to(tl.float32)
    else:
        m1 = dy1
        mm2 = dy2
    c = (tl.sum(m1 * xh1, axis=0) + tl.sum(mm2 * xh2, axis=0)) / n_cols
    dx1 = rstd * (m1 - xh1 * c)
    dx2 = rstd * (mm2 - xh2 * c)
    if HAS_GRAD_RES:
        dres_row = dres_ptr + row * stride_dres
        dx1 = dx1 + tl.load(dres_row + c1, eviction_policy="evict_first").to(tl.float32)
        if EVEN_2:
            dx2 = dx2 + tl.load(dres_row + c2, eviction_policy="evict_first").to(tl.float32)
        else:
            dx2 = dx2 + tl.load(dres_row + c2, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
    tl.store(dx_row + c1, dx1.to(dx_ptr.dtype.element_ty))
    if EVEN_2:
        tl.store(dx_row + c2, dx2.to(dx_ptr.dtype.element_ty))
    else:
        tl.store(dx_row + c2, dx2.to(dx_ptr.dtype.element_ty), mask=m2)


@triton.jit(do_not_specialize=["n_rows", "num_ctas", "offset"])
def _rms_norm_bwd_fused_single_kernel(
    x_ptr,
    dy_ptr,
    dres_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dres,
    stride_dx,
    num_ctas,
    offset,
    HAS_GRAD_RES: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    if not EVEN_N:
        mask = cols < n_cols
    if COMPUTE_DX:
        w_use = (tl.load(w_ptr + cols) if EVEN_N else tl.load(w_ptr + cols, mask=mask, other=0.0)).to(tl.float32)
        if HAS_OFFSET:
            w_use = w_use + offset
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    inv_n = 1.0 / n_cols
    row_end = n_rows.to(tl.int64)
    row_step = num_ctas.to(tl.int64)
    for row in tl.range(pid, row_end, row_step, num_stages=3):
        if EVEN_N:
            x = tl.load(x_ptr + row * stride_x + cols, eviction_policy="evict_first").to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
        if COMPUTE_DX and HAS_GRAD_RES:
            if EVEN_N:
                dres = tl.load(dres_ptr + row * stride_dres + cols, eviction_policy="evict_first").to(tl.float32)
            else:
                dres = tl.load(
                    dres_ptr + row * stride_dres + cols, mask=mask, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = x * rstd
        if LLAMA_CAST:
            dw_acc += dy * x_hat.to(x_ptr.dtype.element_ty).to(tl.float32)
        else:
            dw_acc += dy * x_hat
        if COMPUTE_DX:
            m = dy * w_use
            if LLAMA_CAST:
                m = m.to(x_ptr.dtype.element_ty).to(tl.float32)
            c = tl.sum(m * x_hat, axis=0) * inv_n
            dx = rstd * (m - x_hat * c)
            if HAS_GRAD_RES:
                dx = dx + dres
            if EVEN_N:
                tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
            else:
                tl.store(
                    dx_ptr + row * stride_dx + cols,
                    dx.to(dx_ptr.dtype.element_ty),
                    mask=mask,
                    eviction_policy="evict_first",
                )
    if EVEN_N:
        tl.store(partial_dw_ptr + pid * n_cols + cols, dw_acc)
    else:
        tl.store(partial_dw_ptr + pid * n_cols + cols, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "num_ctas", "offset"])
def _rms_norm_bwd_fused_split_kernel(
    x_ptr,
    dy_ptr,
    dres_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    n_cols,
    stride_x,
    stride_dy,
    stride_dres,
    stride_dx,
    num_ctas,
    offset,
    HAS_GRAD_RES: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    LLAMA_CAST: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    EVEN_2: tl.constexpr,
    BLOCK_1: tl.constexpr,
    BLOCK_2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    c1 = tl.arange(0, BLOCK_1)
    c2 = BLOCK_1 + tl.arange(0, BLOCK_2)
    if not EVEN_2:
        m2 = c2 < n_cols
    if COMPUTE_DX:
        w1_use = tl.load(w_ptr + c1).to(tl.float32)
        w2_use = (tl.load(w_ptr + c2) if EVEN_2 else tl.load(w_ptr + c2, mask=m2, other=0.0)).to(tl.float32)
        if HAS_OFFSET:
            w1_use = w1_use + offset
            w2_use = w2_use + offset
    dw1 = tl.zeros((BLOCK_1,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_2,), dtype=tl.float32)
    inv_n = 1.0 / n_cols
    row_end = n_rows.to(tl.int64)
    row_step = num_ctas.to(tl.int64)
    for row in tl.range(pid, row_end, row_step, num_stages=3):
        x_row = x_ptr + row * stride_x
        dy_row = dy_ptr + row * stride_dy
        x1 = tl.load(x_row + c1, eviction_policy="evict_first").to(tl.float32)
        dy1 = tl.load(dy_row + c1, eviction_policy="evict_first").to(tl.float32)
        if EVEN_2:
            x2 = tl.load(x_row + c2, eviction_policy="evict_first").to(tl.float32)
            dy2 = tl.load(dy_row + c2, eviction_policy="evict_first").to(tl.float32)
        else:
            x2 = tl.load(x_row + c2, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dy2 = tl.load(dy_row + c2, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if COMPUTE_DX and HAS_GRAD_RES:
            dres_row = dres_ptr + row * stride_dres
            dr1 = tl.load(dres_row + c1, eviction_policy="evict_first").to(tl.float32)
            if EVEN_2:
                dr2 = tl.load(dres_row + c2, eviction_policy="evict_first").to(tl.float32)
            else:
                dr2 = tl.load(dres_row + c2, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        xh1 = x1 * rstd
        xh2 = x2 * rstd
        if LLAMA_CAST:
            dw1 += dy1 * xh1.to(x_ptr.dtype.element_ty).to(tl.float32)
            dw2 += dy2 * xh2.to(x_ptr.dtype.element_ty).to(tl.float32)
        else:
            dw1 += dy1 * xh1
            dw2 += dy2 * xh2
        if COMPUTE_DX:
            m1 = dy1 * w1_use
            mm2 = dy2 * w2_use
            if LLAMA_CAST:
                m1 = m1.to(x_ptr.dtype.element_ty).to(tl.float32)
                mm2 = mm2.to(x_ptr.dtype.element_ty).to(tl.float32)
            c = (tl.sum(m1 * xh1, axis=0) + tl.sum(mm2 * xh2, axis=0)) * inv_n
            dx1 = rstd * (m1 - xh1 * c)
            dx2 = rstd * (mm2 - xh2 * c)
            if HAS_GRAD_RES:
                dx1 = dx1 + dr1
                dx2 = dx2 + dr2
            dx_row = dx_ptr + row * stride_dx
            tl.store(dx_row + c1, dx1.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
            if EVEN_2:
                tl.store(dx_row + c2, dx2.to(dx_ptr.dtype.element_ty), eviction_policy="evict_first")
            else:
                tl.store(dx_row + c2, dx2.to(dx_ptr.dtype.element_ty), mask=m2, eviction_policy="evict_first")
    p_row = partial_dw_ptr + pid * n_cols
    tl.store(p_row + c1, dw1)
    if EVEN_2:
        tl.store(p_row + c2, dw2)
    else:
        tl.store(p_row + c2, dw2, mask=m2)


@triton.jit(do_not_specialize=["num_ctas"])
def _rms_norm_bwd_dw_reduce_kernel(
    partial_dw_ptr,
    dw_ptr,
    num_ctas,
    n_cols,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < n_cols
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for m_start in range(0, num_ctas, BLOCK_M):
        rows = m_start + tl.arange(0, BLOCK_M)
        row_mask = rows < num_ctas
        ptrs = partial_dw_ptr + rows[:, None] * n_cols + cols[None, :]
        tile = tl.load(ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        acc += tl.sum(tile, axis=0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=col_mask)


def _ensure_row_contiguous(tensor: torch.Tensor, n_cols: int) -> torch.Tensor:
    t_2d = tensor.reshape(-1, n_cols)
    if t_2d.stride(-1) != 1 or (n_cols % 8 == 0 and t_2d.stride(0) % 8 != 0):
        t_2d = t_2d.contiguous()
    return t_2d


def _launch_rms_norm_fwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    offset: float,
    casting_mode: CastingMode,
    save_rstd: bool,
    residual_2d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    n_rows, n_cols = x_2d.shape
    llama_cast = casting_mode == "llama"
    out_dtype = torch.promote_types(x_2d.dtype, weight.dtype) if (llama_cast and weight is not None) else x_2d.dtype
    y_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=out_dtype)
    has_residual = residual_2d is not None
    out_res_2d = torch.empty((n_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype) if has_residual else None
    rstd = (
        torch.empty((n_rows,), device=x_2d.device, dtype=torch.float32)
        if save_rstd
        else x_2d.new_empty(0, dtype=torch.float32)
    )
    if n_rows == 0:
        return y_2d, out_res_2d, rstd

    has_weight = weight is not None
    w_contig = weight.contiguous() if (has_weight and not weight.is_contiguous()) else weight
    has_offset = has_weight and offset != 0.0
    use_split, b1, b2, even_last = _tile_layout(n_cols)
    eff_width = (b1 + b2) if use_split else b1
    num_warps = _fwd_num_warps(eff_width)
    res_arg = residual_2d if has_residual else x_2d
    out_res_arg = out_res_2d if has_residual else y_2d

    if use_split:
        _rms_norm_fwd_split_kernel[(n_rows,)](
            x_2d,
            res_arg,
            w_contig,
            y_2d,
            out_res_arg,
            rstd,
            n_rows,
            n_cols,
            x_2d.stride(0),
            res_arg.stride(0),
            y_2d.stride(0),
            out_res_arg.stride(0),
            eps,
            offset,
            HAS_RESIDUAL=has_residual,
            HAS_WEIGHT=has_weight,
            HAS_OFFSET=has_offset,
            LLAMA_CAST=llama_cast,
            SAVE_RSTD=save_rstd,
            EVEN_2=even_last,
            BLOCK_1=b1,
            BLOCK_2=b2,
            num_warps=num_warps,
        )
    else:
        _rms_norm_fwd_single_kernel[(n_rows,)](
            x_2d,
            res_arg,
            w_contig,
            y_2d,
            out_res_arg,
            rstd,
            n_rows,
            n_cols,
            x_2d.stride(0),
            res_arg.stride(0),
            y_2d.stride(0),
            out_res_arg.stride(0),
            eps,
            offset,
            HAS_RESIDUAL=has_residual,
            HAS_WEIGHT=has_weight,
            HAS_OFFSET=has_offset,
            LLAMA_CAST=llama_cast,
            SAVE_RSTD=save_rstd,
            EVEN_N=even_last,
            BLOCK_N=b1,
            num_warps=num_warps,
        )
    return y_2d, out_res_2d, rstd


def _launch_rms_norm_bwd(
    x_2d: torch.Tensor,
    dy_2d: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
    offset: float,
    casting_mode: CastingMode,
    needs_dx: bool,
    needs_dw: bool,
    dres_2d: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, n_cols = x_2d.shape
    dx_2d = torch.empty_like(x_2d) if needs_dx else None
    if n_rows == 0 or not (needs_dx or (needs_dw and weight is not None)):
        dw = torch.zeros_like(weight) if (needs_dw and weight is not None) else None
        return dx_2d, dw
    dw = torch.empty_like(weight) if (needs_dw and weight is not None) else None

    has_weight = weight is not None
    w_contig = weight.contiguous() if (has_weight and not weight.is_contiguous()) else weight
    has_offset = has_weight and offset != 0.0
    has_grad_res = bool(needs_dx and dres_2d is not None)
    dres_arg = dres_2d if has_grad_res else dy_2d
    llama_cast = casting_mode == "llama"
    compute_dw = bool(needs_dw and has_weight)
    use_split, b1, b2, even_last = _tile_layout(n_cols)
    eff_width = (b1 + b2) if use_split else b1
    num_warps = _bwd_num_warps(eff_width, compute_dw=compute_dw)

    if not compute_dw:
        if use_split:
            _rms_norm_bwd_dx_only_split_kernel[(n_rows,)](
                x_2d,
                dy_2d,
                dres_arg,
                w_contig,
                rstd,
                dx_2d,
                n_rows,
                n_cols,
                x_2d.stride(0),
                dy_2d.stride(0),
                dres_arg.stride(0),
                dx_2d.stride(0),
                offset,
                HAS_GRAD_RES=has_grad_res,
                HAS_WEIGHT=has_weight,
                HAS_OFFSET=has_offset,
                LLAMA_CAST=llama_cast,
                EVEN_2=even_last,
                BLOCK_1=b1,
                BLOCK_2=b2,
                num_warps=num_warps,
            )
        else:
            _rms_norm_bwd_dx_only_single_kernel[(n_rows,)](
                x_2d,
                dy_2d,
                dres_arg,
                w_contig,
                rstd,
                dx_2d,
                n_rows,
                n_cols,
                x_2d.stride(0),
                dy_2d.stride(0),
                dres_arg.stride(0),
                dx_2d.stride(0),
                offset,
                HAS_GRAD_RES=has_grad_res,
                HAS_WEIGHT=has_weight,
                HAS_OFFSET=has_offset,
                LLAMA_CAST=llama_cast,
                EVEN_N=even_last,
                BLOCK_N=b1,
                num_warps=num_warps,
            )
        return dx_2d, None

    num_ctas = _bwd_num_ctas(n_rows, x_2d.device)
    partial_dw = torch.empty((num_ctas, n_cols), device=x_2d.device, dtype=torch.float32)
    dx_stride = dx_2d.stride(0) if dx_2d is not None else n_cols
    if use_split:
        _rms_norm_bwd_fused_split_kernel[(num_ctas,)](
            x_2d,
            dy_2d,
            dres_arg,
            w_contig,
            rstd,
            dx_2d if dx_2d is not None else x_2d,
            partial_dw,
            n_rows,
            n_cols,
            x_2d.stride(0),
            dy_2d.stride(0),
            dres_arg.stride(0),
            dx_stride,
            num_ctas,
            offset,
            HAS_GRAD_RES=has_grad_res,
            HAS_OFFSET=has_offset,
            LLAMA_CAST=llama_cast,
            COMPUTE_DX=needs_dx,
            EVEN_2=even_last,
            BLOCK_1=b1,
            BLOCK_2=b2,
            num_warps=num_warps,
        )
    else:
        _rms_norm_bwd_fused_single_kernel[(num_ctas,)](
            x_2d,
            dy_2d,
            dres_arg,
            w_contig,
            rstd,
            dx_2d if dx_2d is not None else x_2d,
            partial_dw,
            n_rows,
            n_cols,
            x_2d.stride(0),
            dy_2d.stride(0),
            dres_arg.stride(0),
            dx_stride,
            num_ctas,
            offset,
            HAS_GRAD_RES=has_grad_res,
            HAS_OFFSET=has_offset,
            LLAMA_CAST=llama_cast,
            COMPUTE_DX=needs_dx,
            EVEN_N=even_last,
            BLOCK_N=b1,
            num_warps=num_warps,
        )

    _rms_norm_bwd_dw_reduce_kernel[(triton.cdiv(n_cols, _DW_REDUCE_BLOCK_N),)](
        partial_dw,
        dw,
        num_ctas,
        n_cols,
        BLOCK_M=_DW_REDUCE_BLOCK_M,
        BLOCK_N=_DW_REDUCE_BLOCK_N,
        num_warps=4,
    )
    return dx_2d, dw


class _FusedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        offset: float,
        casting_mode: CastingMode,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        n_cols = orig_shape[-1]
        x_2d = _ensure_row_contiguous(hidden_states, n_cols)
        y_2d, _, rstd = _launch_rms_norm_fwd(x_2d, weight, eps, offset, casting_mode, save_rstd=True)
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.offset = offset
        ctx.casting_mode = casting_mode
        ctx.orig_shape = orig_shape
        return y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        n_cols = x_2d.shape[-1]
        dy_2d = _ensure_row_contiguous(grad_output, n_cols)
        dx_2d, dw = _launch_rms_norm_bwd(
            x_2d,
            dy_2d,
            weight,
            rstd,
            ctx.offset,
            ctx.casting_mode,
            needs_dx=ctx.needs_input_grad[0],
            needs_dw=ctx.needs_input_grad[1],
        )
        dx = dx_2d.reshape(ctx.orig_shape) if dx_2d is not None else None
        return dx, dw, None, None, None


class _FusedAddRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        offset: float,
        casting_mode: CastingMode,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden_states.shape
        n_cols = orig_shape[-1]
        h_2d = _ensure_row_contiguous(hidden_states, n_cols)
        r_2d = _ensure_row_contiguous(residual, n_cols)
        y_2d, out_res_2d, rstd = _launch_rms_norm_fwd(
            h_2d,
            weight,
            eps,
            offset,
            casting_mode,
            save_rstd=True,
            residual_2d=r_2d,
        )
        # Save only the summed residual (shared storage with returned updated_residual), matching unfused memory.
        ctx.save_for_backward(out_res_2d, weight, rstd)
        ctx.offset = offset
        ctx.casting_mode = casting_mode
        ctx.orig_shape = orig_shape
        return y_2d.reshape(orig_shape), out_res_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_normed: torch.Tensor | None, grad_updated_residual: torch.Tensor | None):
        x_2d, weight, rstd = ctx.saved_tensors
        needs_h, needs_r, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        needs_dx = needs_h or needs_r
        if grad_normed is None and grad_updated_residual is None:
            return None, None, None, None, None, None
        if grad_normed is None:
            dx = grad_updated_residual.to(x_2d.dtype) if needs_dx else None
            dw = torch.zeros_like(weight) if (needs_dw and weight is not None) else None
            return (dx if needs_h else None), (dx if needs_r else None), dw, None, None, None

        n_cols = x_2d.shape[-1]
        dy_2d = _ensure_row_contiguous(grad_normed, n_cols)
        dres_2d = (
            _ensure_row_contiguous(grad_updated_residual, n_cols) if grad_updated_residual is not None else None
        )
        dx_2d, dw = _launch_rms_norm_bwd(
            x_2d,
            dy_2d,
            weight,
            rstd,
            ctx.offset,
            ctx.casting_mode,
            needs_dx=needs_dx,
            needs_dw=needs_dw,
            dres_2d=dres_2d,
        )
        dx = dx_2d.reshape(ctx.orig_shape) if dx_2d is not None else None
        return (dx if needs_h else None), (dx if needs_r else None), dw, None, None, None


def _eager_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    offset: float,
    casting_mode: CastingMode,
) -> torch.Tensor:
    shape = (hidden_states.shape[-1],)
    w_eff = (weight + offset) if (weight is not None and offset != 0.0) else weight
    if casting_mode == "llama":
        normed = F.rms_norm(hidden_states, shape, None, eps)
        return normed if w_eff is None else w_eff * normed
    if w_eff is not None and w_eff.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, w_eff.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, w_eff, eps)


def _eager_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    offset: float,
    casting_mode: CastingMode,
) -> tuple[torch.Tensor, torch.Tensor]:
    updated_residual = residual + hidden_states
    normed = _eager_rms_norm(updated_residual, weight, eps, offset, casting_mode)
    return normed, updated_residual


def fused_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    eps: float = 1e-6,
    offset: float = 0.0,
    casting_mode: CastingMode = "gemma",
) -> torch.Tensor:
    """High-occupancy Blackwell Triton RMSNorm with CPU / unsupported-shape fallback to ``F.rms_norm``."""
    if casting_mode not in _VALID_CASTING_MODES:
        raise ValueError(f"Unsupported casting_mode={casting_mode!r}; expected one of {sorted(_VALID_CASTING_MODES)}")
    if not (blackwell_rms_norm_enabled() and can_use_fused_rms_norm(hidden_states, weight)):
        return _eager_rms_norm(hidden_states, weight, eps, offset, casting_mode)

    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or (weight is not None and weight.requires_grad)
    )
    if not needs_grad:
        orig_shape = hidden_states.shape
        x_2d = _ensure_row_contiguous(hidden_states, orig_shape[-1])
        y_2d, _, _ = _launch_rms_norm_fwd(x_2d, weight, eps, offset, casting_mode, save_rstd=False)
        return y_2d.reshape(orig_shape)

    return _FusedRMSNormFunction.apply(hidden_states, weight, float(eps), float(offset), casting_mode)


def fused_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    eps: float = 1e-6,
    offset: float = 0.0,
    casting_mode: CastingMode = "gemma",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``updated_residual = residual + hidden_states; normed = rms_norm(updated_residual, weight)`` returning
    ``(normed, updated_residual)``, with CPU / disabled / unsupported-shape fallback to eager add + ``F.rms_norm``."""
    if casting_mode not in _VALID_CASTING_MODES:
        raise ValueError(f"Unsupported casting_mode={casting_mode!r}; expected one of {sorted(_VALID_CASTING_MODES)}")
    if not (blackwell_rms_norm_enabled() and can_use_fused_add_rms_norm(hidden_states, residual, weight)):
        return _eager_add_rms_norm(hidden_states, residual, weight, eps, offset, casting_mode)

    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or residual.requires_grad
        or (weight is not None and weight.requires_grad)
    )
    if not needs_grad:
        orig_shape = hidden_states.shape
        n_cols = orig_shape[-1]
        h_2d = _ensure_row_contiguous(hidden_states, n_cols)
        r_2d = _ensure_row_contiguous(residual, n_cols)
        y_2d, out_res_2d, _ = _launch_rms_norm_fwd(
            h_2d, weight, eps, offset, casting_mode, save_rstd=False, residual_2d=r_2d
        )
        return y_2d.reshape(orig_shape), out_res_2d.reshape(orig_shape)

    return _FusedAddRMSNormFunction.apply(hidden_states, residual, weight, float(eps), float(offset), casting_mode)


def warm_fused_rms_norm_kernels(
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    weight_dtype: torch.dtype | None = None,
    has_weight: bool = True,
    casting_mode: CastingMode = "gemma",
    offset: float = 0.0,
    requires_weight_grad: bool = True,
) -> None:
    """Compile the Triton forward, backward (standalone and fused-residual) and ``dweight``-reduction binaries once on
    a 2-row buffer."""
    if (
        device.type != "cuda"
        or not blackwell_rms_norm_enabled()
        or hidden_size <= 0
        or hidden_size > _MAX_FUSED_HIDDEN
    ):
        return
    if dtype not in _SUPPORTED_DTYPES:
        return
    w_dtype = dtype if weight_dtype is None else weight_dtype
    if has_weight and w_dtype not in _SUPPORTED_DTYPES:
        return
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        r = torch.zeros((2, hidden_size), device=device, dtype=dtype, requires_grad=True)
        w = (
            torch.ones((hidden_size,), device=device, dtype=w_dtype, requires_grad=requires_weight_grad)
            if has_weight
            else None
        )
        y = fused_rms_norm(x, w, eps=1e-6, offset=offset, casting_mode=casting_mode)
        y.sum().backward()
        y_add, r_out = fused_add_rms_norm(x, r, w, eps=1e-6, offset=offset, casting_mode=casting_mode)
        (y_add + r_out).sum().backward()
    with torch.no_grad():
        w_det = w.detach() if w is not None else None
        fused_rms_norm(x.detach(), w_det, eps=1e-6, offset=offset, casting_mode=casting_mode)
        fused_add_rms_norm(x.detach(), r.detach(), w_det, eps=1e-6, offset=offset, casting_mode=casting_mode)


def warm_model_rms_norm_kernels(model: nn.Module) -> None:
    """Warm every distinct native-RMSNorm layout present in ``model`` so step 0 pays no Triton JIT stall."""
    if not blackwell_rms_norm_enabled():
        return
    seen: set[tuple[int, torch.device, torch.dtype, torch.dtype | None, bool, str, bool]] = set()
    for module in model.modules():
        casting_mode = getattr(module, "native_rms_casting_mode", None)
        if casting_mode not in _VALID_CASTING_MODES:
            continue
        has_weight = bool(getattr(module, "with_scale", True))
        weight = getattr(module, "weight", None) if has_weight else None
        if weight is None or not isinstance(weight, torch.Tensor) or not weight.is_cuda or weight.ndim != 1:
            continue
        key = (
            weight.shape[0],
            weight.device,
            weight.dtype,
            weight.dtype,
            True,
            casting_mode,
            bool(weight.requires_grad),
        )
        if key in seen:
            continue
        seen.add(key)
        warm_fused_rms_norm_kernels(
            weight.shape[0],
            weight.device,
            weight.dtype,
            weight_dtype=weight.dtype,
            has_weight=True,
            casting_mode=casting_mode,
            requires_weight_grad=bool(weight.requires_grad),
        )
