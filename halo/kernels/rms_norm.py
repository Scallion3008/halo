"""Fused Blackwell Triton RMSNorm supporting Gemma and Llama casting modes, optional weights and offsets.
Weighted backward runs a single persistent DRAM pass over ``x`` and ``dy`` per SM into an L2-resident
partial buffer followed by a tiny deterministic reduction, avoiding PyTorch's two-pass backward."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

logger = logging.getLogger(__name__)

_LLAMA_MODE = 0
_GEMMA_MODE = 1
_CASTING_MODES = {"llama": _LLAMA_MODE, "gemma": _GEMMA_MODE}
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})
_MAX_FUSED_COLS = 8192
_DW_REDUCE_BLOCK_P = 64
_DW_REDUCE_BLOCK_C = 128

_sm_count_cache: dict[int, int] = {}


def fused_rms_norm_enabled() -> bool:
    """Whether the fused Triton RMSNorm runs on CUDA (``HALO_FUSED_RMS_NORM``, default on)."""
    return env_flag("HALO_FUSED_RMS_NORM", True)


def _device_sm_count(device: torch.device) -> int:
    index = device.index if device.index is not None else torch.cuda.current_device()
    count = _sm_count_cache.get(index)
    if count is None:
        count = int(torch.cuda.get_device_properties(index).multi_processor_count)
        _sm_count_cache[index] = count
    return count


def _as_2d_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    return tensor.reshape(-1, tensor.shape[-1])


def _fwd_launch_config(n_cols: int) -> tuple[int, int, int]:
    """``(BLOCK_N, ROWS_PER_CTA, num_warps)`` keyed only on width so row count changes never recompile."""
    block_n = max(16, triton.next_power_of_2(n_cols))
    if n_cols <= 256:
        return block_n, 8, 4
    if n_cols <= 512:
        return block_n, 4, 4
    if n_cols <= 1024:
        return block_n, 2, 4
    if n_cols <= 4096:
        return block_n, 1, 8
    return block_n, 1, 16


def _bwd_launch_config(n_rows: int, n_cols: int, num_sms: int) -> tuple[int, int, int, int, int]:
    """``(BLOCK_N, ROWS_PER_STEP, num_warps, num_programs, rows_per_prog)`` for persistent weighted backward."""
    block_n = max(16, triton.next_power_of_2(n_cols))
    if n_cols <= 256:
        rows_per_step, num_warps, ctas_per_sm = 8, 4, 4
    elif n_cols <= 512:
        rows_per_step, num_warps, ctas_per_sm = 4, 4, 4
    elif n_cols <= 1024:
        rows_per_step, num_warps, ctas_per_sm = 2, 4, 4
    elif n_cols <= 4096:
        rows_per_step, num_warps, ctas_per_sm = 1, 8, 2
    else:
        rows_per_step, num_warps, ctas_per_sm = 1, 16, 1
    max_programs = max(1, num_sms * ctas_per_sm)
    raw_rows = max(rows_per_step, triton.cdiv(n_rows, max_programs))
    rows_per_prog = triton.cdiv(raw_rows, rows_per_step) * rows_per_step
    num_programs = triton.cdiv(n_rows, rows_per_prog)
    return block_n, rows_per_step, num_warps, num_programs, rows_per_prog


def _resolve_casting_mode(casting_mode: str) -> int:
    mode = _CASTING_MODES.get(casting_mode)
    if mode is None:
        raise ValueError(f"Unknown RMSNorm casting_mode={casting_mode!r}; expected one of {tuple(_CASTING_MODES)}.")
    return mode


def _can_use_fused_rms_norm(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    if not (x.is_cuda and fused_rms_norm_enabled()):
        return False
    if x.ndim < 1 or x.shape[-1] < 1 or x.shape[-1] > _MAX_FUSED_COLS:
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if weight is None:
        return True
    return weight.is_cuda and weight.dtype in _SUPPORTED_DTYPES and weight.ndim == 1 and weight.shape[0] == x.shape[-1]


def _output_dtype(x: torch.Tensor, weight: torch.Tensor | None, mode_id: int) -> torch.dtype:
    if weight is None or mode_id == _GEMMA_MODE:
        return x.dtype
    return torch.result_type(x, weight)


@triton.jit(do_not_specialize=["n_rows", "n_cols", "x_row_stride", "y_row_stride", "eps", "offset"])
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    n_cols,
    x_row_stride,
    y_row_stride,
    eps,
    offset,
    HAS_WEIGHT: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    SAVE_RSTD: tl.constexpr,
    CASTING_MODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < n_cols
    inv_n_cols = 1.0 / n_cols

    if HAS_WEIGHT:
        w_raw = tl.load(w_ptr + cols, mask=col_mask, other=0.0)
        if CASTING_MODE == 1:
            w_f = w_raw.to(tl.float32) + offset if HAS_OFFSET else w_raw.to(tl.float32)
        else:
            w_f = (
                (w_raw.to(tl.float32) + offset).to(w_ptr.dtype.element_ty).to(tl.float32)
                if HAS_OFFSET
                else w_raw.to(tl.float32)
            )

    if ROWS_PER_CTA == 1:
        row = pid
        if row < n_rows:
            x = tl.load(x_ptr + row * x_row_stride + cols, mask=col_mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * inv_n_cols + eps)
            if SAVE_RSTD:
                tl.store(rstd_ptr + row, rstd)
            x_hat = x * rstd
            if HAS_WEIGHT:
                if CASTING_MODE == 0:
                    x_hat = x_hat.to(x_ptr.dtype.element_ty).to(tl.float32)
                y = x_hat * w_f
            else:
                y = x_hat
            tl.store(y_ptr + row * y_row_stride + cols, y.to(y_ptr.dtype.element_ty), mask=col_mask)
    else:
        rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        row_mask = rows < n_rows
        mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + rows[:, None] * x_row_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) * inv_n_cols + eps)
        if SAVE_RSTD:
            tl.store(rstd_ptr + rows, rstd, mask=row_mask)
        x_hat = x * rstd[:, None]
        if HAS_WEIGHT:
            if CASTING_MODE == 0:
                x_hat = x_hat.to(x_ptr.dtype.element_ty).to(tl.float32)
            y = x_hat * w_f[None, :]
        else:
            y = x_hat
        tl.store(y_ptr + rows[:, None] * y_row_stride + cols[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "n_cols", "x_row_stride", "dy_row_stride", "dx_row_stride", "offset"])
def _rms_norm_bwd_dx_only_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    n_cols,
    x_row_stride,
    dy_row_stride,
    dx_row_stride,
    offset,
    HAS_WEIGHT: tl.constexpr,
    HAS_OFFSET: tl.constexpr,
    CASTING_MODE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < n_cols
    inv_n_cols = 1.0 / n_cols

    if HAS_WEIGHT:
        w_raw = tl.load(w_ptr + cols, mask=col_mask, other=0.0)
        if CASTING_MODE == 1:
            w_f = w_raw.to(tl.float32) + offset if HAS_OFFSET else w_raw.to(tl.float32)
        else:
            w_f = (
                (w_raw.to(tl.float32) + offset).to(w_ptr.dtype.element_ty).to(tl.float32)
                if HAS_OFFSET
                else w_raw.to(tl.float32)
            )

    if ROWS_PER_CTA == 1:
        row = pid
        if row < n_rows:
            x = tl.load(x_ptr + row * x_row_stride + cols, mask=col_mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * dy_row_stride + cols, mask=col_mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_hat = x * rstd
            m = dy * w_f if HAS_WEIGHT else dy
            c = tl.sum(m * x_hat, axis=0) * inv_n_cols
            dx = rstd * (m - x_hat * c)
            tl.store(dx_ptr + row * dx_row_stride + cols, dx.to(dx_ptr.dtype.element_ty), mask=col_mask)
    else:
        rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        row_mask = rows < n_rows
        mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + rows[:, None] * x_row_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + rows[:, None] * dy_row_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
        x_hat = x * rstd[:, None]
        m = dy * w_f[None, :] if HAS_WEIGHT else dy
        c = tl.sum(m * x_hat, axis=1) * inv_n_cols
        dx = rstd[:, None] * (m - x_hat * c[:, None])
        tl.store(dx_ptr + rows[:, None] * dx_row_stride + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "n_cols",
        "x_row_stride",
        "dy_row_stride",
        "dx_row_stride",
        "partial_dw_stride",
        "rows_per_prog",
        "offset",
    ]
)
def _rms_norm_bwd_persistent_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    n_rows,
    n_cols,
    x_row_stride,
    dy_row_stride,
    dx_row_stride,
    partial_dw_stride,
    rows_per_prog,
    offset,
    HAS_OFFSET: tl.constexpr,
    CASTING_MODE: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_PER_STEP: tl.constexpr,
):
    pid = tl.program_id(0)
    pid64 = pid.to(tl.int64)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, n_rows)
    row_start64 = pid64 * rows_per_prog

    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < n_cols
    inv_n_cols = 1.0 / n_cols

    w_raw = tl.load(w_ptr + cols, mask=col_mask, other=0.0)
    if CASTING_MODE == 1:
        w_f = w_raw.to(tl.float32) + offset if HAS_OFFSET else w_raw.to(tl.float32)
    else:
        w_f = (w_raw.to(tl.float32) + offset).to(w_raw.dtype).to(tl.float32) if HAS_OFFSET else w_raw.to(tl.float32)

    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    if ROWS_PER_STEP == 1:
        x_row_ptr = x_ptr + row_start64 * x_row_stride + cols
        dy_row_ptr = dy_ptr + row_start64 * dy_row_stride + cols
        dx_row_ptr = dx_ptr + row_start64 * dx_row_stride + cols
        rstd_row_ptr = rstd_ptr + row_start64
        for _ in range(row_start, row_end):
            x = tl.load(x_row_ptr, mask=col_mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_row_ptr, mask=col_mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_row_ptr)
            x_hat = x * rstd
            if CASTING_MODE == 0:
                dw_acc += dy * x_hat.to(x_ptr.dtype.element_ty).to(tl.float32)
            else:
                dw_acc += dy * x_hat
            if COMPUTE_DX:
                m = dy * w_f
                c = tl.sum(m * x_hat, axis=0) * inv_n_cols
                dx = rstd * (m - x_hat * c)
                tl.store(dx_row_ptr, dx.to(dx_ptr.dtype.element_ty), mask=col_mask)
            x_row_ptr += x_row_stride
            dy_row_ptr += dy_row_stride
            dx_row_ptr += dx_row_stride
            rstd_row_ptr += 1
    else:
        row_offs = tl.arange(0, ROWS_PER_STEP)
        row_offs64 = row_offs.to(tl.int64)
        x_tile_ptr = x_ptr + (row_start64 + row_offs64)[:, None] * x_row_stride + cols[None, :]
        dy_tile_ptr = dy_ptr + (row_start64 + row_offs64)[:, None] * dy_row_stride + cols[None, :]
        dx_tile_ptr = dx_ptr + (row_start64 + row_offs64)[:, None] * dx_row_stride + cols[None, :]
        rstd_tile_ptr = rstd_ptr + row_start64 + row_offs64
        x_step = ROWS_PER_STEP * x_row_stride
        dy_step = ROWS_PER_STEP * dy_row_stride
        dx_step = ROWS_PER_STEP * dx_row_stride
        for base_row in range(row_start, row_end, ROWS_PER_STEP):
            row_mask = (base_row + row_offs) < row_end
            mask = row_mask[:, None] & col_mask[None, :]
            x = tl.load(x_tile_ptr, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_tile_ptr, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_tile_ptr, mask=row_mask, other=0.0)
            x_hat = x * rstd[:, None]
            if CASTING_MODE == 0:
                dw_acc += tl.sum(dy * x_hat.to(x_ptr.dtype.element_ty).to(tl.float32), axis=0)
            else:
                dw_acc += tl.sum(dy * x_hat, axis=0)
            if COMPUTE_DX:
                m = dy * w_f[None, :]
                c = tl.sum(m * x_hat, axis=1) * inv_n_cols
                dx = rstd[:, None] * (m - x_hat * c[:, None])
                tl.store(dx_tile_ptr, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            x_tile_ptr += x_step
            dy_tile_ptr += dy_step
            dx_tile_ptr += dx_step
            rstd_tile_ptr += ROWS_PER_STEP

    tl.store(partial_dw_ptr + pid64 * partial_dw_stride + cols, dw_acc, mask=col_mask)


@triton.jit(do_not_specialize=["num_programs", "n_cols", "partial_dw_stride"])
def _rms_norm_dw_reduce_kernel(
    partial_dw_ptr,
    dw_ptr,
    num_programs,
    n_cols,
    partial_dw_stride,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    cols = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    col_mask = cols < n_cols
    p_offs = tl.arange(0, BLOCK_P)
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p0 in range(0, num_programs, BLOCK_P):
        ps = p0 + p_offs
        mask = (ps[:, None] < num_programs) & col_mask[None, :]
        vals = tl.load(
            partial_dw_ptr + ps[:, None].to(tl.int64) * partial_dw_stride + cols[None, :], mask=mask, other=0.0
        )
        acc += tl.sum(vals, axis=0)
    tl.store(dw_ptr + cols, acc.to(dw_ptr.dtype.element_ty), mask=col_mask)


def _rms_norm_forward(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    offset: float,
    mode_id: int,
    *,
    save_rstd: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    orig_shape = x.shape
    x2d = _as_2d_rows(x)
    n_rows, n_cols = x2d.shape
    out_dtype = _output_dtype(x2d, weight, mode_id)
    out = torch.empty((n_rows, n_cols), device=x2d.device, dtype=out_dtype)

    has_weight = weight is not None
    weight_contig = weight.contiguous() if has_weight else None
    rstd = torch.empty((n_rows,), device=x2d.device, dtype=torch.float32) if save_rstd else out

    if n_rows > 0:
        block_n, rows_per_cta, num_warps = _fwd_launch_config(n_cols)
        grid = (triton.cdiv(n_rows, rows_per_cta),)
        _rms_norm_fwd_kernel[grid](
            x2d,
            weight_contig if has_weight else x2d,
            out,
            rstd,
            n_rows,
            n_cols,
            x2d.stride(0),
            out.stride(0),
            eps,
            offset,
            HAS_WEIGHT=has_weight,
            HAS_OFFSET=offset != 0.0,
            SAVE_RSTD=save_rstd,
            CASTING_MODE=mode_id,
            BLOCK_N=block_n,
            ROWS_PER_CTA=rows_per_cta,
            num_warps=num_warps,
        )

    return out.view(orig_shape), x2d, weight_contig, rstd


def _rms_norm_backward(
    x2d: torch.Tensor,
    dy2d: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
    *,
    offset: float,
    mode_id: int,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    has_weight = weight is not None
    n_rows, n_cols = x2d.shape
    dx2d = torch.empty((n_rows, n_cols), device=x2d.device, dtype=x2d.dtype) if needs_dx else None
    dw = torch.zeros((n_cols,), device=x2d.device, dtype=weight.dtype) if (needs_dw and weight is not None) else None

    if n_rows > 0 and (needs_dx or (needs_dw and has_weight)):
        if needs_dw and weight is not None:
            num_sms = _device_sm_count(x2d.device)
            block_n, rows_per_step, num_warps, num_programs, rows_per_prog = _bwd_launch_config(
                n_rows, n_cols, num_sms
            )
            partial_dw = torch.empty((num_programs, n_cols), device=x2d.device, dtype=torch.float32)
            dx_ptr = dx2d if needs_dx else x2d
            dx_stride = dx2d.stride(0) if needs_dx else x2d.stride(0)
            _rms_norm_bwd_persistent_kernel[(num_programs,)](
                x2d,
                dy2d,
                weight,
                rstd,
                dx_ptr,
                partial_dw,
                n_rows,
                n_cols,
                x2d.stride(0),
                dy2d.stride(0),
                dx_stride,
                partial_dw.stride(0),
                rows_per_prog,
                offset,
                HAS_OFFSET=offset != 0.0,
                CASTING_MODE=mode_id,
                COMPUTE_DX=needs_dx,
                BLOCK_N=block_n,
                ROWS_PER_STEP=rows_per_step,
                num_warps=num_warps,
            )
            reduce_grid = (triton.cdiv(n_cols, _DW_REDUCE_BLOCK_C),)
            _rms_norm_dw_reduce_kernel[reduce_grid](
                partial_dw,
                dw,
                num_programs,
                n_cols,
                partial_dw.stride(0),
                BLOCK_P=_DW_REDUCE_BLOCK_P,
                BLOCK_C=_DW_REDUCE_BLOCK_C,
                num_warps=4,
            )
        else:
            block_n, rows_per_cta, num_warps = _fwd_launch_config(n_cols)
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            _rms_norm_bwd_dx_only_kernel[grid](
                x2d,
                dy2d,
                weight if has_weight else x2d,
                rstd,
                dx2d,
                n_rows,
                n_cols,
                x2d.stride(0),
                dy2d.stride(0),
                dx2d.stride(0),
                offset,
                HAS_WEIGHT=has_weight,
                HAS_OFFSET=offset != 0.0,
                CASTING_MODE=mode_id,
                BLOCK_N=block_n,
                ROWS_PER_CTA=rows_per_cta,
                num_warps=num_warps,
            )

    return dx2d, dw


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        offset: float,
        mode_id: int,
    ) -> torch.Tensor:
        out, x2d, weight_contig, rstd = _rms_norm_forward(x, weight, eps, offset, mode_id, save_rstd=True)
        has_weight = weight_contig is not None
        if has_weight:
            ctx.save_for_backward(x2d, weight_contig, rstd)
        else:
            ctx.save_for_backward(x2d, rstd)
        ctx.has_weight = has_weight
        ctx.offset = offset
        ctx.mode_id = mode_id
        ctx.orig_shape = x.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None, None, None, None
        has_weight = ctx.has_weight
        if has_weight:
            x2d, weight, rstd = ctx.saved_tensors
        else:
            x2d, rstd = ctx.saved_tensors
            weight = None

        needs_dx = ctx.needs_input_grad[0]
        needs_dw = has_weight and ctx.needs_input_grad[1]
        dy2d = _as_2d_rows(grad_out)
        dx2d, dw = _rms_norm_backward(
            x2d,
            dy2d,
            weight,
            rstd,
            offset=ctx.offset,
            mode_id=ctx.mode_id,
            needs_dx=needs_dx,
            needs_dw=needs_dw,
        )
        dx = dx2d.view(ctx.orig_shape) if dx2d is not None else None
        return dx, dw, None, None, None


def eager_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    offset: float = 0.0,
    casting_mode: str = "gemma",
) -> torch.Tensor:
    """Reference PyTorch RMSNorm matching Gemma and Llama casting semantics, optional weights and offsets."""
    mode_id = _resolve_casting_mode(casting_mode)
    shape = (x.shape[-1],)
    if mode_id == _LLAMA_MODE:
        normed = torch.nn.functional.rms_norm(x, shape, None, eps)
        if weight is None:
            return normed
        eff_weight = weight + offset if offset != 0.0 else weight
        return eff_weight * normed
    if weight is None:
        return torch.nn.functional.rms_norm(x, shape, None, eps)
    if offset != 0.0 or weight.dtype != x.dtype:
        eff_weight = weight.float() + offset if offset != 0.0 else weight.float()
        return torch.nn.functional.rms_norm(x.float(), shape, eff_weight, eps).type_as(x)
    return torch.nn.functional.rms_norm(x, shape, weight, eps)


def fused_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    offset: float = 0.0,
    casting_mode: str = "gemma",
) -> torch.Tensor:
    """Fused Triton RMSNorm on CUDA (falls back to :func:`eager_rms_norm` on CPU, disabled env flag, or unsupported
    dtype/width)."""
    mode_id = _resolve_casting_mode(casting_mode)
    if _can_use_fused_rms_norm(x, weight):
        needs_grad = torch.is_grad_enabled() and (x.requires_grad or (weight is not None and weight.requires_grad))
        if needs_grad:
            return _FusedRMSNorm.apply(x, weight, float(eps), float(offset), mode_id)
        out, _, _, _ = _rms_norm_forward(x, weight, float(eps), float(offset), mode_id, save_rstd=False)
        return out
    return eager_rms_norm(x, weight, eps, offset=offset, casting_mode=casting_mode)
