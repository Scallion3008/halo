"""Strided 4D Triton unscaled RMSNorm avoiding transpose copies on Muse Glimmer QK-norm."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_rows"])
def _rmsnorm_unscaled_fwd_kernel(
    x_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=1) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd[:, None]

    tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)


@triton.jit(do_not_specialize=["n_rows", "m1", "m2", "dy_s0", "dy_s1", "dy_s2"])
def _rmsnorm_unscaled_bwd_kernel(
    dy_ptr,
    x_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    m1,
    m2,
    dy_s0,
    dy_s1,
    dy_s2,
    n_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]

    i2 = rows % m2
    tmp = rows // m2
    i1 = tmp % m1
    b = tmp // m1

    x_off = rows[:, None] * n_cols + cols[None, :]
    dy_off = (b * dy_s0 + i1 * dy_s1 + i2 * dy_s2)[:, None] + cols[None, :]

    x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + dy_off, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)[:, None]

    x_hat = x * rstd
    dot = tl.sum(dy * x_hat, axis=1, keep_dims=True) / n_cols
    dx = rstd * (dy - x_hat * dot)

    tl.store(dx_ptr + x_off, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _StridedRMSNormUnscaledFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, eps: float) -> torch.Tensor:
        if x.is_contiguous():
            order_bsh = False
            x_ord = x
        elif x.transpose(1, 2).is_contiguous():
            order_bsh = True
            x_ord = x.transpose(1, 2)
        else:
            order_bsh = False
            x_ord = x.contiguous()

        b, m1, m2, n_cols = x_ord.shape
        n_rows = b * m1 * m2
        block_d = triton.next_power_of_2(n_cols)
        block_m = 8 if block_d <= 256 else 4

        y_ord = torch.empty_like(x_ord)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(n_rows, block_m),)
        _rmsnorm_unscaled_fwd_kernel[grid](
            x_ord,
            y_ord,
            rstd,
            n_rows,
            n_cols=n_cols,
            eps=eps,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(x_ord, rstd)
        ctx.order_bsh = order_bsh
        ctx.block_m = block_m
        ctx.block_d = block_d
        return y_ord.transpose(1, 2) if order_bsh else y_ord

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, None]:
        x_ord, rstd = ctx.saved_tensors
        dy_ord = dy.transpose(1, 2) if ctx.order_bsh else dy
        if dy_ord.stride(-1) != 1:
            dy_ord = dy_ord.contiguous()

        b, m1, m2, n_cols = x_ord.shape
        n_rows = b * m1 * m2
        dx_ord = torch.empty_like(x_ord)
        grid = (triton.cdiv(n_rows, ctx.block_m),)
        _rmsnorm_unscaled_bwd_kernel[grid](
            dy_ord,
            x_ord,
            rstd,
            dx_ord,
            n_rows,
            m1,
            m2,
            dy_ord.stride(0),
            dy_ord.stride(1),
            dy_ord.stride(2),
            n_cols=n_cols,
            BLOCK_M=ctx.block_m,
            BLOCK_D=ctx.block_d,
            num_warps=4,
        )
        return (dx_ord.transpose(1, 2) if ctx.order_bsh else dx_ord), None


def strided_rmsnorm_unscaled(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply unscaled RMSNorm to a 4D CUDA tensor without forcing a transpose copy."""
    return _StridedRMSNormUnscaledFn.apply(x, eps)
