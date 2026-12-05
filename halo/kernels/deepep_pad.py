"""Single-launch stride-aware Triton zero-padding on the trailing feature dimension for DeepEP wire alignment."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PAD_BLOCK_C = 1024
_PAD_ROWS = 4
_PAD_ALIGN_ELEMS = 8
_WARMUP_ROWS = 16


# ``n_rows`` and ``row_stride`` vary across dispatch/combine and contiguous vs sliced views; unspecialized, one
# warmed binary serves both layouts without mid-step compilation.
@triton.jit(do_not_specialize=["n_rows", "row_stride"])
def _pad_hidden_kernel(
    src_ptr,
    out_ptr,
    n_rows,
    hidden,
    padded_hidden,
    row_stride,
    ALIGNED_STRIDE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64 row offsets, as n_rows * row_stride can exceed 2**31 on long-context dispatches.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_col_mask = cols < hidden
    out_col_mask = cols < padded_hidden
    padded_i64 = padded_hidden.to(tl.int64)
    row_stride_i64 = row_stride.to(tl.int64)
    if ALIGNED_STRIDE:
        stride_units = row_stride_i64 // 8
        padded_units = padded_i64 // 8
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_valid = row < n_rows
        if ALIGNED_STRIDE:
            src_row_off = (row * stride_units) * 8
            out_row_off = (row * padded_units) * 8
        else:
            src_row_off = row * row_stride_i64
            out_row_off = row * padded_i64
        vals = tl.load(src_ptr + src_row_off + cols, mask=row_valid & in_col_mask, other=0)
        tl.store(out_ptr + out_row_off + cols, vals, mask=row_valid & out_col_mask)


def pad_hidden_dim(x: torch.Tensor, padded_hidden: int) -> torch.Tensor:
    """Zero-pad ``x``'s trailing dimension from ``hidden`` to ``padded_hidden`` in one pass. Reads 2D row-strided CUDA
    tensors (``stride(-1) == 1``) in place without a leading ``.contiguous()`` copy."""
    hidden = x.shape[-1]
    if padded_hidden < hidden:
        raise ValueError(f"padded_hidden ({padded_hidden}) must be >= hidden ({hidden}).")
    if padded_hidden == hidden:
        return x.contiguous()
    if not x.is_cuda:
        out = x.new_empty((*x.shape[:-1], padded_hidden))
        out[..., :hidden].copy_(x)
        out[..., hidden:].zero_()
        return out

    orig_shape = x.shape
    x_2d = x if (x.ndim == 2 and x.stride(-1) == 1) else x.contiguous().view(-1, hidden)
    n_rows = x_2d.shape[0]
    out = torch.empty((n_rows, padded_hidden), device=x.device, dtype=x.dtype)
    if n_rows > 0:
        row_stride = x_2d.stride(0)
        aligned = (row_stride % _PAD_ALIGN_ELEMS == 0) and (padded_hidden % _PAD_ALIGN_ELEMS == 0)
        grid = (triton.cdiv(n_rows, _PAD_ROWS), triton.cdiv(padded_hidden, _PAD_BLOCK_C))
        _pad_hidden_kernel[grid](
            x_2d,
            out,
            n_rows,
            hidden,
            padded_hidden,
            row_stride,
            ALIGNED_STRIDE=aligned,
            BLOCK_C=_PAD_BLOCK_C,
            ROWS=_PAD_ROWS,
            num_warps=4,
        )
    return out.view(*orig_shape[:-1], padded_hidden)


def warm_pad_hidden_dim(hidden: int, padded_hidden: int, *, device: torch.device, dtype: torch.dtype) -> None:
    """Precompile :func:`_pad_hidden_kernel` for ``(hidden, padded_hidden)`` ahead of the first DeepEP dispatch."""
    if padded_hidden <= hidden or device.type != "cuda":
        return
    wide = torch.zeros((_WARMUP_ROWS, padded_hidden), device=device, dtype=dtype)
    pad_hidden_dim(wide[:, :hidden], padded_hidden)
    if hidden % _PAD_ALIGN_ELEMS != 0:
        pad_hidden_dim(torch.zeros((_WARMUP_ROWS, hidden), device=device, dtype=dtype), padded_hidden)
