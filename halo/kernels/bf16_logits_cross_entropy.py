"""Liger's Triton cross-entropy over a bf16 logits plane without its fp32 copy: the loss, each row's argmax hit and the
bf16 logit gradient carry the bits of ``LigerCrossEntropyFunction`` over ``logits.float()`` and of the copy's backward.
The forward keeps each row's max and exp-sum; the backward recomputes the gradient into the logits in place."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.kernels.triton_launch import launch

# Liger's: its kernel takes e^x as 2^(x·log2 e).
_LOG2_E = tl.constexpr(1.4426950408889634)
# Liger's block over the vocabulary on CUDA and its warps for an fp32 plane; with the load width below they fix the
# order its block sums reduce in.
_MAX_BLOCK = 32768
_NUM_WARPS = 32


# The target count changes every step: specialized, a step could compile a new variant mid-run.
@triton.jit(do_not_specialize=["row_stride", "n_non_ignore"])
def _forward_kernel(
    x_ptr,
    row_stride,
    y_ptr,
    loss_ptr,
    stats_ptr,
    hit_ptr,
    n_cols,
    n_non_ignore,
    ignore_index,
    VEC: tl.constexpr,
    MEAN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Liger's first pass, with its token-accuracy argmax. Triton loads a 16-byte-aligned fp32 row 4 to a thread and an
    # unaligned one 1 to a thread; a row offset of VEC elements gives these bf16 loads that width, so each thread holds
    # the elements Liger's does and every tl.sum adds them in its order.
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(y_ptr + row)
    if y == ignore_index:
        return
    x_ptr += row * (row_stride * VEC)
    m = float("-inf")
    d = 0.0
    argmax_idx = 0
    ori_x_y = tl.load(x_ptr + y).cast(tl.float32)
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets, mask=offsets < n_cols, other=float("-inf")).cast(tl.float32)
        block_max = tl.max(x)
        # Only a block that raises the running max moves the argmax: the first column holding it.
        if block_max > m:
            argmax_idx = tl.min(tl.where(x == block_max, offsets, n_cols))
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp2((m - m_new) * _LOG2_E) + tl.sum(tl.exp2((x - m_new) * _LOG2_E))
        m = m_new
    lse = m + tl.log(d)
    loss = lse - ori_x_y
    z_loss = 0.0 * lse * lse
    if MEAN:
        loss = loss / n_non_ignore
        z_loss = z_loss / n_non_ignore
    loss += z_loss
    tl.store(loss_ptr + row, loss)
    tl.store(stats_ptr + 2 * row, m)
    tl.store(stats_ptr + 2 * row + 1, d)
    tl.store(hit_ptr + row, argmax_idx == y)


@triton.jit(do_not_specialize=["n_non_ignore"])
def _backward_kernel(
    x_ptr,
    row_stride,
    y_ptr,
    stats_ptr,
    grad_output_ptr,
    n_cols,
    n_non_ignore,
    ignore_index,
    MEAN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Liger's second pass and its target fix-up, then element_mul's scale and the bf16 copy's rounding, in place.
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(y_ptr + row)
    x_ptr += row * row_stride
    grad_output = tl.load(grad_output_ptr)
    if y == ignore_index:
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            zeros = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
            tl.store(x_ptr + offsets, (zeros * grad_output).to(x_ptr.dtype.element_ty), mask=offsets < n_cols)
        return
    m = tl.load(stats_ptr + 2 * row)
    d = tl.load(stats_ptr + 2 * row + 1)
    lse = m + tl.log(d)
    ori_x_y = tl.load(x_ptr + y).cast(tl.float32)
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets, mask=offsets < n_cols, other=float("-inf")).cast(tl.float32)
        x = tl.exp2((x - m) * _LOG2_E) / d
        x += 0.0 * lse * x
        if MEAN:
            x = x / n_non_ignore
        tl.store(x_ptr + offsets, (x * grad_output).to(x_ptr.dtype.element_ty), mask=offsets < n_cols)
    # The loop's store to the target column lands before this one.
    tl.debug_barrier()
    dx_y = tl.exp2((ori_x_y - m) * _LOG2_E) / d
    dx_y += 0.0 * lse * dx_y
    dx_y += -1.0
    if MEAN:
        dx_y = dx_y / n_non_ignore
    tl.store(x_ptr + y, (dx_y * grad_output).to(x_ptr.dtype.element_ty))


class _Bf16LogitsCrossEntropy(Function):
    @staticmethod
    def forward(ctx, logits, targets, ignore_index, n_non_ignore, mean):
        rows, vocab = logits.shape
        block = min(_MAX_BLOCK, triton.next_power_of_2(vocab))
        # Liger's fp32 copy is contiguous, so its row stride is the vocabulary, aligned to 16 bytes exactly when Triton
        # specializes it as a multiple of 16.
        vec = 4 if vocab % 16 == 0 else 1
        loss_rows = torch.zeros(rows, dtype=torch.float32, device=logits.device)
        stats = torch.empty((rows, 2), dtype=torch.float32, device=logits.device)
        hits = torch.zeros(rows, dtype=torch.bool, device=logits.device)
        if rows:
            launch(
                _forward_kernel,
                (rows,),
                logits,
                vocab // vec,
                targets,
                loss_rows,
                stats,
                hits,
                vocab,
                n_non_ignore,
                ignore_index,
                VEC=vec,
                MEAN=mean,
                BLOCK_SIZE=block,
                num_warps=_NUM_WARPS,
            )
        ctx.save_for_backward(logits, targets, stats)
        ctx.args = (vocab, n_non_ignore, ignore_index, mean, block)
        ctx.mark_non_differentiable(hits)
        return torch.sum(loss_rows), hits

    @staticmethod
    def backward(ctx, grad_loss, _grad_hits):
        logits, targets, stats = ctx.saved_tensors
        vocab, n_non_ignore, ignore_index, mean, block = ctx.args
        if logits.shape[0]:
            launch(
                _backward_kernel,
                (logits.shape[0],),
                logits,
                vocab,
                targets,
                stats,
                grad_loss.contiguous(),
                vocab,
                n_non_ignore,
                ignore_index,
                MEAN=mean,
                BLOCK_SIZE=block,
                num_warps=_NUM_WARPS,
            )
        return logits, None, None, None, None


def bf16_logits_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, *, ignore_index: int, n_non_ignore: int, mean: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Liger's cross-entropy over contiguous bf16 ``logits`` ``[N, V]`` and ``targets`` ``[N]``, summed over the rows or,
    under ``mean``, each row divided by ``n_non_ignore`` first, and each row's hit, whether its first argmax is its
    target (``False`` on an ignored row). The backward writes the logits' gradient over ``logits``, which nothing may
    read after this call."""
    return _Bf16LogitsCrossEntropy.apply(logits, targets.contiguous(), ignore_index, n_non_ignore, mean)
