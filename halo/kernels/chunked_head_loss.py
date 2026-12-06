"""Coarse-chunked fused linear and softcapped cross-entropy for large-vocabulary causal LM heads.
Each chunk projects once through the head and runs a deterministic, zero-atomic Triton pass computing loss,
argmax and in-place logit gradients without materializing the full ``[N, V]`` logits plane."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Target byte budget for the working [chunk_rows, V] logits/dlogits buffer (1 GiB -> 2048 rows at V=262k bf16).
_CHUNK_BYTES = 1024 * 1024 * 1024
_MIN_CHUNK_ROWS = 512
_MAX_CHUNK_ROWS = 4096
_CHUNK_ALIGN = 128
_MAX_BLOCK_V = 4096
_ALIGN_BYTES = 16
_TENSOR_CORE_DTYPES = (torch.float16, torch.bfloat16)
_LOG2_E = tl.constexpr(1.4426950408889634)
_LN_2 = tl.constexpr(0.6931471805599453)


def head_ce_chunk_rows(vocab_size: int, dtype: torch.dtype) -> int:
    """Coarse row chunk size keeping the ``[chunk_rows, V]`` working buffer near 1 GiB and 128-aligned for GEMMs."""
    raw_rows = _CHUNK_BYTES // max(vocab_size * dtype.itemsize, 1)
    aligned = (raw_rows // _CHUNK_ALIGN) * _CHUNK_ALIGN
    return max(_MIN_CHUNK_ROWS, min(_MAX_CHUNK_ROWS, aligned))


def _triton_block_and_warps(n_cols: int) -> tuple[int, int]:
    block_v = min(_MAX_BLOCK_V, triton.next_power_of_2(max(n_cols, 16)))
    if block_v >= 512:
        return block_v, 4
    return block_v, 2


@triton.jit
def _fast_tanh(x):
    """Hardware MUFU ``tanh.approx.f32`` (~1-2 ULP error), replacing libdevice's multi-branch software ``tanhf``."""
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


# ``n_rows`` and ``n_cols`` vary across chunks and vocabularies; unaligned target slices (``labels[:, 1:]``) share
# one compiled binary instead of recompiling per alignment.
@triton.jit(
    do_not_specialize=["n_rows", "n_cols"],
    do_not_specialize_on_alignment=["targets_ptr", "losses_ptr"],
)
def _softcap_ce_fwd_bwd_kernel(
    logits_ptr,
    bias_ptr,
    targets_ptr,
    losses_ptr,
    predicted_ptr,
    inv_denom_ptr,
    n_rows,
    n_cols,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_BIAS: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    RETURN_PREDICTED: tl.constexpr,
    EVEN_N_COLS: tl.constexpr,
    ROW_ALIGNED: tl.constexpr,
    ALIGN_ELEMS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # int64, as n_rows * n_cols can exceed 2**31 on large vocabularies.
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_offset = row * n_cols
    if ROW_ALIGNED:
        row_offset = tl.multiple_of(row_offset, ALIGN_ELEMS)
    row_ptr = logits_ptr + row_offset
    offs_b = tl.arange(0, BLOCK_V).to(tl.int32)

    if target == ignore_index:
        tl.store(losses_ptr + row, tl.full([], 0.0, tl.float32))
        if RETURN_PREDICTED:
            tl.store(predicted_ptr + row, tl.full([], -1, tl.int64))
        if WRITE_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
            for col_start in range(0, n_cols, BLOCK_V):
                cols = col_start + offs_b
                if EVEN_N_COLS:
                    tl.store(row_ptr + cols, zeros)
                else:
                    tl.store(row_ptr + cols, zeros, mask=cols < n_cols)
        return

    m_i = tl.full([], float("-inf"), tl.float32)
    d_i = tl.full([], 0.0, tl.float32)
    best_col = tl.full([], 0, tl.int32)
    softcap_log2e = softcap * _LOG2_E

    for col_start in range(0, n_cols, BLOCK_V):
        cols = col_start + offs_b
        if EVEN_N_COLS:
            x = tl.load(row_ptr + cols).to(tl.float32)
            if HAS_BIAS:
                x = x + tl.load(bias_ptr + cols).to(tl.float32)
        else:
            col_mask = cols < n_cols
            x = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                x = x + tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        if HAS_LOGIT_SCALE:
            x = x * logit_scale
        z = _fast_tanh(x * inv_softcap) * softcap_log2e if HAS_SOFTCAP else x * _LOG2_E
        if not EVEN_N_COLS:
            z = tl.where(col_mask, z, float("-inf"))
        block_max = tl.max(z, axis=0)
        if RETURN_PREDICTED:
            is_max = (z == block_max) if EVEN_N_COLS else ((z == block_max) & col_mask)
            tile_best = tl.min(tl.where(is_max, cols, n_cols), axis=0).to(tl.int32)
            best_col = tl.where(block_max > m_i, tile_best, best_col)
        m_new = tl.maximum(m_i, block_max)
        decay = tl.where(m_i == m_new, 1.0, tl.exp2(m_i - m_new))
        exp_z = tl.exp2(z - m_new)
        if not EVEN_N_COLS:
            exp_z = tl.where(col_mask, exp_z, 0.0)
        d_i = d_i * decay + tl.sum(exp_z, axis=0)
        m_i = m_new

    lse_log2 = m_i + tl.math.log2(d_i)
    lse = lse_log2 * _LN_2
    target_val = tl.load(row_ptr + target).to(tl.float32)
    if HAS_BIAS:
        target_val = target_val + tl.load(bias_ptr + target).to(tl.float32)
    if HAS_LOGIT_SCALE:
        target_val = target_val * logit_scale
    if HAS_SOFTCAP:
        target_val = _fast_tanh(target_val * inv_softcap) * softcap
    tl.store(losses_ptr + row, lse - target_val)
    if RETURN_PREDICTED:
        tl.store(predicted_ptr + row, best_col.to(tl.int64))

    if WRITE_GRAD:
        grad_scale = tl.load(inv_denom_ptr).to(tl.float32)
        if HAS_LOGIT_SCALE:
            grad_scale = grad_scale * logit_scale
        target_i32 = target.to(tl.int32)
        for col_start in range(0, n_cols, BLOCK_V):
            cols = col_start + offs_b
            if EVEN_N_COLS:
                x = tl.load(row_ptr + cols).to(tl.float32)
                if HAS_BIAS:
                    x = x + tl.load(bias_ptr + cols).to(tl.float32)
            else:
                col_mask = cols < n_cols
                x = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    x = x + tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            if HAS_LOGIT_SCALE:
                x = x * logit_scale
            if HAS_SOFTCAP:
                t = _fast_tanh(x * inv_softcap)
                probs = tl.exp2(tl.fma(t, softcap_log2e, -lse_log2))
                scale = grad_scale * tl.fma(-t, t, 1.0)
            else:
                probs = tl.exp2(tl.fma(x, _LOG2_E, -lse_log2))
                scale = grad_scale
            grad = (probs - tl.where(cols == target_i32, 1.0, 0.0)) * scale
            if EVEN_N_COLS:
                tl.store(row_ptr + cols, grad.to(logits_ptr.dtype.element_ty))
            else:
                tl.store(row_ptr + cols, grad.to(logits_ptr.dtype.element_ty), mask=col_mask)


def _compute_inv_denom(
    targets: torch.Tensor, ignore_index: int, num_items_in_batch: int | torch.Tensor | None
) -> torch.Tensor:
    """0-d fp32 reciprocal denominator on ``targets.device``, with zero host sync and 0.0 when empty."""
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.detach().to(device=targets.device, dtype=torch.float32)
            if isinstance(num_items_in_batch, torch.Tensor)
            else targets.new_tensor(float(num_items_in_batch), dtype=torch.float32)
        )
        return torch.where(denom > 0, 1.0 / denom.clamp_min(1.0), denom.new_zeros(()))
    num_valid = (targets != ignore_index).sum(dtype=torch.float32)
    return torch.where(num_valid > 0, 1.0 / num_valid.clamp_min(1.0), num_valid.new_zeros(()))


def _chunked_head_ce_cuda_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    softcap: float | None,
    logit_scale: float | None,
    hidden_scale: float | None,
    inv_denom: torch.Tensor,
    needs_hidden_grad: bool,
    needs_weight_grad: bool,
    needs_bias_grad: bool,
    return_predicted_tokens: bool,
    chunk_rows: int | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    bool,
]:
    """Run coarse-chunked projection, Triton softcap+CE and (when requested) input/weight gradient GEMMs."""
    device = hidden.device
    compute_dtype = (
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type) and hidden.dtype != torch.float64
        else hidden.dtype
    )

    with torch.autocast(device.type, enabled=False):
        w_compute = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        if not w_compute.is_contiguous():
            w_compute = w_compute.contiguous()
        b_compute = None
        if bias is not None:
            b_compute = bias if bias.dtype == compute_dtype else bias.to(compute_dtype)
            if not b_compute.is_contiguous():
                b_compute = b_compute.contiguous()

        n_rows, hidden_size = hidden.shape
        vocab_size = w_compute.shape[0]
        rows_per_chunk = head_ce_chunk_rows(vocab_size, compute_dtype) if chunk_rows is None else chunk_rows
        write_grad = needs_hidden_grad or needs_weight_grad or needs_bias_grad

        # Defer 1/denom to backward only for fp16 so small non-target probabilities do not flush to zero.
        defer_inv_denom = compute_dtype == torch.float16
        kernel_inv_denom = inv_denom.new_ones(()) if defer_inv_denom else inv_denom

        losses = torch.empty((n_rows,), device=device, dtype=torch.float32)
        predicted = (
            torch.empty((n_rows,), device=device, dtype=torch.long)
            if return_predicted_tokens
            else targets.new_empty(0, dtype=torch.long)
        )
        grad_hidden = (
            torch.empty((n_rows, hidden_size), device=device, dtype=hidden.dtype) if needs_hidden_grad else None
        )
        grad_weight = torch.empty(weight.shape, device=device, dtype=weight.dtype) if needs_weight_grad else None
        grad_bias = (
            torch.zeros(bias.shape, device=device, dtype=torch.float32)
            if needs_bias_grad and bias is not None
            else None
        )
        logits_buf = torch.empty((min(n_rows, rows_per_chunk), vocab_size), device=device, dtype=compute_dtype)

        block_v, num_warps = _triton_block_and_warps(vocab_size)
        even_n_cols = vocab_size % block_v == 0
        align_elems = max(_ALIGN_BYTES // compute_dtype.itemsize, 1)
        row_aligned = (vocab_size % align_elems == 0) and (logits_buf.data_ptr() % _ALIGN_BYTES == 0)
        has_bias = b_compute is not None
        has_logit_scale = logit_scale is not None
        has_softcap = softcap is not None
        logit_scale_val = 1.0 if logit_scale is None else float(logit_scale)
        softcap_val = 1.0 if softcap is None else abs(float(softcap))
        inv_softcap_val = 1.0 / softcap_val

        for start in range(0, n_rows, rows_per_chunk):
            end = min(start + rows_per_chunk, n_rows)
            rows = end - start
            h_chunk = hidden[start:end]
            if h_chunk.dtype != compute_dtype:
                h_chunk = h_chunk.to(compute_dtype)
            elif not h_chunk.is_contiguous():
                h_chunk = h_chunk.contiguous()
            if hidden_scale is not None:
                h_chunk = h_chunk * hidden_scale

            logits = logits_buf[:rows]
            torch.mm(h_chunk, w_compute.t(), out=logits)

            t_chunk = targets[start:end]
            if not t_chunk.is_contiguous():
                t_chunk = t_chunk.contiguous()

            _softcap_ce_fwd_bwd_kernel[(rows,)](
                logits,
                b_compute,
                t_chunk,
                losses[start:end],
                predicted[start:end] if return_predicted_tokens else None,
                kernel_inv_denom,
                rows,
                vocab_size,
                ignore_index,
                logit_scale_val,
                softcap_val,
                inv_softcap_val,
                HAS_BIAS=has_bias,
                HAS_LOGIT_SCALE=has_logit_scale,
                HAS_SOFTCAP=has_softcap,
                WRITE_GRAD=write_grad,
                RETURN_PREDICTED=return_predicted_tokens,
                EVEN_N_COLS=even_n_cols,
                ROW_ALIGNED=row_aligned,
                ALIGN_ELEMS=align_elems,
                BLOCK_V=block_v,
                num_warps=num_warps,
                num_stages=2,
            )

            if grad_hidden is not None:
                gh_slice = grad_hidden[start:end]
                if gh_slice.dtype == compute_dtype:
                    torch.mm(logits, w_compute, out=gh_slice)
                elif gh_slice.dtype == torch.float32 and compute_dtype in _TENSOR_CORE_DTYPES:
                    torch.mm(logits, w_compute, out_dtype=torch.float32, out=gh_slice)
                else:
                    gh_slice.copy_(torch.mm(logits, w_compute))
                if hidden_scale is not None:
                    gh_slice.mul_(hidden_scale)

            if grad_weight is not None:
                if grad_weight.dtype == compute_dtype:
                    if start == 0:
                        torch.mm(logits.t(), h_chunk, out=grad_weight)
                    else:
                        grad_weight.addmm_(logits.t(), h_chunk)
                elif grad_weight.dtype == torch.float32 and compute_dtype in _TENSOR_CORE_DTYPES:
                    if start == 0:
                        torch.mm(logits.t(), h_chunk, out_dtype=torch.float32, out=grad_weight)
                    else:
                        torch.addmm(grad_weight, logits.t(), h_chunk, out_dtype=torch.float32, out=grad_weight)
                else:
                    chunk_gw = torch.mm(logits.t(), h_chunk)
                    if start == 0:
                        grad_weight.copy_(chunk_gw)
                    else:
                        grad_weight.add_(chunk_gw)

            if grad_bias is not None:
                grad_bias.add_(logits.sum(dim=0, dtype=torch.float32))

        del logits_buf
        loss = losses.sum(dtype=torch.float32) * inv_denom
        if grad_bias is not None and bias is not None:
            grad_bias = grad_bias.to(bias.dtype)

    return loss, predicted, grad_hidden, grad_weight, grad_bias, defer_inv_denom


class _ChunkedHeadCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        ignore_index: int,
        softcap: float | None,
        logit_scale: float | None,
        hidden_scale: float | None,
        inv_denom: torch.Tensor,
        needs_hidden_grad: bool,
        needs_weight_grad: bool,
        needs_bias_grad: bool,
        return_predicted_tokens: bool,
        chunk_rows: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss, predicted, grad_hidden, grad_weight, grad_bias, defer_inv_denom = _chunked_head_ce_cuda_forward(
            hidden,
            weight,
            bias,
            targets,
            ignore_index=ignore_index,
            softcap=softcap,
            logit_scale=logit_scale,
            hidden_scale=hidden_scale,
            inv_denom=inv_denom,
            needs_hidden_grad=needs_hidden_grad,
            needs_weight_grad=needs_weight_grad,
            needs_bias_grad=needs_bias_grad,
            return_predicted_tokens=return_predicted_tokens,
            chunk_rows=chunk_rows,
        )
        ctx.save_for_backward(grad_hidden, grad_weight, grad_bias, inv_denom if defer_inv_denom else None)
        ctx.mark_non_differentiable(predicted)
        return loss, predicted

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, _grad_predicted: torch.Tensor | None):
        grad_hidden, grad_weight, grad_bias, deferred_inv_denom = ctx.saved_tensors
        scale = grad_loss.to(torch.float32)
        if deferred_inv_denom is not None:
            scale = scale * deferred_inv_denom
        if grad_hidden is not None:
            grad_hidden.mul_(scale.to(grad_hidden.dtype))
        if grad_weight is not None:
            grad_weight.mul_(scale.to(grad_weight.dtype))
        if grad_bias is not None:
            grad_bias.mul_(scale.to(grad_bias.dtype))
        return (
            grad_hidden,
            grad_weight,
            grad_bias,
            None,
            None,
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


def _eager_chunked_head_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    softcap: float | None,
    logit_scale: float | None,
    hidden_scale: float | None,
    inv_denom: torch.Tensor,
    return_predicted_tokens: bool,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows = hidden.shape[0]
    if n_rows == 0 or weight.shape[0] == 0:
        loss = hidden.sum(dtype=torch.float32) * 0.0
        predicted = targets.new_empty(0, dtype=torch.long) if return_predicted_tokens else None
        return loss, predicted

    rows_per_chunk = head_ce_chunk_rows(weight.shape[0], hidden.dtype) if chunk_rows is None else chunk_rows
    total = hidden.new_zeros((), dtype=torch.float32)
    predicted_chunks: list[torch.Tensor] = []
    for start in range(0, n_rows, rows_per_chunk):
        end = min(start + rows_per_chunk, n_rows)
        h_chunk = hidden[start:end]
        if hidden_scale is not None:
            h_chunk = h_chunk * hidden_scale
        logits = F.linear(h_chunk, weight, bias).to(torch.float32)
        if logit_scale is not None:
            logits = logits * logit_scale
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        t_chunk = targets[start:end]
        if return_predicted_tokens:
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                predicted_chunks.append(torch.where(t_chunk == ignore_index, -1, pred))
        total = total + F.cross_entropy(logits, t_chunk, ignore_index=ignore_index, reduction="sum")
    loss = total * inv_denom
    predicted = torch.cat(predicted_chunks) if return_predicted_tokens else None
    return loss, predicted


def chunked_head_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    ignore_index: int = LABEL_IGNORE_INDEX,
    softcap: float | None = None,
    logit_scale: float | None = None,
    hidden_scale: float | None = None,
    vocab_size: int | None = None,
    num_items_in_batch: int | torch.Tensor | None = None,
    frozen_head: bool = False,
    return_predicted_tokens: bool = False,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Coarse-chunked cross-entropy over ``softcap(logit_scale * (hidden_scale * hidden @ weight.T + bias))`` with
    optional vocabulary cut to ``vocab_size``. Runs a deterministic Triton kernel per chunk on CUDA and an eager
    chunked fallback on CPU, returning ``(loss, predicted_tokens_or_none)``."""
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    flat_targets = targets.reshape(-1)
    if flat_hidden.shape[0] != flat_targets.shape[0]:
        raise ValueError(
            f"hidden rows ({flat_hidden.shape[0]}) and targets ({flat_targets.shape[0]}) must match in "
            "chunked_head_cross_entropy"
        )
    if flat_hidden.shape[-1] != weight.shape[-1]:
        raise ValueError(
            f"hidden width ({flat_hidden.shape[-1]}) and weight width ({weight.shape[-1]}) must match in "
            "chunked_head_cross_entropy"
        )
    if vocab_size is not None and vocab_size < weight.shape[0]:
        weight = weight[:vocab_size]
        if bias is not None:
            bias = bias[:vocab_size]
    if frozen_head:
        weight = weight.detach()
        if bias is not None:
            bias = bias.detach()

    inv_denom = _compute_inv_denom(flat_targets, ignore_index, num_items_in_batch)

    if not flat_hidden.is_cuda or flat_targets.numel() == 0 or weight.shape[0] == 0:
        loss, predicted = _eager_chunked_head_ce(
            flat_hidden,
            weight,
            bias,
            flat_targets,
            ignore_index=ignore_index,
            softcap=softcap,
            logit_scale=logit_scale,
            hidden_scale=hidden_scale,
            inv_denom=inv_denom,
            return_predicted_tokens=return_predicted_tokens,
            chunk_rows=chunk_rows,
        )
        return loss, None if predicted is None else predicted.reshape(targets.shape)

    grad_enabled = torch.is_grad_enabled()
    needs_hidden_grad = grad_enabled and flat_hidden.requires_grad
    needs_weight_grad = grad_enabled and weight.requires_grad
    needs_bias_grad = grad_enabled and bias is not None and bias.requires_grad

    if not (needs_hidden_grad or needs_weight_grad or needs_bias_grad):
        loss, predicted, _, _, _, _ = _chunked_head_ce_cuda_forward(
            flat_hidden,
            weight,
            bias,
            flat_targets,
            ignore_index=ignore_index,
            softcap=softcap,
            logit_scale=logit_scale,
            hidden_scale=hidden_scale,
            inv_denom=inv_denom,
            needs_hidden_grad=False,
            needs_weight_grad=False,
            needs_bias_grad=False,
            return_predicted_tokens=return_predicted_tokens,
            chunk_rows=chunk_rows,
        )
    else:
        loss, predicted = _ChunkedHeadCEFunction.apply(
            flat_hidden,
            weight,
            bias,
            flat_targets,
            ignore_index,
            softcap,
            logit_scale,
            hidden_scale,
            inv_denom,
            needs_hidden_grad,
            needs_weight_grad,
            needs_bias_grad,
            return_predicted_tokens,
            chunk_rows,
        )
    return loss, predicted.reshape(targets.shape) if return_predicted_tokens else None
