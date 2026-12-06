"""Causal self-attention for heads past FlashAttention's widest (head_dim 512), in chunks of query rows: cuBLAS takes
the score and value products, Triton each chunk's softmax statistics, its output normalization and, in the backward,
the probability and score-gradient tiles, so no fp32 score or score-gradient matrix of the backward reaches memory.
The backward's row sums read the forward's output with its bf16 rounding residual, which keeps dq and dk at the
accuracy of an fp32 output."""

import math

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels.fp32_matmul import bmm_fp32

# Query rows per chunk; the scores of one chunk against its key prefix are the largest buffer either pass holds.
CHUNK_ROWS = 512
# One query row's fp32 scores sit in registers in the forward, which spill past this many keys.
MAX_SEQ = 16384
_LOG2E = math.log2(math.e)
# The backward tile kernel's [rows, keys] tile and its step over the head dim.
_TILE = 128
_TILE_DIM = 64


@triton.jit
def _softmax_row_stats(
    scores, probs, lse, inv_sum, stop, start, rows_per_head, heads_per_group, seq, scale_log2e, BLOCK: tl.constexpr
):
    """One query row's fp32 scores in registers (``BLOCK >= stop``): its unnormalized probabilities exp(s - max), whose
    largest entry is exactly 1, its base-2 log-sum-exp into ``lse [B*H, seq]`` and the reciprocal of its sum."""
    row = tl.program_id(0)
    pos = start + row % rows_per_head
    head = (row // rows_per_head) % heads_per_group
    group = row // (rows_per_head * heads_per_group)
    offset = row.to(tl.int64) * stop
    cols = tl.arange(0, BLOCK)
    x = tl.load(scores + offset + cols, mask=cols <= pos, other=float("-inf")) * scale_log2e
    peak = tl.max(x, 0)
    p = tl.exp2(x - peak)
    total = tl.sum(p, 0)
    tl.store(probs + offset + cols, p.to(probs.dtype.element_ty), mask=cols < stop)
    tl.store(lse + (group * heads_per_group + head).to(tl.int64) * seq + pos, peak + tl.log2(total))
    tl.store(inv_sum + row, 1.0 / total)


@triton.jit
def _normalized_output(
    acc, inv_sum, out, residual, start, rows_per_head, seq,
    H: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr,
):  # fmt: skip
    """A chunk's fp32 rows of P~ V, ordered (batch, KV head, head in group, row), divided by their sums into ``out``
    ``[B, S, H, D]`` and the bf16 rounding of that into ``residual``."""
    GROUP: tl.constexpr = H // HKV
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    kv_group = rows // (GROUP * rows_per_head)
    head = (kv_group % HKV) * GROUP + (rows // rows_per_head) % GROUP
    pos = start + rows % rows_per_head
    cols = tl.arange(0, D)
    value = tl.load(acc + rows.to(tl.int64)[:, None] * D + cols[None, :]) * tl.load(inv_sum + rows)[:, None]
    rounded = value.to(out.dtype.element_ty)
    offset = (((kv_group // HKV).to(tl.int64) * seq + pos) * H + head)[:, None] * D + cols[None, :]
    tl.store(out + offset, rounded)
    tl.store(residual + offset, (value - rounded.to(tl.float32)).to(residual.dtype.element_ty))


@triton.jit
def _output_gradient_row_sums(
    out, residual, grad_out, row_sums, seq, H: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr
):
    """``sum_d (out + residual) * grad_out`` per query row into ``row_sums [B*H, seq]``, all three ``[B, S, H, D]``."""
    batch_head = tl.program_id(0)
    batch, head = batch_head // H, batch_head % H
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    offset = batch.to(tl.int64) * seq * H * D + rows[:, None] * (H * D) + head * D + cols[None, :]
    value = tl.load(out + offset).to(tl.float32) + tl.load(residual + offset).to(tl.float32)
    grad = tl.load(grad_out + offset).to(tl.float32)
    tl.store(row_sums + batch_head.to(tl.int64) * seq + rows, tl.sum(value * grad, 1))


@triton.jit
def _probability_and_score_gradient_tiles(
    query, key, value, grad_out, probs, grad_scores, lse, row_sums, scale_log2e, scale, start, rows_per_head, seq,
    H: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """Axis 0: (batch, head, ``BM``-row block of the chunk); axis 1: ``BN``-key block of the chunk's key prefix. Each
    tile accumulates S = Q K^T and dP = dO V^T in fp32 registers and stores P = exp(S - lse) and dS = P (dP - row sum),
    in rows ordered as the chunk's GEMMs read them; a tile wholly above the diagonal skips both and stores zeros."""
    GROUP: tl.constexpr = H // HKV
    row_blocks = rows_per_head // BM
    program = tl.program_id(0)
    key0 = tl.program_id(1) * BN
    batch_head, block = program // row_blocks, program % row_blocks
    batch, head = batch_head // H, batch_head % H
    row0 = start + block * BM
    query_row = (batch * H + head) * seq + row0
    key_row = (batch * HKV + head // GROUP) * seq + key0
    out_row = batch_head * rows_per_head + block * BM
    depth = tl.where(key0 <= row0 + BM - 1, D, 0)
    acc_scores = tl.zeros([BM, BN], tl.float32)
    acc_grad = tl.zeros([BM, BN], tl.float32)
    for k in range(0, depth, BK):
        acc_scores = tl.dot(query.load([query_row, k]), tl.trans(key.load([key_row, k])), acc_scores)
        acc_grad = tl.dot(grad_out.load([query_row, k]), tl.trans(value.load([key_row, k])), acc_grad)
    rows = row0 + tl.arange(0, BM)
    cols = key0 + tl.arange(0, BN)
    stats = (batch * H + head).to(tl.int64) * seq + rows
    p = tl.exp2(acc_scores * scale_log2e - tl.load(lse + stats)[:, None])
    p = tl.where(rows[:, None] >= cols[None, :], p, 0.0)
    ds = p * (acc_grad - tl.load(row_sums + stats)[:, None]) * scale
    probs.store([out_row, key0], p.to(probs.dtype))
    grad_scores.store([out_row, key0], ds.to(grad_scores.dtype))


def supports_wide_head_causal_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """The kernels' contract for ``[B, H, S, D]`` self-attention: bf16 on CUDA, a head dim of 512 (the width they are
    tuned at), query heads a multiple of the KV heads, and whole chunks of at most :data:`MAX_SEQ` keys."""
    _, heads, seq, dim = query.shape
    return (
        query.is_cuda
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and dim == 512
        and key.shape == value.shape
        and key.shape[-2:] == query.shape[-2:]
        and heads % key.shape[1] == 0
        and seq % CHUNK_ROWS == 0
        and seq <= MAX_SEQ
    )


class WideHeadCausalAttention(torch.autograd.Function):
    """Contiguous bf16 query ``[B, H, S, D]``, key and value ``[B, HKV, S, D]`` meeting
    :func:`supports_wide_head_causal_attention`; returns ``[B, S, H, D]``."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group, groups = heads // kv_heads, batch * kv_heads
        out = torch.empty(batch, seq, heads, dim, dtype=query.dtype, device=query.device)
        residual = torch.empty_like(out)
        lse = torch.empty(batch, heads, seq, dtype=torch.float32, device=query.device)
        query_groups, key_groups = query.view(groups, group, seq, dim), key.view(groups, seq, dim)
        value_groups = value.view(groups, seq, dim)
        rows = groups * group * CHUNK_ROWS
        for start in range(0, seq, CHUNK_ROWS):
            stop = start + CHUNK_ROWS
            chunk = query_groups[:, :, start:stop].reshape(groups, group * CHUNK_ROWS, dim)
            scores = bmm_fp32(chunk, key_groups[:, :stop].transpose(1, 2))
            probs = torch.empty(scores.shape, dtype=query.dtype, device=query.device)
            inv_sum = torch.empty(rows, dtype=torch.float32, device=query.device)
            width = triton.next_power_of_2(stop)
            _softmax_row_stats[(rows,)](
                scores, probs, lse, inv_sum, stop, start, CHUNK_ROWS, group, seq, scale * _LOG2E,
                BLOCK=width, num_warps=max(4, min(32, width // 512)),
            )  # fmt: skip
            del scores
            _normalized_output[(rows // 8,)](
                bmm_fp32(probs, value_groups[:, :stop]), inv_sum, out, residual, start, CHUNK_ROWS, seq,
                H=heads, HKV=kv_heads, D=dim, BLOCK_R=8, num_warps=4,
            )  # fmt: skip
        ctx.save_for_backward(query, key, value, out, residual, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, residual, lse = ctx.saved_tensors
        scale = ctx.scale
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group, groups = heads // kv_heads, batch * kv_heads
        grad_out = grad_out.contiguous()
        row_sums = torch.empty_like(lse)
        _output_gradient_row_sums[(batch * heads, seq // 32)](
            out, residual, grad_out, row_sums, seq, H=heads, D=dim, BLOCK_M=32, num_warps=8
        )
        grad_heads = grad_out.transpose(1, 2).contiguous()  # [B, H, S, D], the layout the tiles and GEMMs read
        query_groups, grad_groups = query.view(groups, group, seq, dim), grad_heads.view(groups, group, seq, dim)
        key_groups = key.view(groups, seq, dim)
        grad_query = torch.empty_like(query)
        grad_query_groups = grad_query.view(groups, group, seq, dim)
        grad_key = torch.zeros(groups, seq, dim, dtype=torch.float32, device=key.device)
        grad_value = torch.zeros_like(grad_key)
        operand = (_TILE, _TILE_DIM)
        descriptors = [
            TensorDescriptor.from_tensor(t.view(-1, dim), list(operand)) for t in (query, key, value, grad_heads)
        ]
        for start in range(0, seq, CHUNK_ROWS):
            stop = start + CHUNK_ROWS
            tiles = torch.empty(2, groups * group * CHUNK_ROWS, stop, dtype=query.dtype, device=query.device)
            probs, grad_scores = tiles[0], tiles[1]
            _probability_and_score_gradient_tiles[(batch * heads * (CHUNK_ROWS // _TILE), triton.cdiv(stop, _TILE))](
                *descriptors,
                TensorDescriptor.from_tensor(probs, [_TILE, _TILE]),
                TensorDescriptor.from_tensor(grad_scores, [_TILE, _TILE]),
                lse, row_sums, scale * _LOG2E, scale, start, CHUNK_ROWS, seq,
                H=heads, HKV=kv_heads, D=dim, BM=_TILE, BN=_TILE, BK=_TILE_DIM, num_warps=8, num_stages=3,
            )  # fmt: skip
            grad_scores = grad_scores.view(groups, group * CHUNK_ROWS, stop)
            probs = probs.view(groups, group * CHUNK_ROWS, stop)
            grad_query_groups[:, :, start:stop] = torch.bmm(grad_scores, key_groups[:, :stop]).view(
                groups, group, CHUNK_ROWS, dim
            )
            grad_rows = grad_groups[:, :, start:stop].reshape(groups, group * CHUNK_ROWS, dim)
            query_rows = query_groups[:, :, start:stop].reshape(groups, group * CHUNK_ROWS, dim)
            bmm_fp32(probs.transpose(1, 2), grad_rows, out=grad_value[:, :stop])
            bmm_fp32(grad_scores.transpose(1, 2), query_rows, out=grad_key[:, :stop])
        return grad_query, grad_key.view(key.shape).to(key.dtype), grad_value.view(value.shape).to(value.dtype), None
