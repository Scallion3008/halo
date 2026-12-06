"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.moe_permute import gather_reduce_rows, gather_rows

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def materialize_grouped_mm_grad(grad_output: torch.Tensor) -> torch.Tensor:
    """Materialize broadcast (zero-stride) grads SM100+ ``F.grouped_mm`` rejects, including 0-row tensors whose
    ``contiguous()`` keeps ``[0, 0]`` strides."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output.contiguous()
    return grad_output


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    grad_output = materialize_grouped_mm_grad(grad_output)
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(
            mat_a if ctx.needs_input_grad[1] else None,
            mat_b if ctx.needs_input_grad[0] else None,
            offs,
        )
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


class _GatherGroupedMMFunction(Function):
    """``tokens[sorted_token_idx] @ weight`` without retaining the gathered ``[n_sorted, H]`` tensor across forward:
    saves the smaller ``tokens`` buffer and re-gathers it in backward for ``grad_weight``."""

    @staticmethod
    def forward(
        ctx,
        tokens,
        weight,
        sorted_token_idx,
        inv_map,
        offs,
        out_padded_hidden: int | None = None,
        on_padded_buf: Callable[[torch.Tensor], None] | None = None,
    ):
        if offs is not None:
            offs = offs.to(torch.int32)
        sorted_tokens = gather_rows(tokens, sorted_token_idx)
        out = F.grouped_mm(sorted_tokens, weight, offs=offs)
        needs_tokens, needs_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        ctx.save_for_backward(
            tokens if needs_weight else None,
            weight if needs_tokens else None,
            sorted_token_idx if needs_weight else None,
            inv_map if needs_tokens else None,
            offs,
        )
        ctx.out_padded_hidden = out_padded_hidden
        ctx.on_padded_buf = on_padded_buf
        return out

    @staticmethod
    def backward(ctx, grad_output):
        tokens, weight, sorted_token_idx, inv_map, offs = ctx.saved_tensors
        needs_tokens, needs_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_output = materialize_grouped_mm_grad(grad_output)
        grad_tokens = None
        if needs_tokens:
            grad_sorted = F.grouped_mm(grad_output, weight.transpose(-2, -1), offs=offs)
            grad_tokens = gather_reduce_rows(
                grad_sorted,
                inv_map,
                out_padded_hidden=ctx.out_padded_hidden,
                on_padded_buf=ctx.on_padded_buf,
            )
        grad_weight = None
        if needs_weight:
            sorted_tokens = gather_rows(tokens, sorted_token_idx)
            grad_weight = F.grouped_mm(sorted_tokens.transpose(-2, -1), grad_output, offs=offs)
        return (grad_tokens, grad_weight, *(None,) * (len(ctx.needs_input_grad) - 2))


class _GatherDualGroupedMMFunction(Function):
    """Separate ``(gate_proj, up_proj)`` sibling of :class:`_GatherGroupedMMFunction`: re-gathers ``sorted_tokens``
    once in backward for both weight gradients and runs one atomic-free ``gather_reduce_rows`` on their summed token
    gradient."""

    @staticmethod
    def forward(
        ctx,
        tokens,
        gate_weight,
        up_weight,
        sorted_token_idx,
        inv_map,
        offs,
        out_padded_hidden: int | None = None,
        on_padded_buf: Callable[[torch.Tensor], None] | None = None,
    ):
        if offs is not None:
            offs = offs.to(torch.int32)
        sorted_tokens = gather_rows(tokens, sorted_token_idx)
        gate = F.grouped_mm(sorted_tokens, gate_weight, offs=offs)
        up = F.grouped_mm(sorted_tokens, up_weight, offs=offs)
        needs_tokens = ctx.needs_input_grad[0]
        needs_weights = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        ctx.save_for_backward(
            tokens if needs_weights else None,
            gate_weight if needs_tokens else None,
            up_weight if needs_tokens else None,
            sorted_token_idx if needs_weights else None,
            inv_map if needs_tokens else None,
            offs,
        )
        ctx.out_padded_hidden = out_padded_hidden
        ctx.on_padded_buf = on_padded_buf
        return gate, up

    @staticmethod
    def backward(ctx, grad_gate, grad_up):
        tokens, gate_weight, up_weight, sorted_token_idx, inv_map, offs = ctx.saved_tensors
        needs_tokens, needs_gate_w, needs_up_w = ctx.needs_input_grad[:3]
        if grad_gate is not None:
            grad_gate = materialize_grouped_mm_grad(grad_gate)
        if grad_up is not None:
            grad_up = materialize_grouped_mm_grad(grad_up)
        grad_tokens = None
        if needs_tokens:
            grad_sorted = None
            if grad_gate is not None:
                grad_sorted = F.grouped_mm(grad_gate, gate_weight.transpose(-2, -1), offs=offs)
            if grad_up is not None:
                grad_sorted_up = F.grouped_mm(grad_up, up_weight.transpose(-2, -1), offs=offs)
                grad_sorted = grad_sorted_up if grad_sorted is None else grad_sorted + grad_sorted_up
            if grad_sorted is not None:
                grad_tokens = gather_reduce_rows(
                    grad_sorted,
                    inv_map,
                    out_padded_hidden=ctx.out_padded_hidden,
                    on_padded_buf=ctx.on_padded_buf,
                )
        grad_gate_w = None
        grad_up_w = None
        if (needs_gate_w and grad_gate is not None) or (needs_up_w and grad_up is not None):
            sorted_tokens = gather_rows(tokens, sorted_token_idx)
            if needs_gate_w and grad_gate is not None:
                grad_gate_w = F.grouped_mm(sorted_tokens.transpose(-2, -1), grad_gate, offs=offs)
            if needs_up_w and grad_up is not None:
                grad_up_w = F.grouped_mm(sorted_tokens.transpose(-2, -1), grad_up, offs=offs)
        return (grad_tokens, grad_gate_w, grad_up_w, *(None,) * (len(ctx.needs_input_grad) - 3))


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def gather_grouped_mm(
    tokens: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    out_padded_hidden: int | None = None,
    on_padded_buf: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    return _GatherGroupedMMFunction.apply(
        tokens, weight, sorted_token_idx, inv_map, offs, out_padded_hidden, on_padded_buf
    )


def gather_dual_grouped_mm(
    tokens: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    out_padded_hidden: int | None = None,
    on_padded_buf: Callable[[torch.Tensor], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _GatherDualGroupedMMFunction.apply(
        tokens, gate_weight, up_weight, sorted_token_idx, inv_map, offs, out_padded_hidden, on_padded_buf
    )
