"""transformers' layer-accumulating router aux loss (gpt-oss's ``load_balancing_loss_func``, shared by most MoE families)
with every per-layer op that does not need its own call batched over the layers: a dozen launches a layer become two,
and the value and every gradient keep their bits."""

from __future__ import annotations

from collections.abc import Callable

import torch
from transformers.models.gpt_oss import modeling_gpt_oss

# The body this module reproduces; a function compiled from another body keeps its own.
_REFERENCE = modeling_gpt_oss.load_balancing_loss_func
# fp32 counts stay exact integers below 2**24, so one scatter over every layer equals the per-layer running sum.
_EXACT_COUNT_LIMIT = 2**24


def _routing(gate_logits: tuple[torch.Tensor, ...], top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every layer's softmax and top-k in one call each: both work row by row, so each row keeps its bits."""
    routing_weights = torch.nn.functional.softmax(torch.cat(gate_logits), dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    return routing_weights, selected_experts


def _layer_sums_in_order(weights: torch.Tensor, rows: int, num_experts: int) -> torch.Tensor:
    """``Σ_layers weights_l.sum(0)`` as the reference adds it: one ``[rows, E]`` reduction per layer, whose kernel and
    order a single 3-D reduction would change, accumulated left to right. ``split`` keeps the backward one copy."""
    total = torch.zeros(num_experts, dtype=torch.float32, device=weights.device)
    for layer_weights in weights.split(rows):
        total = total + layer_weights.sum(dim=0)
    return total


def batched_load_balancing_loss(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k=2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """The reference's value and gradients, bit for bit. Layers of different row counts or devices, a floating
    (weighted) mask or counts past fp32's exact integers take the reference."""
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0
    first = gate_logits[0]
    rows, layers = first.shape[0], len(gate_logits)
    if (
        any(g.shape != first.shape or g.device != first.device for g in gate_logits)
        or layers * rows * top_k >= _EXACT_COUNT_LIMIT
        or (attention_mask is not None and attention_mask.is_floating_point())
    ):
        return _REFERENCE(gate_logits, num_experts, top_k, attention_mask)
    device = first.device
    routing_weights, selected_experts = _routing(gate_logits, top_k)
    if attention_mask is None:
        histc_dtype = torch.float32 if device.type in ("cpu", "mps") else torch.int32
        tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=device) + torch.histc(
            selected_experts.reshape(-1).to(histc_dtype), bins=num_experts, min=0, max=num_experts
        )
        router_prob_sum = _layer_sums_in_order(routing_weights.float(), rows, num_experts)
        total_rows = float(layers * rows)
    else:
        flat_mask = attention_mask.reshape(-1).to(device=device, dtype=torch.float32)
        tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=device).scatter_add_(
            0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k).repeat(layers)
        )
        # In place on the fp32 copy, whose own backward needs no saved value.
        weighted = routing_weights.float().mul_(flat_mask.repeat(layers).unsqueeze(-1))
        router_prob_sum = _layer_sums_in_order(weighted, rows, num_experts)
        total_rows = flat_mask.sum() * layers

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows
    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


def _body(fn: Callable) -> tuple:
    """A function's bytecode, names and constants, its docstring left out."""
    code = getattr(fn, "__code__", None)
    if code is None:
        return ()
    return code.co_code, code.co_names, tuple(c for c in code.co_consts if c != fn.__doc__)


def resolve_router_aux_loss(load_balancing_loss_func: Callable) -> Callable:
    """:func:`batched_load_balancing_loss` for a function compiled from the reference's body, else the function."""
    return (
        batched_load_balancing_loss
        if _body(load_balancing_loss_func) == _body(_REFERENCE)
        else load_balancing_loss_func
    )
