"""The batched router aux loss gives transformers' layer-accumulating value and every router-logit gradient bit for bit,
takes it only for a function compiled from that body, and leaves a weighted mask or uneven layers to it."""

import pytest
import torch
from transformers.models.gpt_oss import modeling_gpt_oss
from transformers.models.mixtral import modeling_mixtral
from transformers.models.switch_transformers import modeling_switch_transformers

from halo.model_loading.liger.router_aux_loss import batched_load_balancing_loss, resolve_router_aux_loss

REFERENCE = modeling_gpt_oss.load_balancing_loss_func
LAYERS, ROWS, EXPERTS, TOP_K = 6, 40, 8, 2


def _logits(ties: bool, rows=ROWS) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(int(ties))
    logits = [torch.randn(rows, EXPERTS, generator=generator) * 3 for _ in range(LAYERS)]
    # Rounded logits tie often, so top-k has to break ties as the per-layer call does.
    return [(x.round() if ties else x).to(torch.bfloat16) for x in logits]


def _mask(kind: str) -> torch.Tensor | None:
    if kind == "none":
        return None
    mask = torch.ones(2, ROWS // 2, dtype=torch.int64)
    if kind == "padded":
        mask[1, -7:] = 0
    if kind == "weighted":
        return mask.float() * 0.3
    return mask.bool() if kind == "bool" else mask


def _value_and_grads(loss_func, logits, mask):
    leaves = tuple(x.clone().requires_grad_() for x in logits)
    loss = loss_func(leaves, EXPERTS, TOP_K, mask)
    # A second consumer of the logits, as the routing is, so the aux term's gradient lands in a shared buffer.
    (loss * 1e-3 + sum((x.float() * 0.5).sum() for x in leaves) * 1e-6).backward()
    return loss.detach(), [x.grad for x in leaves]


def _assert_bitwise(expected, actual):
    assert torch.equal(expected[0], actual[0]), (expected[0].item(), actual[0].item())
    assert all(torch.equal(a, b) for a, b in zip(expected[1], actual[1], strict=True))


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("mask_kind", ["none", "ones", "padded", "bool", "weighted"])
def test_value_and_gradients_match_the_reference_bitwise(mask_kind, ties):
    logits, mask = _logits(ties), _mask(mask_kind)
    _assert_bitwise(
        _value_and_grads(REFERENCE, logits, mask), _value_and_grads(batched_load_balancing_loss, logits, mask)
    )


def test_layers_of_different_row_counts_take_the_reference():
    logits = _logits(False)
    logits[-1] = logits[-1][: ROWS // 2]
    _assert_bitwise(
        _value_and_grads(REFERENCE, logits, None), _value_and_grads(batched_load_balancing_loss, logits, None)
    )


def test_no_logits_give_zero():
    assert batched_load_balancing_loss(None, EXPERTS, TOP_K) == 0


def test_only_the_reference_body_resolves_to_the_batched_loss():
    assert resolve_router_aux_loss(REFERENCE) is batched_load_balancing_loss
    # Mixtral's copy carries the same body under its own docstring.
    assert resolve_router_aux_loss(modeling_mixtral.load_balancing_loss_func) is batched_load_balancing_loss
    other = modeling_switch_transformers.load_balancing_loss_func
    assert resolve_router_aux_loss(other) is other


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
