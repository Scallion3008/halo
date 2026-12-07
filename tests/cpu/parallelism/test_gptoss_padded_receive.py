"""A gpt-oss EP layer on the fused expert FFN pads a small bf16 receive with zero rows to a multiple of
``FUSED_EXPERT_FFN_ROW_MULTIPLE``, and the padding changes no output or gradient. On CPU, with the fused FFN stood in
by an eager reference of its contract that returns its padding rows as NaN, so a read of them anywhere downstream
shows."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_family
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels.gptoss_expert_ffn import (
    FUSED_EXPERT_FFN_PADDED_MAX_ROWS,
    FUSED_EXPERT_FFN_ROW_MULTIPLE,
    resolve_fused_expert_ffn_rows,
)
from halo.models.moe.expert_layout import split_interleaved_gate_up
from tests.common.ep_reference import dispatched_receive_counts
from tests.common.ep_stubs import stubbed_rank_ep_layer

E, H, M, K = 16, 16, 32, 2  # experts, hidden, expert intermediate, top_k
TOKENS = 24


class _ReferenceFusedFFN:
    """``fused_expert_ffn`` in eager torch, its padding rows NaN where the kernel's are zero, recording ``(rows, receive)``
    per call."""

    def __init__(self):
        self.rows: list[tuple[int, int]] = []

    def __call__(self, tokens, gate_up, gate_up_bias, down, down_bias, offs, expert_ids, *, alpha, limit):
        receive = expert_ids.shape[0]
        self.rows.append((tokens.shape[0], receive))
        assert not tokens[receive:].any(), "a padding row reached the expert FFN nonzero"
        x = tokens[:receive].float()
        pre = torch.einsum("th,thn->tn", x, gate_up.float()[expert_ids]) + gate_up_bias.float()[expert_ids]
        gate, up = split_interleaved_gate_up(pre)
        gate, up = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
        act = (up + 1) * gate * torch.sigmoid(gate * alpha)
        out = torch.einsum("tm,tmh->th", act, down.float()[expert_ids]) + down_bias.float()[expert_ids]
        return torch.cat((out, out.new_full((tokens.shape[0] - receive, H), float("nan")))).to(tokens.dtype)


def _fused_layer(monkeypatch, rank: int, ffn: _ReferenceFusedFFN) -> EPGptOssMoELayer:
    torch.manual_seed(0)
    block = GptOssMLP(
        GptOssConfig(
            hidden_size=H,
            intermediate_size=M,
            num_local_experts=E,
            num_experts_per_tok=K,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
            swiglu_limit=1.0,
        )
    )
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    monkeypatch.setattr(gpt_oss_family, "supports_fused_expert_ffn", lambda *args: True)
    monkeypatch.setattr(gpt_oss_family, "fused_expert_ffn", ffn)
    layer = stubbed_rank_ep_layer(EPGptOssMoELayer, copy.deepcopy(block), 2, 2, rank, grouped=True)
    assert layer._fused_expert_ffn and hasattr(layer, "gate_up_proj"), "the layer did not take the fused layout"
    return layer


def _receive(layer: EPGptOssMoELayer, seed: int):
    """A dispatched receive: ids off this rank are DeepEP's ``-1``, and every token holds a local one."""
    generator = torch.Generator().manual_seed(seed)
    picks = torch.rand(TOKENS, E, generator=generator).argsort(dim=-1)[:, :K] - layer.expert_start
    picks[(picks < 0) | (picks >= layer.experts_per_rank)] = -1
    experts = picks[(picks >= 0).any(dim=-1)]
    tokens = torch.randn(experts.shape[0], H, generator=generator).to(torch.bfloat16)
    weights = torch.rand(experts.shape, generator=generator)
    cotangent = torch.randn(tokens.shape, generator=generator).to(torch.bfloat16)
    return tokens, experts, weights, cotangent


def _forward_backward(layer: EPGptOssMoELayer, tokens, experts, weights, cotangent) -> dict[str, torch.Tensor]:
    layer.zero_grad(set_to_none=True)
    tokens, weights = tokens.clone().requires_grad_(), weights.clone().requires_grad_()
    counts = dispatched_receive_counts(layer, experts)
    out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
    out.backward(cotangent)
    grads = {name: param.grad for name, param in layer.expert_named_params()}
    return {"out": out.detach(), "tokens": tokens.grad, "weights": weights.grad, **grads}


@pytest.mark.parametrize("rank", (0, 1))
def test_a_padded_receive_trains_as_the_unpadded_one(monkeypatch, rank):
    ffn = _ReferenceFusedFFN()
    layer = _fused_layer(monkeypatch, rank, ffn)
    receive = _receive(layer, seed=rank)
    padded = _forward_backward(layer, *receive)
    monkeypatch.setattr(gpt_oss_family, "resolve_fused_expert_ffn_rows", lambda rows: rows)
    unpadded = _forward_backward(layer, *receive)

    (rows, real), (unpadded_rows, _) = ffn.rows
    assert rows == FUSED_EXPERT_FFN_ROW_MULTIPLE > real, (rows, real)
    assert unpadded_rows == real
    for name, want in unpadded.items():
        assert torch.isfinite(want).all(), f"rank {rank}: {name} is not finite"
        assert torch.equal(padded[name], want), f"rank {rank}: padding changed {name}"


def test_only_the_fused_path_pads(monkeypatch):
    """The split path, which a non-bf16 receive or the de-interleaved layout takes, reads its receive unpadded."""
    layer = _fused_layer(monkeypatch, 0, _ReferenceFusedFFN())
    assert layer._receive_rows(37, torch.bfloat16) == FUSED_EXPERT_FFN_ROW_MULTIPLE
    assert layer._receive_rows(37, torch.float16) == 37
    layer._fused_expert_ffn = False
    assert layer._receive_rows(37, torch.bfloat16) == 37


def test_a_receive_pads_to_the_row_multiple_below_the_cap():
    """Below the cap a receive rounds up to the row multiple, the cap at most; from the cap on it stays as it is."""
    multiple, cap = FUSED_EXPERT_FFN_ROW_MULTIPLE, FUSED_EXPERT_FFN_PADDED_MAX_ROWS
    for receive, rows in ((1, multiple), (multiple, multiple), (multiple + 1, 2 * multiple), (cap - 1, cap)):
        assert resolve_fused_expert_ffn_rows(receive) == rows, receive
    for receive in (cap, cap + 1, 4 * cap + 3):
        assert resolve_fused_expert_ffn_rows(receive) == receive


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
