#!/usr/bin/env python
"""CPU contract tests for ``halo.kernels.moe_router`` and ``EPNemotronHMoELayer`` / ``EPGroupLimitedMoELayerBase``
router integration: shape guards, CPU fallback parity, bias resolution, routing replay, and ``fp32_router``."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels import moe_router as moe_router_mod
from halo.kernels.moe_router import (
    MAX_FUSED_EXPERTS,
    MAX_FUSED_TOPK,
    bf16_to_fp32_linear,
    fused_sigmoid_topk_router,
    fused_sigmoid_topk_routing,
    supports_fused_sigmoid_topk,
)
from tests.common.parallelism import single_process_ep_config


def _build_nemotron_ep_layer(
    *,
    num_experts: int = 8,
    hidden: int = 32,
    mid: int = 24,
    top_k: int = 2,
    n_group: int = 1,
    topk_group: int = 1,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 2.5,
    fp32_router: bool = False,
) -> tuple[NemotronHMoE, EPNemotronHMoELayer]:
    torch.manual_seed(11)
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=hidden,
        intermediate_size=2 * mid,
        moe_intermediate_size=mid,
        moe_shared_expert_intermediate_size=2 * mid,
        moe_latent_size=None,
        n_routed_experts=num_experts,
        num_experts_per_tok=top_k,
        n_group=n_group,
        topk_group=topk_group,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        mlp_hidden_act="relu2",
        layers_block_type=["moe"],
    )
    ref_block = NemotronHMoE(cfg, layer_idx=0)
    with torch.no_grad():
        for p in ref_block.parameters():
            nn.init.normal_(p, std=0.05)
        ref_block.gate.e_score_correction_bias.copy_(torch.linspace(-0.08, 0.08, num_experts))
    ep_src = NemotronHMoE(cfg, layer_idx=0)
    ep_src.load_state_dict(ref_block.state_dict())
    ep_cfg = single_process_ep_config(num_experts, use_grouped_gemm=False, fp32_router=fp32_router)
    ep_layer = EPNemotronHMoELayer(ep_src, ep_cfg)
    return ref_block, ep_layer


def test_supports_fused_sigmoid_topk_boundaries():
    assert supports_fused_sigmoid_topk(1, 1) is True
    assert supports_fused_sigmoid_topk(128, 6) is True
    assert supports_fused_sigmoid_topk(MAX_FUSED_EXPERTS, MAX_FUSED_TOPK) is True
    assert supports_fused_sigmoid_topk(0, 1) is False
    assert supports_fused_sigmoid_topk(8, 0) is False
    assert supports_fused_sigmoid_topk(4, 5) is False
    assert supports_fused_sigmoid_topk(MAX_FUSED_EXPERTS + 1, 6) is False
    assert supports_fused_sigmoid_topk(64, MAX_FUSED_TOPK + 1) is False


@pytest.mark.parametrize("norm_topk_prob", [True, False])
@pytest.mark.parametrize("with_bias", [True, False])
def test_cpu_fallbacks_match_eager_fwd_and_bwd(norm_topk_prob: bool, with_bias: bool):
    torch.manual_seed(0)
    n_tokens, hidden, num_experts, top_k = 17, 32, 8, 3
    scale, eps = 2.5, 1e-20

    base_x = torch.randn(n_tokens, hidden, dtype=torch.bfloat16)
    base_w = torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.05
    bias = torch.randn(num_experts, dtype=torch.float32) * 0.05 if with_bias else None
    grad_per_expert = torch.randn(n_tokens, num_experts, dtype=torch.float32)

    # Eager reference
    x_ref = base_x.clone().requires_grad_(True)
    w_ref = base_w.clone().requires_grad_(True)
    logits_ref = F.linear(x_ref.float(), w_ref.float())
    scores_ref = logits_ref.sigmoid()
    sel_ref = scores_ref + bias if bias is not None else scores_ref
    idx_ref = torch.topk(sel_ref, k=top_k, dim=-1, sorted=False)[1]
    tw_ref = scores_ref.gather(1, idx_ref)
    if norm_topk_prob:
        tw_ref = tw_ref / (tw_ref.sum(dim=-1, keepdim=True) + eps)
    tw_ref = tw_ref * scale
    tw_ref.backward(grad_per_expert.gather(1, idx_ref))

    # bf16_to_fp32_linear + fused_sigmoid_topk_routing on CPU
    x_a = base_x.clone().requires_grad_(True)
    w_a = base_w.clone().requires_grad_(True)
    logits_a = bf16_to_fp32_linear(x_a, w_a)
    assert torch.equal(logits_a, logits_ref)
    idx_a, tw_a = fused_sigmoid_topk_routing(
        logits_a, bias, top_k=top_k, norm_topk_prob=norm_topk_prob, scaling_factor=scale, eps=eps
    )
    tw_a.backward(grad_per_expert.gather(1, idx_a))
    assert torch.equal(idx_a.sort(dim=-1).values, idx_ref.sort(dim=-1).values)
    torch.testing.assert_close(x_a.grad, x_ref.grad)
    torch.testing.assert_close(w_a.grad, w_ref.grad)

    # fused_sigmoid_topk_router on CPU
    x_b = base_x.clone().requires_grad_(True)
    w_b = base_w.clone().requires_grad_(True)
    idx_b, tw_b = fused_sigmoid_topk_router(
        x_b, w_b, bias, top_k=top_k, norm_topk_prob=norm_topk_prob, scaling_factor=scale, eps=eps
    )
    tw_b.backward(grad_per_expert.gather(1, idx_b))
    assert torch.equal(idx_b.sort(dim=-1).values, idx_ref.sort(dim=-1).values)
    torch.testing.assert_close(x_b.grad, x_ref.grad)
    torch.testing.assert_close(w_b.grad, w_ref.grad)

    # Empty N=0 batch on CPU
    e_x = torch.empty(0, hidden, dtype=torch.bfloat16, requires_grad=True)
    e_w = base_w.clone().requires_grad_(True)
    e_idx, e_tw = fused_sigmoid_topk_router(
        e_x, e_w, bias, top_k=top_k, norm_topk_prob=norm_topk_prob, scaling_factor=scale, eps=eps
    )
    assert e_idx.shape == (0, top_k) and e_tw.shape == (0, top_k)
    e_tw.sum().backward()
    assert e_x.grad.shape == (0, hidden) and torch.all(e_w.grad == 0)


def test_ep_nemotron_h_router_guards_and_bias_resolution():
    _, layer = _build_nemotron_ep_layer(num_experts=8, top_k=2)
    flat_cpu = torch.randn(12, 32, dtype=torch.bfloat16)

    # Off CUDA: fused guards return False.
    assert layer._can_use_fused_sigmoid_routing(flat_cpu) is False
    assert layer._can_use_fused_router(flat_cpu) is False

    # Native e_score_correction_bias is resolved in fp32; transient bias adds onto it.
    bias = layer._resolve_selection_bias(flat_cpu)
    assert bias is not None and bias.dtype == torch.float32
    torch.testing.assert_close(bias, layer.gate.e_score_correction_bias.float())

    layer.balancing_biases = torch.full((8,), 0.25, dtype=torch.float32)
    combined = layer._resolve_selection_bias(flat_cpu)
    assert combined is not None
    torch.testing.assert_close(combined, layer.gate.e_score_correction_bias.float() + 0.25)

    # Missing declared native slot raises AttributeError, matching _selection_scores.
    delattr(layer.gate, "e_score_correction_bias")
    with pytest.raises(AttributeError, match="e_score_correction_bias"):
        layer._resolve_selection_bias(flat_cpu)


def test_ep_nemotron_h_router_guards_respect_flag_group_replay_and_fp32_router():
    _, layer = _build_nemotron_ep_layer(num_experts=8, top_k=2, fp32_router=False)
    _, fp32_layer = _build_nemotron_ep_layer(num_experts=8, top_k=2, fp32_router=True)
    _, grouped_layer = _build_nemotron_ep_layer(num_experts=8, top_k=2, n_group=2, topk_group=1)

    class _FakeCudaTensor:
        def __init__(self, dtype: torch.dtype):
            self.is_cuda = True
            self.dtype = dtype

    bf16_cuda = _FakeCudaTensor(torch.bfloat16)
    fp32_cuda = _FakeCudaTensor(torch.float32)

    assert layer._can_use_fused_sigmoid_routing(bf16_cuda) is True
    layer.gate.weight.data = layer.gate.weight.data.bfloat16()
    assert layer._can_use_fused_router(bf16_cuda) is True
    assert layer._can_use_fused_router(fp32_cuda) is False

    # fp32_router keeps fp32 weight: fused routing still applies, fused bf16 projection does not.
    assert fp32_layer._can_use_fused_sigmoid_routing(bf16_cuda) is True
    assert fp32_layer._can_use_fused_router(bf16_cuda) is False

    # Group-limited routing (n_group > 1) stays on eager.
    assert grouped_layer._can_use_fused_sigmoid_routing(bf16_cuda) is False

    # Routing replay armed disables fused routing.
    layer._forced_topk_indices = torch.zeros((4, 2), dtype=torch.long)
    assert layer._can_use_fused_sigmoid_routing(bf16_cuda) is False
    layer._forced_topk_indices = None

    # Env flag off disables fused routing.
    with patch.object(moe_router_mod, "_FUSED_MOE_ROUTER_ENABLED", False):
        assert layer._can_use_fused_sigmoid_routing(bf16_cuda) is False
        assert layer._can_use_fused_router(bf16_cuda) is False


def test_ep_nemotron_h_cpu_routing_and_replay_parity():
    ref_block, ep_layer = _build_nemotron_ep_layer(num_experts=8, top_k=2, routed_scaling_factor=2.5)
    torch.manual_seed(5)
    x = torch.randn(2, 6, 32, dtype=torch.float32)
    flat = x.view(-1, 32)

    # Natural forward matches HF NemotronHMoE end to end (routing + scaling + experts + shared).
    ref_out = ref_block(x)
    ep_out = ep_layer(x)
    torch.testing.assert_close(ep_out, ref_out)

    # Routing replay forces indices while keeping gate.weight gradients live.
    forced = torch.tensor([[0, 1]] * flat.shape[0], dtype=torch.long)
    ep_layer._forced_topk_indices = forced
    ep_layer._forced_cursor = 0
    flat_g = flat.clone().requires_grad_(True)
    ep_layer.zero_grad()
    idx, weights = ep_layer._route_hidden_states(flat_g)
    assert torch.equal(idx, forced)
    weights.sum().backward()
    assert flat_g.grad is not None and ep_layer.gate.weight.grad is not None
    assert ep_layer.gate.weight.grad[:2].abs().max().item() > 0.0
    assert torch.all(ep_layer.gate.weight.grad[2:] == 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
