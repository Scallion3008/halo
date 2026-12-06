#!/usr/bin/env python
"""CPU contract tests for ``halo.kernels.fused_relu2``: activation probe, eager/CPU fallback parity, and
``EPNemotronHMoELayer`` shared-expert wiring."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels.fused_relu2 import (
    FusedRelu2,
    fused_relu2,
    fused_relu2_linear,
    is_relu2_activation,
    relu2_bwd_weighted,
    relu2_eager,
)
from tests.common.parallelism import single_process_ep_config

RELU2_ALIASES = frozenset({"relu2"})


def test_every_registered_activation_is_classified_against_relu2(subtests):
    assert ACT2FN, "transformers registers no activation"
    for name in sorted(ACT2FN.keys()):
        with subtests.test(name):
            assert is_relu2_activation(ACT2FN[name]) is (name in RELU2_ALIASES)


@pytest.mark.parametrize(
    "act_fn",
    [
        relu2_eager,
        fused_relu2,
        FusedRelu2(),
        lambda x: torch.pow(F.relu(x), 2),
        lambda x: F.relu(x) * F.relu(x),
    ],
    ids=["eager", "fused_fn", "fused_module", "pow", "mul"],
)
def test_any_spelling_of_relu2_is_accepted(act_fn):
    assert is_relu2_activation(act_fn)


@pytest.mark.parametrize(
    "act_fn",
    [
        None,
        "relu2",
        object(),
        F.relu,
        F.silu,
        lambda x: (_ for _ in ()).throw(RuntimeError("needs kwargs")),
        lambda x: (relu2_eager(x), None),
        lambda x: relu2_eager(x).bfloat16(),
        lambda x: relu2_eager(x).sum(),
        lambda x: relu2_eager(x) + 1e-6,
    ],
    ids=[
        "none",
        "string",
        "not_callable",
        "relu",
        "silu",
        "raises",
        "returns_tuple",
        "downcasts",
        "reduces",
        "off_by_epsilon",
    ],
)
def test_anything_unrecognizable_fails_closed(act_fn):
    assert is_relu2_activation(act_fn) is False


def test_an_ambient_meta_default_device_does_not_break_the_probe():
    with torch.device("meta"):
        assert is_relu2_activation(ACT2FN["relu2"]) is True
        assert is_relu2_activation(ACT2FN["silu"]) is False


def test_fused_relu2_cpu_matches_transformers_relu2_fwd_and_bwd():
    torch.manual_seed(0)
    base = torch.randn(17, 64, dtype=torch.float32) * 2.0
    base[0, 0] = 0.0
    grad_out = torch.randn_like(base)

    x_fused = base.clone().requires_grad_(True)
    x_ref = base.clone().requires_grad_(True)
    out_fused = FusedRelu2()(x_fused)
    out_ref = ACT2FN["relu2"](x_ref)
    assert torch.equal(out_fused, out_ref)

    out_fused.backward(grad_out)
    out_ref.backward(grad_out)
    assert torch.equal(x_fused.grad, x_ref.grad)


def test_relu2_bwd_weighted_cpu_matches_autograd():
    torch.manual_seed(3)
    n_rows, width = 19, 48
    up = torch.randn(n_rows, width, dtype=torch.float32) * 2.0
    u = torch.randn(n_rows, width, dtype=torch.float32)
    weights = torch.randn(n_rows, dtype=torch.float32)
    weights[::5] = 0.0

    ref_up = up.clone().requires_grad_(True)
    ref_h = relu2_eager(ref_up)
    ref_h.backward(u * weights.unsqueeze(-1))
    ref_gw = (u * ref_h.detach()).sum(dim=-1)
    ref_hw = ref_h.detach() * weights.unsqueeze(-1)

    for write_up in (True, False):
        for w_grad in (True, False):
            for need_hw in (True, False):
                dup = torch.empty_like(up) if write_up else None
                gw, hw = relu2_bwd_weighted(
                    up,
                    u,
                    weights,
                    dup,
                    write_up_grad=write_up,
                    weight_grad=w_grad,
                    needs_h_weighted=need_hw,
                )
                if write_up:
                    torch.testing.assert_close(dup, ref_up.grad)
                assert (gw is not None) is w_grad
                assert (hw is not None) is need_hw
                if w_grad:
                    torch.testing.assert_close(gw, ref_gw)
                    assert gw[::5].abs().max().item() > 0.0
                if need_hw:
                    torch.testing.assert_close(hw, ref_hw)
                    assert torch.all(hw[::5] == 0)

    # Empty dispatch (n_rows == 0).
    empty_gw, empty_hw = relu2_bwd_weighted(
        torch.empty(0, width), torch.empty(0, width), torch.empty(0), torch.empty(0, width)
    )
    assert empty_gw.shape == (0,) and empty_hw.shape == (0, width)


def test_ep_nemotron_h_shared_experts_uses_fused_relu2_with_no_extra_params():
    torch.manual_seed(7)
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=24,
        moe_shared_expert_intermediate_size=48,
        moe_latent_size=None,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        mlp_hidden_act="relu2",
        layers_block_type=["moe"],
    )
    ref_block = NemotronHMoE(cfg, layer_idx=0)
    ep_source = NemotronHMoE(cfg, layer_idx=0)
    ep_source.load_state_dict(ref_block.state_dict())

    ref_shared_param_count = sum(p.numel() for p in ref_block.shared_experts.parameters())
    ep_layer = EPNemotronHMoELayer(ep_source, single_process_ep_config(4, use_grouped_gemm=False))

    assert isinstance(ep_layer.shared_experts.act_fn, FusedRelu2)
    assert ep_layer._is_relu2 is True
    assert sum(p.numel() for p in ep_layer.shared_experts.parameters()) == ref_shared_param_count

    x = torch.randn(2, 5, 32)
    ref_out = ref_block.shared_experts(x)
    ep_out = ep_layer.shared_experts(x)
    assert torch.equal(ep_out, ref_out)
    assert isinstance(ep_layer.shared_experts.act_fn, nn.Module)

    # Guard checks: CPU inputs, non-plain nn.Linear subclasses (LoRA), and forward hooks must decline fusion.
    assert EPNemotronHMoELayer._can_fuse_shared_relu2_linear(ep_layer.shared_experts, x) is False
    handle = ep_layer.shared_experts.down_proj.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert ep_layer.shared_experts.down_proj._forward_hooks
        assert EPNemotronHMoELayer._can_fuse_shared_relu2_linear(ep_layer.shared_experts, x) is False
    finally:
        handle.remove()


def test_fused_relu2_linear_cpu_matches_eager_fwd_and_bwd():
    torch.manual_seed(11)
    for use_bias in (False, True):
        up = torch.randn(2, 7, 24, dtype=torch.float32) * 2.0
        w = torch.randn(16, 24, dtype=torch.float32) * 0.1
        b = torch.randn(16, dtype=torch.float32) * 0.1 if use_bias else None
        grad = torch.randn(2, 7, 16, dtype=torch.float32)

        u1, w1 = up.clone().requires_grad_(True), w.clone().requires_grad_(True)
        b1 = b.clone().requires_grad_(True) if b is not None else None
        u2, w2 = up.clone().requires_grad_(True), w.clone().requires_grad_(True)
        b2 = b.clone().requires_grad_(True) if b is not None else None

        o1 = fused_relu2_linear(u1, w1, b1)
        o2 = F.linear(relu2_eager(u2), w2, b2)
        assert torch.equal(o1, o2)
        o1.backward(grad)
        o2.backward(grad)
        assert torch.equal(u1.grad, u2.grad)
        assert torch.equal(w1.grad, w2.grad)
        if use_bias:
            assert torch.equal(b1.grad, b2.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
