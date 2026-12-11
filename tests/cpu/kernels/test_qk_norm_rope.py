#!/usr/bin/env python
"""CPU tests for ``halo/kernels/rmsnorm.py``, ``halo/kernels/qk_norm_rope.py``, and the Gemma 4 attention/router
patches: reference parity, env toggles, precondition guards, and patch idempotence."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextAttention

from halo.kernels.qk_norm_rope import (
    _bwd_p_tok,
    _fwd_1d_chunk_and_grid,
    can_use_fused_norm_rope,
    can_use_fused_qkv_norm_rope,
    eager_norm_rope,
    eager_qkv_norm_rope,
    fused_norm_rope,
    fused_qk_norm_rope_enabled,
    fused_qkv_norm_rope,
)
from halo.kernels.rmsnorm import quack_rms_norm_enabled, rms_norm_gemma
from halo.models.families import gemma4 as gemma4_family
from halo.models.gradient_checkpointing import patch_layer_forward


def test_env_flags_default_on_and_disable_cleanly(monkeypatch):
    monkeypatch.delenv("HALO_QUACK_RMSNORM", raising=False)
    monkeypatch.delenv("HALO_FUSED_QK_NORM_ROPE", raising=False)
    monkeypatch.delenv("HALO_FUSED_ROPE", raising=False)
    assert quack_rms_norm_enabled() is True
    assert fused_qk_norm_rope_enabled() is True

    monkeypatch.setenv("HALO_QUACK_RMSNORM", "0")
    assert quack_rms_norm_enabled() is False

    monkeypatch.setenv("HALO_FUSED_QK_NORM_ROPE", "0")
    assert fused_qk_norm_rope_enabled() is False

    monkeypatch.delenv("HALO_FUSED_QK_NORM_ROPE")
    monkeypatch.setenv("HALO_FUSED_ROPE", "0")
    assert fused_qk_norm_rope_enabled() is False


@pytest.mark.parametrize("with_scale", [True, False])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_rms_norm_gemma_cpu_matches_eager_forward_and_backward(with_scale, act_dtype, weight_dtype):
    torch.manual_seed(0)
    eager = Gemma4RMSNorm(64, eps=1e-6, with_scale=with_scale).to(weight_dtype)
    if with_scale:
        with torch.no_grad():
            eager.weight.normal_(1.0, 0.2)
    x = (torch.randn(4, 8, 64) * 2.0).to(act_dtype)
    dy = torch.randn(4, 8, 64).to(act_dtype)

    x_ref = x.clone().requires_grad_(True)
    y_ref = eager(x_ref)
    y_ref.backward(dy)

    x_got = x.clone().requires_grad_(True)
    w_got = eager.weight.detach().clone().requires_grad_(True) if with_scale else None
    y_got = rms_norm_gemma(x_got, w_got, 1e-6)
    y_got.backward(dy)

    assert y_got.dtype == act_dtype
    tol = {"rtol": 1e-5, "atol": 1e-5} if act_dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(y_got, y_ref, **tol)
    torch.testing.assert_close(x_got.grad, x_ref.grad, **tol)
    if with_scale:
        assert w_got.grad.dtype == weight_dtype
        torch.testing.assert_close(w_got.grad, eager.weight.grad, **tol)


@pytest.mark.parametrize("k_eq_v", [False, True])
def test_fused_qkv_norm_rope_cpu_fallback_matches_eager_and_gradcheck(k_eq_v):
    torch.manual_seed(3)
    b, s, hq, hkv, d = 2, 5, 4, 2, 32
    q0 = torch.randn(b, s, hq, d, dtype=torch.float32)
    k0 = torch.randn(b, s, hkv, d, dtype=torch.float32)
    v0 = None if k_eq_v else torch.randn(b, s, hkv, d, dtype=torch.float32)
    qw0 = torch.randn(d, dtype=torch.float32) * 0.2 + 1.0
    kw0 = torch.randn(d, dtype=torch.float32) * 0.2 + 1.0
    angles = torch.randn(b, s, d // 2, dtype=torch.float32)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1)

    assert not can_use_fused_norm_rope(q0, qw0, cos, sin)
    assert not can_use_fused_qkv_norm_rope(q0, k0, v0, qw0, kw0, cos, sin)

    q_got = q0.clone().requires_grad_(True)
    k_got = k0.clone().requires_grad_(True)
    v_got = None if k_eq_v else v0.clone().requires_grad_(True)
    qw_got = qw0.clone().requires_grad_(True)
    kw_got = kw0.clone().requires_grad_(True)
    oq_got, ok_got, ov_got = fused_qkv_norm_rope(q_got, k_got, v_got, qw_got, kw_got, cos, sin, eps=1e-6)
    oq_ref, ok_ref, ov_ref = eager_qkv_norm_rope(q0, k0, v0, qw0, kw0, cos, sin, eps=1e-6)
    assert torch.equal(oq_got, oq_ref)
    assert torch.equal(ok_got, ok_ref)
    assert torch.equal(ov_got, ov_ref)

    sq = fused_norm_rope(q0, qw0, cos, sin, eps=1e-6)
    assert torch.equal(sq, eager_norm_rope(q0, qw0, cos, sin, eps=1e-6))

    # Backward grads agree with separate F.rms_norm + RoPE + transpose.
    dq, dk, dv = torch.randn_like(oq_got), torch.randn_like(ok_got), torch.randn_like(ov_got)
    torch.autograd.backward((oq_got, ok_got, ov_got), (dq, dk, dv))

    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    v_ref = None if k_eq_v else v0.clone().requires_grad_(True)
    qw_ref = qw0.clone().requires_grad_(True)
    kw_ref = kw0.clone().requires_grad_(True)
    oq_r, ok_r, ov_r = eager_qkv_norm_rope(q_ref, k_ref, v_ref, qw_ref, kw_ref, cos, sin, eps=1e-6)
    torch.autograd.backward((oq_r, ok_r, ov_r), (dq, dk, dv))
    torch.testing.assert_close(q_got.grad, q_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(k_got.grad, k_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(qw_got.grad, qw_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(kw_got.grad, kw_ref.grad, rtol=1e-6, atol=1e-6)
    if not k_eq_v:
        torch.testing.assert_close(v_got.grad, v_ref.grad, rtol=1e-6, atol=1e-6)


def test_gemma4_attention_patch_is_idempotent_and_matches_upstream_on_cpu():
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=32,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        num_experts=8,
        top_k_experts=2,
    )
    cfg._attn_implementation = "eager"
    prev_router = modeling_gemma4.Gemma4TextRouter.forward
    prev_attn = modeling_gemma4.Gemma4TextAttention.forward
    prev_mlp_cls = modeling_gemma4.Gemma4TextMLP
    prev_mlp_fwd = modeling_gemma4.Gemma4TextMLP.forward
    prev_model = modeling_gemma4.Gemma4Model.forward
    try:
        patch_layer_forward(modeling_gemma4.Gemma4TextAttention, gemma4_family.UPSTREAM_ATTENTION_FORWARD)
        torch.manual_seed(11)
        attn_ref = Gemma4TextAttention(cfg, layer_idx=0)
        for p in attn_ref.parameters():
            nn.init.normal_(p, std=0.1)
        attn_got = Gemma4TextAttention(cfg, layer_idx=0)
        attn_got.load_state_dict(attn_ref.state_dict())

        x = torch.randn(2, 6, 64)
        angles = torch.randn(2, 6, 16)
        pos_emb = (torch.cat((angles.cos(), angles.cos()), dim=-1), torch.cat((angles.sin(), angles.sin()), dim=-1))

        out_ref, _ = attn_ref(x, pos_emb, None, {})

        gemma4_family.apply_gemma4_patches()
        gemma4_family.apply_gemma4_patches()
        assert modeling_gemma4.Gemma4TextAttention.forward is gemma4_family._attention_forward
        assert modeling_gemma4.Gemma4TextRouter.forward is gemma4_family._router_forward

        out_got, _ = attn_got(x, pos_emb, None, {})
        assert torch.equal(out_got, out_ref)
    finally:
        patch_layer_forward(modeling_gemma4.Gemma4TextRouter, prev_router)
        patch_layer_forward(modeling_gemma4.Gemma4TextAttention, prev_attn)
        modeling_gemma4.Gemma4TextMLP = prev_mlp_cls
        patch_layer_forward(prev_mlp_cls, prev_mlp_fwd)
        patch_layer_forward(modeling_gemma4.Gemma4Model, prev_model)


def test_router_scale_fusion_formula_matches_unfused_in_fp32():
    """Fusing ``scale * scalar_root_size`` into RMSNorm weight preserves forward and gradients."""
    torch.manual_seed(5)
    x = torch.randn(17, 64, dtype=torch.float32)
    scale = torch.randn(64, dtype=torch.float32) * 0.2 + 1.0
    root = 64**-0.5
    dy = torch.randn_like(x)

    x_ref, s_ref = x.clone().requires_grad_(True), scale.clone().requires_grad_(True)
    y_ref = F.rms_norm(x_ref, (64,), None, 1e-6) * s_ref * root
    y_ref.backward(dy)

    x_got, s_got = x.clone().requires_grad_(True), scale.clone().requires_grad_(True)
    y_got = rms_norm_gemma(x_got, s_got * root, 1e-6)
    y_got.backward(dy)

    torch.testing.assert_close(y_got, y_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s_got.grad, s_ref.grad, rtol=1e-5, atol=1e-5)


def test_fwd_1d_chunk_and_bwd_p_tok_cover_all_tokens(monkeypatch):
    monkeypatch.setattr("halo.kernels.qk_norm_rope._sm_count", lambda _dev: 148)
    for n_tokens in (1, 17, 1024, 16384, 32768):
        for total_h in (16, 18, 32):
            chunk_t, grid_t = _fwd_1d_chunk_and_grid(n_tokens, total_h, 0)
            assert 1 <= chunk_t <= 32
            assert grid_t >= 1 and grid_t * chunk_t >= n_tokens
            assert (grid_t - 1) * chunk_t < n_tokens
            p_tok = _bwd_p_tok(n_tokens, total_h, 0)
            assert 1 <= p_tok <= n_tokens


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
