"""CPU parity and edge-case tests for fused residual-add + RMSNorm and Nemotron-H cross-layer fusion."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nem_mod
from transformers import NemotronHConfig, NemotronHModel

from halo.kernels.fused_rms_norm import fused_add_rms_norm
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules
from halo.model_loading.liger.residual_norm import apply_nemotron_residual_norm_fusion


def _tiny_nemotron_config() -> NemotronHConfig:
    return NemotronHConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        layers_block_type=["linear_attention", "moe", "linear_attention", "full_attention", "moe", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=4,
        mamba_head_dim=16,
        n_groups=2,
        ssm_state_size=8,
        conv_kernel=4,
        chunk_size=16,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        moe_latent_size=None,
        use_cache=False,
        attn_implementation="eager",
    )


@pytest.mark.parametrize("casting_mode", ["gemma", "llama", "none"])
@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_fused_add_rms_norm_cpu_fallback_parity(casting_mode: str, offset: float):
    torch.manual_seed(0)
    h = torch.randn(3, 5, 32, requires_grad=True)
    r = torch.randn(3, 5, 32, requires_grad=True)
    w = torch.empty(32).uniform_(0.5, 1.5).requires_grad_(True)
    h_ref, r_ref, w_ref = h.detach().clone().requires_grad_(True), r.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)

    y, u = fused_add_rms_norm(h, r, w, eps=1e-5, offset=offset, casting_mode=casting_mode)
    u_ref = r_ref + h_ref
    w_eff = w_ref + offset if offset != 0.0 else w_ref
    if casting_mode == "llama":
        y_ref = w_eff * F.rms_norm(u_ref, (32,), None, 1e-5)
    else:
        y_ref = F.rms_norm(u_ref, (32,), w_eff, 1e-5)

    dy, du = torch.randn_like(y), torch.randn_like(u)
    torch.autograd.backward((y, u), (dy, du))
    torch.autograd.backward((y_ref, u_ref), (dy, du))

    torch.testing.assert_close(u, u_ref)
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(h.grad, h_ref.grad)
    torch.testing.assert_close(r.grad, r_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)


@pytest.mark.parametrize(
    ("ckpt_mask", "use_reentrant", "freeze_embed", "min_fused"),
    [
        ([False] * 6, True, False, 6),
        ([True, False, True, False, False, False], True, False, 7),
        ([True, False, True, False, False, False], False, False, 7),
        ([True] * 6, True, False, 1),
        ([True, False, True, False, False, False], True, True, 7),
    ],
    ids=["no_gc", "selective_reentrant", "selective_nonreentrant", "full_gc", "frozen_embed_selective"],
)
def test_nemotron_residual_norm_fusion_cpu_parity(monkeypatch, ckpt_mask, use_reentrant, freeze_embed, min_fused):
    spec = next(s for s in LIGER_FAMILY_SPECS if "nemotron_h" in s.model_types)
    apply_fused_modules(nem_mod, spec, {"rms_norm": True})
    # Re-applying must be an idempotent no-op.
    assert apply_nemotron_residual_norm_fusion(nem_mod) is False

    torch.manual_seed(11)
    cfg = _tiny_nemotron_config()
    model = NemotronHModel(cfg).float()
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    loss_weight = torch.randn(2, 16, cfg.hidden_size)

    def run(enabled: bool):
        monkeypatch.setenv("HALO_BLACKWELL_RMS_NORM", "1" if enabled else "0")
        fused_calls = [0]
        orig_norm_fwd = nem_mod.NemotronHRMSNorm.forward

        def counting_forward(self_norm, hidden_states, residual=None):
            if residual is not None:
                fused_calls[0] += 1
            return orig_norm_fwd(self_norm, hidden_states, residual)

        monkeypatch.setattr(nem_mod.NemotronHRMSNorm, "forward", counting_forward)
        model.zero_grad(set_to_none=True)
        model.embeddings.weight.requires_grad_(not freeze_embed)
        model.train()
        if any(ckpt_mask):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
            for layer, flag in zip(model.layers, ckpt_mask, strict=True):
                layer.gradient_checkpointing = flag
        else:
            model.gradient_checkpointing_disable()
        out = model(input_ids=ids, use_cache=False).last_hidden_state
        (out * loss_weight).mean().backward()
        return (
            out.detach().clone(),
            {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None},
            fused_calls[0],
        )

    y_off, g_off, calls_off = run(False)
    y_on, g_on, calls_on = run(True)
    assert calls_off == 0 and calls_on >= min_fused, (calls_off, calls_on, min_fused)
    torch.testing.assert_close(y_on, y_off, rtol=1e-5, atol=1e-5)
    assert set(g_on) == set(g_off)
    for name in g_off:
        torch.testing.assert_close(g_on[name], g_off[name], rtol=1e-4, atol=1e-4)


def test_nemotron_residual_norm_edge_cases_pp_identity_capture_and_mtp(monkeypatch):
    spec = next(s for s in LIGER_FAMILY_SPECS if "nemotron_h" in s.model_types)
    apply_fused_modules(nem_mod, spec, {"rms_norm": True})
    monkeypatch.setenv("HALO_BLACKWELL_RMS_NORM", "1")

    torch.manual_seed(13)
    cfg = _tiny_nemotron_config()
    model = NemotronHModel(cfg).float().eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 16))

    # 1. output_hidden_states falls back cleanly and returns all layer states.
    out_hs = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    assert out_hs.hidden_states is not None and len(out_hs.hidden_states) == cfg.num_hidden_layers + 1

    # 2. MTP pre-hook on a draft layer must never see residual tensors or `_defer_residual` in captured args/kwargs.
    captured: list[tuple[tuple, dict]] = []

    def fake_mtp_capture(_module, args, kwargs):
        captured.append((args[1:], dict(kwargs)))

    fake_mtp_capture.__module__ = "halo.models.mtp.head"
    handle = model.layers[3].register_forward_pre_hook(fake_mtp_capture, with_kwargs=True)
    try:
        out_mtp = model(input_ids=ids, use_cache=False).last_hidden_state
    finally:
        handle.remove()
    assert len(captured) == 1
    assert captured[0][0] == ()
    assert "_defer_residual" not in captured[0][1]
    assert "_residual" not in captured[0][1]
    torch.testing.assert_close(out_mtp, out_hs.last_hidden_state, rtol=1e-5, atol=1e-5)

    # 3. Non-last PP stage replaces norm_f with nn.Identity(); must match unfused output.
    model.norm_f = nn.Identity()
    y_on = model(input_ids=ids, use_cache=False).last_hidden_state
    monkeypatch.setenv("HALO_BLACKWELL_RMS_NORM", "0")
    y_off = model(input_ids=ids, use_cache=False).last_hidden_state
    torch.testing.assert_close(y_on, y_off, rtol=1e-5, atol=1e-5)


def test_nemotron_residual_norm_unpadded_none_mask_matches_all_ones(monkeypatch):
    spec = next(s for s in LIGER_FAMILY_SPECS if "nemotron_h" in s.model_types)
    apply_fused_modules(nem_mod, spec, {"rms_norm": True})
    monkeypatch.setenv("HALO_BLACKWELL_RMS_NORM", "1")

    torch.manual_seed(17)
    cfg = _tiny_nemotron_config()
    cfg._attn_implementation = "sdpa"
    model = NemotronHModel(cfg).float().eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    ones_mask = torch.ones_like(ids)

    y_ones = model(input_ids=ids, attention_mask=ones_mask, use_cache=False).last_hidden_state
    y_none = model(input_ids=ids, attention_mask=None, use_cache=False).last_hidden_state
    torch.testing.assert_close(y_none, y_ones, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
