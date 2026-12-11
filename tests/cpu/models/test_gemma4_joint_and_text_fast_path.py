#!/usr/bin/env python
"""CPU tests for Gemma 4 joint dense MLP patching and the text-only ``Gemma4Model.forward`` fast path."""

from __future__ import annotations

import ast
import inspect
import textwrap
from contextlib import contextmanager

import pytest
import torch
from transformers import Gemma4Config, Gemma4Model
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, register_flex_sliding_attention
from halo.models.families import gemma4 as gemma4_family
from halo.models.gradient_checkpointing import patch_layer_forward
from tests.common.models import TINY_GEMMA4_MOE_CONFIG


@contextmanager
def _restore_gemma4_patches():
    prev_router = modeling_gemma4.Gemma4TextRouter.forward
    prev_attn = modeling_gemma4.Gemma4TextAttention.forward
    prev_mlp_cls = modeling_gemma4.Gemma4TextMLP
    prev_mlp_fwd = modeling_gemma4.Gemma4TextMLP.forward
    prev_model = modeling_gemma4.Gemma4Model.forward
    try:
        yield
    finally:
        patch_layer_forward(modeling_gemma4.Gemma4TextRouter, prev_router)
        patch_layer_forward(modeling_gemma4.Gemma4TextAttention, prev_attn)
        modeling_gemma4.Gemma4TextMLP = prev_mlp_cls
        patch_layer_forward(prev_mlp_cls, prev_mlp_fwd)
        patch_layer_forward(modeling_gemma4.Gemma4Model, prev_model)


def _tiny_gemma4_text_config(attn_impl: str = "eager") -> Gemma4TextConfig:
    cfg = Gemma4TextConfig(
        **{
            **TINY_GEMMA4_MOE_CONFIG,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_hidden_layers": 2,
        }
    )
    cfg._attn_implementation = attn_impl
    return cfg


def test_gemma4_text_fast_path_env_flag(monkeypatch):
    monkeypatch.delenv("HALO_GEMMA4_TEXT_FAST_PATH", raising=False)
    assert gemma4_family.gemma4_text_fast_path_enabled() is True
    monkeypatch.setenv("HALO_GEMMA4_TEXT_FAST_PATH", "0")
    assert gemma4_family.gemma4_text_fast_path_enabled() is False


def test_gemma4_mlp_patch_is_idempotent_liger_compatible_and_canonical_ast():
    with _restore_gemma4_patches():
        modeling_gemma4.Gemma4TextMLP = gemma4_family.UPSTREAM_MLP_CLASS
        patch_layer_forward(gemma4_family.UPSTREAM_MLP_CLASS, gemma4_family.UPSTREAM_MLP_FORWARD)

        gemma4_family.apply_gemma4_patches()
        first_cls = modeling_gemma4.Gemma4TextMLP
        gemma4_family.apply_gemma4_patches()
        assert modeling_gemma4.Gemma4TextMLP is first_cls
        assert first_cls.forward is gemma4_family._mlp_forward
        assert first_cls.__name__ == "Gemma4TextMLP"
        assert first_cls.__module__ == modeling_gemma4.__name__
        assert getattr(first_cls, "_halo_liger_patched_role", None) == "glu_mlp"

        # Canonical GLU AST check from test_liger_family_coverage must remain satisfied.
        node = ast.parse(textwrap.dedent(inspect.getsource(first_cls.forward))).body[0]
        attrs = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
        assert attrs == {"down_proj", "act_fn", "gate_proj", "up_proj"}

        # Running Liger's apply_fused_modules after apply_gemma4_patches must preserve our class & forward.
        spec = next(s for s in LIGER_FAMILY_SPECS if "gemma4_text" in s.model_types)
        apply_fused_modules(modeling_gemma4, spec, {"geglu": True})
        assert modeling_gemma4.Gemma4TextMLP is first_cls
        assert modeling_gemma4.Gemma4TextMLP.forward is gemma4_family._mlp_forward

        # Reverse order: Liger first, then apply_gemma4_patches.
        modeling_gemma4.Gemma4TextMLP = gemma4_family.UPSTREAM_MLP_CLASS
        apply_fused_modules(modeling_gemma4, spec, {"geglu": True})
        assert modeling_gemma4.Gemma4TextMLP.forward is not gemma4_family._mlp_forward
        gemma4_family.apply_gemma4_patches()
        assert modeling_gemma4.Gemma4TextMLP.forward is gemma4_family._mlp_forward

        # Parity vs stock Gemma4TextMLP on CPU.
        cfg = _tiny_gemma4_text_config()
        torch.manual_seed(9)
        ref = gemma4_family.UPSTREAM_MLP_CLASS(cfg, layer_idx=0)
        got = modeling_gemma4.Gemma4TextMLP(cfg, layer_idx=0)
        got.load_state_dict(ref.state_dict())
        assert getattr(got, "_halo_glu_mul", None) is not None

        x0 = torch.randn(2, 6, cfg.hidden_size)
        dy = torch.randn_like(x0)
        x_ref = x0.clone().requires_grad_(True)
        y_ref = ref(x_ref)
        y_ref.backward(dy)

        x_got = x0.clone().requires_grad_(True)
        y_got = got(x_got)
        y_got.backward(dy)

        torch.testing.assert_close(y_got, y_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        for (name, p_got), (_, p_ref) in zip(got.named_parameters(), ref.named_parameters(), strict=True):
            torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-5, atol=1e-5, msg=name)

        # Public phase-1 helper matches act(gate(x)) * up(x).
        mid_got = gemma4_family.gemma4_dense_mlp_phase1(got, x0)
        mid_ref = ref.act_fn(ref.gate_proj(x0)) * ref.up_proj(x0)
        torch.testing.assert_close(mid_got, mid_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("attn_impl", ["eager", SDPA_FLEX_SLIDING])
@pytest.mark.parametrize("mask_kind", ["none", "all_ones", "padded"])
@pytest.mark.parametrize("return_dict", [True, False])
def test_gemma4_model_text_fast_path_matches_upstream_and_skips_placeholder_mask(
    attn_impl, mask_kind, return_dict, monkeypatch
):
    if attn_impl == SDPA_FLEX_SLIDING:
        register_flex_sliding_attention()
    text_cfg = _tiny_gemma4_text_config(attn_impl=attn_impl)
    vlm_cfg = Gemma4Config(text_config=text_cfg.to_dict())
    vlm_cfg._attn_implementation = attn_impl
    vlm_cfg.text_config._attn_implementation = attn_impl

    with _restore_gemma4_patches():
        patch_layer_forward(modeling_gemma4.Gemma4Model, gemma4_family.UPSTREAM_MODEL_FORWARD)
        torch.manual_seed(17)
        ref = Gemma4Model(vlm_cfg).float().train()
        got = Gemma4Model(vlm_cfg).float().train()
        got.load_state_dict(ref.state_dict())

        ids = torch.randint(3, text_cfg.vocab_size, (2, 10))
        if mask_kind == "none":
            attn_mask = None
        elif mask_kind == "all_ones":
            attn_mask = torch.ones_like(ids)
        else:
            attn_mask = torch.ones_like(ids)
            attn_mask[1, -3:] = 0

        out_ref = ref(input_ids=ids, attention_mask=attn_mask, use_cache=False, return_dict=return_dict)
        hs_ref = out_ref.last_hidden_state if return_dict else out_ref[0]
        grad_out = torch.randn_like(hs_ref)
        hs_ref.backward(grad_out)

        gemma4_family.apply_gemma4_patches()
        assert modeling_gemma4.Gemma4Model.forward is gemma4_family._model_forward

        placeholder_calls = 0
        orig_placeholder = modeling_gemma4.Gemma4Model.get_placeholder_mask

        def spy_placeholder(self, *args, **kwargs):
            nonlocal placeholder_calls
            placeholder_calls += 1
            return orig_placeholder(self, *args, **kwargs)

        # Keep method identity on the class so _can_use_text_only_fast_path still engages,
        # while verifying get_placeholder_mask is never called on pure text.
        monkeypatch.setattr(modeling_gemma4.Gemma4Model, "get_placeholder_mask", spy_placeholder)
        out_got = got(input_ids=ids, attention_mask=attn_mask, use_cache=False, return_dict=return_dict)
        hs_got = out_got.last_hidden_state if return_dict else out_got[0]
        hs_got.backward(grad_out)

        assert placeholder_calls == 0
        assert torch.equal(hs_got, hs_ref)
        for (name, p_got), (_, p_ref) in zip(got.named_parameters(), ref.named_parameters(), strict=True):
            if p_ref.grad is None:
                assert p_got.grad is None, name
            else:
                assert p_got.grad is not None, name
                torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-5, atol=1e-5, msg=name)


def test_gemma4_model_text_fast_path_falls_back_on_mm_token_type_ids_or_placeholder_tokens():
    text_cfg = _tiny_gemma4_text_config(attn_impl="eager")
    vlm_cfg = Gemma4Config(text_config=text_cfg.to_dict(), image_token_id=5)

    with _restore_gemma4_patches():
        patch_layer_forward(modeling_gemma4.Gemma4Model, gemma4_family.UPSTREAM_MODEL_FORWARD)
        torch.manual_seed(23)
        ref = Gemma4Model(vlm_cfg).float().eval()
        got = Gemma4Model(vlm_cfg).float().eval()
        got.load_state_dict(ref.state_dict())

        # Input containing literal image_token_id=5 without pixel_values must match upstream (replaces with pad_token_id).
        ids_with_placeholder = torch.tensor([[3, 5, 7, 9, 11, 13]], dtype=torch.long)
        with torch.no_grad():
            ref_ph = ref(input_ids=ids_with_placeholder, use_cache=False).last_hidden_state
            gemma4_family.apply_gemma4_patches()
            got_ph = got(input_ids=ids_with_placeholder, use_cache=False).last_hidden_state
        assert torch.equal(got_ph, ref_ph)

        # Passing mm_token_type_ids must fall back to upstream.
        ids_clean = torch.tensor([[3, 4, 7, 9, 11, 13]], dtype=torch.long)
        mm_tti = torch.zeros_like(ids_clean)
        with torch.no_grad():
            ref_mm = gemma4_family.UPSTREAM_MODEL_FORWARD(
                ref, input_ids=ids_clean, mm_token_type_ids=mm_tti, use_cache=False
            ).last_hidden_state
            got_mm = got(input_ids=ids_clean, mm_token_type_ids=mm_tti, use_cache=False).last_hidden_state
        assert torch.equal(got_mm, ref_mm)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
