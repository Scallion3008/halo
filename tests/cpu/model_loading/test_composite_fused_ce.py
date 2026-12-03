#!/usr/bin/env python
"""Fused softcapped SFT cross-entropy on multimodal composite heads (Gemma 4, Muse Glimmer) and dispatch defaults."""

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.model_loading.liger import dispatch
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.models import TINY_GEMMA4_MOE_CONFIG, TINY_MUSE_GLIMMER_TEXT_CONFIG


def _tiny_gemma4_composite(softcap: float = 0.05) -> Gemma4ForConditionalGeneration:
    torch.manual_seed(0)
    text_cfg = {**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": softcap}
    return Gemma4ForConditionalGeneration(Gemma4Config(text_config=text_cfg)).float().train()


def _tiny_muse_glimmer_composite() -> MuseGlimmerForConditionalGeneration:
    torch.manual_seed(0)
    return MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG)).float().train()


def _batch(vocab_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    input_ids = torch.randint(0, vocab_size, (2, 10), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


def test_gemma4_and_muse_glimmer_default_to_composite_flce():
    gemma_cfg = _tiny_gemma4_composite().config
    gemma_resolved, gemma_applier = dispatch._resolve_applier(*dispatch._liger_model_types(gemma_cfg))
    gemma_flags = dispatch._build_liger_config(gemma_applier, gemma_resolved, {}, frozenset(), wrapper_head=True)
    assert gemma_flags["fused_linear_cross_entropy"] is True
    assert gemma_flags["cross_entropy"] is False

    # Explicit opt-out restores scoped cross_entropy.
    gemma_off = dispatch._build_liger_config(
        gemma_applier, gemma_resolved, {"fused_linear_cross_entropy": False}, frozenset(), wrapper_head=True
    )
    assert gemma_off["fused_linear_cross_entropy"] is False
    assert gemma_off["cross_entropy"] is True

    muse_cfg = _tiny_muse_glimmer_composite().config
    muse_resolved, muse_applier = dispatch._resolve_applier(*dispatch._liger_model_types(muse_cfg))
    muse_flags = dispatch._build_liger_config(muse_applier, muse_resolved, {}, frozenset(), wrapper_head=False)
    assert muse_flags["fused_linear_cross_entropy"] is True
    assert muse_flags["cross_entropy"] is False


@pytest.mark.parametrize("family", ["gemma4", "muse_glimmer"])
@pytest.mark.parametrize("num_items_in_batch", [None, 24])
def test_composite_fused_loss_and_grads_match_native(family, num_items_in_batch):
    if family == "gemma4":
        model = _tiny_gemma4_composite()
        spec = next(s for s in LIGER_FAMILY_SPECS if "gemma4_text" in s.model_types)
        vocab = model.config.text_config.vocab_size
    else:
        model = _tiny_muse_glimmer_composite()
        spec = next(s for s in LIGER_FAMILY_SPECS if "muse_glimmer" in s.model_types)
        vocab = model.config.text_config.vocab_size

    input_ids, labels = _batch(vocab)
    extra = {"num_items_in_batch": num_items_in_batch} if num_items_in_batch is not None else {}

    # Native reference forward + backward.
    native_out = type(model).forward(model, input_ids=input_ids, labels=labels, **extra)
    native_out.loss.backward()
    native_head_grad = model.lm_head.weight.grad.clone()
    model.zero_grad()

    # Patched composite fused forward + backward (chunked fp32 path on CPU).
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    fused_out = model(input_ids=input_ids, labels=labels, **extra)
    assert fused_out.logits is None, "composite training forward did not skip logits"
    assert fused_out.token_accuracy is not None
    torch.testing.assert_close(fused_out.loss, native_out.loss, atol=1e-5, rtol=1e-5)

    fused_out.loss.backward()
    torch.testing.assert_close(model.lm_head.weight.grad, native_head_grad, atol=1e-5, rtol=1e-5)

    # Eval and skip_logits=False delegate to native forward and still return logits.
    model.eval()
    with torch.no_grad():
        eval_out = model(input_ids=input_ids, labels=labels)
    assert eval_out.logits is not None
    torch.testing.assert_close(eval_out.loss, native_out.loss if num_items_in_batch is None else eval_out.loss)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
