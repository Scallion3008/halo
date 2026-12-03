#!/usr/bin/env python
"""Fused softcapped SFT cross-entropy on multimodal composite heads (Gemma 4, Muse Glimmer) and dispatch defaults."""

import pytest
import torch
import torch.nn.functional as F
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
)

from halo.kernels.chunked_head_loss import chunked_head_cross_entropy, head_ce_chunk_rows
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


def test_chunked_head_cross_entropy_transforms_and_frozen_head():
    assert head_ce_chunk_rows(262144, torch.bfloat16) == 2048
    assert head_ce_chunk_rows(262144, torch.float32) == 1024

    gen = torch.Generator().manual_seed(3)
    hidden = torch.randn(15, 16, generator=gen, requires_grad=True)
    weight = torch.randn(40, 16, generator=gen, requires_grad=True)
    bias = torch.randn(40, generator=gen, requires_grad=True)
    targets = torch.randint(0, 28, (15,), generator=gen)
    targets[:3] = -100

    # Reference with hidden_scale, vocab_size cut, bias, logit_scale, softcap, and num_items_in_batch.
    ref_h = hidden.detach().clone().requires_grad_(True)
    ref_w = weight.detach().clone().requires_grad_(True)
    ref_b = bias.detach().clone().requires_grad_(True)
    logits = F.linear(ref_h * 0.5, ref_w[:28], ref_b[:28]) * 0.25
    logits = torch.tanh(logits / 1.5) * 1.5
    ref_loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum") / 10.0
    ref_loss.backward()

    loss, pred = chunked_head_cross_entropy(
        hidden,
        weight,
        targets,
        bias,
        softcap=1.5,
        logit_scale=0.25,
        hidden_scale=0.5,
        vocab_size=28,
        num_items_in_batch=10,
        return_predicted_tokens=True,
        chunk_rows=4,
    )
    loss.backward()
    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(hidden.grad, ref_h.grad)
    torch.testing.assert_close(weight.grad, ref_w.grad)
    torch.testing.assert_close(bias.grad, ref_b.grad)
    assert pred is not None
    assert (pred[:3] == -1).all()
    assert torch.equal(pred[3:], logits[3:].argmax(dim=-1))

    # Frozen head leaves weight/bias grads None while keeping hidden grad intact.
    frozen_h = hidden.detach().clone().requires_grad_(True)
    frozen_w = weight.detach().clone().requires_grad_(True)
    frozen_b = bias.detach().clone().requires_grad_(True)
    frozen_loss, _ = chunked_head_cross_entropy(
        frozen_h,
        frozen_w,
        targets,
        frozen_b,
        softcap=1.5,
        logit_scale=0.25,
        hidden_scale=0.5,
        vocab_size=28,
        num_items_in_batch=10,
        frozen_head=True,
        chunk_rows=4,
    )
    frozen_loss.backward()
    torch.testing.assert_close(frozen_loss, ref_loss)
    torch.testing.assert_close(frozen_h.grad, ref_h.grad)
    assert frozen_w.grad is None
    assert frozen_b.grad is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
