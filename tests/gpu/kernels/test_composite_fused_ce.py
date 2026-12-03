#!/usr/bin/env python
"""GPU parity and peak-memory check for fused softcapped SFT cross-entropy on Gemma 4 and Muse Glimmer."""

import torch
import torch.nn.functional as F
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
)

from halo.kernels.chunked_head_loss import chunked_head_cross_entropy
from halo.model_loading.liger.cross_entropy import _fused_transformed_causal_lm_loss
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_GEMMA4_MOE_CONFIG, TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.rank_log import log


def _check_composite_parity(name: str, model: torch.nn.Module, spec) -> dict:
    model = model.to(device="cuda", dtype=torch.bfloat16).train()
    vocab = model.config.text_config.vocab_size
    gen = torch.Generator(device="cuda").manual_seed(11)
    input_ids = torch.randint(0, vocab, (2, 32), device="cuda", generator=gen)
    labels = input_ids.clone()
    labels[:, :6] = -100

    native = type(model).forward(model, input_ids=input_ids, labels=labels, num_items_in_batch=50)
    native.loss.backward()
    native_grad = model.lm_head.weight.grad.clone()
    model.zero_grad()

    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    fused = model(input_ids=input_ids, labels=labels, num_items_in_batch=50)
    assert fused.logits is None, f"{name}: expected logits=None on fused path"
    fused.loss.backward()
    fused_grad = model.lm_head.weight.grad.clone()

    loss_diff = (fused.loss.float() - native.loss.float()).abs().item()
    grad_rel = (
        (fused_grad.float() - native_grad.float()).norm() / native_grad.float().norm().clamp_min(1e-12)
    ).item()
    log(f"{name}: loss_diff={loss_diff:.3e}, grad_rel_l2={grad_rel:.3e}")
    return {
        f"{name}_loss_match": loss_diff < 5e-3,
        f"{name}_grad_match": grad_rel < 2e-2,
    }


def _check_gemma4_head_memory() -> dict:
    """Verify fused softcapped head avoids materializing the 262k logits plane at T=4096."""
    hidden_size, vocab_size, tokens = 2816, 262144, 4096
    head = torch.nn.Linear(hidden_size, vocab_size, bias=False, device="cuda", dtype=torch.bfloat16)
    transform = HeadTransform(softcap=30.0)
    hidden = torch.randn(1, tokens, hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, vocab_size, (1, tokens), device="cuda")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    loss, acc = _fused_transformed_causal_lm_loss(head, transform, hidden, labels, None, {})
    loss.backward()
    torch.cuda.synchronize()
    peak_extra_gib = (torch.cuda.max_memory_allocated() - base_mem) / 2**30
    log(f"Gemma4 262k head T={tokens}: loss={loss.item():.4f}, acc={acc.item():.4f}, peak_extra={peak_extra_gib:.2f} GiB")
    # Unfused bf16 + fp32 logits + log_softmax at T=4096, V=262k is >8 GiB; fused stays under 3.5 GiB.
    return {
        "gemma4_262k_finite": bool(torch.isfinite(loss).item() and torch.isfinite(hidden.grad).all().item()),
        "gemma4_262k_low_mem": peak_extra_gib < 3.5,
    }


def _check_chunked_kernel_transforms() -> dict:
    """Verify multi-chunk CUDA Triton kernel parity across softcap, scales, bias, vocab cut, and frozen_head."""
    gen = torch.Generator(device="cuda").manual_seed(17)
    hidden = torch.randn(25, 64, device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
    weight = torch.randn(192, 64, device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
    bias = torch.randn(192, device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
    targets = torch.randint(0, 140, (25,), device="cuda", generator=gen)
    targets[:5] = -100

    ref_h = hidden.detach().clone().requires_grad_(True)
    ref_w = weight.detach().clone().requires_grad_(True)
    ref_b = bias.detach().clone().requires_grad_(True)
    logits = (torch.mm(ref_h * 0.5, ref_w[:140].t()).float() + ref_b[:140].float()) * 0.25
    logits = torch.tanh(logits / 2.0) * 2.0
    ref_loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum") / 16.0
    ref_loss.backward()

    loss, pred = chunked_head_cross_entropy(
        hidden,
        weight,
        targets,
        bias,
        softcap=2.0,
        logit_scale=0.25,
        hidden_scale=0.5,
        vocab_size=140,
        num_items_in_batch=16,
        return_predicted_tokens=True,
        chunk_rows=8,
    )
    loss.backward()

    loss_diff = (loss.float() - ref_loss.float()).abs().item()
    dh_rel = ((hidden.grad.float() - ref_h.grad.float()).norm() / ref_h.grad.float().norm().clamp_min(1e-12)).item()
    dw_rel = ((weight.grad.float() - ref_w.grad.float()).norm() / ref_w.grad.float().norm().clamp_min(1e-12)).item()
    db_rel = ((bias.grad.float() - ref_b.grad.float()).norm() / ref_b.grad.float().norm().clamp_min(1e-12)).item()
    pred_ok = bool(pred is not None and (pred[:5] == -1).all().item() and torch.equal(pred[5:], logits[5:].argmax(-1)))

    frozen_h = hidden.detach().clone().requires_grad_(True)
    frozen_w = weight.detach().clone().requires_grad_(True)
    frozen_loss, _ = chunked_head_cross_entropy(
        frozen_h,
        frozen_w,
        targets,
        bias.detach(),
        softcap=2.0,
        logit_scale=0.25,
        hidden_scale=0.5,
        vocab_size=140,
        num_items_in_batch=16,
        frozen_head=True,
        chunk_rows=8,
    )
    frozen_loss.backward()
    frozen_ok = bool(frozen_w.grad is None and torch.allclose(frozen_h.grad, hidden.grad, atol=1e-2, rtol=1e-2))

    log(
        f"chunked_kernel: loss_diff={loss_diff:.3e}, dh_rel={dh_rel:.3e}, dw_rel={dw_rel:.3e}, "
        f"db_rel={db_rel:.3e}, pred_ok={pred_ok}, frozen_ok={frozen_ok}"
    )
    return {
        "chunked_kernel_loss_match": loss_diff < 5e-3,
        "chunked_kernel_grad_match": max(dh_rel, dw_rel, db_rel) < 2e-2,
        "chunked_kernel_pred_match": pred_ok,
        "chunked_kernel_frozen_head": frozen_ok,
    }


@gpu_test_main(min_world_size=1, prefix="composite_fused_ce")
def run(_ctx):
    checks = {}
    gemma_spec = next(s for s in LIGER_FAMILY_SPECS if "gemma4_text" in s.model_types)
    gemma = Gemma4ForConditionalGeneration(
        Gemma4Config(text_config={**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": 0.5})
    )
    checks.update(_check_composite_parity("gemma4", gemma, gemma_spec))

    muse_spec = next(s for s in LIGER_FAMILY_SPECS if "muse_glimmer" in s.model_types)
    muse = MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG))
    checks.update(_check_composite_parity("muse_glimmer", muse, muse_spec))

    checks.update(_check_chunked_kernel_transforms())
    checks.update(_check_gemma4_head_memory())
    return {"checks": checks}


if __name__ == "__main__":
    run()
