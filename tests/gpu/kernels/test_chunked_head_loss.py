#!/usr/bin/env python
"""GPU parity tests for coarse-chunked fused head cross-entropy (EVEN_V / ragged V, backward scale skip / non-unit
scale, fp16 deferred scaling, plain LigerForCausalLMLoss routing, and warmup)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result

from halo.kernels.chunked_head_loss import chunked_head_cross_entropy, warm_chunked_head_ce_kernels
from halo.model_loading.liger.cross_entropy import _fused_causal_lm_loss
from halo.models.head_transform import HeadTransform
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _check_kernel_parity(
    name: str,
    *,
    n_rows: int,
    hidden_size: int,
    vocab_size: int,
    dtype: torch.dtype,
    chunk_rows: int,
    grad_scale: float = 1.0,
    num_items_in_batch: int | None = None,
    return_predicted: bool = True,
    softcap: float | None = None,
) -> dict[str, bool]:
    gen = torch.Generator(device="cuda").manual_seed(19)
    hidden = torch.randn(n_rows, hidden_size, device="cuda", dtype=dtype, generator=gen, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_size, device="cuda", dtype=dtype, generator=gen, requires_grad=True)
    targets = torch.randint(0, vocab_size, (n_rows,), device="cuda", generator=gen)
    targets[:7] = -100

    ref_h = hidden.detach().clone().requires_grad_(True)
    ref_w = weight.detach().clone().requires_grad_(True)
    logits = torch.mm(ref_h, ref_w.t()).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    if num_items_in_batch is None:
        ref_loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="mean")
    else:
        ref_loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum") / float(num_items_in_batch)
    (ref_loss * grad_scale).backward()

    loss, pred = chunked_head_cross_entropy(
        hidden,
        weight,
        targets,
        softcap=softcap,
        num_items_in_batch=num_items_in_batch,
        return_predicted_tokens=return_predicted,
        chunk_rows=chunk_rows,
    )
    (loss * grad_scale).backward()

    loss_diff = (loss.float() - ref_loss.float()).abs().item()
    dh_rel = _rel_l2(hidden.grad, ref_h.grad)
    dw_rel = _rel_l2(weight.grad, ref_w.grad)
    if return_predicted:
        pred_ok = bool(pred is not None and (pred[:7] == -1).all().item() and torch.equal(pred[7:], logits[7:].argmax(-1)))
    else:
        pred_ok = pred is None

    log(f"{name}: loss_diff={loss_diff:.3e}, dh_rel={dh_rel:.3e}, dw_rel={dw_rel:.3e}, pred_ok={pred_ok}")
    return {
        f"{name}_loss": loss_diff < 5e-3,
        f"{name}_grads": max(dh_rel, dw_rel) < 2e-2,
        f"{name}_pred": pred_ok,
    }


def _check_fused_causal_lm_routing() -> dict[str, bool]:
    """Verify ``_fused_causal_lm_loss`` matches ``LigerForCausalLMLoss`` on bf16 CUDA and honors env opt-out."""
    gen = torch.Generator(device="cuda").manual_seed(23)
    b, s, h, v = 2, 128, 256, 16384
    hidden = torch.randn(b, s, h, device="cuda", dtype=torch.bfloat16, generator=gen)
    head = nn.Linear(h, v, bias=False, device="cuda", dtype=torch.bfloat16)
    nn.init.normal_(head.weight, generator=gen)
    labels = torch.randint(0, v, (b, s), device="cuda", generator=gen)
    labels[:, :5] = -100
    model = SimpleNamespace(get_output_embeddings=lambda: head)

    # Reference via LigerForCausalLMLoss directly.
    ref_h = hidden.detach().clone().requires_grad_(True)
    ref_w = head.weight.detach().clone().requires_grad_(True)
    res = LigerForCausalLMLoss(
        hidden_states=ref_h,
        lm_head_weight=ref_w,
        labels=labels,
        hidden_size=h,
        num_items_in_batch=200,
        return_token_accuracy=True,
        use_token_scaling=False,
    )
    ref_loss, _, ref_acc, _ = unpack_cross_entropy_result(res)
    ref_loss.backward()

    # Coarse-chunked route via _fused_causal_lm_loss with packed backbone kwargs.
    h_coarse = hidden.detach().clone().requires_grad_(True)
    head.weight.grad = None
    prev = os.environ.get("HALO_COARSE_CHUNKED_HEAD_LOSS")
    os.environ["HALO_COARSE_CHUNKED_HEAD_LOSS"] = "1"
    try:
        loss, acc = _fused_causal_lm_loss(
            model,
            HeadTransform(),
            h_coarse,
            labels,
            None,
            {
                "num_items_in_batch": 200,
                "return_token_accuracy": True,
                "use_token_scaling": False,
                "seq_idx": torch.zeros(b, s, device="cuda", dtype=torch.int32),
            },
        )
        loss.backward()
        coarse_dw = head.weight.grad.clone()

        # Without return_token_accuracy, token_accuracy stays None like LigerForCausalLMLoss.
        with torch.no_grad():
            loss_no_acc, acc_none = _fused_causal_lm_loss(model, HeadTransform(), hidden, labels, None, {})
    finally:
        if prev is None:
            os.environ.pop("HALO_COARSE_CHUNKED_HEAD_LOSS", None)
        else:
            os.environ["HALO_COARSE_CHUNKED_HEAD_LOSS"] = prev

    loss_diff = (loss.float() - ref_loss.float()).abs().item()
    acc_diff = (acc.float() - ref_acc.float()).abs().item()
    dh_rel = _rel_l2(h_coarse.grad, ref_h.grad)
    dw_rel = _rel_l2(coarse_dw, ref_w.grad)
    log(
        f"routing_bf16: loss_diff={loss_diff:.3e}, acc_diff={acc_diff:.3e}, dh_rel={dh_rel:.3e}, "
        f"dw_rel={dw_rel:.3e}, no_acc_none={acc_none is None}"
    )
    return {
        "routing_loss": loss_diff < 5e-3,
        "routing_acc": acc_diff < 1e-5,
        "routing_grads": max(dh_rel, dw_rel) < 2e-2,
        "routing_no_acc_none": acc_none is None and bool(torch.isfinite(loss_no_acc).item()),
    }


def _check_warmup() -> dict[str, bool]:
    warm_chunked_head_ce_kernels(16384, torch.bfloat16, torch.device("cuda"))
    warm_chunked_head_ce_kernels(15000, torch.float16, torch.device("cuda"), has_softcap=True, has_bias=True)
    torch.cuda.synchronize()
    return {"warmup_ok": True}


@gpu_test_main(min_world_size=1, prefix="chunked_head_loss")
def run(_ctx):
    checks = {}
    # EVEN_V=True (16384 % 8192 == 0), grad_scale == 1.0 (triggers Triton zero-sync fast skip)
    checks.update(
        _check_kernel_parity(
            "even_v_bf16_scale1",
            n_rows=300,
            hidden_size=256,
            vocab_size=16384,
            dtype=torch.bfloat16,
            chunk_rows=128,
            grad_scale=1.0,
            return_predicted=True,
        )
    )
    # EVEN_V=False (15000 % 8192 != 0), non-unit grad_scale (exercises Triton scale path)
    checks.update(
        _check_kernel_parity(
            "ragged_v_bf16_scale025",
            n_rows=200,
            hidden_size=192,
            vocab_size=15000,
            dtype=torch.bfloat16,
            chunk_rows=64,
            grad_scale=0.25,
            num_items_in_batch=150,
            return_predicted=False,
        )
    )
    # fp16 deferred inv_denom scaling + softcap
    checks.update(
        _check_kernel_parity(
            "even_v_fp16_softcap",
            n_rows=160,
            hidden_size=128,
            vocab_size=16384,
            dtype=torch.float16,
            chunk_rows=64,
            grad_scale=0.5,
            softcap=30.0,
            return_predicted=True,
        )
    )
    # bf16 softcap (exercises tuned BLOCK_V=2048, num_warps=4 softcap path)
    checks.update(
        _check_kernel_parity(
            "even_v_bf16_softcap",
            n_rows=192,
            hidden_size=128,
            vocab_size=16384,
            dtype=torch.bfloat16,
            chunk_rows=64,
            grad_scale=1.0,
            softcap=30.0,
            return_predicted=True,
        )
    )
    checks.update(_check_fused_causal_lm_routing())
    checks.update(_check_warmup())
    return {"checks": checks}


if __name__ == "__main__":
    run()
