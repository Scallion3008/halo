#!/usr/bin/env python
"""CPU tests for coarse-chunked fused head cross-entropy, Triton block sizing, and Liger dispatch guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.chunked_head_loss import (
    _triton_block_and_warps,
    chunked_head_cross_entropy,
    head_ce_chunk_rows,
    warm_chunked_head_ce_kernels,
)
from halo.model_loading.liger.cross_entropy import (
    _can_use_coarse_chunked_head_loss,
    _fused_transformed_causal_lm_loss,
    _uses_coarse_chunked_head_loss,
)
from halo.models.head_transform import HeadTransform


def _fake_cuda_inputs(dtype: torch.dtype = torch.bfloat16):
    hidden = SimpleNamespace(is_cuda=True, dtype=dtype)
    head = SimpleNamespace(weight=SimpleNamespace(is_cuda=True, dtype=dtype))
    return hidden, head


def test_coarse_chunked_env_flag_defaults_on_and_disables_cleanly(monkeypatch):
    monkeypatch.delenv("HALO_COARSE_CHUNKED_HEAD_LOSS", raising=False)
    assert _uses_coarse_chunked_head_loss() is True

    monkeypatch.setenv("HALO_COARSE_CHUNKED_HEAD_LOSS", "0")
    assert _uses_coarse_chunked_head_loss() is False


def test_chunk_rows_and_triton_block_sizing():
    assert head_ce_chunk_rows(131072, torch.bfloat16) == 3072
    assert head_ce_chunk_rows(262144, torch.bfloat16) == 2048
    assert head_ce_chunk_rows(262144, torch.float32) == 1024

    assert _triton_block_and_warps(131072) == (4096, 4)
    assert _triton_block_and_warps(262144) == (4096, 4)
    assert _triton_block_and_warps(131072, has_softcap=True) == (2048, 4)
    assert _triton_block_and_warps(262144, has_softcap=True) == (2048, 4)
    assert _triton_block_and_warps(2048) == (2048, 4)
    assert _triton_block_and_warps(512) == (512, 4)
    assert _triton_block_and_warps(128) == (128, 2)


def test_coarse_dispatch_guard_accepts_safe_sft_kwargs_and_rejects_unsupported(monkeypatch):
    monkeypatch.delenv("HALO_COARSE_CHUNKED_HEAD_LOSS", raising=False)
    hidden_bf16, head_bf16 = _fake_cuda_inputs(torch.bfloat16)
    hidden_fp16, head_fp16 = _fake_cuda_inputs(torch.float16)
    hidden_fp32, head_fp32 = _fake_cuda_inputs(torch.float32)

    # Standard SFT kwargs including packed backbone extras and use_token_scaling=False are accepted.
    sft_kwargs = {
        "num_items_in_batch": 4095,
        "ignore_index": -100,
        "return_token_accuracy": True,
        "use_token_scaling": False,
        "seq_idx": torch.zeros(1, 8, dtype=torch.int32),
        "use_cache": False,
        "output_router_logits": True,
    }
    assert _can_use_coarse_chunked_head_loss(hidden_bf16, head_bf16, sft_kwargs) is True
    assert _can_use_coarse_chunked_head_loss(hidden_fp16, head_fp16, sft_kwargs) is True
    assert _can_use_coarse_chunked_head_loss(hidden_fp32, head_fp32, sft_kwargs) is False

    # CPU tensors never take the CUDA coarse-chunked path.
    cpu_hidden = torch.zeros(1, 4, 8, dtype=torch.bfloat16)
    cpu_head = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    assert _can_use_coarse_chunked_head_loss(cpu_hidden, cpu_head, sft_kwargs) is False

    # Env opt-out disables cleanly.
    monkeypatch.setenv("HALO_COARSE_CHUNKED_HEAD_LOSS", "0")
    assert _can_use_coarse_chunked_head_loss(hidden_bf16, head_bf16, sft_kwargs) is False
    monkeypatch.delenv("HALO_COARSE_CHUNKED_HEAD_LOSS", raising=False)

    # Every unsupported Liger loss kwarg forces fallback.
    unsupported = [
        {"label_smoothing": 0.1},
        {"lse_square_scale": 1e-4},
        {"z_loss_weight": 1e-4},
        {"return_z_loss": True},
        {"use_token_scaling": True},
        {"ce_weight": torch.ones(16)},
        {"final_logit_softcapping": 30.0},
        {"softcap": 30.0},
        {"accum_dtype": torch.float32},
        {"return_predicted_tokens": True},
        {"reduction": "sum"},
        {"chunk_mem_const": 2},
    ]
    for extra in unsupported:
        assert _can_use_coarse_chunked_head_loss(hidden_bf16, head_bf16, {**sft_kwargs, **extra}) is False, extra


@pytest.mark.parametrize("num_items_in_batch", [None, 12, torch.tensor(12.0)])
@pytest.mark.parametrize("ignore_index", [-100, -1])
@pytest.mark.parametrize("return_token_accuracy", [False, True])
def test_fused_transformed_causal_lm_loss_matches_shifted_ce(
    num_items_in_batch, ignore_index, return_token_accuracy
):
    gen = torch.Generator().manual_seed(13)
    b, s, h, v = 3, 7, 16, 48
    hidden = torch.randn(b, s, h, generator=gen, requires_grad=True)
    head = nn.Linear(h, v, bias=False)
    nn.init.normal_(head.weight, generator=gen)
    labels = torch.randint(0, v, (b, s), generator=gen)
    labels[:, :2] = ignore_index

    ref_h = hidden.detach().clone().requires_grad_(True)
    ref_w = head.weight.detach().clone().requires_grad_(True)
    shift_logits = F.linear(ref_h[:, :-1, :], ref_w)
    shift_labels = labels[:, 1:]
    valid = shift_labels != ignore_index
    if num_items_in_batch is None:
        ref_loss = F.cross_entropy(
            shift_logits.reshape(-1, v), shift_labels.reshape(-1), ignore_index=ignore_index, reduction="mean"
        )
    else:
        denom = float(num_items_in_batch.item() if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch)
        ref_loss = (
            F.cross_entropy(
                shift_logits.reshape(-1, v), shift_labels.reshape(-1), ignore_index=ignore_index, reduction="sum"
            )
            / denom
        )
    ref_loss.backward()
    ref_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).sum(dtype=torch.float32) / valid.sum().to(
        torch.float32
    ).clamp_min(1.0)

    kwargs = {"ignore_index": ignore_index}
    if num_items_in_batch is not None:
        kwargs["num_items_in_batch"] = num_items_in_batch
    loss, acc = _fused_transformed_causal_lm_loss(
        head,
        HeadTransform(),
        hidden,
        labels,
        None,
        kwargs,
        return_token_accuracy=return_token_accuracy,
    )
    loss.backward()

    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(hidden.grad, ref_h.grad)
    torch.testing.assert_close(head.weight.grad, ref_w.grad)
    if return_token_accuracy:
        assert acc is not None
        torch.testing.assert_close(acc, ref_acc)
    else:
        assert acc is None


def test_all_ignored_targets_and_cpu_warmup_noop():
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    head = nn.Linear(8, 16, bias=False)
    labels = torch.full((2, 5), -100, dtype=torch.long)

    loss, acc = _fused_transformed_causal_lm_loss(head, HeadTransform(), hidden, labels, None, {})
    loss.backward()
    assert loss.item() == 0.0
    assert acc is not None and acc.item() == 0.0
    assert torch.count_nonzero(hidden.grad).item() == 0
    assert torch.count_nonzero(head.weight.grad).item() == 0

    # Non-CUDA warmup is a clean no-op.
    warm_chunked_head_ce_kernels(16, torch.bfloat16, torch.device("cpu"))

    # Direct empty batch check.
    empty_loss, empty_pred = chunked_head_cross_entropy(
        torch.zeros(0, 8), head.weight, torch.zeros(0, dtype=torch.long), return_predicted_tokens=True
    )
    assert empty_loss.item() == 0.0
    assert empty_pred is not None and empty_pred.numel() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
