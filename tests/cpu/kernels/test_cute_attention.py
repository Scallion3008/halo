#!/usr/bin/env python
"""CPU contract tests for ``halo.kernels.cute_attention``: signature parity with ``split_head_attention``,
architecture/shape/window rejection guards, shared-KV aliasing detection, and scratch-budget tile sizing."""

from __future__ import annotations

import inspect

import pytest
import torch

from halo.kernels.cute_attention import (
    _D512_SCRATCH_BUDGET_BYTES,
    _is_shared_kv,
    _select_d512_tiles,
    cute_attention,
    cute_attention_unsupported,
    warm_cute_attention_kernels,
)
from halo.kernels.split_head_attention import split_head_attention, warm_split_head_kernels


def test_drop_in_signature_matches_split_head_attention():
    assert inspect.signature(cute_attention) == inspect.signature(split_head_attention), (
        "cute_attention must keep exact drop-in parameter parity with split_head_attention"
    )
    assert inspect.signature(warm_cute_attention_kernels) == inspect.signature(warm_split_head_kernels), (
        "warm_cute_attention_kernels must match warm_split_head_kernels"
    )


def test_unsupported_guards_reject_invalid_configs():
    cuda_dev = torch.device("cuda", 0)
    assert cute_attention_unsupported(torch.float32, cuda_dev, 256, 16, 8) is not None
    assert cute_attention_unsupported(torch.bfloat16, cuda_dev, 128, 16, 8) is not None
    assert cute_attention_unsupported(torch.bfloat16, cuda_dev, 256, 15, 8) is not None
    assert cute_attention_unsupported(torch.bfloat16, cuda_dev, 256, 16, 0) is not None
    assert cute_attention_unsupported(torch.bfloat16, cuda_dev, 512, 16, 2, window_size=1024) is not None
    assert cute_attention_unsupported(torch.bfloat16, cuda_dev, 256, 16, 8, window_size=1) is not None
    assert cute_attention_unsupported(torch.bfloat16, cuda_dev, 256, 16, 8, window_size=0) is not None
    assert cute_attention_unsupported(torch.bfloat16, torch.device("cpu"), 256, 16, 8) is not None


def test_unsupported_rejects_non_blackwell_cuda(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("halo.kernels.cute_attention._device_sm_major", lambda idx: 9)
    monkeypatch.setattr("halo.kernels.cute_attention._cute_stack_available", lambda: True)
    reason = cute_attention_unsupported(torch.bfloat16, torch.device("cuda", 0), 256, 16, 8, window_size=1024)
    assert reason is not None and "SM9x" in reason


def test_unsupported_accepts_blackwell_gemma4_geometries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("halo.kernels.cute_attention._device_sm_major", lambda idx: 10)
    monkeypatch.setattr("halo.kernels.cute_attention._cute_stack_available", lambda: True)
    monkeypatch.setattr("halo.kernels.cute_attention._load_cublas_strided_batched_ex", lambda: object())
    dev = torch.device("cuda", 0)
    assert cute_attention_unsupported(torch.bfloat16, dev, 256, 16, 8, window_size=1024) is None
    assert cute_attention_unsupported(torch.bfloat16, dev, 256, 16, 8, window_size=None) is None
    assert cute_attention_unsupported(torch.float16, dev, 256, 16, 8, window_size=512) is None
    assert cute_attention_unsupported(torch.bfloat16, dev, 512, 16, 2, window_size=None) is None
    assert cute_attention_unsupported(torch.float16, dev, 512, 16, 2, window_size=None) is None


def test_cute_attention_validates_tensor_ranks_and_shapes():
    q = torch.zeros(1, 16, 32, 256, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 32, 256, dtype=torch.bfloat16)
    v = torch.zeros(1, 8, 32, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        cute_attention(q, k, v, scale=1.0)
    with pytest.raises(ValueError, match="4D"):
        cute_attention(q[0], k, v, scale=1.0)
    with pytest.raises(ValueError, match="matching query"):
        cute_attention(q, k[:, :, :16, :], v[:, :, :16, :], scale=1.0)
    with pytest.raises(ValueError, match="one dtype"):
        cute_attention(q, k.half(), v.half(), scale=1.0)
    with pytest.raises(ValueError, match="max_seqlen"):
        cute_attention(q, k, v, scale=1.0, cu_seqlens=torch.tensor([0, 32], dtype=torch.int32), max_seqlen=None)


def test_shared_kv_detection():
    base = torch.zeros(1, 2, 16, 512, dtype=torch.bfloat16)
    assert _is_shared_kv(base, base)
    assert _is_shared_kv(base, base.view(1, 2, 16, 512))
    assert not _is_shared_kv(base, base.clone())
    assert not _is_shared_kv(base, base.transpose(1, 2).contiguous().transpose(1, 2))


@pytest.mark.parametrize(
    ("batch_kv", "gqa_group", "seq_len"),
    [
        (2, 8, 32768),
        (2, 8, 16384),
        (4, 8, 8192),
        (10, 8, 4096),
        (32, 8, 1024),
    ],
)
def test_d512_tile_selector_respects_scratch_budget(batch_kv: int, gqa_group: int, seq_len: int):
    c_m, c_n = _select_d512_tiles(batch_kv, gqa_group, seq_len)
    eff_m, eff_n = min(c_m, seq_len), min(c_n, seq_len)
    scratch_bytes = batch_kv * gqa_group * 12 * eff_m * eff_n
    assert scratch_bytes <= _D512_SCRATCH_BUDGET_BYTES, (
        f"tile ({c_m}, {c_n}) exceeds scratch budget: {scratch_bytes / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
