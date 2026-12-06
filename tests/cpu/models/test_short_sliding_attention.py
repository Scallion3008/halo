"""CPU dispatch and warm-up tests for short-sequence (``seq_len <= sliding_window``) sliding-window attention in
``halo.models.attention.sdpa_flex_sliding``."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.models.attention import sdpa_flex_sliding
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG


def _doc_mask(lengths: list[int], pad: int = 0) -> torch.Tensor:
    doc = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)] + [torch.full((pad,), -1)])
    pos = torch.arange(doc.numel())
    real = doc >= 0
    return ((doc[:, None] == doc[None]) & (pos[None] <= pos[:, None]) & real[:, None] & real)[None, None]


def _qkv(batch: int = 2, heads: int = 16, kv_heads: int = 8, seq: int = 64, dim: int = 256, dtype=torch.bfloat16):
    return (
        torch.zeros(batch, heads, seq, dim, dtype=dtype),
        torch.zeros(batch, kv_heads, seq, dim, dtype=dtype),
        torch.zeros(batch, kv_heads, seq, dim, dtype=dtype),
    )


def _spy(label: str, calls: list):
    def fn(q, k, v, **kwargs):
        calls.append((label, kwargs))
        return q.transpose(1, 2).contiguous()

    return fn


def test_short_sliding_prefers_fa4_on_blackwell_dense_causal():
    q, k, v = _qkv(seq=64, dim=256)
    calls: list = []
    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto", "FLASH_ATTENTION_DETERMINISTIC": "0"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa2_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_short_causal_attention", _spy("fa4", calls)),
        patch.object(sdpa_flex_sliding, "_fa2_sliding_attention", _spy("fa2", calls)),
        patch.object(sdpa_flex_sliding, "_sdpa_flash_causal_attention", _spy("sdpa_flash", calls)),
    ):
        out = sdpa_flex_sliding._try_short_sliding_attention(
            q, k, v, attention_mask=None, scale=1.0, causal=True, sliding_window=1024
        )
    assert out is not None and out.shape == (2, 64, 16, 256)
    assert calls == [("fa4", {"scale": 1.0})]


def test_short_sliding_falls_back_from_fa4_on_determinism_non_blackwell_or_small_head_dim():
    q, k, v = _qkv(seq=64, dim=256)
    # 1. Deterministic mode skips FA4 and passes deterministic=True, window_size=None to FA2.
    calls: list = []
    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto", "FLASH_ATTENTION_DETERMINISTIC": "1"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa2_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_short_causal_attention", _spy("fa4", calls)),
        patch.object(sdpa_flex_sliding, "_fa2_sliding_attention", _spy("fa2", calls)),
    ):
        sdpa_flex_sliding._try_short_sliding_attention(
            q, k, v, attention_mask=None, scale=1.0, causal=True, sliding_window=1024
        )
    assert len(calls) == 1 and calls[0][0] == "fa2"
    assert calls[0][1]["window_size"] is None and calls[0][1]["deterministic"] is True

    # 2. Non-Blackwell without FA2 uses local flash SDPA with native GQA.
    calls.clear()
    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto", "FLASH_ATTENTION_DETERMINISTIC": "0"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: False),
        patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa2_available", lambda: False),
        patch.object(sdpa_flex_sliding, "_sdpa_flash_causal_attention", _spy("sdpa_flash", calls)),
    ):
        sdpa_flex_sliding._try_short_sliding_attention(
            q, k, v, attention_mask=None, scale=1.0, causal=True, sliding_window=1024
        )
    assert calls == [("sdpa_flash", {"scale": 1.0})]

    # 3. head_dim=64 on Blackwell skips FA4 (avoids JIT on tiny models) and uses FA2.
    q64, k64, v64 = _qkv(seq=32, dim=64)
    calls.clear()
    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto", "FLASH_ATTENTION_DETERMINISTIC": "0"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa2_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_short_causal_attention", _spy("fa4", calls)),
        patch.object(sdpa_flex_sliding, "_fa2_sliding_attention", _spy("fa2", calls)),
    ):
        sdpa_flex_sliding._try_short_sliding_attention(
            q64, k64, v64, attention_mask=None, scale=1.0, causal=True, sliding_window=32
        )
    assert len(calls) == 1 and calls[0][0] == "fa2"


def test_short_sliding_handles_packed_and_single_doc_materialized_masks():
    q, k, v = _qkv(batch=1, seq=64, dim=256)
    single_mask = _doc_mask([64])
    packed_mask = _doc_mask([40, 24])
    calls: list = []
    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto", "FLASH_ATTENTION_DETERMINISTIC": "0"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa2_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_short_causal_attention", _spy("fa4", calls)),
        patch.object(sdpa_flex_sliding, "_fa2_sliding_attention", _spy("fa2", calls)),
    ):
        # Single-doc materialized mask collapses to dense FA4.
        sdpa_flex_sliding._try_short_sliding_attention(
            q, k, v, attention_mask=single_mask, scale=1.0, causal=True, sliding_window=1024
        )
        # Packed multi-doc mask routes to FA2 varlen with window_size=None.
        sdpa_flex_sliding._try_short_sliding_attention(
            q, k, v, attention_mask=packed_mask, scale=1.0, causal=True, sliding_window=1024
        )
    assert calls[0][0] == "fa4"
    assert calls[1][0] == "fa2"
    assert calls[1][1]["window_size"] is None
    assert calls[1][1]["cu_seqlens"].tolist() == [0, 40, 64]
    assert calls[1][1]["max_seqlen"] == 40


@pytest.mark.parametrize("case", ["fp32", "non_causal", "seq_1", "padded", "flex_override"])
def test_short_sliding_returns_none_on_ineligible_calls(case):
    q, k, v = _qkv(batch=1, seq=1 if case == "seq_1" else 64, dim=256, dtype=torch.float32 if case == "fp32" else torch.bfloat16)
    mask = _doc_mask([48], pad=16) if case == "padded" else None
    causal = case != "non_causal"
    env = {"HALO_SLIDING_ATTN_BACKEND": "flex" if case == "flex_override" else "auto"}
    with (
        patch.dict(os.environ, env),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa2_available", lambda: True),
    ):
        out = sdpa_flex_sliding._try_short_sliding_attention(
            q, k, v, attention_mask=mask, scale=1.0, causal=causal, sliding_window=1024
        )
    assert out is None


def test_fa4_short_causal_calls_selects_only_blackwell_eligible_sliding_layers():
    cfg = Gemma4TextConfig(
        **{
            **TINY_GEMMA4_WIDE_HEAD_CONFIG,
            "head_dim": 256,
            "global_head_dim": 512,
            "layer_types": ["sliding_attention", "full_attention"],
        }
    )
    model = Gemma4ForCausalLM(cfg)
    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto", "FLASH_ATTENTION_DETERMINISTIC": "0"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
    ):
        calls = sdpa_flex_sliding.fa4_short_causal_calls(model)
        assert len(calls) == 1
        call = next(iter(calls))
        assert call.head_dim == 256 and call.window is not None

    # Non-Blackwell, deterministic, or non-auto backend yields empty set.
    for patch_kw in (
        {"blackwell": False, "det": "0", "backend": "auto"},
        {"blackwell": True, "det": "1", "backend": "auto"},
        {"blackwell": True, "det": "0", "backend": "fa2"},
    ):
        with (
            patch.dict(
                os.environ,
                {"HALO_SLIDING_ATTN_BACKEND": patch_kw["backend"], "FLASH_ATTENTION_DETERMINISTIC": patch_kw["det"]},
            ),
            patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda b=patch_kw["blackwell"]: b),
            patch.object(sdpa_flex_sliding, "_fa4_available", lambda: True),
        ):
            assert sdpa_flex_sliding.fa4_short_causal_calls(model) == set()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
