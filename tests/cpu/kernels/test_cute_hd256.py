#!/usr/bin/env python
"""CPU contract tests for the Blackwell SM100 head_dim=256 attention paths in ``halo.kernels.cute_attention``:
fused-vs-split backward routing, zero-copy dense and single-row varlen layout views, and backward dispatch."""

from __future__ import annotations

import pytest
import torch
from transformers.masking_utils import and_masks, causal_mask_function, sliding_window_overlay

from halo.kernels import cute_attention as ca
from halo.kernels.cute_attention import (
    _HD256_FUSED_CAUSAL_MAX_SEQ,
    _hd256_bshd_view,
    _hd256_qkv_view,
    _use_hd256_fused_bwd,
)
from halo.models.attention import sdpa_flex_sliding as sfs


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("heads", "kv_heads", "seq", "window_size", "is_varlen", "max_seqlen", "expected"),
    [
        # Gemma 4 sliding-window geometry (Hq=16, Hkv=8, W=1024): always fused across all lengths and varlen.
        (16, 8, 1024, 1024, False, None, True),
        (16, 8, 2048, 1024, False, None, True),
        (16, 8, 4096, 1024, False, None, True),
        (16, 8, 16384, 1024, False, None, True),
        (16, 8, 32768, 1024, False, None, True),
        (16, 8, 16384, 1024, True, 5120, True),
        # Short causal (window_size=None, span <= 4096): fused wins.
        (16, 8, 1024, None, False, None, True),
        (16, 8, _HD256_FUSED_CAUSAL_MAX_SEQ, None, False, None, True),
        (16, 8, 8192, None, True, _HD256_FUSED_CAUSAL_MAX_SEQ, True),
        # Long full causal (window_size=None, span > 4096): fall back to atomic-free split 2CTA.
        (16, 8, _HD256_FUSED_CAUSAL_MAX_SEQ + 1, None, False, None, False),
        (16, 8, 8192, None, False, None, False),
        (16, 8, 16384, None, True, 8192, False),
        # Packable GQA ratios (qhead_per_kvhead >= 2 dividing tile_m=128) route to fused.
        (32, 8, 4096, 1024, False, None, True),
        (64, 8, 4096, 1024, False, None, True),
        # MHA (ratio=1) and non-packable GQA ratios stay on atomic-free split 2CTA.
        (8, 8, 4096, 1024, False, None, False),
        (8, 8, 16384, 1024, False, None, False),
        (12, 4, 4096, 1024, False, None, False),
        (20, 4, 4096, 1024, False, None, False),
        (24, 8, 1024, None, False, None, False),
    ],
)
def test_hd256_fused_bwd_routing(
    heads: int,
    kv_heads: int,
    seq: int,
    window_size: int | None,
    is_varlen: bool,
    max_seqlen: int | None,
    expected: bool,
):
    assert (
        _use_hd256_fused_bwd(
            heads,
            kv_heads,
            seq,
            window_size=window_size,
            is_varlen=is_varlen,
            max_seqlen=max_seqlen,
        )
        is expected
    )


@pytest.mark.cpu
def test_hd256_qkv_view_zero_copy_dense_and_single_row_varlen():
    # Dense [B, H, S, D] -> zero-copy [B, S, H, D]
    x_dense = torch.randn(3, 16, 32, 256, dtype=torch.bfloat16)
    v_dense = _hd256_qkv_view(x_dense, is_varlen=False)
    assert v_dense.shape == (3, 32, 16, 256)
    assert v_dense.stride(-1) == 1
    assert v_dense.data_ptr() == x_dense.data_ptr()
    assert torch.equal(v_dense, x_dense.transpose(1, 2))

    # Single-row packed varlen [1, H, S, D] -> zero-copy [S, H, D]
    x_vl1 = torch.randn(1, 16, 64, 256, dtype=torch.bfloat16)
    v_vl1 = _hd256_qkv_view(x_vl1, is_varlen=True)
    assert v_vl1.shape == (64, 16, 256)
    assert v_vl1.stride(-1) == 1
    assert v_vl1.data_ptr() == x_vl1.data_ptr()
    assert torch.equal(v_vl1, x_vl1.transpose(1, 2).contiguous().view(64, 16, 256))

    # Multi-row varlen [B>1, H, S, D] -> flattened contiguous [B*S, H, D]
    x_vl2 = torch.randn(2, 8, 32, 256, dtype=torch.bfloat16)
    v_vl2 = _hd256_qkv_view(x_vl2, is_varlen=True)
    assert v_vl2.shape == (64, 8, 256)
    assert v_vl2.is_contiguous()
    assert torch.equal(v_vl2, x_vl2.transpose(1, 2).contiguous().view(64, 8, 256))

    # Non-contiguous last dim copies cleanly
    x_nc = torch.randn(1, 16, 256, 32, dtype=torch.bfloat16).transpose(2, 3)
    v_nc = _hd256_qkv_view(x_nc, is_varlen=True)
    assert v_nc.shape == (32, 16, 256)
    assert v_nc.stride(-1) == 1
    assert torch.equal(v_nc, x_nc.transpose(1, 2).contiguous().view(32, 16, 256))


@pytest.mark.cpu
def test_hd256_bshd_view_zero_copy_contracts():
    # Dense contiguous [B, S, H, D] -> zero-copy
    y_dense = torch.randn(2, 32, 16, 256, dtype=torch.bfloat16)
    v_dense = _hd256_bshd_view(y_dense, is_varlen=False)
    assert v_dense.data_ptr() == y_dense.data_ptr()

    # Single-row varlen [1, S, H, D] -> zero-copy [S, H, D]
    y_vl1 = torch.randn(1, 64, 16, 256, dtype=torch.bfloat16)
    v_vl1 = _hd256_bshd_view(y_vl1, is_varlen=True)
    assert v_vl1.shape == (64, 16, 256)
    assert v_vl1.data_ptr() == y_vl1.data_ptr()
    assert torch.equal(v_vl1, y_vl1.view(64, 16, 256))

    # Multi-row varlen [B>1, S, H, D] -> [B*S, H, D]
    y_vl2 = torch.randn(2, 32, 16, 256, dtype=torch.bfloat16)
    v_vl2 = _hd256_bshd_view(y_vl2, is_varlen=True)
    assert v_vl2.shape == (64, 16, 256)
    assert torch.equal(v_vl2, y_vl2.contiguous().view(64, 16, 256))


@pytest.mark.cpu
def test_hd256_backward_dispatches_to_fused_when_eligible(monkeypatch: pytest.MonkeyPatch):
    called: list[str] = []

    def fake_fused(*args, **kwargs):
        called.append("fused")
        return None, None, None

    monkeypatch.setattr(ca, "_hd256_fused_backward", fake_fused)
    q = torch.zeros(1, 16, 2048, 256, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 2048, 256, dtype=torch.bfloat16)
    v = torch.zeros(1, 8, 2048, 256, dtype=torch.bfloat16)
    o = torch.zeros(1, 2048, 16, 256, dtype=torch.bfloat16)
    lse = torch.zeros(1, 16, 2048, dtype=torch.float32)

    ca._hd256_backward(
        q,
        k,
        v,
        o,
        o,
        lse,
        scale=256**-0.5,
        window_size=1024,
        cu_seqlens=None,
        max_seqlen=None,
        needs_q=True,
        needs_k=True,
        needs_v=True,
    )
    assert called == ["fused"]


@pytest.mark.cpu
@pytest.mark.parametrize("packed", [False, True])
def test_short_sliding_hd256_packable_gqa_routes_to_cute_on_blackwell(
    monkeypatch: pytest.MonkeyPatch, packed: bool
):
    called: list[dict] = []

    def fake_cute(q, k, v, *, scale, window_size=None, cu_seqlens=None, max_seqlen=None):
        called.append({"window_size": window_size, "cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen})
        return q.transpose(1, 2).contiguous()

    def fail_fa4(*args, **kwargs):
        raise AssertionError("FA4 short causal should not run for packable-GQA head_dim=256 on Blackwell")

    monkeypatch.setattr(sfs, "is_blackwell_gpu", lambda: True)
    monkeypatch.setattr(sfs, "cute_attention_unsupported", lambda *args, **kwargs: None)
    monkeypatch.setattr(sfs, "cute_attention", fake_cute)
    monkeypatch.setattr(sfs, "_fa4_short_causal_attention", fail_fa4)

    q = torch.zeros(1, 16, 1024, 256, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 1024, 256, dtype=torch.bfloat16)
    v = torch.zeros(1, 8, 1024, 256, dtype=torch.bfloat16)
    if packed:
        cu = torch.tensor([0, 600, 1024], dtype=torch.int32)
        monkeypatch.setattr(sfs, "_causal_or_varlen_layout", lambda *args, **kwargs: (False, cu, 600))
    else:
        monkeypatch.setattr(sfs, "_causal_or_varlen_layout", lambda *args, **kwargs: (True, None, 1024))

    out = sfs._try_short_sliding_attention(
        q, k, v, attention_mask=None, scale=256**-0.5, causal=True, sliding_window=1024
    )
    assert out is not None and out.shape == (1, 1024, 16, 256)
    assert len(called) == 1
    assert called[0]["window_size"] is None
    if packed:
        assert called[0]["cu_seqlens"] is not None and called[0]["max_seqlen"] == 600
    else:
        assert called[0]["cu_seqlens"] is None and called[0]["max_seqlen"] is None


@pytest.mark.cpu
def test_short_sliding_hd256_mha_keeps_fa4_on_blackwell(monkeypatch: pytest.MonkeyPatch):
    called: list[str] = []
    monkeypatch.setattr(sfs, "is_blackwell_gpu", lambda: True)
    monkeypatch.setattr(sfs, "_fa4_available", lambda: True)
    monkeypatch.setattr(sfs, "flash_attention_deterministic", lambda: False)
    monkeypatch.setattr(sfs, "_fa4_short_causal_attention", lambda q, k, v, *, scale: (called.append("fa4"), q.transpose(1, 2))[1])

    q = torch.zeros(1, 8, 1024, 256, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 1024, 256, dtype=torch.bfloat16)
    v = torch.zeros(1, 8, 1024, 256, dtype=torch.bfloat16)
    out = sfs._try_short_sliding_attention(
        q, k, v, attention_mask=None, scale=256**-0.5, causal=True, sliding_window=1024
    )
    assert out is not None
    assert called == ["fa4"]


@pytest.mark.cpu
def test_hd256_fused_bwd_deterministic_flags(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    monkeypatch.delenv("HALO_CUTE_ATTN_DETERMINISTIC", raising=False)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    assert ca._hd256_fused_bwd_deterministic() is False

    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")
    assert ca._hd256_fused_bwd_deterministic() is True
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "0")
    assert ca._hd256_fused_bwd_deterministic() is False

    monkeypatch.setenv("HALO_CUTE_ATTN_DETERMINISTIC", "1")
    assert ca._hd256_fused_bwd_deterministic() is True
    monkeypatch.delenv("HALO_CUTE_ATTN_DETERMINISTIC", raising=False)

    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert ca._hd256_fused_bwd_deterministic() is True


@pytest.mark.cpu
def test_lazy_single_doc_layout_fast_path_skips_cu_seqlens_allocation(monkeypatch: pytest.MonkeyPatch):
    slide_fn = and_masks(sliding_window_overlay(1024), causal_mask_function)
    mask = sfs.sdpa_flex_sliding_mask(
        batch_size=1,
        q_length=64,
        kv_length=64,
        mask_function=slide_fn,
        local_size=1024,
        allow_is_causal_skip=False,
        device="cpu",
    )
    assert isinstance(mask, sfs._LazyCausalMask)
    q = torch.zeros(1, 16, 64, 256, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 64, 256, dtype=torch.bfloat16)

    def fail_lazy_layout(*args, **kwargs):
        raise AssertionError("_lazy_document_layout should not run for un-packed _LazyCausalMask")

    monkeypatch.setattr(sfs, "_lazy_document_layout", fail_lazy_layout)
    assert sfs._causal_or_varlen_layout(q, k, mask, True, 1024) == (True, None, 64)
    assert sfs._causal_or_varlen_layout(q, k, mask, True, None) == (True, None, 64)
    assert mask._dense is None

    # Cached single-doc cu_seqlens returns the identical tensor for repeated (B, S, device).
    cu1 = sfs._cached_single_doc_cu_seqlens(2, 64, torch.device("cpu"))
    cu2 = sfs._cached_single_doc_cu_seqlens(2, 64, torch.device("cpu"))
    assert cu1 is cu2
    assert cu1.tolist() == [0, 64, 128]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
