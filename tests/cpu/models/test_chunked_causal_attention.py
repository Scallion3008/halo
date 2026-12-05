"""On Hopper, ``sdpa_flex_sliding`` runs an unmasked causal call of a head too wide for flash on the wide-head kernels
from a floor of rows, and otherwise past the matmul budget on chunked matmul attention: one chunk of query rows at a
time against its key prefix, the backward recomputing each chunk's scores. It attends exactly as causal attention
does, at every chunk boundary and GQA ratio."""

from unittest.mock import patch

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.layout import AttentionCall
from tests.common.attention_stubs import causal_attention
from tests.common.flex_sliding import flex_sliding_on_cpu


def _reference(query, key, value, scale):
    """Eager causal attention over ``[B, H, S, D]`` with the KV heads repeated; returns ``[B, S, H, D]``."""
    group = query.shape[1] // key.shape[1]
    key, value = (t.repeat_interleave(group, 1) for t in (key, value))
    seq = query.shape[-2]
    future = torch.ones(seq, seq, dtype=torch.bool).triu(1)
    scores = (query @ key.transpose(-1, -2) * scale).masked_fill(future, float("-inf"))
    return (torch.softmax(scores, -1) @ value).transpose(1, 2)


def _inputs(batch, heads, kv_heads, seq, dim, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, h, seq, dim, generator=generator, dtype=torch.float64).requires_grad_()
        for h in (heads, kv_heads, kv_heads)
    ]


@pytest.mark.parametrize("scale", [1.0, 0.3])
@pytest.mark.parametrize("seq, rows", [(11, 4), (8, 4), (5, 8), (9, 1)])
def test_the_chunked_kernel_has_the_exact_gradient(seq, rows, scale):
    generator = torch.Generator().manual_seed(seq * rows)
    query = torch.randn(2, 3, seq, 8, generator=generator, dtype=torch.float64, requires_grad=True)
    key, value = (torch.randn(2, seq, 8, generator=generator, dtype=torch.float64, requires_grad=True) for _ in "kv")
    with patch.object(sdpa_flex_sliding, "CHUNKED_CAUSAL_QUERY_ROWS", rows):
        assert torch.autograd.gradcheck(
            lambda q, k, v: sdpa_flex_sliding._ChunkedCausalAttention.apply(q, k, v, scale), (query, key, value)
        )


@pytest.mark.parametrize("heads, kv_heads", [(6, 2), (4, 4), (8, 1)])
def test_chunked_attention_attends_as_causal_attention(heads, kv_heads):
    query, key, value = _inputs(2, heads, kv_heads, 37, 16)
    grad = torch.randn(2, 37, heads, 16, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    with patch.object(sdpa_flex_sliding, "CHUNKED_CAUSAL_QUERY_ROWS", 8):
        out = sdpa_flex_sliding._chunked_causal_attention(query, key, value, 0.25)
    out.backward(grad)
    leaves = [t.detach().clone().requires_grad_() for t in (query, key, value)]
    expected = _reference(*leaves, 0.25)
    expected.backward(grad)
    torch.testing.assert_close(out, expected)
    for got, want in zip((query, key, value), leaves, strict=True):
        torch.testing.assert_close(got.grad, want.grad)


def test_an_unmasked_wide_head_call_past_the_budget_runs_chunked_on_hopper():
    module = causal_attention(4, 2, 512, scaling=1.0)
    query, key, value = _inputs(1, 4, 2, 40, 512)
    calls = []
    real = sdpa_flex_sliding._chunked_causal_attention
    with (
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "CHUNKED_CAUSAL_QUERY_ROWS", 16),
        patch.object(sdpa_flex_sliding, "_chunked_causal_attention", lambda *a: calls.append(1) or real(*a)),
    ):
        out, weights = flex_sliding_on_cpu(module, query, key, value, None, scaling=1.0)
    assert calls == [1] and weights is None
    torch.testing.assert_close(out, _reference(query, key, value, 1.0))


def test_a_call_within_the_budget_stays_on_matmul_attention():
    module = causal_attention(4, 2, 512, scaling=1.0)
    query, key, value = _inputs(1, 4, 2, 40, 512)
    with (
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_chunked_causal_attention", side_effect=AssertionError("chunked")),
    ):
        out, _ = flex_sliding_on_cpu(module, query, key, value, None, scaling=1.0)
    torch.testing.assert_close(out, _reference(query, key, value, 1.0))


def test_an_unmasked_wide_head_call_from_the_row_floor_takes_the_wide_head_kernels_on_hopper():
    module = causal_attention(4, 2, 512, scaling=1.0)
    query, key, value = _inputs(2, 4, 2, 20, 512)
    calls = []
    with (
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "WIDE_HEAD_MIN_ROWS", 40),  # 2 rows of 20 tokens
        patch.object(sdpa_flex_sliding, "_wide_head_attention", lambda *a: calls.append(1) or _reference(*a)),
        patch.object(sdpa_flex_sliding, "_matmul_global_attention", side_effect=AssertionError("matmul")),
    ):
        out, weights = flex_sliding_on_cpu(module, query, key, value, None, scaling=1.0)
    assert calls == [1] and weights is None
    torch.testing.assert_close(out, _reference(query, key, value, 1.0))


def test_a_wide_head_call_below_the_row_floor_stays_on_matmul_attention():
    module = causal_attention(4, 2, 512, scaling=1.0)
    query, key, value = _inputs(2, 4, 2, 20, 512)
    with (
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "WIDE_HEAD_MIN_ROWS", 41),
        patch.object(sdpa_flex_sliding, "_wide_head_attention", side_effect=AssertionError("wide-head")),
    ):
        out, _ = flex_sliding_on_cpu(module, query, key, value, None, scaling=1.0)
    torch.testing.assert_close(out, _reference(query, key, value, 1.0))


def test_a_call_off_the_wide_head_contract_falls_through_to_the_chunked_path():
    """fp64 is off the kernels' bf16 contract, so the dispatcher moves on as if they were absent."""
    module = causal_attention(4, 2, 512, scaling=1.0)
    query, key, value = _inputs(1, 4, 2, 40, 512)
    calls = []
    real = sdpa_flex_sliding._chunked_causal_attention
    with (
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "WIDE_HEAD_MIN_ROWS", 0),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "CHUNKED_CAUSAL_QUERY_ROWS", 16),
        patch.object(sdpa_flex_sliding, "_chunked_causal_attention", lambda *a: calls.append(1) or real(*a)),
    ):
        out, _ = flex_sliding_on_cpu(module, query, key, value, None, scaling=1.0)
    assert calls == [1]
    torch.testing.assert_close(out, _reference(query, key, value, 1.0))


def test_the_wide_head_warm_up_runs_each_global_call_shape_in_bf16_whatever_the_run_dtype():
    """An fp32 run reaches the kernels under bf16 autocast, so a warm-up in the run dtype would leave them to compile
    mid-run. Sliding and flash-width calls are not warmed."""
    calls = {
        AttentionCall(4, 1, 512, 512, None, 1.0, None),
        AttentionCall(4, 2, 256, 256, 32, 1.0, None),  # sliding
        AttentionCall(8, 8, 128, 128, None, 1.0, None),  # flash takes it
    }
    seen = []

    def supports(query, key, value):
        seen.append((query.shape[1], key.shape[1], query.shape[-2], query.dtype, value.dtype))
        return False

    with (
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "attention_calls", lambda model: calls),
        patch.object(sdpa_flex_sliding, "supports_wide_head_causal_attention", supports),
    ):
        sdpa_flex_sliding._warm_wide_head_kernels(torch.nn.Module(), torch.device("cpu"))
    assert seen == [(4, 1, sdpa_flex_sliding.MAX_SEQ, torch.bfloat16, torch.bfloat16)]


def _serves(query_len=40, key_len=40, mask=None, causal=True, hopper=True):
    query, key = torch.empty(1, 4, query_len, 512), torch.empty(1, 2, key_len, 512)
    with patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: hopper):
        return sdpa_flex_sliding._chunked_causal_serves(query, key, mask, causal)


def test_chunked_attention_takes_only_unmasked_causal_self_attention_on_hopper(monkeypatch):
    assert _serves()
    assert not _serves(mask=torch.ones(1, 1, 40, 40, dtype=torch.bool))  # packed rows keep the per-document kernel
    assert not _serves(causal=False)
    assert not _serves(query_len=1, key_len=1)
    assert not _serves(query_len=8)  # queries behind a cache attend from the first key
    assert not _serves(hopper=False)
    monkeypatch.setenv("HALO_CHUNKED_CAUSAL", "0")
    assert not _serves()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
