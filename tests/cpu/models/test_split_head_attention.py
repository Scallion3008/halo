"""CPU tests for ``halo.kernels.split_head_attention`` validation/layout helpers and ``sdpa_flex_sliding`` sliding
document extraction and backend selection."""

import os
from unittest.mock import patch

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import split_head_attention as sha
from halo.models.attention import sdpa_flex_sliding
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG


def _sliding_mask(lengths: list[int], window: int | None, pad: int = 0) -> torch.Tensor:
    document = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)] + [torch.full((pad,), -1)])
    pos = torch.arange(document.numel())
    real = document >= 0
    mask = (document[:, None] == document[None]) & (pos[None] <= pos[:, None]) & real[:, None] & real
    if window is not None:
        mask &= pos[:, None] - pos[None] < window
    return mask


def _batch(*rows: torch.Tensor) -> torch.Tensor:
    return torch.stack(rows)[:, None]


def test_split_head_unsupported_rejects_invalid_dtype_dim_groups_and_device():
    cpu = torch.device("cpu")
    assert "bf16 or fp16" in sha.split_head_unsupported(torch.float32, cpu, 512, 16, 2)
    assert "head_dim" in sha.split_head_unsupported(torch.bfloat16, cpu, 96, 16, 2)
    assert "head_dim" in sha.split_head_unsupported(torch.bfloat16, cpu, 1024, 16, 2)
    assert "group" in sha.split_head_unsupported(torch.bfloat16, cpu, 512, 15, 2)
    assert "group" in sha.split_head_unsupported(torch.bfloat16, cpu, 512, 16, 0)
    assert "CUDA" in sha.split_head_unsupported(torch.bfloat16, cpu, 512, 16, 2)
    cuda = torch.device("cuda:0")
    with patch.object(torch.cuda, "is_available", lambda: True):
        for dim in sha.SUPPORTED_HEAD_DIMS:
            assert sha.split_head_unsupported(torch.bfloat16, cuda, dim, 16, 2) is None
            assert sha.split_head_unsupported(torch.float16, cuda, dim, 16, 8) is None


def test_aligned_strides_normalizes_singleton_dims_to_alignment():
    # Singleton batch/head dims can carry stride 1 or arbitrary strides; all returned strides stay >= 16 and % 16 == 0.
    base = torch.empty((1, 1, 13, 64), dtype=torch.bfloat16)
    s0, s1, s2 = sha._aligned_strides(base)
    assert all(s >= sha._STRIDE_ALIGNMENT and s % sha._STRIDE_ALIGNMENT == 0 for s in (s0, s1, s2))
    # Non-singleton token-major transposed view keeps its true strides without copying.
    tok_major = torch.empty((2, 17, 4, 256), dtype=torch.bfloat16).transpose(1, 2)
    assert sha._aligned_strides(tok_major) == tok_major.stride()[:3]
    assert all(s % sha._STRIDE_ALIGNMENT == 0 for s in sha._aligned_strides(tok_major))
    # Contiguous head-major tensor with non-aligned seq_len keeps strides divisible by 16 because D >= 64.
    head_major = torch.empty((2, 4, 17, 512), dtype=torch.bfloat16)
    assert sha._aligned_strides(head_major) == head_major.stride()[:3]
    assert all(s % sha._STRIDE_ALIGNMENT == 0 for s in sha._aligned_strides(head_major))


def test_lse_stride_rounds_up_to_multiple_of_16():
    assert sha._lse_stride(1) == 16
    assert sha._lse_stride(16) == 16
    assert sha._lse_stride(17) == 32
    assert sha._lse_stride(1027) == 1040


@pytest.mark.parametrize(
    ("rows", "window", "expected_single"),
    [
        ([[200]], 64, True),
        ([[200], [200]], 64, True),
        ([[150, 50]], 64, False),
        ([[100, 100], [200]], 64, False),
        ([[100, 7, 45]], 32, False),
        ([[5]], 1, False),
        ([[1]], 1, True),
    ],
)
def test_causal_documents_extracts_sliding_window_documents(rows, window, expected_single):
    mask = _batch(*(_sliding_mask(lengths, window) for lengths in rows))
    layout = sdpa_flex_sliding._causal_document_layout(mask, window)
    assert layout is not None
    assert layout.single_doc_per_row is expected_single
    expected_lengths = [1] * sum(rows[0]) * len(rows) if window == 1 else [n for row in rows for n in row]
    expected_cu = [0, *torch.tensor(expected_lengths).cumsum(0).tolist()]
    assert layout.cu_seqlens.tolist() == expected_cu
    assert layout.max_len == max(expected_lengths)
    # Cached independently per window on the mask tensor.
    cu, max_len = sdpa_flex_sliding.causal_documents(mask, sliding_window=window)
    assert cu is layout.cu_seqlens
    assert max_len == layout.max_len
    if 1 < window < max(max(row) for row in rows):
        assert sdpa_flex_sliding.causal_documents(mask, sliding_window=None) is None
    elif window == 1:
        cu_no_win, max_no_win = sdpa_flex_sliding.causal_documents(mask, sliding_window=None)
        assert cu_no_win.tolist() == expected_cu
        assert max_no_win == 1


def test_sliding_document_extraction_rejects_padded_and_bidirectional_masks():
    padded = _sliding_mask([120, 40], window=32, pad=20)[None, None]
    assert sdpa_flex_sliding.causal_documents(padded, sliding_window=32) is None

    bidir = _sliding_mask([160], window=32)
    bidir[20:30, 20:30] = True
    assert sdpa_flex_sliding.causal_documents(bidir[None, None], sliding_window=32) is None

    hole = _sliding_mask([160], window=32)
    hole[100, 90] = False
    assert sdpa_flex_sliding.causal_documents(hole[None, None], sliding_window=32) is None

    wrong_window = _sliding_mask([160], window=64)[None, None]
    assert sdpa_flex_sliding.causal_documents(wrong_window, sliding_window=32) is None


def test_intervals_are_shared_between_document_extraction_and_block_masks():
    mask = _sliding_mask([150, 70], window=32)[None, None]
    calls = []
    real = sdpa_flex_sliding.key_intervals

    def counting(allowed):
        calls.append(1)
        return real(allowed)

    with patch.object(sdpa_flex_sliding, "key_intervals", counting):
        assert sdpa_flex_sliding.causal_documents(mask, sliding_window=32) is not None
        assert sdpa_flex_sliding.row_block_masks(mask) is not None
    assert len(calls) == 1, f"expected one key_intervals scan shared across both callers, got {len(calls)}"


def test_backend_env_knobs_and_warmup_calls(caplog):
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HALO_WIDE_HEAD_ATTN", None)
        os.environ.pop("HALO_SLIDING_ATTN_BACKEND", None)
        assert sdpa_flex_sliding._wide_head_attn_backend() == "auto"
        assert sdpa_flex_sliding._sliding_attn_backend() == "auto"

    with patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "legacy", "HALO_SLIDING_ATTN_BACKEND": "fa2"}):
        assert sdpa_flex_sliding._wide_head_attn_backend() == "legacy"
        assert sdpa_flex_sliding._effective_sliding_backend(256) == "fa2"

    with (
        patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "bogus", "HALO_SLIDING_ATTN_BACKEND": "bogus"}),
        caplog.at_level("WARNING", logger=sdpa_flex_sliding.logger.name),
    ):
        assert sdpa_flex_sliding._wide_head_attn_backend() == "auto"
        assert sdpa_flex_sliding._sliding_attn_backend() == "auto"
    assert any("HALO_WIDE_HEAD_ATTN" in r.getMessage() for r in caplog.records)
    assert any("HALO_SLIDING_ATTN_BACKEND" in r.getMessage() for r in caplog.records)

    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_cute_stack_available", lambda: False),
    ):
        assert sdpa_flex_sliding._effective_sliding_backend(256) == "triton"
        assert sdpa_flex_sliding._effective_sliding_backend(128) == "flex"

    with (
        patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": "auto", "HALO_WIDE_HEAD_ATTN": "auto"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_cute_stack_available", lambda: True),
    ):
        assert sdpa_flex_sliding._effective_sliding_backend(256) == "cute"
        assert sdpa_flex_sliding._effective_wide_head_backend() == "cute"

    cfg = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=["sliding_attention", "full_attention"])
    model = Gemma4ForCausalLM(cfg)
    with (
        patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "triton", "HALO_SLIDING_ATTN_BACKEND": "auto"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_cute_stack_available", lambda: False),
    ):
        triton_calls = sdpa_flex_sliding.split_head_attention_calls(model)
        assert {c.head_dim for c in triton_calls} == {TINY_GEMMA4_WIDE_HEAD_CONFIG["head_dim"], 512}
    with (
        patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "auto", "HALO_SLIDING_ATTN_BACKEND": "auto"}),
        patch.object(sdpa_flex_sliding, "is_blackwell_gpu", lambda: True),
        patch.object(sdpa_flex_sliding, "_cute_stack_available", lambda: True),
    ):
        cute_calls = sdpa_flex_sliding.cute_attention_calls(model)
        assert {c.head_dim for c in cute_calls} == {TINY_GEMMA4_WIDE_HEAD_CONFIG["head_dim"], 512}
    with patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "legacy", "HALO_SLIDING_ATTN_BACKEND": "triton"}):
        triton_calls = sdpa_flex_sliding.split_head_attention_calls(model)
        assert {c.head_dim for c in triton_calls} == {TINY_GEMMA4_WIDE_HEAD_CONFIG["head_dim"]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
