#!/usr/bin/env python
"""DeepEP's ``hidden % 256`` transport padding: a wrong width feeds the FFN garbage columns silently. GptOss's 2880
pads to 3072; the EP correctness tests all run models whose hidden divides 256."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.capacity import DEEPEP_HIDDEN_ALIGN
from halo.kernels.moe_permute import build_inv_map, gather_reduce_rows

# The first pads (GptOss), the rest already conform.
GPTOSS_HIDDEN = 2880


class _StubDispatcher:
    def __init__(self, hidden_dim: int):
        self.hidden_dim = hidden_dim


def _backend(hidden_dim: int) -> _ElasticBackend:
    return _ElasticBackend(_StubDispatcher(hidden_dim))


@pytest.mark.parametrize(
    ("hidden", "expected"),
    [
        (GPTOSS_HIDDEN, 3072),  # 2880 -> 11.25 blocks -> 12.
        (256, 256),
        (1, 256),
        (255, 256),
        (257, 512),  # One element over a block boundary costs a whole block.
    ],
)
def test_the_wire_width_rounds_up_to_a_whole_number_of_blocks(hidden, expected):
    backend = _backend(hidden)
    assert backend._padded_hidden == expected
    assert backend._padded_hidden % DEEPEP_HIDDEN_ALIGN == 0
    assert backend._padded_hidden >= hidden, "the wire must never be NARROWER than the real hidden"


@pytest.mark.parametrize("hidden", [GPTOSS_HIDDEN, 255])
def test_a_non_conforming_hidden_takes_the_padding_branch(hidden):
    assert _backend(hidden)._needs_pad is True


def test_a_conforming_hidden_skips_the_padding_branch():
    assert _backend(256)._needs_pad is False


def test_pad_then_slice_returns_the_original_tensor_exactly():
    torch.manual_seed(0)
    backend = _backend(GPTOSS_HIDDEN)
    tokens = torch.randn(37, GPTOSS_HIDDEN, dtype=torch.bfloat16)

    wire = backend._pad(tokens)
    assert wire.shape == (37, 3072), f"wire width wrong: {tuple(wire.shape)}"

    back = backend._slice(wire)
    assert back.shape == tokens.shape
    assert torch.equal(back, tokens), "the pad/slice round trip changed the payload"


def test_slicing_a_wire_tensor_drops_only_the_padding():
    """The leading real columns."""
    backend = _backend(GPTOSS_HIDDEN)
    wire = torch.arange(3072, dtype=torch.float32).repeat(4, 1)
    sliced = backend._slice(wire)
    assert sliced.shape == (4, GPTOSS_HIDDEN)
    assert torch.equal(sliced[0], torch.arange(GPTOSS_HIDDEN, dtype=torch.float32))


def test_the_slice_is_a_row_strided_view_not_a_copy():
    """The receive side hands back a view of the padded wire buffer, with no copy per transport call."""
    backend = _backend(GPTOSS_HIDDEN)
    padded = backend._pad(torch.randn(5, GPTOSS_HIDDEN))
    sliced = backend._slice(padded)
    assert sliced.stride() == (padded.shape[-1], 1)
    assert sliced.data_ptr() == padded.data_ptr()


def test_the_pad_columns_are_zero_whatever_the_allocator_returned():
    """A recycled block's stale values must not reach the wire."""
    backend = _backend(GPTOSS_HIDDEN)
    tokens = torch.randn(7, GPTOSS_HIDDEN)
    padded = backend._pad(tokens)
    assert torch.equal(padded[:, :GPTOSS_HIDDEN], tokens)
    assert torch.count_nonzero(padded[:, GPTOSS_HIDDEN:]) == 0


def test_a_conforming_hidden_is_passed_through_untouched():
    """Identity, so conforming models pay nothing."""
    backend = _backend(4096)
    tokens = torch.randn(11, 4096)
    assert backend._pad(tokens) is tokens
    assert backend._slice(tokens) is tokens


@pytest.mark.parametrize("shape", [(1, GPTOSS_HIDDEN), (0, GPTOSS_HIDDEN), (3, 5, GPTOSS_HIDDEN)])
def test_the_round_trip_holds_for_the_shapes_a_dispatch_produces(shape):
    """A single token, a rank that received none, and the topk-expanded 3-D layout."""
    backend = _backend(GPTOSS_HIDDEN)
    tokens = torch.randn(*shape, dtype=torch.bfloat16)
    back = backend._slice(backend._pad(tokens))
    assert back.shape == tokens.shape
    assert torch.equal(back, tokens)


def test_pad_or_reuse_skips_pad_only_for_recorded_zero_padded_buffers():
    """Fused zero-pad handoff from ``gather_reduce_rows`` avoids a pad copy, while arbitrary strided views carrying
    non-zero/NaN trailing garbage, offset slices, and second reads always take ``pad_hidden_dim``."""
    hidden = 2688
    backend = _backend(hidden)
    assert backend.padded_hidden == 2816
    assert _backend(256).padded_hidden is None

    torch.manual_seed(1)
    n_out, top_k = 7, 4
    idx = torch.tensor([0, 0, 2, 5, 5, 5], dtype=torch.long)
    inv_map = build_inv_map(idx, n_out, top_k)
    src = torch.randn(idx.numel(), hidden, dtype=torch.bfloat16)

    recorded: list[torch.Tensor] = []
    out = gather_reduce_rows(
        src,
        inv_map,
        out_padded_hidden=backend.padded_hidden,
        on_padded_buf=lambda buf: (recorded.append(buf), backend.record_zero_padded(buf)),
    )
    assert len(recorded) == 1
    assert out.shape == (n_out, hidden)
    assert out.stride() == (2816, 1)

    with patch.object(backends_mod, "pad_hidden_dim", side_effect=AssertionError("must not copy")) as _mock:
        reused = backend._pad_or_reuse(out)
    assert reused is recorded[0]
    assert reused.shape == (n_out, 2816)
    assert torch.equal(reused[:, :hidden], out)
    assert torch.count_nonzero(reused[:, hidden:]) == 0

    # Single-use pop: a second call must not reuse without a fresh handoff.
    second = backend._pad_or_reuse(out)
    assert second.data_ptr() != reused.data_ptr()
    assert torch.equal(second[:, :hidden], out)
    assert torch.count_nonzero(second[:, hidden:]) == 0

    # Arbitrary strided view with NaN/Inf/garbage in trailing columns must NEVER bypass pad_hidden_dim.
    wide_garbage = torch.randn(n_out, 2816, dtype=torch.bfloat16)
    wide_garbage[:, hidden:] = float("nan")
    wide_garbage[0, hidden] = float("inf")
    garbage_view = wide_garbage[:, :hidden]
    assert garbage_view.stride() == (2816, 1) and garbage_view.storage_offset() == 0
    # Even if a different zero-padded buffer is pending, provenance mismatch forces pad_hidden_dim.
    backend.record_zero_padded(recorded[0])
    padded = backend._pad_or_reuse(garbage_view)
    assert padded.data_ptr() != wide_garbage.data_ptr()
    assert torch.equal(padded[:, :hidden], garbage_view)
    assert torch.count_nonzero(padded[:, hidden:]) == 0
    assert torch.isfinite(padded[:, hidden:]).all()

    # Offset slice (storage_offset != 0) and explicit clear also fall back to pad_hidden_dim.
    backend.record_zero_padded(recorded[0])
    offset_padded = backend._pad_or_reuse(out[1:])
    assert offset_padded.shape == (n_out - 1, 2816)
    assert torch.equal(offset_padded[:, :hidden], out[1:])
    assert torch.count_nonzero(offset_padded[:, hidden:]) == 0

    backend.record_zero_padded(recorded[0])
    backend.clear_pending_zero_padded()
    cleared_padded = backend._pad_or_reuse(out)
    assert cleared_padded.data_ptr() != recorded[0].data_ptr()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
