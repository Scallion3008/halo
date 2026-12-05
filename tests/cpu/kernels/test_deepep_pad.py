#!/usr/bin/env python
"""CPU contract tests for ``halo.kernels.deepep_pad`` and strided-input handoff in ``DeepEPDispatcher``."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend, _ElasticBackend, _LegacyBackend
from halo.distributed.expert_parallel.deepep.dispatcher import _prepare_wire_tensor
from halo.kernels.deepep_pad import pad_hidden_dim

NEMOTRON_HIDDEN = 2688
NEMOTRON_PADDED = 2816


class _StubDispatcher:
    def __init__(self, hidden_dim: int):
        self.hidden_dim = hidden_dim


def test_pad_hidden_dim_cpu_handles_contiguous_strided_empty_and_3d():
    torch.manual_seed(0)
    # Contiguous 2D.
    x = torch.randn(13, NEMOTRON_HIDDEN, dtype=torch.bfloat16)
    padded = pad_hidden_dim(x, NEMOTRON_PADDED)
    assert padded.shape == (13, NEMOTRON_PADDED) and padded.is_contiguous()
    assert torch.equal(padded[:, :NEMOTRON_HIDDEN], x)
    assert torch.count_nonzero(padded[:, NEMOTRON_HIDDEN:]) == 0

    # Strided 2D view (e.g. sliced from a previous padded wire buffer).
    wide = torch.randn(13, NEMOTRON_PADDED, dtype=torch.bfloat16)
    sliced = wide[:, :NEMOTRON_HIDDEN]
    assert sliced.stride() == (NEMOTRON_PADDED, 1)
    repadded = pad_hidden_dim(sliced, NEMOTRON_PADDED)
    assert repadded.shape == (13, NEMOTRON_PADDED) and repadded.is_contiguous()
    assert torch.equal(repadded[:, :NEMOTRON_HIDDEN], sliced)
    assert torch.count_nonzero(repadded[:, NEMOTRON_HIDDEN:]) == 0

    # Empty (0 rows) and 3D.
    empty = pad_hidden_dim(torch.empty(0, NEMOTRON_HIDDEN, dtype=torch.bfloat16), NEMOTRON_PADDED)
    assert empty.shape == (0, NEMOTRON_PADDED) and empty.is_contiguous()

    x3d = torch.randn(2, 5, NEMOTRON_HIDDEN, dtype=torch.bfloat16)
    p3d = pad_hidden_dim(x3d, NEMOTRON_PADDED)
    assert p3d.shape == (2, 5, NEMOTRON_PADDED)
    assert torch.equal(p3d[..., :NEMOTRON_HIDDEN], x3d)
    assert torch.count_nonzero(p3d[..., NEMOTRON_HIDDEN:]) == 0

    # Equal width returns contiguous payload; narrower raises.
    assert torch.equal(pad_hidden_dim(sliced, NEMOTRON_HIDDEN), sliced.contiguous())
    with pytest.raises(ValueError, match="padded_hidden"):
        pad_hidden_dim(x, NEMOTRON_HIDDEN - 1)


def test_prepare_wire_tensor_skips_copy_only_when_backend_accepts_strided_2d():
    padded_elastic = _ElasticBackend(_StubDispatcher(NEMOTRON_HIDDEN))
    conforming_elastic = _ElasticBackend(_StubDispatcher(4096))
    legacy = _LegacyBackend(_StubDispatcher(NEMOTRON_HIDDEN))

    assert padded_elastic.accepts_strided_input is True
    assert conforming_elastic.accepts_strided_input is False
    assert legacy.accepts_strided_input is False
    assert DeepEPBackend.accepts_strided_input.fget(legacy) is False

    wide = torch.randn(9, NEMOTRON_PADDED, dtype=torch.bfloat16)
    strided_2d = wide[:, :NEMOTRON_HIDDEN]
    assert not strided_2d.is_contiguous() and strided_2d.stride() == (NEMOTRON_PADDED, 1)

    # Padded elastic keeps 2D row-strided view untouched (no .contiguous() copy).
    kept = _prepare_wire_tensor(strided_2d, padded_elastic)
    assert kept is strided_2d and kept.data_ptr() == strided_2d.data_ptr()

    # Non-unit last stride and 3D strided views still materialize to contiguous.
    transposed = torch.randn(NEMOTRON_HIDDEN, 9, dtype=torch.bfloat16).t()
    assert transposed.stride(-1) != 1
    assert _prepare_wire_tensor(transposed, padded_elastic).is_contiguous()

    strided_3d = torch.randn(2, 3, NEMOTRON_PADDED, dtype=torch.bfloat16)[..., :NEMOTRON_HIDDEN]
    assert _prepare_wire_tensor(strided_3d, padded_elastic).is_contiguous()

    # Conforming elastic and legacy backends always receive contiguous buffers.
    assert _prepare_wire_tensor(strided_2d, conforming_elastic).is_contiguous()
    assert _prepare_wire_tensor(strided_2d, legacy).is_contiguous()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
