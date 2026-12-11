#!/usr/bin/env python
"""CPU contract tests for Round-4 EP small-batch overlap gating and two-phase backward hooks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.families import gemma4 as gemma4_ep
from halo.distributed.expert_parallel.moe_layer import layer as moe_layer
from halo.env import env_pinned


class _StubEPLayer(moe_layer.EPMoELayerBase):
    def __init__(self, ep_size: int = 2):
        nn.Module.__init__(self)
        self.ep_size = ep_size
        self._allow_shared_overlap = True

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        return hidden_states


def test_shared_overlap_min_tokens_env_and_gate():
    layer = _StubEPLayer(ep_size=2)
    small_cuda = SimpleNamespace(is_cuda=True, shape=(1, 1024, 2816), numel=lambda: 1024 * 2816)
    mid_cuda = SimpleNamespace(is_cuda=True, shape=(1, 4096, 2816), numel=lambda: 4096 * 2816)
    big_cuda = SimpleNamespace(is_cuda=True, shape=(1, 8192, 2816), numel=lambda: 8192 * 2816)
    flat_small = SimpleNamespace(is_cuda=True, shape=(4096, 2816), numel=lambda: 4096 * 2816)
    flat_big = SimpleNamespace(is_cuda=True, shape=(8192, 2816), numel=lambda: 8192 * 2816)

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), env_pinned("HALO_EP_SHARED_OVERLAP_MIN_TOKENS", ""):
        assert moe_layer.shared_overlap_min_tokens() == 8192
        assert layer.can_overlap_shared(small_cuda) is False
        assert layer.can_overlap_shared(mid_cuda) is False
        assert layer.can_overlap_shared(big_cuda) is True
        assert layer.can_overlap_shared(flat_small) is False
        assert layer.can_overlap_shared(flat_big) is True

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), env_pinned("HALO_EP_SHARED_OVERLAP_MIN_TOKENS", "4096"):
        assert layer.can_overlap_shared(small_cuda) is False
        assert layer.can_overlap_shared(mid_cuda) is True
        assert layer.can_overlap_shared(big_cuda) is True

    with env_pinned("HALO_EP_SHARED_OVERLAP", "1"), env_pinned("HALO_EP_SHARED_OVERLAP_MIN_TOKENS", "0"):
        assert layer.can_overlap_shared(small_cuda) is True


def test_bwd_combine_overlap_env_flag():
    with env_pinned("HALO_EP_BWD_COMBINE_OVERLAP", ""):
        assert moe_layer.bwd_combine_overlap_enabled() is True
    with env_pinned("HALO_EP_BWD_COMBINE_OVERLAP", "0"):
        assert moe_layer.bwd_combine_overlap_enabled() is False
    with env_pinned("HALO_EP_BWD_COMBINE_OVERLAP", "1"):
        assert moe_layer.bwd_combine_overlap_enabled() is True


def test_bwd_after_dispatch_combine_hook_fires_callback_in_backward():
    events: list[object] = []
    ev_box = {"ev": "marker-event"}
    x = torch.randn(4, 8, requires_grad=True)
    y = moe_layer._BwdAfterDispatchCombineHook.apply(x, lambda ev: events.append(ev), ev_box)
    y.sum().backward()
    assert events == ["marker-event"]
    assert ev_box == {}
    assert torch.equal(x.grad, torch.ones_like(x))


def test_attach_side_grad_delivers_side_grad_and_runs_fallback_finish():
    class _FakeStream:
        def __init__(self):
            self.waited: list[object] = []

        def wait_stream(self, other):
            self.waited.append(other)

    side = _FakeStream()
    current = _FakeStream()
    anchor = torch.randn(4, 8, requires_grad=True)
    side_in = torch.randn(4, 8, requires_grad=True)
    expected_side_grad = torch.randn(4, 8)
    box: dict = {}

    def _finish(_ev=None):
        box["side_grad"] = expected_side_grad

    box["finish_phase1"] = _finish
    out = moe_layer._AttachSideGrad.apply(anchor, side_in, box, side, current, False)
    out.sum().backward()
    assert box["wait_stream"] is side
    assert current.waited == []
    assert torch.equal(anchor.grad, torch.ones_like(anchor))
    assert torch.equal(side_in.grad, expected_side_grad)

    # wait_here=True waits immediately on side_stream.
    anchor2 = torch.randn(4, 8, requires_grad=True)
    side_in2 = torch.randn(4, 8, requires_grad=True)
    box2: dict = {"side_grad": expected_side_grad}
    out2 = moe_layer._AttachSideGrad.apply(anchor2, side_in2, box2, side, current, True)
    out2.sum().backward()
    assert current.waited == [side]
    assert torch.equal(side_in2.grad, expected_side_grad)
    assert gemma4_ep._can_fuse_triple_post_attn_norms(nn.Module(), anchor) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
