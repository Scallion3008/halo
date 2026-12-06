#!/usr/bin/env python
"""CPU contract tests for Gemma-4 two-phase dense-MLP / DeepEP combine overlap and fused RMSNorm guards."""

from __future__ import annotations

import contextlib
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.families import gemma4 as gemma4_ep
from halo.distributed.expert_parallel.moe_layer.layer import (
    _resolve_two_phase_side_output,
    _TwoPhaseSideHandle,
)


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.events: list[str] = []

    def wait_stream(self, other: _FakeStream) -> None:
        self.events.append(f"wait:{other.name}")

    def wait_event(self, event: object) -> None:
        self.events.append(f"wait_event:{event}")


class _GatedMLP(nn.Module):
    def __init__(self, hidden: int = 8, intermediate: int = 12):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def test_two_phase_side_handle_syncs_and_runs_phase2_once():
    side = _FakeStream("side")
    current = _FakeStream("current")
    active = [current]
    ran_on: list[str] = []

    @contextlib.contextmanager
    def fake_stream(s):
        prev = active[0]
        active[0] = s
        try:
            yield
        finally:
            active[0] = prev

    def phase2():
        ran_on.append(active[0].name)
        return torch.tensor([42.0])

    handle = _TwoPhaseSideHandle(phase2, side, current)
    with patch.object(torch.cuda, "stream", fake_stream):
        handle.launch_phase2("ev0")
        handle.launch_phase2("ev0")  # idempotent
        out = _resolve_two_phase_side_output(handle)

    assert side.events == ["wait_event:ev0"]
    assert ran_on == ["side"]
    assert torch.equal(out, torch.tensor([42.0]))


def test_two_phase_side_handle_resolves_fallback_when_after_combine_not_called():
    side = _FakeStream("side")
    current = _FakeStream("current")
    ran = []

    @contextlib.contextmanager
    def fake_stream(_s):
        yield

    handle = _TwoPhaseSideHandle(lambda: (ran.append(1) or torch.tensor([7.0])), side, current)
    with patch.object(torch.cuda, "stream", fake_stream):
        out = _resolve_two_phase_side_output(handle)
    assert ran == [1]
    assert side.events == ["wait:current"]
    assert torch.equal(out, torch.tensor([7.0]))


def test_split_dense_mlp_matches_monolithic_forward_and_backward():
    torch.manual_seed(0)
    layer = nn.Module()
    layer.pre_feedforward_layernorm = nn.LayerNorm(8)
    layer.mlp = _GatedMLP(8, 12)
    layer.post_feedforward_layernorm_1 = nn.LayerNorm(8)

    assert gemma4_ep._can_split_dense_mlp(layer.mlp) is True
    assert gemma4_ep._can_split_dense_mlp(nn.Sequential(nn.Linear(8, 8))) is False

    hook = layer.mlp.register_forward_hook(lambda _m, _i, o: o)
    assert gemma4_ep._can_split_dense_mlp(layer.mlp) is False
    hook.remove()

    x_ref = torch.randn(2, 4, 8, requires_grad=True)
    x_split = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)

    out_ref = layer.post_feedforward_layernorm_1(layer.mlp(layer.pre_feedforward_layernorm(x_ref)))
    out_ref.backward(dy)
    ref_grads = [p.grad.clone() for p in layer.parameters()]
    for p in layer.parameters():
        p.grad = None

    mid = gemma4_ep._dense_mlp_phase1(layer, x_split)
    out_split = gemma4_ep._dense_mlp_phase2(layer, mid)
    out_split.backward(dy)

    assert torch.equal(out_split, out_ref)
    assert torch.equal(x_split.grad, x_ref.grad)
    for g_ref, p in zip(ref_grads, layer.parameters(), strict=True):
        assert torch.equal(p.grad, g_ref)


def test_can_fuse_gemma_rms_norm_guards():
    norm = nn.LayerNorm(8)
    cpu_x = torch.randn(2, 8)
    assert gemma4_ep._can_fuse_gemma_rms_norm(norm, cpu_x) is False

    norm.native_rms_casting_mode = "gemma"
    norm.with_scale = True
    assert gemma4_ep._can_fuse_gemma_rms_norm(norm, cpu_x) is False  # off CUDA

    class _FakeCudaTensor:
        is_cuda = True

    assert gemma4_ep._can_fuse_gemma_rms_norm(norm, _FakeCudaTensor()) is True
    norm.with_scale = False
    assert gemma4_ep._can_fuse_gemma_rms_norm(norm, _FakeCudaTensor()) is False
    norm.with_scale = True
    hook = norm.register_forward_hook(lambda _m, _i, o: o)
    assert gemma4_ep._can_fuse_gemma_rms_norm(norm, _FakeCudaTensor()) is False
    hook.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
