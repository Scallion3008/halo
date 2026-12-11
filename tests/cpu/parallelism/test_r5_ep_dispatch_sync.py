#!/usr/bin/env python
"""CPU contract tests for Round-5 DeepEP capacity stream isolation and per-layer EP dispatch diet."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, ep_dispatch_capacity
from halo.distributed.expert_parallel.families import gemma4 as gemma4_ep
from halo.distributed.expert_parallel.moe_layer import compute as compute_mod
from halo.distributed.expert_parallel.moe_layer import layer as layer_mod
from halo.env import env_pinned
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEGatherPermute, build_inv_map
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.sync_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1


class _FakeProcessGroup:
    """Stand-in for ``dist.ProcessGroup`` in CPU unit tests."""


def test_resolve_capacity_uses_dedicated_private_stream_without_main_stream_sync(monkeypatch):
    capacity_scope.clear()
    group = _FakeProcessGroup()
    backend = backends_mod._ElasticBackend(
        SimpleNamespace(dispatch_group=group, hidden_dim=2816, spans_domains=False, num_experts=128)
    )

    cap_stream = _FakeStream("cap")
    main_stream = _FakeStream("main")
    active = [main_stream]
    host_buf = torch.zeros((1,), dtype=torch.int64)
    dev_buf = torch.zeros((1,), dtype=torch.int64)
    reduced_on: list[str] = []

    @contextlib.contextmanager
    def fake_stream(stream):
        prev = active[0]
        active[0] = stream
        try:
            yield
        finally:
            active[0] = prev

    def fake_all_reduce(tensor, op=None, group=None):
        reduced_on.append(active[0].name)
        tensor.fill_(3000)

    monkeypatch.setattr(backends_mod, "EP_CAPACITY_DEDUP", True)
    monkeypatch.setattr(backends_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backends_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(backends_mod.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(backends_mod.torch.cuda, "stream", fake_stream)
    monkeypatch.setattr(backends_mod.dist, "ProcessGroup", _FakeProcessGroup)
    monkeypatch.setattr(backends_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(backends_mod.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(backends_mod, "_capacity_buffer_state", lambda _dev: (host_buf, dev_buf, cap_stream))

    needed = backend._resolve_capacity(1024, 8)
    assert needed == ep_dispatch_capacity(3000)
    assert reduced_on == ["cap"]
    assert cap_stream.sync_calls == 1
    assert main_stream.sync_calls == 0
    assert int(host_buf[0].item()) == 3000
    assert capacity_scope.lookup(id(group), 8) == needed

    # Subsequent layer in the same forward generation hits capacity_scope without touching cap_stream or all_reduce.
    assert backend._resolve_capacity(1024, 8) == needed
    assert len(reduced_on) == 1
    assert cap_stream.sync_calls == 1
    capacity_scope.clear()


def test_fused_gather_grouped_mm_matches_permute_then_grouped_mm(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(7)
    num_tokens, hidden, width, num_experts, top_k = 6, 8, 12, 3, 2
    tokens_ref = torch.randn(num_tokens, hidden, requires_grad=True)
    tokens_got = tokens_ref.detach().clone().requires_grad_(True)
    weight_ref = torch.randn(num_experts, hidden, width, requires_grad=True)
    weight_got = weight_ref.detach().clone().requires_grad_(True)

    sorted_token_idx = torch.tensor([0, 2, 5, 1, 3, 4, 0, 1, 2, 3, 4, 5], dtype=torch.long)
    offs = torch.tensor([3, 7, 12], dtype=torch.int32)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    grad_out = torch.randn(sorted_token_idx.shape[0], width)

    out_ref = grouped_mm(MoEGatherPermute.apply(tokens_ref, sorted_token_idx, inv_map), weight_ref, offs=offs)
    out_ref.backward(grad_out)

    out_got = compute_mod._FusedGatherGroupedMM.apply(tokens_got, weight_got, sorted_token_idx, inv_map, offs)
    out_got.backward(grad_out)

    assert torch.equal(out_got, out_ref)
    assert torch.equal(tokens_got.grad, tokens_ref.grad)
    assert torch.equal(weight_got.grad, weight_ref.grad)

    # Empty dispatch (0 received slots) stays well-defined and produces zero grads.
    empty_idx = torch.empty(0, dtype=torch.long)
    empty_inv = build_inv_map(empty_idx, num_tokens, top_k)
    empty_offs = torch.zeros(num_experts, dtype=torch.int32)
    tok_e = torch.randn(num_tokens, hidden, requires_grad=True)
    w_e = torch.randn(num_experts, hidden, width, requires_grad=True)
    out_e = compute_mod._FusedGatherGroupedMM.apply(tok_e, w_e, empty_idx, empty_inv, empty_offs)
    out_e.backward(torch.empty_like(out_e))
    assert out_e.shape == (0, width)
    assert torch.equal(tok_e.grad, torch.zeros_like(tok_e))
    assert torch.equal(w_e.grad, torch.zeros_like(w_e))


def test_cached_env_helpers_track_os_environ_changes():
    with env_pinned("HALO_TRIPLE_RMSNORM", "0"):
        assert gemma4_ep._triple_rmsnorm_enabled() is False
    with env_pinned("HALO_TRIPLE_RMSNORM", "1"):
        assert gemma4_ep._triple_rmsnorm_enabled() is True
    with env_pinned("HALO_EP_COMBINE_OVERLAP", "0"):
        assert gemma4_ep._combine_overlap_enabled() is False
    with env_pinned("HALO_EP_COMBINE_OVERLAP", "1"):
        assert gemma4_ep._combine_overlap_enabled() is True
    with env_pinned("HALO_EP_SHARED_OVERLAP_MIN_TOKENS", "2048"):
        assert layer_mod.shared_overlap_min_tokens() == 2048
    with env_pinned("HALO_EP_SHARED_OVERLAP_MIN_TOKENS", ""):
        assert layer_mod.shared_overlap_min_tokens() == 8192


def test_fast_small_rms_norm_matches_gemma_norm_and_respects_hooks():
    class _GemmaNorm(nn.Module):
        native_rms_casting_mode = "gemma"
        with_scale = True

        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(dim))
            self.eps = 1e-6
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)

    torch.manual_seed(3)
    norm = _GemmaNorm(16)
    x_fast = torch.randn(2, 4, 16, requires_grad=True)
    x_ref = x_fast.detach().clone().requires_grad_(True)

    y_fast = gemma4_ep._fast_small_rms_norm(norm, x_fast)
    assert norm.calls == 0, "unhooked matching-dtype norm should bypass nn.Module.__call__"
    y_ref = norm(x_ref)
    assert norm.calls == 1
    assert torch.equal(y_fast, y_ref)

    y_fast.sum().backward()
    g_w_fast = norm.weight.grad.clone()
    norm.weight.grad = None
    y_ref.sum().backward()
    assert torch.equal(x_fast.grad, x_ref.grad)
    assert torch.equal(g_w_fast, norm.weight.grad)

    # A registered forward hook forces fallback through norm(x).
    hook = norm.register_forward_hook(lambda _m, _i, o: o)
    try:
        gemma4_ep._fast_small_rms_norm(norm, x_ref.detach())
        assert norm.calls == 2
    finally:
        hook.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
