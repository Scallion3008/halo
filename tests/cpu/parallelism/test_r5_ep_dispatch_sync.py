#!/usr/bin/env python
"""CPU contract tests for Round-5 DeepEP capacity stream isolation and per-layer EP dispatch diet."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, ep_dispatch_capacity


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.sync_calls = 0

    def synchronize(self) -> None:
        self.sync_calls += 1


class _FakeProcessGroup(dist.ProcessGroup):
    """Subclass check target without creating a real C++ ProcessGroup."""

    def __new__(cls):
        return object.__new__(cls)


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
