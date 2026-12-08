"""MoEMetricsCallback's expert-load all-reduce must be reached by every rank, or none. A rank with no captured router
logits returning early is a NCCL hang, and a payload shaped by the local max is a size mismatch."""

from __future__ import annotations

import pytest
import torch

from halo.callbacks import moe_metrics
from halo.callbacks.moe_metrics import MoEMetricsCallback


class _State:
    def __init__(self, global_step: int):
        self.global_step = global_step


class _RecordingDist:
    """Records every all-reduce payload shape. ``get_world_size`` also stands in for :func:`get_global_world_size`, and
    ``rank_max`` for the dims agreement."""

    ReduceOp = torch.distributed.ReduceOp

    def __init__(self, world_size: int = 2):
        self._world_size = world_size
        self.calls: list[tuple[int, ...]] = []

    def get_world_size(self):
        return self._world_size

    def all_reduce(self, tensor, op=None, group=None):
        self.calls.append(tuple(tensor.shape))
        return None

    def rank_max(self, values, group=None):
        self.calls.append((len(values),))
        return list(values)


def _install(monkeypatch, stub: _RecordingDist) -> None:
    monkeypatch.setattr(moe_metrics, "dist", stub)
    monkeypatch.setattr(moe_metrics, "rank_max", stub.rank_max)
    monkeypatch.setattr(moe_metrics, "get_global_world_size", stub.get_world_size)


@pytest.fixture
def recording_dist(monkeypatch):
    stub = _RecordingDist()
    _install(monkeypatch, stub)
    return stub


def _callback(counters):
    cb = MoEMetricsCallback(topk=1)
    cb._counters = counters
    return cb


@pytest.mark.parametrize("counters", [[], [None, None]], ids=["never-captured", "hooked-but-idle"])
def test_rank_with_no_counters_still_joins_the_collective(recording_dist, counters):
    """Both spellings of captured-nothing behave alike: no hook ever fired, and hooked routers that never ran."""
    cb = _callback(counters)

    cb.on_step_end(args=None, state=_State(global_step=1), control=None)

    assert recording_dist.calls, (
        "a rank with no captured router logits issued NO collective on a logging step, while a rank "
        "with counters issues two — that is a NCCL hang"
    )
    assert recording_dist.calls[0] == (5,), "the first collective must be the dims agreement"


def test_rank_with_counters_agrees_dims_before_reducing_payload(recording_dist):
    cb = _callback([torch.ones(4), torch.ones(4)])

    cb.on_step_end(args=None, state=_State(global_step=1), control=None)

    assert recording_dist.calls[0] == (5,), "dims must be agreed before the payload is built"
    assert len(recording_dist.calls) == 2, "expected dims agreement + payload reduce"


def test_non_logging_step_issues_no_collective_on_any_rank(recording_dist):
    """The skip gate is rank-uniform trainer state, so skipping entirely is safe."""
    cb = MoEMetricsCallback(topk=1, log_every_n_steps=10)
    cb._counters = [torch.ones(4)]

    cb.on_step_end(args=None, state=_State(global_step=3), control=None)

    assert recording_dist.calls == [], "a non-logging step must issue no collective at all"
    assert torch.equal(cb._counters[0], torch.zeros(4)), "counters must still be zeroed each step"


def _matrix_callback(routers: int = 2, width: int = 4) -> MoEMetricsCallback:
    cb = MoEMetricsCallback(topk=1)
    cb._counters = [None] * routers
    for position in range(routers):
        cb._count(position, torch.zeros(3, 1, dtype=torch.long), width, None)
    return cb


def test_an_agreed_matrix_reduces_at_the_optimizer_step_with_no_dims_agreement(recording_dist):
    cb = _matrix_callback()
    cb.on_step_end(args=None, state=_State(global_step=1), control=None)
    assert cb._agreed_shape == (2, 4)
    recording_dist.calls.clear()

    cb.on_optimizer_step(args=None, state=_State(global_step=1), control=None)
    cb.on_step_end(args=None, state=_State(global_step=2), control=None)

    assert recording_dist.calls == [(2, 4)], "an agreed step must issue the payload reduce alone"


def test_a_peer_without_the_matrix_keeps_every_rank_on_the_dims_agreement(recording_dist, monkeypatch):
    """The agreement's minimum carries a peer whose routers are not all rows; no rank may then skip it."""
    cb = _matrix_callback()
    monkeypatch.setattr(moe_metrics, "rank_max", lambda values, group=None: [*values[:2], 0, 0, 0])
    cb.on_step_end(args=None, state=_State(global_step=1), control=None)
    assert cb._agreed_shape is None
    recording_dist.calls.clear()

    cb.on_optimizer_step(args=None, state=_State(global_step=1), control=None)
    assert recording_dist.calls == [], "the optimizer step reduced before every rank agreed the matrix"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
