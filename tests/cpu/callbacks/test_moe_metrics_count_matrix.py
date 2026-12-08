"""``MoEMetricsCallback`` keeps its routers' counters as rows of one matrix, so a step's first count per router is one
scatter and the step end rounds, reduces and zeroes the matrix whole. Every logged metric, counter and run total must
be what one counter per router, each a fresh histogram added in, gives."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.kernels.histogram import accumulate_bincount, sync_free_bincount
from halo.models.moe.router_logits import DeclaredRouter

EXPERTS = 8
TOP_K = 2


class _PerRouterCounters(MoEMetricsCallback):
    """The reference: one counter per router, each count a fresh histogram added in."""

    def _count(self, position, indices, size, weights):
        self._counters[position] = accumulate_bincount(self._counters[position], indices, size, weights=weights)


def _wired(cls, routers: int) -> MoEMetricsCallback:
    callback = cls(topk=TOP_K)
    callback._counters = [None] * routers
    return callback


def _routing(seed: int, tokens: int, width: int = EXPERTS) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, width, (tokens, TOP_K), generator=generator)


def _run(callback, steps, widths, idle=(), weighted=False):
    """``steps`` of ``microbatches`` per step; each microbatch routes every router but those in ``idle``."""
    logged, counters = [], []
    for step in range(1, steps + 1):
        for micro in range(3 if step % 2 else 1):
            for position, width in enumerate(widths):
                if position in idle:
                    continue
                indices = _routing(1000 * step + 10 * micro + position, 5 + micro, width)
                weights = None
                if weighted:
                    weights = torch.arange(1, indices.shape[0] + 1, dtype=torch.float32)[:, None].expand_as(indices)
                callback._count(position, indices, width, weights)
        counters.append([None if c is None else c.clone() for c in callback._counters])
        callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None)
        logged.append(dict(callback._pending))
        callback._pending = {}
    return logged, counters, callback.run_counts_record(steps, token_replicas=1)


@pytest.mark.parametrize(
    ("widths", "idle", "weighted"),
    (
        ((EXPERTS,) * 4, (), False),
        ((EXPERTS,) * 4, (), True),
        ((EXPERTS,) * 4, (2,), False),
        ((EXPERTS, EXPERTS + 1, EXPERTS), (), False),
    ),
    ids=("every-router", "weighted", "an-idle-router", "a-wider-router"),
)
def test_the_count_matrix_logs_what_per_router_counters_log(widths, idle, weighted):
    got = _run(_wired(MoEMetricsCallback, len(widths)), 4, widths, idle, weighted)
    want = _run(_wired(_PerRouterCounters, len(widths)), 4, widths, idle, weighted)

    for step, (got_logs, want_logs) in enumerate(zip(got[0], want[0], strict=True), 1):
        assert got_logs == want_logs, f"step {step}: logged {got_logs}, per-router counters log {want_logs}"
    for step, (got_counts, want_counts) in enumerate(zip(got[1], want[1], strict=True), 1):
        for position, (g, w) in enumerate(zip(got_counts, want_counts, strict=True)):
            assert (g is None) == (w is None), f"step {step} router {position}: counted {g}, reference {w}"
            if g is not None:
                assert torch.equal(g, w), f"step {step} router {position}: {g.tolist()} != {w.tolist()}"
    assert got[2] == want[2], f"run totals {got[2]} != per-router totals {want[2]}"


def test_routers_of_one_width_share_one_matrix():
    callback = _wired(MoEMetricsCallback, 3)
    for position in range(3):
        callback._count(position, _routing(position, 4), EXPERTS, None)
    matrix = callback._count_matrix
    assert matrix is not None and matrix.shape == (3, EXPERTS)
    for position, counter in enumerate(callback._counters):
        assert counter.data_ptr() == matrix[position].data_ptr(), f"router {position}'s counter is no matrix row"


def test_a_steps_second_count_adds_a_fresh_histogram():
    """The first count of a step lands in a zero row; a second must add, not land."""
    callback = _wired(MoEMetricsCallback, 1)
    first, second = _routing(1, 6), _routing(2, 6)
    callback._count(0, first, EXPERTS, None)
    callback._count(0, second, EXPERTS, None)
    want = sync_free_bincount(first, EXPERTS) + sync_free_bincount(second, EXPERTS)
    assert torch.equal(callback._counters[0], want)
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    assert not callback._counters[0].any(), "the step end must zero the counters"
    callback._count(0, first, EXPERTS, None)
    assert torch.equal(callback._counters[0], sync_free_bincount(first, EXPERTS))


class _StepEndClose(MoEMetricsCallback):
    """The reference: every step closed at its end, behind a dims agreement and a read of the summary."""

    def on_step_end(self, args, state, control, **kwargs):
        super().on_step_end(args, state, control, **kwargs)
        self._agreed_shape = None


def _hook(callback, position: int, indices: torch.Tensor) -> None:
    """A router forward as its hook sees it: GptOss's ``(logits, scores, indices)``."""
    module = SimpleNamespace(training=True)
    router = DeclaredRouter(name=f"router{position}", module=module, logits_index=0, folds_discard_slot=False)
    logits = torch.zeros(indices.shape[0], EXPERTS)
    callback._router_hook(position, router, module, (), (logits, torch.ones(indices.shape), indices))


def _train(callback, steps: int, routers: int, idle_step: int | None = None):
    """Each step runs 1 or 3 forwards of every router, on a token count per forward, and closes as transformers does:
    optimizer step, global step + 1, step end, log. ``idle_step``'s second forward skips router 1."""
    logged = []
    for step in range(1, steps + 1):
        for micro in range(3 if step % 2 else 1):
            for position in range(routers):
                if step == idle_step and micro == 1 and position == 1:
                    continue
                _hook(callback, position, _routing(1000 * step + 10 * micro + position, 5 + micro))
        callback.on_optimizer_step(args=None, state=SimpleNamespace(global_step=step - 1), control=None)
        callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None)
        logs = {}
        callback.on_log(args=None, state=None, control=None, logs=logs)
        logged.append(logs)
    return logged, callback.run_counts_record(steps, token_replicas=1)


@pytest.mark.parametrize("idle_step", (None, 3), ids=("every-forward-whole", "a-forward-skips-a-router"))
def test_an_agreed_matrix_closes_at_the_optimizer_step_with_the_step_ends_counts(idle_step):
    want_logged, want_record = _train(_wired(_StepEndClose, 3), 5, 3, idle_step)
    callback = _wired(MoEMetricsCallback, 3)
    logged, record = _train(callback, 5, 3, idle_step)
    assert callback._agreed_shape == (3, EXPERTS), "every router is a row of one matrix, yet no shape was agreed"
    assert callback._closed_step == 5, "the last step did not close at its optimizer step"
    assert all(entry for entry in want_logged)
    assert logged == want_logged
    assert record == want_record


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
