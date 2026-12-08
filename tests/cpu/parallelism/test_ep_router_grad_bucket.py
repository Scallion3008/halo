#!/usr/bin/env python
"""The EP router hooks all-reduce once per dtype at the end of the backward they fire in, and leave every gradient bit
for bit what one all-reduce per hook leaves. A reentrant checkpoint's nested backward averages its own gradients."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer import grad_sync
from halo.distributed.grad_reduce import reduce_grad
from tests.common.gloo import run_gloo_ranks

WORLD = 2
HIDDEN = 8
EXPERTS = 4
LAYERS = 3
FP32_ROUTER = 1
ROUTER_NUMEL = EXPERTS * HIDDEN + EXPERTS
# Every bf16 gradient: the bf16 routers' and the replicated projection's.
BF16_NUMEL = (LAYERS - 1) * ROUTER_NUMEL + HIDDEN * HIDDEN + HIDDEN
# name: (bucketed, fp32 reduce, reentrant checkpoint per router, sync step)
CASES = {
    "bucketed": (True, False, False, True),
    "per_hook": (False, False, False, True),
    "bucketed_fp32": (True, True, False, True),
    "per_hook_fp32": (False, True, False, True),
    "bucketed_reentrant": (True, False, True, True),
    "per_hook_reentrant": (False, False, True, True),
    "bucketed_unsynced": (True, False, False, False),
}


class _Router(nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(EXPERTS, HIDDEN, dtype=dtype))
        self.bias = nn.Parameter(torch.randn(EXPERTS, dtype=dtype))

    def forward(self, x):
        logits = nn.functional.linear(x.to(self.weight.dtype), self.weight, self.bias)
        return x * logits.float().softmax(-1).amax(-1, keepdim=True)


class _Model(nn.Module):
    """bf16 routers and one fp32 router, a replicated bf16 projection and a frozen layer, which takes no hook."""

    def __init__(self, reentrant: bool):
        super().__init__()
        torch.manual_seed(0)
        self.frozen = nn.Linear(HIDDEN, HIDDEN, bias=False).requires_grad_(False)
        dtypes = [torch.float32 if i == FP32_ROUTER else torch.bfloat16 for i in range(LAYERS)]
        self.routers = nn.ModuleList(_Router(dtype) for dtype in dtypes)
        self.shared = nn.Linear(HIDDEN, HIDDEN, dtype=torch.bfloat16)
        self.reentrant = reentrant

    def forward(self, x):
        x = self.frozen(x)
        for router in self.routers:
            x = checkpoint(router, x, use_reentrant=True) if self.reentrant else router(x)
        return self.shared(x.to(torch.bfloat16)).float().pow(2).sum()


def _per_hook_average(ep_config):
    """The hook before bucketing: one all-reduce as each gradient accumulates."""

    def hook(param):
        reduce_grad(
            param.grad,
            op=dist.ReduceOp.SUM,
            divisor=ep_config.stage_world_size,
            group=ep_config.dp_scope_group,
            fp32=ep_config.fp32_grad_reduce,
        )

    return hook


def _run(rank: int, bucketed: bool, fp32: bool, reentrant: bool, synced: bool) -> dict:
    model = _Model(reentrant)
    ep_config = SimpleNamespace(stage_world_size=WORLD, dp_scope_group=None, fp32_grad_reduce=fp32)
    average = grad_sync.build_dp_average_grad_hook(ep_config) if bucketed else _per_hook_average(ep_config)
    events: list[str] = []
    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    for name, param in trainable:
        param.register_post_accumulate_grad_hook(average)
        param.register_post_accumulate_grad_hook(lambda _param, name=name: events.append(f"hook {name}"))
    real_all_reduce = dist.all_reduce

    def all_reduce(tensor, *args, **kwargs):
        events.append(f"all_reduce {tensor.dtype} {tensor.numel()}")
        return real_all_reduce(tensor, *args, **kwargs)

    torch.manual_seed(1 + rank)
    x = torch.randn(5, HIDDEN, requires_grad=True)
    with (
        patch.object(dist, "all_reduce", all_reduce),
        patch.object(grad_sync, "should_sync_gradients", return_value=synced),
    ):
        model(x).backward()
    return {"events": events, "grads": {name: param.grad.clone() for name, param in trainable}}


def _worker(rank: int, out: str) -> None:
    torch.save({name: _run(rank, *case) for name, case in CASES.items()}, f"{out}.{rank}")


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> list[dict]:
    out = str(tmp_path_factory.mktemp("router_grad_bucket") / "runs")
    run_gloo_ranks(_worker, WORLD, out)
    return [torch.load(Path(f"{out}.{rank}"), weights_only=False) for rank in range(WORLD)]


def _kinds(events: list[str]) -> list[str]:
    return [event.split()[0] for event in events]


@pytest.mark.parametrize("fp32", [False, True], ids=["bf16_reduce", "fp32_reduce"])
def test_a_backward_reduces_one_bucket_per_dtype_after_its_last_hook(runs, fp32):
    """The bf16 bucket goes first, upcast under an fp32 reduce; the fp32 router's gradients form their own."""
    case = "bucketed_fp32" if fp32 else "bucketed"
    for per_rank in runs:
        events = per_rank[case]["events"]
        assert _kinds(events) == ["hook"] * (2 * LAYERS + 2) + ["all_reduce"] * 2, events
        assert events[-2:] == [
            f"all_reduce {torch.float32 if fp32 else torch.bfloat16} {BF16_NUMEL}",
            f"all_reduce {torch.float32} {ROUTER_NUMEL}",
        ], events


def test_negative_control_the_per_hook_average_reduces_as_each_gradient_lands(runs):
    for per_rank in runs:
        events = per_rank["per_hook"]["events"]
        assert _kinds(events) == ["all_reduce", "hook"] * (2 * LAYERS + 2), events


def test_a_reentrant_segment_reduces_its_own_bucket_when_its_backward_ends(runs):
    """The replicated projection's gradients accumulate first, in the outer backward, and reduce when it ends, after
    each checkpointed router's nested backward has reduced its pair."""
    for per_rank in runs:
        events = per_rank["bucketed_reentrant"]["events"]
        assert _kinds(events) == ["hook"] * 2 + ["hook", "hook", "all_reduce"] * LAYERS + ["all_reduce"], events
        assert events[:2] == ["hook shared.weight", "hook shared.bias"] or events[:2] == [
            "hook shared.bias",
            "hook shared.weight",
        ], events
        reduces = [event for event in events if event.startswith("all_reduce")]
        router_dtypes = [torch.float32 if i == FP32_ROUTER else torch.bfloat16 for i in reversed(range(LAYERS))]
        assert reduces == [f"all_reduce {dtype} {ROUTER_NUMEL}" for dtype in router_dtypes] + [
            f"all_reduce {torch.bfloat16} {HIDDEN * HIDDEN + HIDDEN}"
        ], events


@pytest.mark.parametrize("case", ["", "_fp32", "_reentrant"], ids=["bf16_reduce", "fp32_reduce", "reentrant"])
def test_the_buckets_leave_every_gradient_bit_for_bit_as_the_per_hook_average(runs, case):
    for per_rank in runs:
        bucketed, per_hook = per_rank[f"bucketed{case}"]["grads"], per_rank[f"per_hook{case}"]["grads"]
        assert bucketed.keys() == per_hook.keys() and len(bucketed) == 2 * LAYERS + 2
        for name, grad in bucketed.items():
            assert grad.dtype == per_hook[name].dtype and torch.equal(grad, per_hook[name]), name
    for name, grad in runs[0][f"bucketed{case}"]["grads"].items():
        assert torch.equal(grad, runs[1][f"bucketed{case}"]["grads"][name]), f"{name} differs across ranks"


def test_an_accumulation_micro_step_reduces_nothing(runs):
    for per_rank in runs:
        assert "all_reduce" not in _kinds(per_rank["bucketed_unsynced"]["events"])
    rank0, rank1 = (per_rank["bucketed_unsynced"]["grads"] for per_rank in runs)
    assert all(not torch.equal(grad, rank1[name]) for name, grad in rank0.items()), "premise: local gradients differ"


def test_a_gradient_cleared_before_its_backward_ends_raises():
    """Its peers would all-reduce a bucket this rank no longer holds."""
    param = nn.Parameter(torch.ones(3))
    ep_config = SimpleNamespace(stage_world_size=WORLD, dp_scope_group=None, fp32_grad_reduce=False)
    param.register_post_accumulate_grad_hook(grad_sync.build_dp_average_grad_hook(ep_config))
    param.register_post_accumulate_grad_hook(lambda p: setattr(p, "grad", None))
    with pytest.raises(RuntimeError, match="cleared before its backward ended"):
        param.sum().backward()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
