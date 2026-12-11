#!/usr/bin/env python
"""Coalesced host syncs and collectives: stacked FSDP+EP grad-norm all-reduce, settled grad-norm handoff to HF
Trainer, single-readback ``drain_step_work``, and fused SFT loss-metric + token-count flush."""

from __future__ import annotations

import math
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from trl import SFTTrainer

from halo.callbacks.efficiency import EfficiencyCallback
from halo.distributed.parallelism_config import ParallelismConfig
from halo.optimizers.step_skip import DeviceStepSkipMixin
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.metrics import token_metrics, world_metrics
from halo.trainers.metrics.token_metrics import TokenMetricsMixin
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer


class _NoHostSyncTensor(torch.Tensor):
    def item(self):
        raise AssertionError("redundant host sync via .item()")


class _FakeSkipOptimizer(DeviceStepSkipMixin):
    def __init__(self):
        self.settled: list[bool] = []
        self.flags: list[torch.Tensor] = []

    def skip_next_step_if(self, flag: torch.Tensor) -> None:
        self.flags.append(flag)

    def settle_step(self, *, skipped: bool) -> None:
        self.settled.append(skipped)

    def step(self, *args, **kwargs):
        return None

    def zero_grad(self, set_to_none: bool = True):
        return None


def _fake_clip_host(fsdp_group, dispatch_ep_group):
    model = nn.Module()
    model.dense = nn.Parameter(torch.ones(4))
    model.expert = nn.Parameter(torch.ones(4))
    model.dense.grad = torch.tensor([1.0, 2.0, 3.0, 4.0])
    model.expert.grad = torch.tensor([2.0, 0.0, 1.0, 2.0])
    host = SimpleNamespace(
        _pp_stage_group=fsdp_group,
        _pp_chain_group=None,
        _device_mesh=None,
        _fsdp_wrapped=True,
        _ep_config=SimpleNamespace(
            expert_tp_size=1,
            expert_tp_group=None,
            dispatch_ep_group=dispatch_ep_group,
        ),
        _top_level_model=lambda: model,
        _get_sharded_expert_param_ids=lambda: {id(model.expert)},
        _tp_sharded_plain_param_ids=lambda: set(),
        _fsdp_shard_group=lambda _mesh: fsdp_group,
    )
    # Route dense grad into fsdp_full bucket and expert grad into expert bucket.
    host._bucket_grad_shards = lambda _params: {
        "fsdp_full": [model.dense.grad],
        "expert": [model.expert.grad],
        "tp1d": [],
        "tp2d": [],
        "dp": [],
        "other": [],
    }
    return host, list(model.parameters())


def test_grad_norm_stacks_fsdp_and_ep_when_groups_match():
    shared_group = object()
    host, params = _fake_clip_host(shared_group, shared_group)
    calls: list[tuple[tuple[int, ...], object]] = []

    def fake_all_reduce(tensor, op=None, group=None):
        calls.append((tuple(tensor.shape), group))
        tensor.mul_(2.0)

    with patch("halo.trainers.parallelism.grad_clipping.dist.all_reduce", side_effect=fake_all_reduce):
        norm = DistributedTrainerMixin._compute_global_grad_norm(host, params)

    assert calls == [((2,), shared_group)], "matching FSDP and EP groups must coalesce into one 2-elem all_reduce"
    expected = math.sqrt(2.0 * (1 + 4 + 9 + 16) + 2.0 * (4 + 0 + 1 + 4))
    assert float(norm) == pytest.approx(expected)


def test_grad_norm_keeps_separate_reduces_when_fsdp_and_ep_groups_differ():
    fsdp_group, ep_group = object(), object()
    host, params = _fake_clip_host(fsdp_group, ep_group)
    calls: list[tuple[tuple[int, ...], object]] = []

    def fake_all_reduce(tensor, op=None, group=None):
        calls.append((tuple(tensor.shape), group))
        tensor.mul_(2.0)

    with patch("halo.trainers.parallelism.grad_clipping.dist.all_reduce", side_effect=fake_all_reduce):
        norm = DistributedTrainerMixin._compute_global_grad_norm(host, params)

    assert calls == [((), fsdp_group), ((), ep_group)]
    expected = math.sqrt(2.0 * (1 + 4 + 9 + 16) + 2.0 * (4 + 0 + 1 + 4))
    assert float(norm) == pytest.approx(expected)


@pytest.mark.parametrize("as_kwarg", [False, True], ids=["positional", "keyword"])
def test_step_guard_hands_settled_python_float_to_hf_log(as_kwarg):
    received: list[object] = []

    class _Base:
        def _get_grad_norm(self, model, grad_norm=None):
            return grad_norm

        def _maybe_log_save_evaluate(self, tr_loss, grad_norm=None, *args, **kwargs):
            received.append(grad_norm)

    class _GuardHost(NonFiniteStepGuardMixin, _Base):
        pass

    host = _GuardHost()
    host.optimizer = _FakeSkipOptimizer()
    host.state = SimpleNamespace(global_step=0)
    host.control = SimpleNamespace(should_log=True, should_evaluate=False, should_save=False)
    host._globalstep_last_logged = 0
    host._tr_loss = torch.tensor(1.0)
    host._tr_loss_before_step = torch.tensor(0.0)
    host._install_nonfinite_step_skip()

    grad_norm = torch.tensor(3.5).as_subclass(_NoHostSyncTensor)
    host._get_grad_norm(None, grad_norm=grad_norm)
    host.optimizer.step()
    host.state.global_step = 1

    if as_kwarg:
        host._maybe_log_save_evaluate(host._tr_loss, grad_norm=grad_norm)
    else:
        host._maybe_log_save_evaluate(host._tr_loss, grad_norm)

    assert len(received) == 1
    assert type(received[0]) is float and received[0] == pytest.approx(3.5)


def test_drain_step_work_reads_reduced_and_local_values_in_one_tolist(monkeypatch):
    all_reduces: list[list[float]] = []
    tolist_calls = 0
    real_tolist = torch.Tensor.tolist

    def spy_tolist(self):
        nonlocal tolist_calls
        tolist_calls += 1
        return real_tolist(self)

    def fake_all_reduce(tensor, group=None):
        all_reduces.append(real_tolist(tensor))
        tensor.mul_(2.0)

    monkeypatch.setattr(world_metrics, "is_multi_rank_run", lambda: True)
    monkeypatch.setattr(world_metrics, "collective_device", lambda _group=None: torch.device("cpu"))
    monkeypatch.setattr(world_metrics.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(token_metrics, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)

    host = SimpleNamespace(
        args=SimpleNamespace(include_num_input_tokens_seen="all"),
        state=SimpleNamespace(num_input_tokens_seen=100),
        _unsummed_input_tokens=torch.tensor(25),
        _data_wait_seconds=1.5,
        _local_attention_work_accum=torch.tensor([1234.0, 4.0], dtype=torch.float64),
    )
    flops, docs, data_wait = TokenMetricsMixin.drain_step_work(host)

    assert tolist_calls == 1, f"expected 1 host readback, got {tolist_calls}"
    assert all_reduces == [[25.0, 1.5]], "only [input_tokens, data_wait] may enter all_reduce"
    assert flops == pytest.approx(1234.0) and docs == 4
    assert data_wait == pytest.approx(2 * 1.5 / 2)
    assert host.state.num_input_tokens_seen == 150


def test_sft_log_coalesces_loss_metrics_and_token_counts_into_one_collective(monkeypatch):
    all_reduces: list[int] = []
    tolist_calls = 0
    real_tolist = torch.Tensor.tolist

    def spy_tolist(self):
        nonlocal tolist_calls
        tolist_calls += 1
        return real_tolist(self)

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduces.append(tensor.numel())
        tensor.mul_(2.0)

    monkeypatch.setattr(world_metrics, "is_multi_rank_run", lambda: True)
    monkeypatch.setattr(world_metrics, "collective_device", lambda _group=None: torch.device("cpu"))
    monkeypatch.setattr(world_metrics.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)

    logged: list[dict] = []

    host = object.__new__(DistributedSFTTrainer)
    host._pp_runner = None
    host._ep_config = None
    host._ep_layers = lambda: []
    host.model = SimpleNamespace(training=True)
    host.state = SimpleNamespace(global_step=1, num_input_tokens_seen=0, total_flos=0.0)
    host.current_flos = 100.0
    host._unsummed_input_tokens = torch.tensor(32)
    host._local_unmasked_token_accum = torch.tensor(16)
    host._total_train_tokens = 0
    host._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    host._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    host.parallelism_config = SimpleNamespace(
        data_parallel_size=2,
        non_dp_replication_factor=1,
        has_ep_group=False,
        is_tp_mode=False,
        is_cp_mode=False,
        is_expert_tp_mode=False,
    )
    # Seed the steady-state schema layout (step 2+) so the fast layout path runs directly.
    host._loss_metrics["train"]._layouts[None] = (("attended_tokens", "sum"), ("mean_token_accuracy", "fraction"))
    host._loss_metrics["train"].fraction("mean_token_accuracy", torch.tensor(12), torch.tensor(16))
    host._loss_metrics["train"].sum("attended_tokens", torch.tensor(32))

    # Exercise both DistributedSFTTrainer.log and DistributedTrainerMixin.log, stubbing only TRL's SFTTrainer.log.
    with patch.object(SFTTrainer, "log", lambda _self, logs, _start_time=None: logged.append(dict(logs))):
        host.log({})

    assert len(all_reduces) == 1, f"expected 1 coalesced all_reduce, got {all_reduces}"
    assert tolist_calls == 1, f"expected 1 host readback, got {tolist_calls}"
    assert host._metrics["train"]["mean_token_accuracy"] == [pytest.approx(0.75)]
    assert host._total_train_tokens == 64
    assert host.state.num_input_tokens_seen == 64
    assert host.state.total_flos == pytest.approx(200.0)
    assert logged[0]["num_unmasked_output_tokens_seen"] == 32


def test_unbound_drain_token_counts_accepts_simple_namespace(monkeypatch):
    monkeypatch.setattr(token_metrics, "world_sums", lambda values: [float(v) * 2 for v in values])
    host = SimpleNamespace(
        state=SimpleNamespace(num_input_tokens_seen=0, total_flos=0.0),
        _unsummed_input_tokens=10,
        _local_unmasked_token_accum=torch.tensor(5),
        current_flos=100.0,
        parallelism_config=SimpleNamespace(non_dp_replication_factor=1),
    )
    DistributedTrainerMixin._drain_token_counts(host)
    assert host.state.num_input_tokens_seen == 20
    assert host.state.total_flos == pytest.approx(200.0)
    assert host._cumulative_unmasked_output_tokens == 10


def test_efficiency_on_step_end_coalesces_drain_step_work_into_sft_log(monkeypatch):
    all_reduces: list[int] = []
    tolist_calls = 0
    real_tolist = torch.Tensor.tolist

    def spy_tolist(self):
        nonlocal tolist_calls
        tolist_calls += 1
        return real_tolist(self)

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduces.append(tensor.numel())
        tensor.mul_(2.0)

    monkeypatch.setattr(world_metrics, "is_multi_rank_run", lambda: True)
    monkeypatch.setattr(world_metrics, "collective_device", lambda _group=None: torch.device("cpu"))
    monkeypatch.setattr(world_metrics.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(token_metrics, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)

    host = object.__new__(DistributedSFTTrainer)
    host._pp_runner = None
    host._ep_config = None
    host._ep_layers = lambda: []
    host.model = SimpleNamespace(training=True)
    host.args = SimpleNamespace(
        include_num_input_tokens_seen="all",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        logging_steps=1,
    )
    host.state = SimpleNamespace(global_step=3, num_input_tokens_seen=100, total_flos=0.0)
    host.current_flos = 100.0
    host._unsummed_input_tokens = torch.tensor(32)
    host._local_unmasked_token_accum = torch.tensor(16)
    host._local_attention_work_accum = torch.tensor([1234.0, 4.0], dtype=torch.float64)
    host._data_wait_seconds = 1.5
    host._total_train_tokens = 0
    host._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    host._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    host.parallelism_config = ParallelismConfig(world_size=2, gpus_per_node=2)
    host._loss_metrics["train"]._layouts[None] = (("attended_tokens", "sum"), ("mean_token_accuracy", "fraction"))
    host._loss_metrics["train"].fraction("mean_token_accuracy", torch.tensor(12), torch.tensor(16))
    host._loss_metrics["train"].sum("attended_tokens", torch.tensor(32))

    cb = EfficiencyCallback(host.parallelism_config, n_warmup_steps=0)
    cb.training_args = host.args
    cb.bind_attention_work_source(host)
    cb._run.step_start_tokens_seen = 100
    control = SimpleNamespace(should_log=True)

    cb.on_step_begin(host.args, host.state, control)
    cb.on_step_end(host.args, host.state, control)
    assert all_reduces == [] and tolist_calls == 0, "logged step should defer drain_step_work to log()"

    logs: dict = {}
    with patch.object(SFTTrainer, "log", lambda _self, payload, _start_time=None: logs.update(payload)):
        host.log(logs)
    cb.on_log(host.args, host.state, control, logs)

    assert len(all_reduces) == 1, f"expected 1 coalesced all_reduce across drain_step_work + log, got {all_reduces}"
    assert tolist_calls == 1, f"expected 1 host readback across drain_step_work + log, got {tolist_calls}"
    assert host.state.num_input_tokens_seen == 164
    assert cb.data_wait.step_data_wait_seconds == pytest.approx(1.5)
    assert cb._run.step_start_tokens_seen == 164


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
