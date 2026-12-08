#!/usr/bin/env python
"""Coalesced host syncs and collectives: stacked FSDP+EP grad-norm all-reduce, settled grad-norm handoff to HF
Trainer, single-readback ``drain_step_work``, and fused SFT loss-metric + token-count flush."""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from trl import SFTTrainer

from halo.callbacks import efficiency as efficiency_mod
from halo.callbacks.efficiency import EfficiencyCallback
from halo.callbacks.moe_metrics import MoELoadMetricsBase, _compute_moe_load_metrics_tensor
from halo.diagnostics import phase_timers
from halo.models.attention.layout import AttentionLayout, LayerAttention
from halo.optimizers.step_skip import DeviceStepSkipMixin
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.dataloaders import UNPADDED_ATTENTION_MASK_KEY, _UnpaddedMaskTagger
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.metrics import token_metrics, world_metrics
from halo.trainers.metrics.token_metrics import TokenMetricsMixin
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from scripts.benchmarks.reference.recording import batch_digest, layout_digest
from tests.common.parallelism import make_parallelism_config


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


def test_sft_maybe_log_coalesces_tr_loss_into_world_metrics_collective(monkeypatch):
    """``_maybe_log_save_evaluate`` reduces ``tr_loss``, loss metrics and token counts in one all-reduce and one
    host readback, bypassing HF's separate ``nested_gather(tr_loss)`` collective."""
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
    monkeypatch.setattr("halo.trainers.sft.get_global_world_size", lambda: 2)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)
    monkeypatch.setattr(
        "transformers.trainer.nested_gather",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("nested_gather should not run when coalesced")),
    )

    logged: list[dict] = []

    host = object.__new__(DistributedSFTTrainer)
    host._pp_runner = None
    host._ep_config = None
    host._ep_layers = lambda: []
    host.model = SimpleNamespace(training=True)
    host.state = SimpleNamespace(global_step=2, num_input_tokens_seen=0, total_flos=0.0)
    host.control = SimpleNamespace(should_log=True, should_evaluate=False, should_save=False)
    host._globalstep_last_logged = 1
    host._total_loss_scalar = 0.0
    host.current_flos = 50.0
    host._unsummed_input_tokens = torch.tensor(16)
    host._local_unmasked_token_accum = torch.tensor(8)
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
    host._loss_metrics["train"]._layouts[None] = (("attended_tokens", "sum"), ("mean_token_accuracy", "fraction"))
    host._loss_metrics["train"].fraction("mean_token_accuracy", torch.tensor(6), torch.tensor(8))
    host._loss_metrics["train"].sum("attended_tokens", torch.tensor(16))

    tr_loss = torch.tensor(1.5, dtype=torch.float32)
    with patch.object(SFTTrainer, "log", lambda _self, logs, _start_time=None: logged.append(dict(logs))):
        host._maybe_log_save_evaluate(tr_loss, 2.5, host.model, None, 0.1, None, 0.0, learning_rate=1e-5)

    assert len(all_reduces) == 1, f"expected 1 coalesced all_reduce, got {all_reduces}"
    assert tolist_calls == 1, f"expected 1 host readback, got {tolist_calls}"
    # fake_all_reduce multiplies by 2 (sum over 2 ranks), divided by world_size=2 -> 1.5.
    assert logged[0]["loss"] == pytest.approx(1.5)
    assert logged[0]["grad_norm"] == pytest.approx(2.5)
    assert logged[0]["learning_rate"] == pytest.approx(1e-5)
    assert float(tr_loss) == 0.0
    assert host._total_loss_scalar == pytest.approx(1.5)
    assert host._globalstep_last_logged == 2
    assert host._metrics["train"]["mean_token_accuracy"] == [pytest.approx(0.75)]
    assert host.state.num_input_tokens_seen == 32


def test_training_step_skips_redundant_model_train_walk_and_resets_after_eval():
    """Full ``model.train()`` runs on step 1, skips the recursive walk while already training, and re-runs after eval."""
    train_calls: list[bool] = []

    class _TrackedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(2, 2)

        def train(self, mode: bool = True):
            train_calls.append(mode)
            return super().train(mode)

    class _Base:
        def training_step(self, model, inputs, num_items_in_batch=None):
            model.train()
            return torch.tensor(0.0)

        def prediction_step(self, model, inputs, prediction_loss_only=True, ignore_keys=None):
            model.eval()
            return (None, None, None)

    class _Host(DistributedTrainerMixin, _Base):
        pass

    host = object.__new__(_Host)
    host._pp_runner = None
    host._attention_work_bound = True
    host._attention_layout = None
    host._memory_margin_checked = True
    host._window_modules = []
    host._window_end_armed = True
    host._train_mode_verified_model = None
    host._fsdp2_groups_of = (None, [])
    host.accelerator = SimpleNamespace(sync_gradients=False)
    model = _TrackedModel()

    host.training_step(model, {})
    assert train_calls == [True]
    assert "train" not in vars(model), "temporary fast-train hook must be removed after training_step"

    host.training_step(model, {})
    assert train_calls == [True], "second step while already in training mode must skip model.train() walk"

    host.prediction_step(model, {})
    assert train_calls == [True, False]

    host.training_step(model, {})
    assert train_calls == [True, False, True], "eval must re-arm full model.train() on the next training step"


def test_world_metrics_single_row_fold_preserves_signed_zero_and_specials():
    """The ``depth == 1`` fast path matches Python's ``sum``/``min``/``max`` bit for bit, including ``-0.0``."""
    records = {
        "neg_zero_sum": ("sum", [(torch.tensor(-0.0, dtype=torch.float64),)]),
        "neg_zero_max": ("max", [(torch.tensor(-0.0, dtype=torch.float64),)]),
        "nan_sum": ("sum", [(torch.tensor(math.nan, dtype=torch.float64),)]),
        "inf_sum": ("sum", [(torch.tensor(math.inf, dtype=torch.float64),)]),
    }
    fold = world_metrics._RankFold(records)
    s_zero = float(fold._folded[("neg_zero_sum", 0)])
    m_zero = float(fold._folded[("neg_zero_max", 0)])
    assert s_zero == 0.0 and math.copysign(1.0, s_zero) == 1.0
    assert m_zero == 0.0 and math.copysign(1.0, m_zero) == -1.0
    assert math.isnan(float(fold._folded[("nan_sum", 0)]))
    assert math.isinf(float(fold._folded[("inf_sum", 0)]))


def test_sft_logged_step_coalesces_efficiency_and_moe_stats_into_one_collective(monkeypatch):
    """On a logged SFT step, ``EfficiencyCallback.on_step_end`` defers its drain and ``MoELoadMetricsBase`` defers
    its 6-scalar DtoH so ``_maybe_log_save_evaluate`` performs exactly one all-reduce and one host readback."""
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

    clock = iter((0.0, 0.25))
    monkeypatch.setattr(phase_timers, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(efficiency_mod, "read_cuda_memory", lambda: None)
    monkeypatch.setattr(world_metrics, "is_multi_rank_run", lambda: True)
    monkeypatch.setattr(world_metrics, "collective_device", lambda _group=None: torch.device("cpu"))
    monkeypatch.setattr(world_metrics.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr("halo.trainers.sft.get_global_world_size", lambda: 2)
    monkeypatch.setattr("halo.callbacks.efficiency.get_global_world_size", lambda: 2)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)

    parallelism = make_parallelism_config(world_size=2, gpus_per_node=2)
    eff_cb = EfficiencyCallback(parallelism, n_warmup_steps=0)
    eff_cb.training_args = SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=1)
    moe_cb = MoELoadMetricsBase()

    host = object.__new__(DistributedSFTTrainer)
    host._pp_runner = None
    host._ep_config = None
    host._ep_layers = lambda: []
    host.args = SimpleNamespace(include_num_input_tokens_seen="all")
    host.model = SimpleNamespace(training=True)
    host.state = SimpleNamespace(global_step=1, num_input_tokens_seen=0, total_flos=0.0)
    host.control = SimpleNamespace(should_log=True, should_evaluate=False, should_save=False)
    host.callback_handler = SimpleNamespace(callbacks=[eff_cb, moe_cb])
    host._globalstep_last_logged = 0
    host._total_loss_scalar = 0.0
    host.current_flos = 50.0
    host._unsummed_input_tokens = 16
    host._data_wait_seconds = 0.1
    host._local_attention_flops_cpu = 0.0
    host._local_attention_docs_cpu = 0
    host._local_attention_work_accum = None
    host._local_unmasked_token_accum = torch.tensor(8)
    host._total_train_tokens = 0
    host._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    host._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    host.parallelism_config = parallelism
    eff_cb.bind_attention_work_source(host)

    host._loss_metrics["train"]._layouts[None] = (("attended_tokens", "sum"), ("mean_token_accuracy", "fraction"))
    host._loss_metrics["train"].fraction("mean_token_accuracy", torch.tensor(6), torch.tensor(8))
    host._loss_metrics["train"].sum("attended_tokens", torch.tensor(16))

    counts = torch.tensor([[10.0, 20.0, 0.0, 10.0], [5.0, 5.0, 5.0, 5.0]])
    expected_moe_stats, expected_layers = _compute_moe_load_metrics_tensor(counts)
    expected_moe_list = real_tolist(expected_moe_stats)
    moe_cb._queue_load_metrics(counts)

    eff_cb.on_step_begin(host.args, SimpleNamespace(global_step=0, num_input_tokens_seen=0), host.control)
    eff_cb.on_step_end(host.args, host.state, host.control)
    assert all_reduces == [], "EfficiencyCallback.on_step_end must defer collective on logged SFT steps"
    assert tolist_calls == 0, "EfficiencyCallback.on_step_end must not sync host on logged SFT steps"
    assert eff_cb.has_deferred_step

    logged: list[dict] = []

    def fake_trl_log(_self, logs, _start_time=None):
        eff_cb.on_log(host.args, host.state, host.control, logs=logs)
        moe_cb.on_log(host.args, host.state, host.control, logs=logs)
        logged.append(dict(logs))

    tr_loss = torch.tensor(1.5, dtype=torch.float32)
    with patch.object(SFTTrainer, "log", fake_trl_log):
        host._maybe_log_save_evaluate(tr_loss, 2.5, host.model, None, 0.1, None, 0.0, learning_rate=1e-5)

    assert len(all_reduces) == 1, f"expected 1 coalesced all_reduce across step end + log, got {all_reduces}"
    assert tolist_calls == 1, f"expected 1 coalesced host readback across step end + log, got {tolist_calls}"
    assert not eff_cb.has_deferred_step
    assert logged[0]["loss"] == pytest.approx(1.5)
    assert logged[0]["step_time_seconds"] == pytest.approx(0.25)
    assert logged[0]["step_data_wait_seconds"] == pytest.approx(0.1)
    assert logged[0]["moe/num_layers"] == expected_layers
    assert logged[0]["moe/load_max"] == pytest.approx(expected_moe_list[0])
    assert logged[0]["moe/load_min"] == pytest.approx(expected_moe_list[1])
    assert logged[0]["moe/load_cv"] == pytest.approx(expected_moe_list[2])
    assert logged[0]["moe/dead_frac"] == pytest.approx(expected_moe_list[3])
    assert host.state.num_input_tokens_seen == 32


def _identity_collator(features):
    return dict(features[0])


def test_unpadded_mask_tagger_guards_pickling_and_recording_digests():
    """``_UnpaddedMaskTagger`` tags only CPU all-ones 2D masks without packing/multimodal keys, survives
    pickling for DataLoader workers, and leaves ``recording.py`` batch/layout digests identical."""
    tagger = pickle.loads(pickle.dumps(_UnpaddedMaskTagger(_identity_collator)))

    unpadded = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "labels": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
    }
    tagged = tagger([unpadded])
    assert tagged.get(UNPADDED_ATTENTION_MASK_KEY) is True
    assert batch_digest(tagged) == batch_digest(unpadded)
    assert layout_digest(tagged) == layout_digest(unpadded)

    padded = {**unpadded, "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])}
    assert UNPADDED_ATTENTION_MASK_KEY not in tagger([padded])

    non_one = {**unpadded, "attention_mask": torch.tensor([[1, 2, 1, 1], [1, 1, 1, 1]])}
    assert UNPADDED_ATTENTION_MASK_KEY not in tagger([non_one])

    packed = {**unpadded, "position_ids": torch.tensor([[0, 1, 0, 1], [0, 1, 2, 3]])}
    assert UNPADDED_ATTENTION_MASK_KEY not in tagger([packed])

    multimodal = {**unpadded, "pixel_values": torch.zeros(1, 3, 4, 4)}
    assert UNPADDED_ATTENTION_MASK_KEY not in tagger([multimodal])


def test_unpadded_uniform_attention_flops_skips_tensor_ops():
    """Unpadded uniform rows accumulate attention FLOPs on host with exact parity to ``flops_for_documents``."""
    layout = AttentionLayout((LayerAttention("full", 1024.0), LayerAttention("window", 512.0, keys=128)))

    class _Host(TokenMetricsMixin):
        def __init__(self):
            self._attention_work_bound = True
            self._attention_layout = layout
            self.args = SimpleNamespace(include_num_input_tokens_seen="no")

        def _extract_document_lengths(self, _inputs):
            raise AssertionError("uniform unpadded path must not run tensor _extract_document_lengths")

    host = _Host()
    host._accumulate_attention_flops({"input_ids": torch.zeros(3, 256, dtype=torch.long)})
    host._accumulate_attention_flops({"input_ids": torch.zeros(2, 256, dtype=torch.long)})
    flops, docs, _ = host.drain_step_work()
    expected = float(layout.flops_for_documents(torch.full((5,), 256, dtype=torch.float64)))
    assert docs == 5
    assert flops == pytest.approx(expected, rel=1e-12)
    assert host.drain_step_work() == (0.0, 0, 0.0)


@pytest.mark.parametrize("exclude_last_slot", [False, True])
def test_compute_moe_load_metrics_tensor_matches_reference(exclude_last_slot: bool):
    """Optimized ``_compute_moe_load_metrics_tensor`` matches elementwise reference on skewed, zero, and 1-layer inputs."""
    for counts in (
        torch.tensor([[10.0, 0.0, 30.0, 5.0], [0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0]]),
        torch.tensor([[7.0, 1.0, 0.0, 2.0]]),
    ):
        stats, n_layers = _compute_moe_load_metrics_tensor(counts, exclude_last_slot=exclude_last_slot)
        c = counts[:, :-1] if exclude_last_slot else counts
        c = c.float()
        frac = c / c.sum(dim=-1, keepdim=True).clamp(min=1.0)
        unif = 1.0 / frac.shape[-1]
        lmax = frac.max(dim=-1).values / unif
        lmin = frac.min(dim=-1).values / unif
        lcv = frac.std(dim=-1, unbiased=False) / frac.mean(dim=-1).clamp(min=1e-9)
        ldead = (c == 0).float().mean(dim=-1)
        ref = torch.stack((lmax.mean(), lmin.mean(), lcv.mean(), ldead.mean(), lmax[0], lmax[-1]))
        assert n_layers == float(counts.shape[0])
        torch.testing.assert_close(stats, ref, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
