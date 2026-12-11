#!/usr/bin/env python
"""Host-overhead fast paths: unwrapped composite LCE backbone lookup, redundant ``model.train()`` walk skipping, and
cached optimizer parameter-id checks for deferred gradient scaling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.distributed.fsdp import _cast_value_if_needed
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import (
    _cached_cache_name,
    _composite_hidden_state_backbone,
    _resolve_cache_name_for_func,
)
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, optimizer_param_ids
from halo.trainers.parallelism.grad_sync import _expert_scale_deferring_optimizer


class _CompositeWithBaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(4, 4)])

    @property
    def base_model(self):
        return self.model


class _CompositeWithLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([nn.Linear(4, 4)])

    @property
    def base_model(self):
        return self


def test_composite_hidden_state_backbone_fast_path_skips_parallel_unwrap():
    comp = _CompositeWithBaseModel()
    with patch.object(
        cross_entropy,
        "hidden_state_backbone",
        side_effect=AssertionError("fast path must not call hidden_state_backbone on unwrapped composite"),
    ):
        assert _composite_hidden_state_backbone(comp) is comp.model

    lm_comp = _CompositeWithLanguageModel()
    with patch.object(
        cross_entropy,
        "hidden_state_backbone",
        side_effect=AssertionError("fast path must not call hidden_state_backbone on language_model composite"),
    ):
        assert _composite_hidden_state_backbone(lm_comp) is lm_comp.language_model


def test_composite_hidden_state_backbone_falls_back_for_wrapped_models():
    inner = _CompositeWithBaseModel()
    wrapper = nn.Module()
    wrapper._orig_mod = inner
    calls: list[nn.Module] = []

    with patch.object(cross_entropy, "hidden_state_backbone", side_effect=lambda m: calls.append(m) or inner.model):
        assert _composite_hidden_state_backbone(wrapper) is inner.model
    assert calls == [wrapper]


def test_cached_cache_name_avoids_repeated_signature_inspection():
    class _Backbone(nn.Module):
        def forward(self, input_ids, past_key_values=None):
            return input_ids

    _resolve_cache_name_for_func.cache_clear()
    a, b = _Backbone(), _Backbone()
    with patch.object(cross_entropy, "resolve_cache_name", wraps=cross_entropy.resolve_cache_name) as spy:
        assert _cached_cache_name(a.forward) == "past_key_values"
        assert _cached_cache_name(a.forward) == "past_key_values"
        assert _cached_cache_name(b.forward) == "past_key_values"
        assert spy.call_count == 1
    _resolve_cache_name_for_func.cache_clear()


def test_skip_redundant_model_train_and_invalidate_on_eval_or_prediction():
    class _CountingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = nn.Linear(4, 4)
            self.train_calls = 0

        def train(self, mode: bool = True):
            self.train_calls += 1
            return super().train(mode)

    class _BaseTrainer:
        def training_step(self, model, inputs, num_items_in_batch=None):
            model.train()
            return torch.tensor(1.0)

        def prediction_step(self, model, inputs, prediction_loss_only=True, ignore_keys=None):
            model.eval()
            return None, None, None

    class _TestTrainer(DistributedTrainerMixin, _BaseTrainer):
        pass

    trainer = object.__new__(_TestTrainer)
    trainer._pp_runner = None
    trainer._attention_work_bound = True
    trainer._attention_layout = None
    trainer._memory_margin_checked = True
    trainer._window_modules = []
    trainer._window_end_armed = True
    trainer._train_mode_verified_model = None
    trainer.accelerator = SimpleNamespace(sync_gradients=False)

    model = _CountingModel()
    model.train()
    model.train_calls = 0

    # Step 1 verifies train mode via real model.train(); step 2 skips the redundant recursive walk.
    trainer.training_step(model, {})
    assert model.train_calls == 1
    assert "train" not in vars(model)

    trainer.training_step(model, {})
    assert model.train_calls == 1, "redundant model.train() walk should be skipped once verified"
    assert "train" not in vars(model)

    # Eval invalidates verification; the next training_step walks the tree again.
    trainer.prediction_step(model, {})
    assert not model.training
    trainer.training_step(model, {})
    assert model.training and model.train_calls == 3  # +1 for eval->train(False), +1 for train(True)

    # Subsequent step skips again.
    trainer.training_step(model, {})
    assert model.train_calls == 3


def test_optimizer_param_ids_cache_invalidates_on_group_mutation():
    p1 = nn.Parameter(torch.zeros(2))
    p2 = nn.Parameter(torch.zeros(2))
    p3 = nn.Parameter(torch.zeros(2))

    class _FakeOpt:
        def __init__(self, params):
            self.param_groups = [{"params": list(params)}]

        def defer_grad_scale(self, scale):
            pass

        def defer_param_grad_scale(self, ids, scale):
            pass

    host = object.__new__(GradientClippingMixin)
    host.optimizer = _FakeOpt([p1, p2])

    ids1 = optimizer_param_ids(host, host.optimizer)
    ids2 = optimizer_param_ids(host, host.optimizer)
    assert ids1 is ids2 and ids1 == frozenset({id(p1), id(p2)})

    # Fast path matches without requiring grads to be populated.
    assert host._grad_scale_deferring_optimizer([p1, p2]) is host.optimizer
    assert _expert_scale_deferring_optimizer(host, expert_ids={id(p2)}) is host.optimizer

    # Mutating param_groups in place invalidates the cache.
    host.optimizer.param_groups[0]["params"].append(p3)
    ids3 = optimizer_param_ids(host, host.optimizer)
    assert ids3 == frozenset({id(p1), id(p2), id(p3)})

    # Subset check falls back to grad-presence equality when params != opt_ids.
    p1.grad = torch.ones(2)
    p2.grad = torch.ones(2)
    p3.grad = None
    assert host._grad_scale_deferring_optimizer([p1, p2]) is host.optimizer
    p3.grad = torch.ones(2)
    assert host._grad_scale_deferring_optimizer([p1, p2]) is None


def test_fast_zero_grad_consumes_one_shot_validated_clip_params():
    class _BaseTrainer:
        def training_step(self, model, inputs, num_items_in_batch=None):
            return torch.tensor(1.0)

    class _TestTrainer(DistributedTrainerMixin, _BaseTrainer):
        pass

    trainer = object.__new__(_TestTrainer)
    trainer._pp_runner = None
    trainer._attention_work_bound = True
    trainer._attention_layout = None
    trainer._memory_margin_checked = True
    trainer._window_modules = []
    trainer._window_end_armed = True
    trainer._train_mode_verified_model = None
    trainer._fast_zero_grad_model = None
    trainer.args = SimpleNamespace(max_grad_norm=1.0, fp16=False)
    trainer.state = SimpleNamespace(global_step=3)
    trainer.accelerator = SimpleNamespace(
        sync_gradients=False,
        clip_grad_norm_=lambda params, max_norm, norm_type=2: torch.tensor(1.0),
    )

    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    trainer.training_step(model, {})

    for p in model.parameters():
        p.grad = torch.ones_like(p)
    trainer._clip_grad_norm(model)

    with patch.object(nn.Module, "named_modules", side_effect=AssertionError("zero_grad walked named_modules")):
        model.zero_grad()
    assert all(p.grad is None for p in model.parameters())

    # Second call without a fresh _clip_grad_norm token falls back to stock nn.Module.zero_grad.
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())


def test_cast_value_if_needed_avoids_allocations_and_preserves_custom_objects():
    class _OpaqueMask:
        pass

    mask = _OpaqueMask()
    bf16_t = torch.zeros(2, 4, dtype=torch.bfloat16)
    int_t = torch.arange(4, dtype=torch.long)
    args = (bf16_t,)
    kwargs = {"attention_mask": mask, "position_ids": int_t, "position_embeddings": (bf16_t, bf16_t)}

    # Already-bf16 / non-floating / opaque containers return exact original objects.
    assert _cast_value_if_needed(torch.bfloat16, args) is args
    assert _cast_value_if_needed(torch.bfloat16, kwargs) is kwargs

    # Floating fp32 tensor inside nested tuple/dict is cast to target dtype without mutating input.
    fp32_t = torch.ones(2, 4, dtype=torch.float32)
    mixed_kwargs = {"attention_mask": mask, "position_embeddings": (fp32_t, bf16_t)}
    casted = _cast_value_if_needed(torch.bfloat16, mixed_kwargs)
    assert casted is not mixed_kwargs
    assert casted["attention_mask"] is mask
    assert casted["position_embeddings"][0].dtype is torch.bfloat16
    assert casted["position_embeddings"][1] is bf16_t
    assert mixed_kwargs["position_embeddings"][0].dtype is torch.float32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
