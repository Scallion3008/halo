#!/usr/bin/env python
"""The per-step parameter walks the trainer memoizes (the top-level unwrap, the deferred sweep's classification, the
clip's parameter list) are redone exactly when their answer could change: another model object, a parameter or
submodule slot that changed anywhere in the tree, or a parameter that flipped ``requires_grad``."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers import distributed_trainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from halo.trainers.parallelism.parameter_memos import ParameterMemoMixin


def _model() -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))


def test_a_memo_is_rebuilt_only_for_another_model_or_a_flipped_requires_grad():
    me, model, builds = ParameterMemoMixin(), _model(), []

    def build():
        builds.append(1)
        return len(builds)

    assert me._memoized_over_parameters("walk", model, build) == 1
    assert me._memoized_over_parameters("walk", model, build) == 1
    model[0].weight.requires_grad_(False)
    assert me._memoized_over_parameters("walk", model, build) == 2
    model[0].weight.requires_grad_(True)
    assert me._memoized_over_parameters("walk", model, build) == 3
    assert me._memoized_over_parameters("walk", _model(), build) == 4
    assert me._memoized_over_parameters("other", model, build) == 5


def test_a_memo_is_rebuilt_when_a_module_slot_takes_another_parameter_object():
    """As FSDP2 does when it registers a gathered group's unsharded parameters in place of the shards."""
    me, model, builds = ParameterMemoMixin(), _model(), []
    me._memoized_over_parameters("walk", model, lambda: builds.append(1))
    model[1].weight = torch.nn.Parameter(model[1].weight.detach().clone())
    me._memoized_over_parameters("walk", model, lambda: builds.append(1))
    assert len(builds) == 2
    me._memoized_over_parameters("walk", model, lambda: builds.append(1))
    assert len(builds) == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda model: model.__setitem__(1, torch.nn.Linear(2, 2)),
        lambda model: model.append(torch.nn.Linear(2, 2)),
        lambda model: model[0].register_parameter("scale", torch.nn.Parameter(torch.ones(2))),
        lambda model: model[0].register_parameter("bias", None),
    ],
    ids=["submodule swapped", "submodule added", "parameter added", "parameter removed"],
)
def test_a_memo_is_rebuilt_when_the_tree_changes_shape(change):
    me, model, builds = ParameterMemoMixin(), _model(), []
    me._memoized_over_parameters("walk", model, lambda: builds.append(1))
    change(model)
    me._memoized_over_parameters("walk", model, lambda: builds.append(1))
    me._memoized_over_parameters("walk", model, lambda: builds.append(1))
    assert len(builds) == 2


def test_the_top_level_model_is_unwrapped_once_per_model_object(monkeypatch):
    unwrapped = []
    monkeypatch.setattr(
        distributed_trainer, "unwrap_framework_wrappers", lambda model: unwrapped.append(model) or model
    )
    me = object.__new__(DistributedTrainerMixin)
    me.model = _model()
    assert me._top_level_model() is me._top_level_model() is me.model
    me.model = _model()
    assert me._top_level_model() is me.model
    assert len(unwrapped) == 2


def test_the_deferred_sweep_classifies_once_per_trainable_set(monkeypatch):
    model, classified = _model(), []
    monkeypatch.setattr(
        GradientSyncMixin, "_deferred_param_classes", lambda self, ep_cfg: classified.append(ep_cfg) or ([], [], [])
    )
    me = object.__new__(GradientSyncMixin)
    me._top_level_model = lambda: model
    me._classify_deferred_params("ep")
    me._classify_deferred_params("ep")
    assert classified == ["ep"]
    model[1].bias.requires_grad_(False)
    me._classify_deferred_params("ep")
    assert classified == ["ep", "ep"]


@pytest.fixture
def clip_trainer():
    me = object.__new__(GradientClippingMixin)
    me.model = _model()
    me.args = SimpleNamespace(max_grad_norm=1.0, fp16=False)
    me.clipped = []
    me.accelerator = SimpleNamespace(
        clip_grad_norm_=lambda params, max_norm, norm_type=2: me.clipped.append((params, max_norm))
        or torch.tensor(1.0)
    )
    return me


def test_the_clip_takes_one_parameter_list_per_parameter_set(clip_trainer):
    """Every parameter, frozen ones too, as transformers passes them: accelerate's FSDP1 clip matches the list against
    the model's ``parameters()``."""
    me = clip_trainer
    me.model[0].bias.requires_grad_(False)
    me._clip_grad_norm(me.model)
    me._clip_grad_norm(me.model)
    (first, max_norm), (second, _) = me.clipped
    assert first is second and first == list(me.model.parameters()) and max_norm == 1.0
    me.model[1].weight = torch.nn.Parameter(torch.ones(2, 2))
    me._clip_grad_norm(me.model)
    assert me.clipped[2][0] == list(me.model.parameters()) and me.clipped[2][0][2] is not first[2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
