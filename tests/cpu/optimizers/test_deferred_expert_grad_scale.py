#!/usr/bin/env python
"""Deferred expert gradient division (``1 / dp_size``) folded into ``grad_clipping`` and ``AdamWBF16``,
skipping the in-place ``_foreach_mul_`` pass while preserving bitwise-identical norms, moments and weights."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin


class _EPModel(nn.Module):
    def __init__(self, dtype: torch.dtype, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.dense = nn.Parameter(torch.randn(16, 8, generator=gen).to(dtype))
        self.expert_up = nn.Parameter(torch.randn(4, 16, 8, generator=gen).to(dtype))
        self.expert_down = nn.Parameter(torch.randn(4, 8, 16, generator=gen).to(dtype))


class _Trainer(GradientClippingMixin, GradientSyncMixin, NonFiniteStepGuardMixin):
    def __init__(self, model: _EPModel, optimizer, *, divisor: int = 8, max_grad_norm: float | None = 1.0):
        self.model = model
        self.optimizer = optimizer
        self.args = SimpleNamespace(max_grad_norm=max_grad_norm)
        self.state = SimpleNamespace(global_step=0)
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False, fp32_grad_reduce=False)
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_stage_group = None
        self._pp_chain_group = None
        self._ep_layers = lambda: [object()]
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            sweep_reduces_replicated_grads=False,
            expert_replica_group=None,
            stage_world_size=divisor,
            expert_tp_size=1,
            fp32_grad_reduce=False,
            dp_scope_group=None,
            dispatch_ep_group=None,
            expert_tp_group=None,
        )
        self._tr_loss = torch.tensor(0.0)
        self._tr_loss_before_step = torch.tensor(0.0)
        self._install_ep_clip()
        self._register_grad_sync_step_hooks()
        self._install_nonfinite_step_skip()

    def _top_level_model(self):
        return self.model

    def _get_sharded_expert_param_ids(self) -> set[int]:
        return {id(self.model.expert_up), id(self.model.expert_down)}

    def _get_ep_param_ids(self) -> set[int]:
        return self._get_sharded_expert_param_ids()

    def _tp_sharded_plain_param_ids(self) -> set[int]:
        return set()


def _assign_grads(model: _EPModel, dtype: torch.dtype, seed: int, *, scale: float = 3.0) -> None:
    gen = torch.Generator().manual_seed(seed)
    for param in model.parameters():
        param.grad = (torch.randn(param.shape, generator=gen) * scale).to(dtype)


def _reference_step(
    model: _EPModel, optimizer: AdamWBF16, *, divisor: int, max_grad_norm: float | None
) -> torch.Tensor:
    with torch.no_grad():
        for param in (model.expert_up, model.expert_down):
            if param.grad is not None:
                param.grad.mul_(1.0 / divisor)
        dense_norms = torch._foreach_norm([model.dense.grad], dtype=torch.float32)
        expert_norms = torch._foreach_norm([model.expert_up.grad, model.expert_down.grad], dtype=torch.float32)
        total_norm = (
            torch.linalg.vector_norm(torch.stack(dense_norms)).pow(2)
            + torch.linalg.vector_norm(torch.stack(expert_norms)).pow(2)
        ).sqrt()
        if max_grad_norm and 0 < max_grad_norm < math.inf:
            coef = torch.nan_to_num(float(max_grad_norm) / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)
            optimizer.defer_grad_scale(coef)
    optimizer.step()
    return total_norm


@pytest.fixture(autouse=True)
def _cpu_device(monkeypatch):
    monkeypatch.setattr("halo.trainers.parallelism.grad_clipping.current_device", lambda: torch.device("cpu"))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("max_grad_norm", [0.5, 0.0, None, math.inf], ids=["clipped", "zero", "none", "inf"])
def test_deferred_expert_divide_matches_in_place_bitwise(dtype, max_grad_norm):
    """Multi-step bitwise match across clipped and unclipped runs, leaving expert ``.grad`` untouched before step."""
    ref_model = _EPModel(dtype, seed=7)
    ref_opt = AdamWBF16(list(ref_model.named_parameters()), lr=1e-2)
    got_model = _EPModel(dtype, seed=7)
    got_opt = AdamWBF16(list(got_model.named_parameters()), lr=1e-2)
    trainer = _Trainer(got_model, got_opt, divisor=8, max_grad_norm=max_grad_norm)

    for step in range(3):
        trainer.state.global_step = step
        _assign_grads(ref_model, dtype, seed=100 + step)
        _assign_grads(got_model, dtype, seed=100 + step)
        raw_expert_grads = [got_model.expert_up.grad.clone(), got_model.expert_down.grad.clone()]

        ref_norm = _reference_step(ref_model, ref_opt, divisor=8, max_grad_norm=max_grad_norm)
        got_norm = trainer.accelerator.clip_grad_norm_(
            got_model.parameters(), math.inf if max_grad_norm is None else max_grad_norm
        )

        # Expert grads stayed untouched in place (no _foreach_mul_ pass).
        assert torch.equal(got_model.expert_up.grad, raw_expert_grads[0])
        assert torch.equal(got_model.expert_down.grad, raw_expert_grads[1])
        assert got_opt.has_deferred_param_grad_scale()
        assert torch.equal(got_norm, ref_norm), f"step {step}: norm mismatch {got_norm} vs {ref_norm}"

        got_opt.step()
        assert not got_opt.has_deferred_param_grad_scale(), "deferred scale must be consumed by step()"

        for (name, p_got), (_, p_ref) in zip(
            got_model.named_parameters(), ref_model.named_parameters(), strict=True
        ):
            assert torch.equal(p_got.detach(), p_ref.detach()), f"step {step} param {name} mismatch"
            assert torch.equal(got_opt.state[p_got]["exp_avg"], ref_opt.state[p_ref]["exp_avg"]), name
            assert torch.equal(got_opt.state[p_got]["exp_avg_sq"], ref_opt.state[p_ref]["exp_avg_sq"]), name

        got_opt.zero_grad()
        ref_opt.zero_grad()


def test_pre_step_hook_defers_expert_divide_when_clip_is_bypassed():
    """Calling ``optimizer.step()`` without ``clip_grad_norm_`` still defers ``1 / dp_size`` cleanly."""
    ref_model = _EPModel(torch.bfloat16, seed=11)
    ref_opt = AdamWBF16(list(ref_model.named_parameters()), lr=1e-2)
    got_model = _EPModel(torch.bfloat16, seed=11)
    got_opt = AdamWBF16(list(got_model.named_parameters()), lr=1e-2)
    _Trainer(got_model, got_opt, divisor=8, max_grad_norm=0.0)

    _assign_grads(ref_model, torch.bfloat16, seed=22)
    _assign_grads(got_model, torch.bfloat16, seed=22)
    raw_up = got_model.expert_up.grad.clone()

    _reference_step(ref_model, ref_opt, divisor=8, max_grad_norm=0.0)
    got_opt.step()

    assert torch.equal(got_model.expert_up.grad, raw_up), "hook should defer rather than scale in place"
    for p_got, p_ref in zip(got_model.parameters(), ref_model.parameters(), strict=True):
        assert torch.equal(p_got.detach(), p_ref.detach())


def test_nonfinite_expert_grad_skips_step_and_clears_deferred_scale():
    """A NaN expert gradient skips weights/moments on device and does not leak the deferred scale to the next step."""
    model = _EPModel(torch.bfloat16, seed=3)
    opt = AdamWBF16(list(model.named_parameters()), lr=1e-2)
    trainer = _Trainer(model, opt, divisor=8, max_grad_norm=1.0)

    # First apply one normal step so moments are non-zero.
    _assign_grads(model, torch.bfloat16, seed=1)
    norm = trainer.accelerator.clip_grad_norm_(model.parameters(), 1.0)
    trainer._device_skip = (1, trainer._copy_norm_to_host(norm))
    opt.step()
    opt.zero_grad()
    trainer._settle_device_verdict()

    saved_weights = [p.detach().clone() for p in model.parameters()]
    saved_moments = [(opt.state[p]["exp_avg"].clone(), opt.state[p]["exp_avg_sq"].clone()) for p in model.parameters()]

    # Second step: NaN in expert grad.
    trainer.state.global_step = 1
    _assign_grads(model, torch.bfloat16, seed=2)
    model.expert_up.grad[0, 0, 0] = float("nan")
    bad_norm = trainer.accelerator.clip_grad_norm_(model.parameters(), 1.0)
    assert math.isnan(float(bad_norm))
    assert opt.has_deferred_param_grad_scale()
    trainer._device_skip = (2, trainer._copy_norm_to_host(bad_norm))
    opt.step()
    assert not opt.has_deferred_param_grad_scale(), "skipped step must clear deferred expert scale"
    opt.zero_grad()
    trainer._settle_device_verdict()

    for p, before in zip(model.parameters(), saved_weights, strict=True):
        assert torch.equal(p.detach(), before), "NaN expert grad reached weights"
    for p, (ea, easq) in zip(model.parameters(), saved_moments, strict=True):
        assert torch.equal(opt.state[p]["exp_avg"], ea)
        assert torch.equal(opt.state[p]["exp_avg_sq"], easq)
    assert trainer._nonfinite_steps_skipped == 1


@pytest.mark.parametrize(
    ("reason", "divisor", "opt_kind"),
    [
        ("non_adamw_bf16", 8, "torch_adamw"),
        ("non_power_of_two_divisor", 3, "adamw_bf16"),
        ("missing_expert_in_optimizer", 8, "partial_adamw_bf16"),
    ],
)
def test_ineligible_configs_fall_back_to_in_place_divide(reason, divisor, opt_kind):
    model = _EPModel(torch.float32, seed=5)
    if opt_kind == "torch_adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    elif opt_kind == "partial_adamw_bf16":
        opt = AdamWBF16([("dense", model.dense), ("expert_up", model.expert_up)], lr=1e-2)
    else:
        opt = AdamWBF16(list(model.named_parameters()), lr=1e-2)
    trainer = _Trainer(model, opt, divisor=divisor, max_grad_norm=0.0)
    _assign_grads(model, torch.float32, seed=9)
    before_up = model.expert_up.grad.clone()

    trainer.accelerator.clip_grad_norm_(model.parameters(), math.inf)

    torch.testing.assert_close(model.expert_up.grad, before_up / divisor, rtol=1e-6, atol=1e-6)
    assert not getattr(opt, "has_deferred_param_grad_scale", lambda: False)(), reason


def test_direct_sweep_call_without_clip_keeps_in_place_divide():
    """Tests and tools invoking ``_run_deferred_grad_sweep()`` directly expect scaled ``.grad`` tensors."""
    model = _EPModel(torch.bfloat16, seed=13)
    opt = AdamWBF16(list(model.named_parameters()), lr=1e-2)
    trainer = _Trainer(model, opt, divisor=8, max_grad_norm=1.0)
    _assign_grads(model, torch.bfloat16, seed=14)
    before = model.expert_up.grad.clone()

    trainer._run_deferred_grad_sweep()

    assert torch.equal(model.expert_up.grad, before * 0.125)
    assert not opt.has_deferred_param_grad_scale()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
