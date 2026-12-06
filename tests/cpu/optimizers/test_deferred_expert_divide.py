#!/usr/bin/env python
"""Fused single-group EP expert_divisor deferral into AdamWBF16: matches eager ``grad.div_(expert_divisor)``
in global norm, clipped/unclipped steps, non-AdamW fallbacks, and fused multi-tensor launch grouping."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16, _tensors_per_launch
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin


class _Model(nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.dense = nn.Parameter(torch.randn(16, 8).to(dtype))
        self.expert = nn.Parameter(torch.randn(2, 16, 8).to(dtype))


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


class _Host(GradientClippingMixin, GradientSyncMixin):
    def __init__(self, model: nn.Module, optimizer, *, expert_divisor: int = 2, max_grad_norm: float = 0.5):
        self.model = model
        self.optimizer = optimizer
        self.args = SimpleNamespace(max_grad_norm=max_grad_norm)
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self.state = SimpleNamespace(global_step=0)
        self._ep_config = SimpleNamespace(
            sweep_reduces_across_replicas=False,
            runs_post_backward_sweep=True,
            expert_replica_group=None,
            stage_world_size=expert_divisor,
            expert_tp_size=1,
            expert_tp_group=None,
            dispatch_ep_group=None,
            fp32_grad_reduce=False,
        )
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_stage_group = None
        self._pp_chain_group = None
        self._ep_layers = lambda: [model.expert]
        self._install_ep_clip()
        self._register_grad_sync_step_hooks()

    def _top_level_model(self):
        return self.model

    def _get_sharded_expert_param_ids(self):
        return {id(self.model.expert)}

    def _get_ep_param_ids(self):
        return {id(self.model.expert)}

    def _tp_sharded_plain_param_ids(self):
        return set()


def _clone_pair(dtype: torch.dtype, seed: int = 7) -> tuple[_Model, _Model]:
    torch.manual_seed(seed)
    a = _Model(dtype)
    b = _Model(dtype)
    b.load_state_dict(a.state_dict())
    return a, b


def _fill_grads(a: _Model, b: _Model, dtype: torch.dtype, seed: int = 13) -> None:
    gen = torch.Generator().manual_seed(seed)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        g = (torch.randn(pa.shape, generator=gen) * 4.0).to(dtype)
        pa.grad = g.clone()
        pb.grad = g.clone()


def _named(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return list(model.named_parameters())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("max_grad_norm", [0.5, 0.0], ids=["clipped", "unclipped"])
@pytest.mark.parametrize("divisor", [2, 8], ids=["ep2", "ep8"])
def test_deferred_expert_divide_matches_eager_div_bit_for_bit(dtype, max_grad_norm, divisor):
    fused_model, ref_model = _clone_pair(dtype)
    fused_opt = AdamWBF16(_named(fused_model), lr=1e-2, use_triton=False)
    ref_opt = AdamWBF16(_named(ref_model), lr=1e-2, use_triton=False)
    fused_host = _Host(fused_model, fused_opt, expert_divisor=divisor, max_grad_norm=max_grad_norm)
    ref_host = _Host(ref_model, ref_opt, expert_divisor=divisor, max_grad_norm=max_grad_norm)
    ref_host._ep_config.runs_post_backward_sweep = False

    for step in range(3):
        fused_host.state.global_step = step
        ref_host.state.global_step = step
        _fill_grads(fused_model, ref_model, dtype, seed=100 + step)
        expert_grad_before = fused_model.expert.grad.clone()

        # Reference: eager div_ then normal clip+step (sweep disabled on ref so div_ is not deferred).
        ref_model.expert.grad.div_(divisor)
        ref_norm = ref_host.accelerator.clip_grad_norm_(ref_model.parameters(), max_grad_norm)
        ref_opt.step()

        # Fused path: clip_grad_norm_ defers expert divisor into AdamWBF16 without touching expert.grad.
        fused_norm = fused_host.accelerator.clip_grad_norm_(fused_model.parameters(), max_grad_norm)
        assert torch.equal(fused_model.expert.grad, expert_grad_before), "expert grad must not be mutated in place"
        assert torch.equal(fused_norm, ref_norm), f"step {step}: global norm diverged ({fused_norm} vs {ref_norm})"
        fused_opt.step()

        for (name, pf), (_, pr) in zip(fused_model.named_parameters(), ref_model.named_parameters(), strict=True):
            assert torch.equal(pf.detach(), pr.detach()), f"step {step} {name}: weight mismatch"
            assert torch.equal(fused_opt.state[pf]["exp_avg"], ref_opt.state[pr]["exp_avg"]), (
                f"step {step} {name}: exp_avg mismatch"
            )
            assert torch.equal(fused_opt.state[pf]["exp_avg_sq"], ref_opt.state[pr]["exp_avg_sq"]), (
                f"step {step} {name}: exp_avg_sq mismatch"
            )


def test_step_pre_hook_without_clip_still_applies_deferred_expert_divide():
    """Calling optimizer.step() directly (bypassing clip_grad_norm_) still divides expert grads once."""
    fused_model, ref_model = _clone_pair(torch.bfloat16)
    fused_opt = AdamWBF16(_named(fused_model), lr=1e-2, use_triton=False)
    ref_opt = AdamWBF16(_named(ref_model), lr=1e-2, use_triton=False)
    _Host(fused_model, fused_opt, expert_divisor=4, max_grad_norm=0.0)

    _fill_grads(fused_model, ref_model, torch.bfloat16)
    expert_grad_before = fused_model.expert.grad.clone()
    ref_model.expert.grad.div_(4)

    fused_opt.step()
    ref_opt.step()

    assert torch.equal(fused_model.expert.grad, expert_grad_before)
    for pf, pr in zip(fused_model.parameters(), ref_model.parameters(), strict=True):
        assert torch.equal(pf.detach(), pr.detach())
        assert torch.equal(fused_opt.state[pf]["exp_avg"], ref_opt.state[pr]["exp_avg"])


def test_non_adamw_optimizer_and_direct_sweep_fall_back_to_eager_div():
    model, _ = _clone_pair(torch.float32)
    sgd = torch.optim.SGD(model.parameters(), lr=1e-2)
    host = _Host(model, sgd, expert_divisor=2, max_grad_norm=0.0)
    model.dense.grad = torch.full_like(model.dense, 4.0)
    model.expert.grad = torch.full_like(model.expert, 8.0)

    host.accelerator.clip_grad_norm_(model.parameters(), 0.0)
    assert torch.equal(model.expert.grad, torch.full_like(model.expert, 4.0))

    # Direct _run_deferred_grad_sweep() outside clip/hook also divides eagerly even with AdamWBF16.
    model2, _ = _clone_pair(torch.bfloat16)
    opt2 = AdamWBF16(_named(model2), lr=1e-2, use_triton=False)
    host2 = _Host(model2, opt2, expert_divisor=2, max_grad_norm=1.0)
    model2.expert.grad = torch.full_like(model2.expert, 8.0)
    host2._run_deferred_grad_sweep()
    assert torch.equal(model2.expert.grad, torch.full_like(model2.expert, 4.0))
    assert opt2._param_grad_scales == []


def test_zero_grad_drops_pending_param_grad_scales():
    model, _ = _clone_pair(torch.bfloat16)
    opt = AdamWBF16(_named(model), lr=1e-2, use_triton=False)
    opt.defer_param_grad_scale({id(model.expert)}, 0.5)
    assert len(opt._param_grad_scales) == 1
    opt.zero_grad()
    assert opt._param_grad_scales == []


def test_fused_launch_separates_subset_scale_bucket_with_composed_scale(monkeypatch):
    """Expert params launch in their own fused batch with ``clip_coef * (1 / divisor)`` while dense keeps ``clip_coef``."""
    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    launches: list[tuple[list[int], torch.Tensor | None]] = []
    monkeypatch.setattr(
        adamw_bf16,
        "_launch_fused",
        lambda updates, _idx, _hp, _np, scale, _skip, _ts: launches.append(
            ([id(u.param) for u in updates], scale.clone() if scale is not None else None)
        ),
    )

    try:
        dense = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
        expert = _CudaParameter(torch.zeros(32, dtype=torch.bfloat16))
        dense.grad = torch.ones_like(dense)
        expert.grad = torch.ones_like(expert)
        opt = AdamWBF16([("dense", dense), ("expert", expert)], lr=1e-2)

        opt.defer_grad_scale(torch.tensor(0.4))
        opt.defer_param_grad_scale({id(expert)}, 0.5)
        opt.step()

        assert len(launches) == 2
        by_ids = {tuple(ids): scale for ids, scale in launches}
        assert torch.allclose(by_ids[(id(dense),)], torch.tensor(0.4))
        assert torch.allclose(by_ids[(id(expert),)], torch.tensor(0.2))

        # Unclipped: dense gets None (HAS_GRAD_SCALE=False), expert gets cached 0.5 scalar.
        launches.clear()
        opt.defer_param_grad_scale({id(expert)}, 0.5)
        opt.step()
        by_ids = {tuple(ids): scale for ids, scale in launches}
        assert by_ids[(id(dense),)] is None
        assert torch.equal(by_ids[(id(expert),)], torch.tensor(0.5))
    finally:
        _tensors_per_launch.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
