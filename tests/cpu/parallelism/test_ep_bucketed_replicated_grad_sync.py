#!/usr/bin/env python
"""Bucketed post-backward replicated EP grad sync: detaches per-parameter router hooks under a trainer, matches
per-parameter ``router_grad_hook`` numerically on Nemotron-H with fewer collectives, and leaves standalone layers and
non-EP plain parameters untouched."""

from __future__ import annotations

import datetime
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.state import GradientState

import halo.distributed.expert_parallel.moe_layer.layer as layer_module
from halo.distributed.expert_parallel.config import EPConfig, bucket_replicated_grads_enabled
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.env import env_pinned
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.grad_sync import _divide_grads_in_place
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

PG_TIMEOUT = datetime.timedelta(seconds=90)
WORLD = 2
SEED = 0
GRAD_ACCUM = 2
NO_CLIP = 1e9


class _Trainer(DistributedTrainerMixin):
    def __init__(self, model: nn.Module, ep_config: EPConfig, max_grad_norm: float):
        self.model = model
        self.args = SimpleNamespace(max_grad_norm=max_grad_norm)
        self.parallelism_config = SimpleNamespace(
            is_tp_mode=False, fsdp_reshard_after_backward=True, fsdp_defer_grad_sync=False
        )
        self.accelerator = SimpleNamespace(sync_gradients=True)
        self.state = SimpleNamespace(global_step=0)
        self._ep_config = ep_config
        self._fsdp_wrapped = False
        self._pp_runner = None
        self._pp_stage_group = None
        self._pp_chain_group = None
        self._device_mesh = None
        self._param_id_caches = {}
        self._install_ep_clip()
        self.optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)
        self._register_grad_sync_step_hooks()


def _nemotron_ep_model(world: int, *, fp32_grad_reduce: bool) -> tuple[nn.Module, EPConfig]:
    ep_config = EPConfig(
        ep_size=world,
        stage_world_size=world,
        nvlink_domain_size=world,
        use_grouped_gemm=False,
        fp32_grad_reduce=fp32_grad_reduce,
        experts_fsdp_managed=False,
    )
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).to(torch.bfloat16)
    with patch.object(layer_module, "DeepEPDispatcher", lambda *args, **kwargs: object()):
        apply_ep_layers(model, ep_config)
    return model, ep_config


def _run_mode(rank: int, *, bucketed: bool, clip: bool) -> dict:
    env_val = "1" if bucketed else "0"
    with env_pinned("HALO_EP_BUCKET_REPLICATED_GRADS", env_val), env_pinned("HALO_EP_SHARED_OVERLAP", "1"):
        model, ep_config = _nemotron_ep_model(WORLD, fp32_grad_reduce=True)
        layers = [layer for _, layer in named_ep_layers(model)]
        hooks_before = sum(len(layer._grad_sync_hooks) for layer in layers)
        trainer = _Trainer(model, ep_config, max_grad_norm=NO_CLIP if clip else 0.0)
        hooks_after = sum(len(layer._grad_sync_hooks) for layer in layers)

        replicated_params: list[tuple[str, nn.Parameter]] = []
        expert_params: list[tuple[str, nn.Parameter]] = []
        non_ep_param = next(
            p for p in model.parameters() if p.requires_grad and id(p) not in trainer._get_ep_param_ids()
        )
        ep_ids = trainer._get_ep_param_ids()
        expert_ids = trainer._get_sharded_expert_param_ids()
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in expert_ids:
                expert_params.append((name, param))
            elif id(param) in ep_ids:
                replicated_params.append((name, param))

        # Track every dist.all_reduce issued during backward vs during post-backward sweep.
        orig_all_reduce = dist.all_reduce
        backward_all_reduces = 0
        sweep_all_reduces = 0
        in_backward = False

        def counting_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
            nonlocal backward_all_reduces, sweep_all_reduces
            if in_backward:
                backward_all_reduces += 1
            else:
                sweep_all_reduces += 1
            return orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

        gen = torch.Generator().manual_seed(SEED + 100 * rank)
        ep_all = [p for _, p in expert_params] + [p for _, p in replicated_params]
        # Give non_ep_param a distinct per-rank grad to prove single-group bucketed sweep does not touch non-EP plain params.
        non_ep_orig_grad = torch.full_like(non_ep_param, float(rank + 1))

        with patch.object(dist, "all_reduce", counting_all_reduce):
            for micro in range(GRAD_ACCUM):
                sync = micro == GRAD_ACCUM - 1
                trainer.accelerator.sync_gradients = sync
                GradientState()._set_sync_gradients(sync)
                in_backward = True
                loss = sum((p * torch.randn(p.shape, dtype=p.dtype, generator=gen)).sum() for p in ep_all)
                loss.backward()
                in_backward = False
            non_ep_param.grad = non_ep_orig_grad.clone()
            if clip:
                trainer.accelerator.clip_grad_norm_(model.parameters(), NO_CLIP)
            trainer.optimizer.step()

        return {
            "hooks_before": hooks_before,
            "hooks_after": hooks_after,
            "sweep_reduces_replicated_grads": ep_config.sweep_reduces_replicated_grads,
            "num_replicated": len(replicated_params),
            "backward_all_reduces": backward_all_reduces,
            "sweep_all_reduces": sweep_all_reduces,
            "replicated_grads": {name: p.grad.float().tolist() for name, p in replicated_params},
            "expert_grads": {name: p.grad.float().tolist() for name, p in expert_params},
            "non_ep_untouched": torch.equal(non_ep_param.grad, non_ep_orig_grad),
        }


def _worker(rank: int, out: str) -> None:
    results = {
        f"bucket{int(bucketed)}-clip{int(clip)}": _run_mode(rank, bucketed=bucketed, clip=clip)
        for bucketed in (False, True)
        for clip in (True, False)
    }
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def parity_runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("bucketed_ep") / "grads")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def test_bucket_replicated_grads_env_flag_defaults_on_and_respects_zero():
    with env_pinned("HALO_EP_BUCKET_REPLICATED_GRADS", ""):
        assert bucket_replicated_grads_enabled() is True
    with env_pinned("HALO_EP_BUCKET_REPLICATED_GRADS", "0"):
        assert bucket_replicated_grads_enabled() is False
    with env_pinned("HALO_EP_BUCKET_REPLICATED_GRADS", "1"):
        assert bucket_replicated_grads_enabled() is True


@pytest.mark.parametrize("clip", [True, False], ids=["ep_clip", "step_pre_hook"])
def test_bucketed_replicated_sync_matches_hooks_bitwise_with_fewer_collectives(parity_runs, clip):
    key_base = f"bucket0-clip{int(clip)}"
    key_opt = f"bucket1-clip{int(clip)}"
    for rank, results in enumerate(parity_runs):
        base, opt = results[key_base], results[key_opt]
        # Premise: Nemotron-H has multiple replicated params (gate, shared_experts, fc1/fc2_latent_proj) per layer.
        assert base["hooks_before"] >= 5 and base["hooks_after"] == base["hooks_before"], base
        assert opt["hooks_before"] == base["hooks_before"] and opt["hooks_after"] == 0, opt
        assert base["sweep_reduces_replicated_grads"] is False
        assert opt["sweep_reduces_replicated_grads"] is True
        # No in-backward collectives when bucketed; far fewer sweep collectives than per-param hooks.
        assert base["backward_all_reduces"] == base["num_replicated"], base
        assert opt["backward_all_reduces"] == 0, opt
        assert opt["sweep_all_reduces"] < base["backward_all_reduces"], (opt, base)
        assert opt["non_ep_untouched"] is True, f"rank {rank}: single-group sweep mutated a non-EP plain param"
        # Bit-exact parity across every replicated and expert parameter in bf16 with fp32_grad_reduce=True.
        assert opt["replicated_grads"] == base["replicated_grads"], f"rank {rank}: replicated grad mismatch"
        assert opt["expert_grads"] == base["expert_grads"], f"rank {rank}: expert grad mismatch"
    # Every rank holds identical replicated gradients after the bucketed sweep.
    assert parity_runs[0][key_opt]["replicated_grads"] == parity_runs[1][key_opt]["replicated_grads"]


@pytest.mark.parametrize("divisor", [1, 2, 3, 4, 6, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_divide_grads_in_place_matches_per_tensor_div_bitwise(divisor, dtype):
    torch.manual_seed(0)
    grads = [torch.randn(8, 16, dtype=dtype), torch.randn(4, 12, dtype=dtype)]
    expected = [g.clone() for g in grads]
    for g in expected:
        g.div_(divisor)
    _divide_grads_in_place(grads, divisor)
    for got, want in zip(grads, expected, strict=True):
        assert torch.equal(got, want)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
