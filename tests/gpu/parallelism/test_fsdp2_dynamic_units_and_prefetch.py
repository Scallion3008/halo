#!/usr/bin/env python
"""Dynamic ZeRO-2 FSDP2 unit sizing and explicit forward prefetching train bit-identically to fixed 2-layer units on
CUDA across no-GC, full-GC, and mixed Selective-GC layouts."""

from __future__ import annotations

import functools
import gc

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_modules,
    fsdp2_param_groups,
    mixed_precision_policy,
    reject_unfinished_fsdp2_backward,
)
from halo.env import env_pinned
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

SEED = 42
VOCAB = 512
HIDDEN = 256
STEPS = 2
BLOCK_TYPES = (
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "moe",
    "mamba",
    "attention",
)


class _HybridBlock(GradientCheckpointingLayer):
    def __init__(self, kind: str, hidden: int = HIDDEN):
        super().__init__()
        self.block_type = kind
        self.norm = nn.RMSNorm(hidden, dtype=torch.bfloat16)
        if kind == "mamba":
            self.in_proj = nn.Linear(hidden, hidden * 4, bias=False, dtype=torch.bfloat16)
            self.out_proj = nn.Linear(hidden * 2, hidden, bias=False, dtype=torch.bfloat16)
        elif kind == "attention":
            self.qkv = nn.Linear(hidden, hidden * 3, bias=False, dtype=torch.bfloat16)
            self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        else:
            self.ep_weight = nn.Parameter(torch.empty(hidden, hidden // 4, dtype=torch.bfloat16))
            nn.init.normal_(self.ep_weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.block_type == "mamba":
            return x + self.out_proj(F.silu(self.in_proj(h)[..., : HIDDEN * 2]))
        if self.block_type == "attention":
            return x + self.o_proj(F.silu(self.qkv(h)[..., :HIDDEN]))
        return x + (h @ self.ep_weight) @ self.ep_weight.t() * 1e-3


class _HybridBackbone(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN, dtype=torch.bfloat16)
        self.layers = layers
        self.norm = nn.RMSNorm(HIDDEN, dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class _HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _HybridBackbone(nn.ModuleList(_HybridBlock(kind) for kind in BLOCK_TYPES))
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False, dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))


def _train_variant(ctx, mesh, gc_cfg: tuple[bool, list[bool]] | None, *, dynamic: bool) -> dict:
    device = torch.device(f"cuda:{ctx.local_rank}")
    torch.manual_seed(SEED)
    model = _HybridModel().to(device)
    if gc_cfg is not None:
        use_reentrant, mask = gc_cfg
        ckpt_fn = functools.partial(checkpoint, use_reentrant=use_reentrant)
        for layer, enabled in zip(model.model.layers, mask, strict=True):
            layer.gradient_checkpointing = enabled
            layer._gradient_checkpointing_func = ckpt_fn

    ignored = [p for n, p in model.named_parameters() if n.endswith("ep_weight")]
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    target = "384" if dynamic else "0"
    prefetch = "1" if dynamic else "0"
    with env_pinned("HALO_FSDP_UNIT_TARGET_MIB", target), env_pinned("HALO_FSDP_FORWARD_PREFETCH", prefetch):
        group_count = apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet(ignored))

    prefetch_links = sum(
        bool(module._get_fsdp_state()._states_to_forward_prefetch)
        for module in (model, model.model, *model.model.layers)
    )
    groups = fsdp2_param_groups(model)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2, foreach=False)
    losses: list[float] = []
    grads: list[list[torch.Tensor]] = []

    for step in range(STEPS):
        gen = torch.Generator(device=device).manual_seed(1000 * step + ctx.rank)
        ids = torch.randint(0, VOCAB, (2, 32), generator=gen, device=device)
        logits = model(ids).float()
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        loss.backward()
        completed = complete_fsdp2_post_backward(groups)
        reject_unfinished_fsdp2_backward(groups)
        if completed != 0:
            raise AssertionError(f"expected 0 post-backward completions, got {completed}")
        states = {id(s): s for s in (m._get_fsdp_state() for m in fsdp2_modules(model))}.values()
        if not all(s._training_state == TrainingState.IDLE for s in states):
            raise AssertionError("FSDP2 states did not settle to IDLE after backward")
        for param in ignored:
            if param.grad is not None:
                dist.all_reduce(param.grad)
                param.grad /= ctx.world_size
        losses.append(float(loss.detach()))
        grads.append(
            [
                (p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).detach().clone()
                for p in model.parameters()
                if p.grad is not None
            ]
        )
        opt.step()
        opt.zero_grad(set_to_none=True)

    weights = [(p.to_local() if isinstance(p, DTensor) else p).detach().clone() for p in model.parameters()]
    del model, opt, groups, ignored
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "groups": group_count,
        "prefetch_links": prefetch_links,
        "losses": losses,
        "grads": grads,
        "weights": weights,
    }


def run(ctx):
    mesh = init_device_mesh("cuda", (ctx.world_size,))
    gc_modes = {
        "gc_off": None,
        "gc_full_nonreentrant": (False, [True] * len(BLOCK_TYPES)),
        "gc_full_reentrant": (True, [True] * len(BLOCK_TYPES)),
        "gc_selective_mamba_only": (True, [kind == "mamba" for kind in BLOCK_TYPES]),
        "gc_selective_first_unckpt": (True, [idx % 4 != 0 for idx in range(len(BLOCK_TYPES))]),
        "gc_selective_last_unckpt": (True, [idx % 4 != 3 for idx in range(len(BLOCK_TYPES))]),
    }

    checks: dict[str, bool] = {}
    for name, gc_cfg in gc_modes.items():
        base = _train_variant(ctx, mesh, gc_cfg, dynamic=False)
        dyn = _train_variant(ctx, mesh, gc_cfg, dynamic=True)
        loss_diff = max(abs(a - b) for a, b in zip(dyn["losses"], base["losses"], strict=True))
        grad_diff = max(
            float((a - b).abs().max())
            for sa, sb in zip(dyn["grads"], base["grads"], strict=True)
            for a, b in zip(sa, sb, strict=True)
        )
        weight_diff = max(float((a - b).abs().max()) for a, b in zip(dyn["weights"], base["weights"], strict=True))
        checks[f"{name}_fewer_groups"] = dyn["groups"] < base["groups"]
        checks[f"{name}_prefetch_wired"] = dyn["prefetch_links"] > 0 and base["prefetch_links"] == 0
        checks[f"{name}_exact_parity"] = loss_diff == 0.0 and grad_diff == 0.0 and weight_diff == 0.0
        log(
            f"  {name:26s} groups {base['groups']}->{dyn['groups']} prefetch_links={dyn['prefetch_links']} "
            f"loss_diff={loss_diff:.1e} grad_diff={grad_diff:.1e} weight_diff={weight_diff:.1e}"
        )

    return {"checks": checks}


main = gpu_test_main(min_world_size=2, prefix="fsdp2_dynamic_units", partial_state=False)(run)

if __name__ == "__main__":
    main()
