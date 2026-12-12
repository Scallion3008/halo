"""Transient-concatenation joint linear projections for sibling bias-free ``nn.Linear`` layers sharing one input.

Keeps every original ``nn.Parameter`` untouched (so FSDP2 sharding, checkpoints, PEFT/LoRA adapters, and optimizers
require zero changes) while fusing sibling ``F.linear`` calls into a single GEMM in forward and single ``dx``/``dw``
GEMMs in backward. The concatenated weight is never saved across forward/backward, bounding extra peak VRAM to one
layer's weights (~44 MB for Gemma 4 QKV).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag


def _in_backward_pass() -> bool:
    """Whether a forward call is executing inside an autograd backward (e.g., checkpoint recompute)."""
    return torch._C._current_graph_task_id() != -1

# Above this token count, individual linear GEMMs already saturate Blackwell SMs, so paying a runtime
# ``torch.cat`` weight copy twice per layer only pays off up to ``_MAX_TOKENS`` (and only when grad is enabled
# and 2-way splits are balanced above ``_LARGE_M_TOKEN_THRESHOLD``).
_LARGE_M_TOKEN_THRESHOLD = 2048
_MAX_TOKENS = 4096


def joint_linear_enabled() -> bool:
    """Whether sibling linear projections fuse via transient weight concatenation (``HALO_JOINT_LINEAR``, default on)."""
    return env_flag("HALO_JOINT_LINEAR", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def can_use_joint_linear(x: torch.Tensor, modules: Sequence[nn.Module]) -> bool:
    """Whether ``modules`` are plain bias-free CUDA ``nn.Linear`` layers sharing ``x``'s dtype and feature width with
    no registered hooks and a favorable fusion roofline (automatically falling back for PEFT/LoRA, quantized linears,
    hooks, mismatched dtypes, large-M ``no_grad`` single-GEMM passes, or highly asymmetric 2-way large-M splits)."""
    if not (joint_linear_enabled() and x.is_cuda and x.ndim >= 2 and x.numel() > 0 and len(modules) >= 2):
        return False
    if torch.is_autocast_enabled() and x.dtype != torch.get_autocast_dtype("cuda"):
        return False
    in_features = x.shape[-1]
    n_tokens = x.numel() // in_features
    if n_tokens > _MAX_TOKENS or (n_tokens > _LARGE_M_TOKEN_THRESHOLD and not torch.is_grad_enabled()):
        return False
    x_dtype = x.dtype
    total_out = 0
    min_out = 0
    for idx, module in enumerate(modules):
        if not (isinstance(module, nn.Linear) and type(module).forward is nn.Linear.forward):
            return False
        if module.bias is not None or _has_hooks(module):
            return False
        weight = module.weight
        if not (weight.is_cuda and weight.dtype == x_dtype and weight.ndim == 2 and weight.shape[1] == in_features):
            return False
        out_f = weight.shape[0]
        total_out += out_f
        min_out = out_f if idx == 0 or out_f < min_out else min_out
    return not (n_tokens > _LARGE_M_TOKEN_THRESHOLD and len(modules) == 2 and min_out * 4 < total_out)


class _JointLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        w_cat = torch.cat(weights, dim=0)
        x_2d = x.reshape(-1, x.shape[-1])
        y = torch.mm(x_2d, w_cat.t()).view(*x.shape[:-1], w_cat.shape[0])
        del w_cat
        ctx.save_for_backward(x, *weights)
        ctx.out_sizes = tuple(w.shape[0] for w in weights)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x = saved[0]
        weights = saved[1:]
        needs_x = ctx.needs_input_grad[0]
        needs_ws = ctx.needs_input_grad[1:]

        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != x.dtype:
            dy_2d = dy_2d.to(x.dtype)

        grad_x = None
        if needs_x:
            w_cat = torch.cat(weights, dim=0)
            grad_x = torch.mm(dy_2d, w_cat).view(x.shape)
            del w_cat

        if not any(needs_ws):
            return (grad_x, *((None,) * len(weights)))

        x_2d = x.reshape(-1, x.shape[-1])
        if all(needs_ws):
            dw_cat = torch.mm(dy_2d.t(), x_2d)
            # Row-major split along dim-0 produces zero-copy contiguous views with disjoint memory ranges.
            dw_parts = torch.split(dw_cat, ctx.out_sizes, dim=0)
            return (grad_x, *dw_parts)

        dw_list: list[torch.Tensor | None] = []
        offset = 0
        for size, need_w in zip(ctx.out_sizes, needs_ws, strict=True):
            if need_w:
                dw_list.append(torch.mm(dy_2d.narrow(1, offset, size).t(), x_2d))
            else:
                dw_list.append(None)
            offset += size
        return (grad_x, *dw_list)


def joint_linear(x: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
    """Compute ``F.linear(x, torch.cat(weights, dim=0))`` with minimal peak VRAM.

    Under ``no_grad`` (checkpointed forward or inference) or during a checkpoint recompute pass
    (``in_backward_pass()``, where only one decoder layer's graph is live at a time), runs native C++
    ``F.linear(x, torch.cat(weights, dim=0))`` directly (one ``cat``, zero Python autograd overhead,
    at most one layer's concatenated weight live). Outside recompute with grad enabled (uncheckpointed
    multi-layer training), uses :class:`_JointLinear` so concatenated weights are never retained across layers.
    """
    if len(weights) < 2:
        raise ValueError(f"joint_linear requires at least two weight tensors, got {len(weights)}")
    if not torch.is_grad_enabled() or _in_backward_pass():
        return F.linear(x, torch.cat(weights, dim=0))
    return _JointLinear.apply(x, *weights)


def joint_linear_modules(x: torch.Tensor, modules: Sequence[nn.Linear]) -> torch.Tensor:
    """Compute concatenated outputs of ``modules(x)`` via :func:`joint_linear` when eligible, else run each module."""
    if can_use_joint_linear(x, modules):
        return joint_linear(x, *(m.weight for m in modules))
    return torch.cat([m(x) for m in modules], dim=-1)
