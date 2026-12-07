"""Fused LoRA forward/backward autograd combining ``addmm_``, rank-R scaling and vectorized masked-scale dx add."""

from __future__ import annotations

from typing import Any

import torch
from peft.tuners.lora import layer as peft_lora_layer

from halo.env import env_flag, env_int
from halo.kernels.fused_lora_bwd import fused_add_masked_scale_
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_LORA_LINEAR_FORWARD = peft_lora_layer.Linear.forward
_ADDMM_MIN_TOKENS = env_int("HALO_LORA_ADDMM_MIN_TOKENS", 2048)


class _FusedLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        dropout_p: float,
        training: bool,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.view(-1, orig_shape[-1]) if x.is_contiguous() else x.contiguous().view(-1, orig_shape[-1])
        if dropout_p > 0.0 and training:
            x_drop, mask = torch._fused_dropout(x_2d, 1.0 - dropout_p)
            inv_keep_p = 1.0 / (1.0 - dropout_p)
        else:
            x_drop, mask = x_2d, None
            inv_keep_p = 1.0

        h = torch.mm(x_drop, w_a.t())
        out = torch.mm(x_2d, w_base.t())
        if x_2d.shape[0] >= _ADDMM_MIN_TOKENS:
            out.addmm_(h, w_b.t(), beta=1.0, alpha=scaling)
        else:
            out.add_(torch.mm(h, w_b.t()), alpha=scaling)

        ctx.save_for_backward(x_drop, mask, h, w_base, w_a, w_b)
        ctx.scaling = scaling
        ctx.inv_keep_p = inv_keep_p
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_drop, mask, h, w_base, w_a, w_b = ctx.saved_tensors
        scaling = ctx.scaling
        need_x, _, need_wa, need_wb = ctx.needs_input_grad[:4]
        g_2d = (
            grad_out.view(-1, grad_out.shape[-1])
            if grad_out.is_contiguous()
            else grad_out.contiguous().view(-1, grad_out.shape[-1])
        )

        grad_wb = torch.mm(g_2d.t(), h * scaling) if need_wb else None
        grad_h = torch.mm(g_2d, w_b).mul_(scaling) if (need_x or need_wa) else None
        grad_wa = torch.mm(grad_h.t(), x_drop) if need_wa else None

        grad_x = None
        if need_x:
            dx_base = torch.mm(g_2d, w_base)
            if mask is not None:
                dx_lora = torch.mm(grad_h, w_a)
                fused_add_masked_scale_(dx_base, dx_lora, mask, ctx.inv_keep_p)
            else:
                dx_base.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
            grad_x = dx_base.view(ctx.orig_shape)

        return grad_x, None, grad_wa, grad_wb, None, None, None


def _fast_lora_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if (
        args
        or kwargs
        or self.disable_adapters
        or self.merged
        or len(self.active_adapters) != 1
        or getattr(self, "use_dora", {}).get(self.active_adapters[0], False)
    ):
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)

    active_adapter = self.active_adapters[0]
    if active_adapter not in self.lora_A:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    lora_variant = getattr(self, "lora_variant", None)
    if lora_variant and active_adapter in lora_variant:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)

    base = self.base_layer
    lora_a = self.lora_A[active_adapter]
    lora_b = self.lora_B[active_adapter]
    dropout = self.lora_dropout[active_adapter]
    scaling = float(self.scaling[active_adapter])

    if (
        isinstance(base, torch.nn.Linear)
        and base.bias is None
        and not base.weight.requires_grad
        and isinstance(lora_a, torch.nn.Linear)
        and lora_a.bias is None
        and isinstance(lora_b, torch.nn.Linear)
        and lora_b.bias is None
        and x.is_cuda
        and x.dtype == base.weight.dtype == lora_a.weight.dtype == lora_b.weight.dtype
        and isinstance(dropout, (torch.nn.Dropout, torch.nn.Identity))
    ):
        p = float(dropout.p) if isinstance(dropout, torch.nn.Dropout) else 0.0
        return _FusedLoraLinearFn.apply(
            x, base.weight, lora_a.weight, lora_b.weight, p, self.training, scaling
        )

    return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)


def apply_fast_lora_epilogue_patch() -> None:
    """Idempotent. Controlled by ``HALO_FAST_LORA_EPILOGUE`` (default on)."""
    if not env_flag("HALO_FAST_LORA_EPILOGUE", True):
        return
    if peft_lora_layer.Linear.forward is not _fast_lora_linear_forward:
        patch_layer_forward(peft_lora_layer.Linear, _fast_lora_linear_forward)
