"""Fused ``addmm_`` epilogue for single-adapter PEFT ``lora.Linear.forward``.

Folds the LoRA ``B`` projection, ``scaling``, and residual addition into a single in-place cuBLAS
``result.addmm_(h, B.weight.T, beta=1.0, alpha=scaling)`` via a custom autograd function, eliminating the full
``[T, out_features]`` ``lora_out`` temporary buffer and separate add kernel while keeping base GEMM and dropout RNG
order identical.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from peft.tuners.lora import layer as peft_lora_layer

from halo.env import env_flag

UPSTREAM_LORA_LINEAR_FORWARD = peft_lora_layer.Linear.forward
_ADDMM_MIN_TOKENS = int(os.environ.get("HALO_LORA_ADDMM_MIN_TOKENS", "2048"))


class _LoRABAddmmFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        result: torch.Tensor,
        h: torch.Tensor,
        weight_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        ctx.save_for_backward(h, weight_b)
        ctx.scaling = scaling
        out_2d = result.view(-1, result.shape[-1])
        h_2d = h.reshape(-1, h.shape[-1])
        out_2d.addmm_(h_2d, weight_b.t(), beta=1.0, alpha=scaling)
        ctx.mark_dirty(result)
        return result

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        h, weight_b = ctx.saved_tensors
        scaling = ctx.scaling
        g_2d = grad_out.reshape(-1, grad_out.shape[-1])
        grad_result = grad_out if ctx.needs_input_grad[0] else None
        grad_h = torch.mm(g_2d, weight_b).mul_(scaling).view_as(h) if ctx.needs_input_grad[1] else None
        grad_wb = torch.mm(g_2d.t(), h.reshape(-1, h.shape[-1])).mul_(scaling) if ctx.needs_input_grad[2] else None
        return grad_result, grad_h, grad_wb, None


def _fast_lora_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if (
        args
        or kwargs
        or self.disable_adapters
        or self.merged
        or len(self.active_adapters) != 1
    ):
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)

    active_adapter = self.active_adapters[0]
    if active_adapter not in self.lora_A:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    if self.use_dora.get(active_adapter, False):
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    lora_variant = getattr(self, "lora_variant", None)
    if lora_variant and active_adapter in lora_variant:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)

    result = self.base_layer(x)
    torch_result_dtype = result.dtype
    lora_a = self.lora_A[active_adapter]
    lora_b = self.lora_B[active_adapter]
    dropout = self.lora_dropout[active_adapter]
    scaling = float(self.scaling[active_adapter])

    x_cast = self._cast_input_dtype(x, lora_a.weight.dtype)
    h = lora_a(dropout(x_cast))

    if (
        isinstance(self.base_layer, torch.nn.Linear)
        and isinstance(lora_b, torch.nn.Linear)
        and lora_b.bias is None
        and result.is_cuda
        and (result.numel() // result.shape[-1]) >= _ADDMM_MIN_TOKENS
        and result.is_contiguous()
        and result.requires_grad
        and not result.is_leaf
        and h.dtype == torch_result_dtype == lora_b.weight.dtype
        and result.shape[:-1] == h.shape[:-1]
        and result.shape[-1] == lora_b.weight.shape[0]
    ):
        return _LoRABAddmmFn.apply(result, h, lora_b.weight, scaling)

    lora_out = lora_b(h)
    if lora_out.dtype != torch_result_dtype:
        lora_out = lora_out.to(torch_result_dtype)
    if (
        isinstance(self.base_layer, torch.nn.Linear)
        and result.requires_grad
        and not result.is_leaf
        and result.shape == lora_out.shape
    ):
        result.add_(lora_out, alpha=scaling)
        return result
    return result + lora_out * scaling


def apply_fast_lora_epilogue_patch() -> None:
    """Idempotent. Controlled by ``HALO_FAST_LORA_EPILOGUE`` (default on)."""
    if not env_flag("HALO_FAST_LORA_EPILOGUE", True):
        return
    if peft_lora_layer.Linear.forward is not _fast_lora_linear_forward:
        peft_lora_layer.Linear.forward = _fast_lora_linear_forward
