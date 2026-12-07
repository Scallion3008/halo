"""Fused single and joint LoRA linear autograd with vectorized masked-scale dx accumulation."""

from __future__ import annotations

from typing import Any

import torch
from peft.tuners.lora import layer as peft_lora_layer

from halo.env import env_flag, env_int
from halo.kernels.fused_lora_bwd import fused_add_masked_scale_
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_LORA_LINEAR_FORWARD = peft_lora_layer.Linear.forward
_ADDMM_MIN_TOKENS = env_int("HALO_LORA_ADDMM_MIN_TOKENS", 2048)
_JOINT_LORA = env_flag("HALO_MUSE_GLIMMER_JOINT_LORA", True)


def _extract_lora_spec(module: torch.nn.Module, x: torch.Tensor):
    if (
        not isinstance(module, peft_lora_layer.Linear)
        or module.disable_adapters
        or module.merged
        or len(module.active_adapters) != 1
        or getattr(module, "use_dora", {}).get(module.active_adapters[0], False)
    ):
        return None
    active = module.active_adapters[0]
    if active not in module.lora_A:
        return None
    lora_variant = getattr(module, "lora_variant", None)
    if lora_variant and active in lora_variant:
        return None
    base = module.base_layer
    lora_a = module.lora_A[active]
    lora_b = module.lora_B[active]
    dropout = module.lora_dropout[active]
    if not (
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
        return None
    p = float(dropout.p) if isinstance(dropout, torch.nn.Dropout) else 0.0
    return (base.weight, lora_a.weight, lora_b.weight, p, float(module.scaling[active]))


def _lora_fwd_branch(
    x_2d: torch.Tensor,
    w_base: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    p: float,
    training: bool,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, float]:
    if p > 0.0 and training:
        x_drop, mask = torch._fused_dropout(x_2d, 1.0 - p)
        inv_keep_p = 1.0 / (1.0 - p)
    else:
        x_drop, mask = x_2d, None
        inv_keep_p = 1.0
    h = torch.mm(x_drop, w_a.t())
    out = torch.mm(x_2d, w_base.t())
    if x_2d.shape[0] >= _ADDMM_MIN_TOKENS:
        out.addmm_(h, w_b.t(), beta=1.0, alpha=scaling)
    else:
        out.add_(torch.mm(h, w_b.t()), alpha=scaling)
    return out, x_drop, mask, h, inv_keep_p


def _lora_bwd_branch(
    g_2d: torch.Tensor,
    x_drop: torch.Tensor,
    mask: torch.Tensor | None,
    h: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    scaling: float,
    inv_keep_p: float,
    need_x: bool,
    need_wa: bool,
    need_wb: bool,
    dx: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if need_wb:
        grad_wb = torch.empty((g_2d.shape[1], h.shape[1]), device=g_2d.device, dtype=g_2d.dtype)
        grad_wb.addmm_(g_2d.t(), h, beta=0.0, alpha=scaling)
    else:
        grad_wb = None
    if need_x or need_wa:
        grad_h = torch.empty((g_2d.shape[0], w_b.shape[1]), device=g_2d.device, dtype=g_2d.dtype)
        grad_h.addmm_(g_2d, w_b, beta=0.0, alpha=scaling)
    else:
        grad_h = None
    grad_wa = torch.mm(grad_h.t(), x_drop) if need_wa else None
    if need_x and dx is not None:
        if mask is not None:
            fused_add_masked_scale_(dx, torch.mm(grad_h, w_a), mask, inv_keep_p)
        else:
            dx.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
    return grad_wa, grad_wb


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
        out, x_drop, mask, h, inv_keep_p = _lora_fwd_branch(x_2d, w_base, w_a, w_b, dropout_p, training, scaling)
        ctx.save_for_backward(x_drop, mask, h, w_base, w_a, w_b)
        ctx.scaling = scaling
        ctx.inv_keep_p = inv_keep_p
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_drop, mask, h, w_base, w_a, w_b = ctx.saved_tensors
        need_x, _, need_wa, need_wb = ctx.needs_input_grad[:4]
        g_2d = (
            grad_out.view(-1, grad_out.shape[-1])
            if grad_out.is_contiguous()
            else grad_out.contiguous().view(-1, grad_out.shape[-1])
        )
        dx = torch.mm(g_2d, w_base) if need_x else None
        grad_wa, grad_wb = _lora_bwd_branch(
            g_2d, x_drop, mask, h, w_a, w_b, ctx.scaling, ctx.inv_keep_p, need_x, need_wa, need_wb, dx
        )
        grad_x = dx.view(ctx.orig_shape) if dx is not None else None
        return grad_x, None, grad_wa, grad_wb, None, None, None


class _FusedJointLoraLinear2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        wb0: torch.Tensor,
        wa0: torch.Tensor,
        wbb0: torch.Tensor,
        wb1: torch.Tensor,
        wa1: torch.Tensor,
        wbb1: torch.Tensor,
        p0: float,
        s0: float,
        p1: float,
        s1: float,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.view(-1, orig_shape[-1]) if x.is_contiguous() else x.contiguous().view(-1, orig_shape[-1])
        o0, xd0, m0, h0, ik0 = _lora_fwd_branch(x_2d, wb0, wa0, wbb0, p0, training, s0)
        o1, xd1, m1, h1, ik1 = _lora_fwd_branch(x_2d, wb1, wa1, wbb1, p1, training, s1)
        ctx.save_for_backward(xd0, m0, h0, wb0, wa0, wbb0, xd1, m1, h1, wb1, wa1, wbb1)
        ctx.meta = (orig_shape, s0, ik0, s1, ik1)
        prefix = orig_shape[:-1]
        return o0.view(*prefix, wb0.shape[0]), o1.view(*prefix, wb1.shape[0])

    @staticmethod
    def backward(ctx: Any, go0: torch.Tensor, go1: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        xd0, m0, h0, wb0, wa0, wbb0, xd1, m1, h1, wb1, wa1, wbb1 = ctx.saved_tensors
        orig_shape, s0, ik0, s1, ik1 = ctx.meta
        need = ctx.needs_input_grad
        need_x = need[0]
        g0 = go0.view(-1, go0.shape[-1]) if go0.is_contiguous() else go0.contiguous().view(-1, go0.shape[-1])
        g1 = go1.view(-1, go1.shape[-1]) if go1.is_contiguous() else go1.contiguous().view(-1, go1.shape[-1])
        dx = None
        if need_x:
            dx = torch.mm(g0, wb0)
            dx.addmm_(g1, wb1, beta=1.0, alpha=1.0)
        gwa0, gwbb0 = _lora_bwd_branch(g0, xd0, m0, h0, wa0, wbb0, s0, ik0, need_x, need[2], need[3], dx)
        gwa1, gwbb1 = _lora_bwd_branch(g1, xd1, m1, h1, wa1, wbb1, s1, ik1, need_x, need[5], need[6], dx)
        grad_x = dx.view(orig_shape) if dx is not None else None
        return grad_x, None, gwa0, gwbb0, None, gwa1, gwbb1, None, None, None, None, None


class _FusedJointLoraLinear3Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        wb0: torch.Tensor,
        wa0: torch.Tensor,
        wbb0: torch.Tensor,
        wb1: torch.Tensor,
        wa1: torch.Tensor,
        wbb1: torch.Tensor,
        wb2: torch.Tensor,
        wa2: torch.Tensor,
        wbb2: torch.Tensor,
        p0: float,
        s0: float,
        p1: float,
        s1: float,
        p2: float,
        s2: float,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.view(-1, orig_shape[-1]) if x.is_contiguous() else x.contiguous().view(-1, orig_shape[-1])
        o0, xd0, m0, h0, ik0 = _lora_fwd_branch(x_2d, wb0, wa0, wbb0, p0, training, s0)
        o1, xd1, m1, h1, ik1 = _lora_fwd_branch(x_2d, wb1, wa1, wbb1, p1, training, s1)
        o2, xd2, m2, h2, ik2 = _lora_fwd_branch(x_2d, wb2, wa2, wbb2, p2, training, s2)
        ctx.save_for_backward(xd0, m0, h0, wb0, wa0, wbb0, xd1, m1, h1, wb1, wa1, wbb1, xd2, m2, h2, wb2, wa2, wbb2)
        ctx.meta = (orig_shape, s0, ik0, s1, ik1, s2, ik2)
        prefix = orig_shape[:-1]
        return o0.view(*prefix, wb0.shape[0]), o1.view(*prefix, wb1.shape[0]), o2.view(*prefix, wb2.shape[0])

    @staticmethod
    def backward(ctx: Any, go0: torch.Tensor, go1: torch.Tensor, go2: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        xd0, m0, h0, wb0, wa0, wbb0, xd1, m1, h1, wb1, wa1, wbb1, xd2, m2, h2, wb2, wa2, wbb2 = ctx.saved_tensors
        orig_shape, s0, ik0, s1, ik1, s2, ik2 = ctx.meta
        need = ctx.needs_input_grad
        need_x = need[0]
        g0 = go0.view(-1, go0.shape[-1]) if go0.is_contiguous() else go0.contiguous().view(-1, go0.shape[-1])
        g1 = go1.view(-1, go1.shape[-1]) if go1.is_contiguous() else go1.contiguous().view(-1, go1.shape[-1])
        g2 = go2.view(-1, go2.shape[-1]) if go2.is_contiguous() else go2.contiguous().view(-1, go2.shape[-1])
        dx = None
        if need_x:
            dx = torch.mm(g0, wb0)
            dx.addmm_(g1, wb1, beta=1.0, alpha=1.0)
            dx.addmm_(g2, wb2, beta=1.0, alpha=1.0)
        gwa0, gwbb0 = _lora_bwd_branch(g0, xd0, m0, h0, wa0, wbb0, s0, ik0, need_x, need[2], need[3], dx)
        gwa1, gwbb1 = _lora_bwd_branch(g1, xd1, m1, h1, wa1, wbb1, s1, ik1, need_x, need[5], need[6], dx)
        gwa2, gwbb2 = _lora_bwd_branch(g2, xd2, m2, h2, wa2, wbb2, s2, ik2, need_x, need[8], need[9], dx)
        grad_x = dx.view(orig_shape) if dx is not None else None
        return grad_x, None, gwa0, gwbb0, None, gwa1, gwbb1, None, gwa2, gwbb2, None, None, None, None, None, None, None


def try_joint_lora_2(
    x: torch.Tensor, m0: torch.nn.Module, m1: torch.nn.Module, training: bool
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run two LoRA linears sharing ``x`` through one autograd Function, or return ``None``."""
    if not _JOINT_LORA:
        return None
    s0 = _extract_lora_spec(m0, x)
    s1 = _extract_lora_spec(m1, x)
    if s0 is None or s1 is None:
        return None
    wb0, wa0, wbb0, p0, sc0 = s0
    wb1, wa1, wbb1, p1, sc1 = s1
    return _FusedJointLoraLinear2Fn.apply(x, wb0, wa0, wbb0, wb1, wa1, wbb1, p0, sc0, p1, sc1, training)


def try_joint_lora_3(
    x: torch.Tensor, m0: torch.nn.Module, m1: torch.nn.Module, m2: torch.nn.Module, training: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run three LoRA linears sharing ``x`` through one autograd Function, or return ``None``."""
    if not _JOINT_LORA:
        return None
    s0 = _extract_lora_spec(m0, x)
    s1 = _extract_lora_spec(m1, x)
    s2 = _extract_lora_spec(m2, x)
    if s0 is None or s1 is None or s2 is None:
        return None
    wb0, wa0, wbb0, p0, sc0 = s0
    wb1, wa1, wbb1, p1, sc1 = s1
    wb2, wa2, wbb2, p2, sc2 = s2
    return _FusedJointLoraLinear3Fn.apply(
        x, wb0, wa0, wbb0, wb1, wa1, wbb1, wb2, wa2, wbb2, p0, sc0, p1, sc1, p2, sc2, training
    )


def _fast_lora_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if args or kwargs:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    spec = _extract_lora_spec(self, x)
    if spec is None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    w_base, w_a, w_b, p, scaling = spec
    return _FusedLoraLinearFn.apply(x, w_base, w_a, w_b, p, self.training, scaling)


def apply_fast_lora_epilogue_patch() -> None:
    """Idempotent. Controlled by ``HALO_FAST_LORA_EPILOGUE`` (default on)."""
    if not env_flag("HALO_FAST_LORA_EPILOGUE", True):
        return
    if peft_lora_layer.Linear.forward is not _fast_lora_linear_forward:
        patch_layer_forward(peft_lora_layer.Linear, _fast_lora_linear_forward)
