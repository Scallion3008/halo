#!/usr/bin/env python
"""GPU parity tests for high-occupancy Blackwell Triton RMSNorm across single-tile and split-tail widths,
gemma/llama/none casting modes, weight offsets, weightless/frozen weights, mixed dtypes, and native routing."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nem_mod
from transformers import NemotronHConfig, NemotronHModel

import halo.kernels.fused_rms_norm as fused_rms_norm_mod
from halo.kernels.fused_rms_norm import (
    blackwell_rms_norm_enabled,
    fused_add_rms_norm,
    fused_rms_norm,
    should_use_fused_add_rms_norm,
    should_use_fused_rms_norm,
    warm_fused_rms_norm_kernels,
    warm_model_rms_norm_kernels,
)
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import _native_rms_norm_class, apply_fused_modules
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _eager_reference(
    x: torch.Tensor,
    w: torch.Tensor | None,
    *,
    eps: float,
    offset: float,
    casting_mode: str,
) -> torch.Tensor:
    shape = (x.shape[-1],)
    w_eff = (w + offset) if (w is not None and offset != 0.0) else w
    if casting_mode == "llama":
        normed = F.rms_norm(x, shape, None, eps)
        return normed if w_eff is None else w_eff * normed
    if w_eff is not None and w_eff.dtype != x.dtype:
        return F.rms_norm(x.float(), shape, w_eff.float(), eps).type_as(x)
    return F.rms_norm(x, shape, w_eff, eps)


def _check_parity(
    name: str,
    *,
    shape: tuple[int, ...],
    act_dtype: torch.dtype,
    weight_dtype: torch.dtype | None = None,
    eps: float = 1e-5,
    offset: float = 0.0,
    casting_mode: str = "gemma",
    weight_requires_grad: bool = True,
    non_contiguous: bool = False,
) -> dict[str, bool]:
    gen = torch.Generator(device="cuda").manual_seed(17)
    h = shape[-1]
    x_raw = torch.randn(shape, device="cuda", dtype=act_dtype, generator=gen) * 2.5
    if non_contiguous:
        x_raw = x_raw.transpose(0, 1)
    x_ref = x_raw.detach().clone().requires_grad_(True)
    x_tri = x_raw.detach().clone().requires_grad_(True)

    if weight_dtype is not None:
        w_base = torch.empty(h, device="cuda", dtype=weight_dtype).uniform_(0.3, 2.5, generator=gen)
        w_ref = w_base.detach().clone().requires_grad_(weight_requires_grad)
        w_tri = w_base.detach().clone().requires_grad_(weight_requires_grad)
    else:
        w_ref = None
        w_tri = None

    y_ref = _eager_reference(x_ref, w_ref, eps=eps, offset=offset, casting_mode=casting_mode)
    y_tri = fused_rms_norm(x_tri, w_tri, eps=eps, offset=offset, casting_mode=casting_mode)

    dy = torch.randn(y_ref.shape, device="cuda", dtype=y_ref.dtype, generator=gen)
    y_ref.backward(dy)
    y_tri.backward(dy)

    tol_rel = 1e-5 if act_dtype == torch.float32 else 1.5e-2
    y_rel = _rel_l2(y_tri, y_ref)
    dx_rel = _rel_l2(x_tri.grad, x_ref.grad)
    dtype_ok = y_tri.dtype == y_ref.dtype and x_tri.grad.dtype == x_ref.grad.dtype

    dw_ok = True
    dw_rel = 0.0
    if w_ref is not None and weight_requires_grad:
        dw_rel = _rel_l2(w_tri.grad, w_ref.grad)
        dw_ok = dw_rel < tol_rel and w_tri.grad.dtype == w_ref.grad.dtype
    elif w_tri is not None:
        dw_ok = w_tri.grad is None

    log(f"{name}: y_rel={y_rel:.3e}, dx_rel={dx_rel:.3e}, dw_rel={dw_rel:.3e}, dtype_ok={dtype_ok}")
    return {
        f"{name}_fwd": y_rel < tol_rel and dtype_ok,
        f"{name}_dx": dx_rel < tol_rel,
        f"{name}_dw": dw_ok,
    }


def _check_casting_mode_distinction() -> dict[str, bool]:
    """Verify llama mode rounds normalized activations before weight multiply while gemma mode stays fp32."""
    gen = torch.Generator(device="cuda").manual_seed(31)
    x = torch.randn(256, 2688, device="cuda", dtype=torch.bfloat16, generator=gen) * 3.0
    w = torch.empty(2688, device="cuda", dtype=torch.bfloat16).uniform_(0.3, 3.0, generator=gen)
    eager_llama = F.rms_norm(x, (2688,), None, 1e-6) * w
    eager_gemma = F.rms_norm(x, (2688,), w, 1e-6)

    out_llama = fused_rms_norm(x, w, eps=1e-6, casting_mode="llama")
    out_gemma = fused_rms_norm(x, w, eps=1e-6, casting_mode="gemma")

    llama_vs_llama = (out_llama != eager_llama).float().mean().item()
    gemma_vs_llama = (out_gemma != eager_llama).float().mean().item()
    gemma_vs_gemma = (out_gemma != eager_gemma).float().mean().item()
    log(
        f"casting_distinction: llama_vs_llama={llama_vs_llama:.4%}, "
        f"gemma_vs_llama={gemma_vs_llama:.4%}, gemma_vs_gemma={gemma_vs_gemma:.4%}"
    )
    return {
        "casting_llama_matches_llama": llama_vs_llama < gemma_vs_llama and llama_vs_llama < 1e-3,
        "casting_gemma_matches_gemma": gemma_vs_gemma < gemma_vs_llama and gemma_vs_gemma < 1e-3,
    }


def _check_native_routing_and_env_toggle() -> dict[str, bool]:
    class _DummyNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-5, with_scale: bool = True):
            super().__init__()
            self.variance_epsilon = eps
            self.with_scale = with_scale
            if with_scale:
                self.weight = nn.Parameter(torch.ones(dim))

    patched_cls = _native_rms_norm_class(_DummyNorm, casting_mode="gemma")
    norm = patched_cls(2688, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    warm_model_rms_norm_kernels(norm)

    # Large activation (16384 x 2688 = 44.0M >= 24M threshold) routes to Blackwell Triton when enabled.
    x = torch.randn(4, 4096, 2688, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    x_small = torch.randn(2, 128, 2688, device="cuda", dtype=torch.bfloat16)

    x_on = x.detach().clone().requires_grad_(True)
    prev = os.environ.get("HALO_BLACKWELL_RMS_NORM")
    try:
        os.environ["HALO_BLACKWELL_RMS_NORM"] = "1"
        enabled_on = blackwell_rms_norm_enabled()
        routes_large = should_use_fused_rms_norm(x, norm.weight)
        skips_small = not should_use_fused_rms_norm(x_small, norm.weight)
        norm.weight.grad = None
        y_on = norm(x_on)
        y_on.backward(dy)
        dw_on = norm.weight.grad.clone()

        os.environ["HALO_BLACKWELL_RMS_NORM"] = "0"
        enabled_off = blackwell_rms_norm_enabled()
        skips_when_off = not should_use_fused_rms_norm(x, norm.weight)
        x_off = x.detach().clone().requires_grad_(True)
        norm.weight.grad = None
        y_off = norm(x_off)
        y_off.backward(dy)
        dw_off = norm.weight.grad.clone()
    finally:
        if prev is None:
            os.environ.pop("HALO_BLACKWELL_RMS_NORM", None)
        else:
            os.environ["HALO_BLACKWELL_RMS_NORM"] = prev

    y_rel = _rel_l2(y_on, y_off)
    dx_rel = _rel_l2(x_on.grad, x_off.grad)
    dw_rel = _rel_l2(dw_on, dw_off)
    log(f"native_routing: y_rel={y_rel:.3e}, dx_rel={dx_rel:.3e}, dw_rel={dw_rel:.3e}")
    return {
        "env_toggle_works": enabled_on is True and enabled_off is False and skips_when_off,
        "native_routing_threshold": routes_large and skips_small,
        "native_routing_parity": max(y_rel, dx_rel, dw_rel) < 1.5e-2,
    }


def _check_add_parity(
    name: str,
    *,
    shape: tuple[int, ...],
    act_dtype: torch.dtype,
    weight_dtype: torch.dtype | None = None,
    eps: float = 1e-5,
    offset: float = 0.0,
    casting_mode: str = "gemma",
    weight_requires_grad: bool = True,
    residual_requires_grad: bool = True,
    with_grad_residual: bool = True,
    with_grad_normed: bool = True,
    non_contiguous: bool = False,
) -> dict[str, bool]:
    gen = torch.Generator(device="cuda").manual_seed(29)
    h = shape[-1]
    h_raw = torch.randn(shape, device="cuda", dtype=act_dtype, generator=gen) * 1.8
    r_raw = torch.randn(shape, device="cuda", dtype=act_dtype, generator=gen) * 1.8
    if non_contiguous:
        h_raw = h_raw.transpose(0, 1)
        r_raw = r_raw.transpose(0, 1)
    h_ref = h_raw.detach().clone().requires_grad_(True)
    r_ref = r_raw.detach().clone().requires_grad_(residual_requires_grad)
    h_tri = h_raw.detach().clone().requires_grad_(True)
    r_tri = r_raw.detach().clone().requires_grad_(residual_requires_grad)

    if weight_dtype is not None:
        w_base = torch.empty(h, device="cuda", dtype=weight_dtype).uniform_(0.3, 2.5, generator=gen)
        w_ref = w_base.detach().clone().requires_grad_(weight_requires_grad)
        w_tri = w_base.detach().clone().requires_grad_(weight_requires_grad)
    else:
        w_ref = None
        w_tri = None

    u_ref = r_ref + h_ref
    y_ref = _eager_reference(u_ref, w_ref, eps=eps, offset=offset, casting_mode=casting_mode)
    y_tri, u_tri = fused_add_rms_norm(h_tri, r_tri, w_tri, eps=eps, offset=offset, casting_mode=casting_mode)

    dy = torch.randn(y_ref.shape, device="cuda", dtype=y_ref.dtype, generator=gen)
    du = torch.randn(u_ref.shape, device="cuda", dtype=u_ref.dtype, generator=gen)
    if with_grad_normed and with_grad_residual:
        torch.autograd.backward((y_ref, u_ref), (dy, du))
        torch.autograd.backward((y_tri, u_tri), (dy, du))
    elif with_grad_normed:
        y_ref.backward(dy)
        y_tri.backward(dy)
    else:
        u_ref.backward(du)
        u_tri.backward(du)

    tol_rel = 1e-5 if act_dtype == torch.float32 else 1.5e-2
    res_exact = torch.equal(u_tri, u_ref)
    y_rel = _rel_l2(y_tri, y_ref)
    dh_rel = _rel_l2(h_tri.grad, h_ref.grad)
    dr_ok = True
    dr_rel = 0.0
    if residual_requires_grad:
        dr_rel = _rel_l2(r_tri.grad, r_ref.grad)
        dr_ok = dr_rel < tol_rel and r_tri.grad.dtype == r_ref.grad.dtype
    else:
        dr_ok = r_tri.grad is None
    dw_ok = True
    dw_rel = 0.0
    if w_ref is not None and weight_requires_grad and with_grad_normed:
        dw_rel = _rel_l2(w_tri.grad, w_ref.grad)
        dw_ok = dw_rel < tol_rel and w_tri.grad.dtype == w_ref.grad.dtype
    elif w_tri is not None and weight_requires_grad and not with_grad_normed:
        dw_ok = w_tri.grad is not None and torch.count_nonzero(w_tri.grad).item() == 0
    elif w_tri is not None:
        dw_ok = w_tri.grad is None

    dtype_ok = y_tri.dtype == y_ref.dtype and u_tri.dtype == u_ref.dtype and h_tri.grad.dtype == h_ref.grad.dtype
    log(
        f"{name}: res_exact={res_exact}, y_rel={y_rel:.3e}, dh_rel={dh_rel:.3e}, "
        f"dr_rel={dr_rel:.3e}, dw_rel={dw_rel:.3e}, dtype_ok={dtype_ok}"
    )
    return {
        f"{name}_fwd": res_exact and y_rel < tol_rel and dtype_ok,
        f"{name}_dh": dh_rel < tol_rel,
        f"{name}_dr": dr_ok,
        f"{name}_dw": dw_ok,
    }


def _check_nemotron_multilayer_gpu() -> dict[str, bool]:
    """Verify multi-layer NemotronHModel fused residual-norm parity and memory across GC modes on CUDA."""
    spec = next(s for s in LIGER_FAMILY_SPECS if "nemotron_h" in s.model_types)
    apply_fused_modules(nem_mod, spec, {"rms_norm": True})

    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=2688,
        intermediate_size=512,
        num_hidden_layers=6,
        layers_block_type=["linear_attention", "moe", "linear_attention", "full_attention", "moe", "moe"],
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=64,
        mamba_num_heads=16,
        mamba_head_dim=64,
        n_groups=4,
        ssm_state_size=16,
        conv_kernel=4,
        chunk_size=64,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        moe_shared_expert_intermediate_size=256,
        moe_latent_size=None,
        use_cache=False,
        attn_implementation="eager",
    )
    torch.manual_seed(7)
    model = NemotronHModel(cfg).to(device="cuda", dtype=torch.bfloat16)
    warm_model_rms_norm_kernels(model)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 128), device="cuda")
    loss_weight = torch.randn(2, 128, cfg.hidden_size, device="cuda", dtype=torch.float32)

    def run_mode(enabled: bool, ckpt_mask: list[bool], use_reentrant: bool, freeze_embed: bool, *, force_fusion: bool = True):
        prev = os.environ.get("HALO_BLACKWELL_RMS_NORM")
        prev_min = fused_rms_norm_mod._NATIVE_FUSED_MIN_ELEMENTS
        os.environ["HALO_BLACKWELL_RMS_NORM"] = "1" if enabled else "0"
        if force_fusion:
            fused_rms_norm_mod._NATIVE_FUSED_MIN_ELEMENTS = 0
        fused_calls = [0]
        orig_apply = nem_mod.NemotronHRMSNorm.forward

        def counting_forward(self_norm, hidden_states, residual=None):
            if residual is not None:
                fused_calls[0] += 1
            return orig_apply(self_norm, hidden_states, residual)

        nem_mod.NemotronHRMSNorm.forward = counting_forward
        try:
            model.zero_grad(set_to_none=True)
            model.embeddings.weight.requires_grad_(not freeze_embed)
            model.train()
            if any(ckpt_mask):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
                for layer, flag in zip(model.layers, ckpt_mask, strict=True):
                    layer.gradient_checkpointing = flag
            else:
                model.gradient_checkpointing_disable()
            torch.cuda.synchronize()
            base_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out = model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss = (out.float() * loss_weight).mean()
            loss.backward()
            torch.cuda.synchronize()
            peak_delta = torch.cuda.max_memory_allocated() - base_alloc
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            return out.detach().clone(), grads, peak_delta, fused_calls[0]
        finally:
            nem_mod.NemotronHRMSNorm.forward = orig_apply
            fused_rms_norm_mod._NATIVE_FUSED_MIN_ELEMENTS = prev_min
            if prev is None:
                os.environ.pop("HALO_BLACKWELL_RMS_NORM", None)
            else:
                os.environ["HALO_BLACKWELL_RMS_NORM"] = prev

    checks: dict[str, bool] = {}
    # Verify default element threshold skips small CPU-bound shapes on CUDA and admits large GPU-bound shapes.
    _, _, _, calls_small_default = run_mode(True, [False] * 6, True, False, force_fusion=False)
    x_big = torch.empty((4, 4096, 2688), device="cuda", dtype=torch.bfloat16)
    x_tiny = torch.empty((1, 4096, 2688), device="cuda", dtype=torch.bfloat16)
    checks["nemotron_small_skips_fusion"] = (
        calls_small_default == 0
        and should_use_fused_add_rms_norm(x_big, x_big, model.norm_f.weight)
        and not should_use_fused_add_rms_norm(x_tiny, x_tiny, model.norm_f.weight)
    )
    del x_big, x_tiny
    cases = [
        ("no_gc", [False] * 6, True, False, 6),
        ("selective_gc_reentrant", [True, False, True, False, False, False], True, False, 7),
        ("selective_gc_nonreentrant", [True, False, True, False, False, False], False, False, 7),
        ("full_gc_reentrant", [True] * 6, True, False, 1),
        ("lora_frozen_embed_selective", [True, False, True, False, False, False], True, True, 7),
    ]
    for label, mask, reentrant, freeze_embed, min_fused in cases:
        y_off, g_off, peak_off, calls_off = run_mode(False, mask, reentrant, freeze_embed)
        y_on, g_on, peak_on, calls_on = run_mode(True, mask, reentrant, freeze_embed)
        y_rel = _rel_l2(y_on, y_off)
        same_keys = set(g_on) == set(g_off)
        flat_off = torch.cat([g_off[k].float().reshape(-1) for k in sorted(g_off)])
        flat_on = torch.cat([g_on[k].float().reshape(-1) for k in sorted(g_on)])
        global_g_rel = _rel_l2(flat_on, flat_off)
        worst_k, max_g_rel = max(((k, _rel_l2(g_on[k], g_off[k])) for k in g_off), key=lambda kv: kv[1])
        mem_delta_mb = (peak_on - peak_off) / (1024**2)
        log(
            f"nemotron_{label}: calls={calls_off}->{calls_on}, y_rel={y_rel:.3e}, global_grad_rel={global_g_rel:.3e}, "
            f"max_grad_rel={max_g_rel:.3e} ({worst_k}), same_keys={same_keys}, peak_delta={mem_delta_mb:+.2f} MiB"
        )
        checks[f"nemotron_{label}_fused_called"] = calls_off == 0 and calls_on >= min_fused
        checks[f"nemotron_{label}_parity"] = same_keys and y_rel < 2e-2 and global_g_rel < 2e-2
        # Verify no persistent activation-memory regression (allowing tiny transient scratch jitter).
        checks[f"nemotron_{label}_mem"] = mem_delta_mb <= 8.0

    # Also verify exact fp32 per-parameter gradient parity under selective reentrant GC (eliminating bf16 routing noise).
    prev_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    model_fp32 = NemotronHModel(cfg).to(device="cuda", dtype=torch.float32)
    warm_model_rms_norm_kernels(model_fp32)
    prev = os.environ.get("HALO_BLACKWELL_RMS_NORM")
    prev_min = fused_rms_norm_mod._NATIVE_FUSED_MIN_ELEMENTS
    fused_rms_norm_mod._NATIVE_FUSED_MIN_ELEMENTS = 0
    try:
        fp32_out = {}
        for enabled in (False, True):
            os.environ["HALO_BLACKWELL_RMS_NORM"] = "1" if enabled else "0"
            model_fp32.zero_grad(set_to_none=True)
            model_fp32.train()
            model_fp32.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            for layer, flag in zip(model_fp32.layers, [True, False, True, False, False, False], strict=True):
                layer.gradient_checkpointing = flag
            out = model_fp32(input_ids=input_ids, use_cache=False).last_hidden_state
            (out * loss_weight).mean().backward()
            fp32_out[enabled] = (
                out.detach().clone(),
                {n: p.grad.detach().clone() for n, p in model_fp32.named_parameters() if p.grad is not None},
            )
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        fused_rms_norm_mod._NATIVE_FUSED_MIN_ELEMENTS = prev_min
        if prev is None:
            os.environ.pop("HALO_BLACKWELL_RMS_NORM", None)
        else:
            os.environ["HALO_BLACKWELL_RMS_NORM"] = prev
    y32_off, g32_off = fp32_out[False]
    y32_on, g32_on = fp32_out[True]
    y32_rel = _rel_l2(y32_on, y32_off)
    max_g32_rel = max(_rel_l2(g32_on[k], g32_off[k]) for k in g32_off)
    log(f"nemotron_selective_gc_fp32: y_rel={y32_rel:.3e}, max_grad_rel={max_g32_rel:.3e}")
    checks["nemotron_selective_gc_fp32_parity"] = set(g32_on) == set(g32_off) and y32_rel < 1e-5 and max_g32_rel < 1e-4
    return checks


def _check_empty_and_warmup() -> dict[str, bool]:
    x = torch.empty((0, 2688), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r = torch.empty((0, 2688), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(2688, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = fused_rms_norm(x, w, eps=1e-5, casting_mode="gemma")
    y.sum().backward()
    empty_ok = (
        y.shape == (0, 2688)
        and x.grad is not None
        and x.grad.shape == (0, 2688)
        and w.grad is not None
        and torch.count_nonzero(w.grad).item() == 0
    )

    x.grad = None
    w.grad = None
    y_add, r_out = fused_add_rms_norm(x, r, w, eps=1e-5, casting_mode="gemma")
    (y_add + r_out).sum().backward()
    empty_add_ok = (
        y_add.shape == (0, 2688)
        and r_out.shape == (0, 2688)
        and x.grad is not None
        and r.grad is not None
        and w.grad is not None
        and torch.count_nonzero(w.grad).item() == 0
    )

    warm_fused_rms_norm_kernels(2688, torch.device("cuda"), torch.bfloat16, casting_mode="gemma")
    warm_fused_rms_norm_kernels(4096, torch.device("cuda"), torch.bfloat16, casting_mode="llama")
    warm_fused_rms_norm_kernels(128, torch.device("cuda"), torch.bfloat16, has_weight=False)
    torch.cuda.synchronize()
    return {"empty_ok": empty_ok and empty_add_ok, "warmup_ok": True}


@gpu_test_main(min_world_size=1, prefix="fused_rms_norm")
def run(_ctx):
    checks = {}
    # Split-tail non-pow2 (Nemotron H=2688 = 2048 + 640) in gemma, llama, none, offset=1.0, mixed weight, frozen, weightless
    checks.update(
        _check_parity(
            "nemotron_2688_gemma_bf16",
            shape=(4096, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="gemma",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_llama_bf16",
            shape=(4096, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="llama",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_none_bf16",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="none",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_offset1",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            offset=1.0,
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_w_fp32_gemma",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            casting_mode="gemma",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_w_fp32_llama",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            casting_mode="llama",
        )
    )
    checks.update(
        _check_parity(
            "nemotron_2688_frozen_w",
            shape=(2048, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            weight_requires_grad=False,
        )
    )
    checks.update(
        _check_parity("nemotron_2688_weightless", shape=(2048, 2688), act_dtype=torch.bfloat16, weight_dtype=None)
    )
    # Even split-tail (H=3072 = 2048 + 1024)
    checks.update(
        _check_parity(
            "split_even_3072_bf16", shape=(2048, 3072), act_dtype=torch.bfloat16, weight_dtype=torch.bfloat16
        )
    )
    # Single-tile pow2 (H=4096) and single-tile ragged (H=3840 Gemma 4, H=96 QK norm) + fp16 + fp32 + 3D non-contiguous
    checks.update(
        _check_parity(
            "pow2_4096_gemma_bf16", shape=(4096, 4096), act_dtype=torch.bfloat16, weight_dtype=torch.bfloat16
        )
    )
    checks.update(
        _check_parity(
            "pow2_4096_llama_fp16",
            shape=(1024, 4096),
            act_dtype=torch.float16,
            weight_dtype=torch.float16,
            casting_mode="llama",
        )
    )
    checks.update(
        _check_parity("gemma4_3840_bf16", shape=(2048, 3840), act_dtype=torch.bfloat16, weight_dtype=torch.bfloat16)
    )
    checks.update(
        _check_parity(
            "small_96_fp32",
            shape=(8, 16, 96),
            act_dtype=torch.float32,
            weight_dtype=torch.float32,
            non_contiguous=True,
        )
    )
    checks.update(_check_casting_mode_distinction())
    checks.update(_check_native_routing_and_env_toggle())
    checks.update(_check_empty_and_warmup())
    # Fused residual-add + RMSNorm parity across split-tail, single-tile, dtypes, casting modes, and grad patterns
    checks.update(
        _check_add_parity(
            "add_nemotron_2688_gemma_bf16",
            shape=(4096, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="gemma",
        )
    )
    checks.update(
        _check_add_parity(
            "add_nemotron_2688_llama_bf16",
            shape=(2048, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            casting_mode="llama",
        )
    )
    checks.update(
        _check_add_parity(
            "add_nemotron_2688_offset1",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            offset=1.0,
        )
    )
    checks.update(
        _check_add_parity(
            "add_nemotron_2688_frozen_w",
            shape=(2048, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            weight_requires_grad=False,
        )
    )
    checks.update(
        _check_add_parity(
            "add_nemotron_2688_frozen_res",
            shape=(2048, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            residual_requires_grad=False,
        )
    )
    checks.update(
        _check_add_parity(
            "add_nemotron_2688_norm_f_no_grad_res",
            shape=(2048, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            with_grad_residual=False,
        )
    )
    checks.update(
        _check_add_parity(
            "add_nemotron_2688_only_grad_res",
            shape=(1024, 2688),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            with_grad_normed=False,
        )
    )
    checks.update(
        _check_add_parity(
            "add_split_even_3072_bf16",
            shape=(2048, 3072),
            act_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
        )
    )
    checks.update(
        _check_add_parity(
            "add_pow2_4096_fp16",
            shape=(1024, 4096),
            act_dtype=torch.float16,
            weight_dtype=torch.float16,
            casting_mode="gemma",
        )
    )
    checks.update(
        _check_add_parity(
            "add_small_96_fp32_noncontig",
            shape=(8, 16, 96),
            act_dtype=torch.float32,
            weight_dtype=torch.float32,
            non_contiguous=True,
        )
    )
    checks.update(_check_nemotron_multilayer_gpu())
    return {"checks": checks}


if __name__ == "__main__":
    run()
