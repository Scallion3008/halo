#!/usr/bin/env python
"""GPU parity, saved-activation pruning, warm-up single-binary, and end-to-end ``EPNemotronHMoELayer`` tests for
``halo.kernels.moe_router``."""

from __future__ import annotations

from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels import moe_router as moe_router_mod
from halo.kernels.moe_router import (
    bf16_to_fp32_linear,
    fused_sigmoid_topk_router,
    fused_sigmoid_topk_routing,
    warm_sigmoid_topk_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.parallelism import single_process_ep_config

DEV = "cuda"


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def _eager_router_ref(
    flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool,
    scaling_factor: float,
    eps: float = 1e-20,
    sorted_topk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        logits = F.linear(flat.float(), weight.float())
    scores = logits.sigmoid()
    sel = scores + bias.float() if bias is not None else scores
    topk_idx = torch.topk(sel, k=top_k, dim=-1, sorted=sorted_topk)[1]
    topk_weights = scores.gather(1, topk_idx)
    if norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + eps)
    topk_weights = topk_weights * scaling_factor
    return logits, topk_idx, topk_weights


def test_bf16_to_fp32_linear_parity_pruning_and_edges():
    for shape in ((1, 5, 3), (17, 33, 7), (4096, 2688, 128)):
        n_tokens, hidden, num_experts = shape
        gen = torch.Generator(device=DEV).manual_seed(n_tokens + hidden + num_experts)
        base_x = torch.randn(n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16)
        base_w = torch.randn(num_experts, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.05
        grad_out = torch.randn(n_tokens, num_experts, generator=gen, device=DEV, dtype=torch.float32)

        x_f, w_f = base_x.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
        x_r, w_r = base_x.clone().requires_grad_(True), base_w.clone().requires_grad_(True)

        saved_f: list[torch.Tensor] = []
        with (
            torch.amp.autocast("cuda", dtype=torch.bfloat16),
            torch.autograd.graph.saved_tensors_hooks(lambda t: saved_f.append(t) or t, lambda t: t),
        ):
            out_f = bf16_to_fp32_linear(x_f, w_f)
        with torch.amp.autocast("cuda", enabled=False):
            out_r = F.linear(x_r.float(), w_r.float())

        assert out_f.dtype == torch.float32
        assert not any(t.dtype == torch.float32 and t.shape == (n_tokens, hidden) for t in saved_f)
        assert fro_rel_err(out_f, out_r) < 1e-4, shape

        out_f.backward(grad_out)
        out_r.backward(grad_out)
        assert x_f.grad.dtype == torch.bfloat16 and w_f.grad.dtype == torch.bfloat16
        assert fro_rel_err(x_f.grad, x_r.grad) < 2e-3, (shape, "dx")
        assert fro_rel_err(w_f.grad, w_r.grad) < 2e-3, (shape, "dw")

    # Frozen branches + empty batch
    base_x = torch.randn(32, 128, device=DEV, dtype=torch.bfloat16)
    base_w = torch.randn(16, 128, device=DEV, dtype=torch.bfloat16) * 0.05
    grad_out = torch.randn(32, 16, device=DEV, dtype=torch.float32)

    x_only = base_x.clone().requires_grad_(True)
    w_frozen = base_w.clone().requires_grad_(False)
    bf16_to_fp32_linear(x_only, w_frozen).backward(grad_out)
    assert x_only.grad is not None and w_frozen.grad is None

    x_frozen = base_x.clone().requires_grad_(False)
    w_only = base_w.clone().requires_grad_(True)
    bf16_to_fp32_linear(x_frozen, w_only).backward(grad_out)
    assert x_frozen.grad is None and w_only.grad is not None

    e_x = torch.empty(0, 128, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    e_w = base_w.clone().requires_grad_(True)
    e_out = bf16_to_fp32_linear(e_x, e_w)
    assert e_out.shape == (0, 16) and e_out.dtype == torch.float32
    e_out.sum().backward()
    assert e_x.grad.shape == (0, 128) and torch.all(e_w.grad == 0)


def test_fused_sigmoid_topk_routing_parity_pruning_and_edges():
    cases = [
        (17, 4, 2, True, True, 1.0, 1e-20),
        (64, 7, 3, False, True, 2.5, 0.0),
        (257, 128, 6, True, True, 2.5, 1e-20),
        (129, 128, 6, True, False, 2.5, 1e-20),
        (65, 256, 8, False, False, 1.8, 0.0),
        (33, 384, 8, True, True, 2.0, 1e-20),
    ]
    for n_tokens, num_experts, top_k, with_bias, norm_topk_prob, scale, eps in cases:
        gen = torch.Generator(device=DEV).manual_seed(n_tokens + num_experts + top_k)
        wide_logits = torch.randn(n_tokens, num_experts + 13, generator=gen, device=DEV, dtype=torch.float32)
        base_logits = wide_logits[:, :num_experts]  # strided!
        bias = torch.randn(num_experts, generator=gen, device=DEV, dtype=torch.float32) * 0.1 if with_bias else None
        grad_per_expert = torch.randn(n_tokens, num_experts, generator=gen, device=DEV, dtype=torch.float32)

        l_f = base_logits.clone().detach().requires_grad_(True)
        l_r = base_logits.clone().detach().requires_grad_(True)

        saved_f: list[torch.Tensor] = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_f.append(t) or t, lambda t: t):
            idx_f, tw_f = fused_sigmoid_topk_routing(
                l_f, bias, top_k=top_k, norm_topk_prob=norm_topk_prob, scaling_factor=scale, eps=eps
            )
        scores_r = l_r.sigmoid()
        sel_r = scores_r + bias if bias is not None else scores_r
        idx_r = torch.topk(sel_r, k=top_k, dim=-1, sorted=True)[1]
        tw_r = scores_r.gather(1, idx_r)
        if norm_topk_prob:
            tw_r = tw_r / (tw_r.sum(dim=-1, keepdim=True) + eps)
        tw_r = tw_r * scale

        assert idx_f.dtype == torch.int64 and tw_f.dtype == torch.float32
        assert not any(t.shape == (n_tokens, num_experts) for t in saved_f), "full [N, E] tensor must not be saved"
        assert torch.equal(idx_f, idx_r), (n_tokens, num_experts, top_k)
        assert max_abs_rel_err(tw_f, tw_r) < 1e-5

        # Strided upstream grad
        wide_gw = torch.empty(n_tokens, top_k + 5, device=DEV, dtype=torch.float32)
        wide_gw[:, :top_k] = grad_per_expert.gather(1, idx_f)
        tw_f.backward(wide_gw[:, :top_k])
        tw_r.backward(grad_per_expert.gather(1, idx_r))
        assert max_abs_rel_err(l_f.grad, l_r.grad) < 1e-5

    # Empty N=0
    e_l = torch.empty(0, 128, device=DEV, dtype=torch.float32, requires_grad=True)
    e_idx, e_tw = fused_sigmoid_topk_routing(e_l, None, top_k=6, norm_topk_prob=True, scaling_factor=2.5)
    assert e_idx.shape == (0, 6) and e_tw.shape == (0, 6)
    e_tw.sum().backward()
    assert e_l.grad.shape == (0, 128)


def test_fused_sigmoid_topk_router_nemotron_shapes_and_pruning():
    hidden, num_experts, top_k = 2688, 128, 6
    scale, eps = 2.5, 1e-20

    for n_tokens in (4096, 32768, 49152):
        gen = torch.Generator(device=DEV).manual_seed(n_tokens)
        base_x = torch.randn(n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16)
        base_w = torch.randn(num_experts, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.05
        bias = torch.randn(num_experts, generator=gen, device=DEV, dtype=torch.float32) * 0.05
        grad_per_expert = torch.randn(n_tokens, num_experts, generator=gen, device=DEV, dtype=torch.float32)

        x_f, w_f = base_x.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
        x_r, w_r = base_x.clone().requires_grad_(True), base_w.clone().requires_grad_(True)

        saved_f: list[torch.Tensor] = []
        with (
            torch.amp.autocast("cuda", dtype=torch.bfloat16),
            torch.autograd.graph.saved_tensors_hooks(lambda t: saved_f.append(t) or t, lambda t: t),
        ):
            idx_f, tw_f = fused_sigmoid_topk_router(
                x_f, w_f, bias, top_k=top_k, norm_topk_prob=True, scaling_factor=scale, eps=eps
            )
        _, idx_r, tw_r = _eager_router_ref(
            x_r, w_r, bias, top_k=top_k, norm_topk_prob=True, scaling_factor=scale, eps=eps, sorted_topk=True
        )

        # Saved activation pruning: no fp32 [N, H] copy, no [N, E] logits or scores!
        assert not any(t.dtype == torch.float32 and t.shape == (n_tokens, hidden) for t in saved_f)
        assert not any(t.shape == (n_tokens, num_experts) for t in saved_f)

        matched_set = (idx_f.sort(dim=-1).values == idx_r.sort(dim=-1).values).all(dim=-1)
        exact_order = (idx_f == idx_r).all(dim=-1)
        assert matched_set.float().mean().item() >= 0.9999, f"N={n_tokens}: set match below 99.99%"
        assert fro_rel_err(tw_f[exact_order], tw_r[exact_order]) < 1e-5, f"N={n_tokens}: topk_w"

        tw_f.backward(grad_per_expert.gather(1, idx_f))
        tw_r.backward(grad_per_expert.gather(1, idx_r))
        assert x_f.grad.dtype == torch.bfloat16 and w_f.grad.dtype == torch.bfloat16
        assert fro_rel_err(x_f.grad[matched_set], x_r.grad[matched_set]) < 5e-4, f"N={n_tokens}: dx"
        assert fro_rel_err(w_f.grad, w_r.grad) < 5e-3, f"N={n_tokens}: dw"


def test_single_compile_serves_all_shapes_and_flags():
    fwd_k = moe_router_mod._sigmoid_topk_fwd_kernel
    bwd_k = moe_router_mod._sigmoid_topk_bwd_kernel
    num_experts, top_k, hidden = 128, 6, 256

    fwd_k.device_caches.clear()
    bwd_k.device_caches.clear()
    warm_sigmoid_topk_kernels(num_experts, top_k, device=torch.device(DEV), split_bf16=True, hidden_dim=hidden)
    warm_sigmoid_topk_kernels(num_experts, top_k, device=torch.device(DEV), split_bf16=False)
    warm = (_compiled_binaries(fwd_k), _compiled_binaries(bwd_k))
    assert warm == (1, 2), f"expected 1 fwd + 2 bwd (split/dense) binaries, got {warm}"

    w = torch.randn(num_experts, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(num_experts, device=DEV, dtype=torch.float32) * 0.05
    for n_tokens in (1, 17, 64, 513):
        for b in (bias, None):
            for norm in (True, False):
                for scale in (1.0, 2.5):
                    x = torch.randn(n_tokens, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                    _, tw = fused_sigmoid_topk_router(
                        x, w, b, top_k=top_k, norm_topk_prob=norm, scaling_factor=scale, eps=1e-20
                    )
                    tw.sum().backward()

                    logits = torch.randn(n_tokens, num_experts, device=DEV, dtype=torch.float32, requires_grad=True)
                    _, tw2 = fused_sigmoid_topk_routing(
                        logits,
                        b,
                        top_k=top_k,
                        norm_topk_prob=norm,
                        scaling_factor=scale,
                        eps=0.0 if not norm else 1e-20,
                    )
                    tw2.sum().backward()
    assert (_compiled_binaries(fwd_k), _compiled_binaries(bwd_k)) == warm


def _build_nemotron_layer(
    num_experts: int,
    hidden: int,
    mid: int,
    top_k: int,
    *,
    latent: int | None,
    fp32_router: bool,
) -> EPNemotronHMoELayer:
    torch.manual_seed(7)
    cfg = NemotronHConfig(
        vocab_size=64,
        hidden_size=hidden,
        intermediate_size=2 * mid,
        moe_intermediate_size=mid,
        moe_shared_expert_intermediate_size=2 * mid,
        moe_latent_size=latent,
        n_routed_experts=num_experts,
        num_experts_per_tok=top_k,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        mlp_hidden_act="relu2",
        layers_block_type=["moe"],
    )
    block = NemotronHMoE(cfg, layer_idx=0)
    with torch.no_grad():
        for p in block.parameters():
            nn.init.normal_(p, std=0.05)
        block.gate.e_score_correction_bias.copy_(torch.linspace(-0.08, 0.08, num_experts))
    ep_cfg = single_process_ep_config(
        num_experts, use_grouped_gemm=True, experts_fsdp_managed=False, fp32_router=fp32_router
    )
    return EPNemotronHMoELayer(block.to(DEV, torch.bfloat16), ep_cfg).to(DEV)


def test_ep_nemotron_h_router_end_to_end_warmup_replay_and_fp32_router():
    num_experts, hidden, mid, top_k = 16, 256, 192, 4
    fwd_k = moe_router_mod._sigmoid_topk_fwd_kernel
    bwd_k = moe_router_mod._sigmoid_topk_bwd_kernel

    for label, latent, fp32_router in (
        ("bf16_router", None, False),
        ("bf16_router_latent", 128, False),
        ("fp32_router", None, True),
    ):
        fused_layer = _build_nemotron_layer(num_experts, hidden, mid, top_k, latent=latent, fp32_router=fp32_router)
        ref_layer = _build_nemotron_layer(num_experts, hidden, mid, top_k, latent=latent, fp32_router=fp32_router)
        wire_dim = latent or hidden

        fwd_k.device_caches.clear()
        bwd_k.device_caches.clear()
        fused_layer._warm_expert_kernels(torch.device(DEV), torch.bfloat16, wire_dim, top_k)
        warm = (_compiled_binaries(fwd_k), _compiled_binaries(bwd_k))
        assert warm == (1, 1), f"{label}: warm binaries={warm}"

        for n_tokens in (17, 64):
            gen = torch.Generator(device=DEV).manual_seed(n_tokens + 100)
            base_x = torch.randn(1, n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.5
            grad_out = torch.randn(1, n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16)

            fused_layer.zero_grad()
            ref_layer.zero_grad()
            x_f = base_x.clone().requires_grad_(True)
            x_r = base_x.clone().requires_grad_(True)

            saved_fused: list[torch.Tensor] = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_fused.append(t) or t, lambda t: t):
                out_f = fused_layer(x_f)
            out_f.backward(grad_out)

            saved_ref: list[torch.Tensor] = []
            with (
                patch.object(moe_router_mod, "_FUSED_MOE_ROUTER_ENABLED", False),
                torch.autograd.graph.saved_tensors_hooks(lambda t: saved_ref.append(t) or t, lambda t: t),
            ):
                out_r = ref_layer(x_r)
            out_r.backward(grad_out)

            if not fp32_router:
                assert not any(t.dtype == torch.float32 and t.shape == (n_tokens, hidden) for t in saved_fused), (
                    f"{label}: flat.float() was saved"
                )
            assert not any(t.shape == (n_tokens, num_experts) for t in saved_fused), (
                f"{label}: [N, E] router tensor was saved"
            )

            assert fro_rel_err(out_f, out_r) < 1e-2, f"{label} n={n_tokens} out"
            assert fro_rel_err(x_f.grad, x_r.grad) < 2e-2, f"{label} n={n_tokens} x.grad"
            assert fused_layer.gate.weight.grad.dtype == fused_layer.gate.weight.dtype
            assert fro_rel_err(fused_layer.gate.weight.grad, ref_layer.gate.weight.grad) < 2e-2, (
                f"{label} n={n_tokens} gate.weight.grad"
            )

        assert (_compiled_binaries(fwd_k), _compiled_binaries(bwd_k)) == warm, (
            f"{label}: compiled new router kernel past warm-up"
        )

    # Routing replay armed falls back cleanly while still computing exact gradients.
    layer = _build_nemotron_layer(num_experts, hidden, mid, top_k, latent=None, fp32_router=False)
    n_tokens = 32
    x = torch.randn(1, n_tokens, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    forced = torch.arange(top_k, device=DEV).unsqueeze(0).expand(n_tokens, top_k).clone()
    layer._forced_topk_indices = forced
    layer._forced_cursor = 0
    layer.zero_grad()
    out = layer(x)
    out.sum().backward()
    assert x.grad is not None and layer.gate.weight.grad is not None
    assert layer.gate.weight.grad[:top_k].abs().max().item() > 0.0
    assert torch.all(layer.gate.weight.grad[top_k:] == 0)


@gpu_test_main(exact_world_size=1, prefix="moe_router", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "bf16_to_fp32_linear_parity_pruning_and_edges", test_bf16_to_fp32_linear_parity_pruning_and_edges
    )
    record_check(
        checks,
        "fused_sigmoid_topk_routing_parity_pruning_and_edges",
        test_fused_sigmoid_topk_routing_parity_pruning_and_edges,
    )
    record_check(
        checks,
        "fused_sigmoid_topk_router_nemotron_shapes_and_pruning",
        test_fused_sigmoid_topk_router_nemotron_shapes_and_pruning,
    )
    record_check(checks, "single_compile_serves_all_shapes_and_flags", test_single_compile_serves_all_shapes_and_flags)
    record_check(
        checks,
        "ep_nemotron_h_router_end_to_end_warmup_replay_and_fp32_router",
        test_ep_nemotron_h_router_end_to_end_warmup_replay_and_fp32_router,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
