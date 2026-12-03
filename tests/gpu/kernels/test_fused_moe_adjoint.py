#!/usr/bin/env python
"""Linear-adjoint fused ``GLU -> down_proj -> MoEWeightedUnpermute`` and conditional ``sorted_tokens`` recompute
match the unfused path forward and backward across packed/separate layouts, ``w=0``, frozen weights/routers,
empty dispatch, strided gradients, ``fp32_experts``, and single-binary EP warm-up.
"""

from unittest.mock import patch

import torch
import torch.nn as nn
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.distributed.expert_parallel.moe_layer import compute as compute_mod
from halo.distributed.expert_parallel.moe_layer.compute import _FusedGluDownUnpermute
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import gather_dual_grouped_mm, gather_grouped_mm, grouped_mm
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.parallelism import single_process_ep_config

DEV = "cuda"


def _make_routing(n_tokens: int, num_experts: int, top_k: int, seed: int):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    scores = torch.randn(n_tokens, num_experts, generator=gen, device=DEV)
    experts = scores.topk(top_k, dim=-1).indices
    flat_e = experts.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_token_idx = order // top_k
    counts = torch.bincount(sorted_e, minlength=num_experts)
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)
    return experts, sorted_token_idx, offs, inv_map


def _unfused_forward(gate_or_gu, up_or_none, down_w, weights, sorted_token_idx, inv_map, offs, combine):
    h = combine.packed(gate_or_gu) if up_or_none is None else combine(gate_or_gu, up_or_none)
    expert_out = grouped_mm(h, down_w, offs=offs)
    return MoEWeightedUnpermute.apply(expert_out.contiguous(), weights, sorted_token_idx, inv_map)


def test_fused_glu_down_unpermute_matches_unfused_packed_and_separate():
    n_tokens, num_experts, top_k, hidden, mid = 96, 4, 2, 128, 192
    _, sorted_token_idx, offs, inv_map = _make_routing(n_tokens, num_experts, top_k, seed=0)
    n_sorted = sorted_token_idx.numel()

    for combine in (GluCombine.gelu_tanh(), GluCombine.silu()):
        for packed in (True, False):
            gen = torch.Generator(device=DEV).manual_seed(11 if packed else 17)
            base_gu = torch.randn(n_sorted, 2 * mid, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.5
            base_down = torch.randn(num_experts, mid, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.1
            base_w = torch.randn(n_sorted, generator=gen, device=DEV, dtype=torch.bfloat16)
            base_w[::9] = 0.0  # Zero-weight rows must still receive exact nonzero grad_weights.
            grad_out = torch.randn(n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16)

            if packed:
                a_f, b_f = base_gu.clone().requires_grad_(True), None
                a_u, b_u = base_gu.clone().requires_grad_(True), None
            else:
                a_f = base_gu[:, :mid].contiguous().requires_grad_(True)
                b_f = base_gu[:, mid:].contiguous().requires_grad_(True)
                a_u = base_gu[:, :mid].contiguous().requires_grad_(True)
                b_u = base_gu[:, mid:].contiguous().requires_grad_(True)
            dw_f, w_f = base_down.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
            dw_u, w_u = base_down.clone().requires_grad_(True), base_w.clone().requires_grad_(True)

            out_f = _FusedGluDownUnpermute.apply(a_f, b_f, dw_f, w_f, sorted_token_idx, inv_map, offs, combine)
            out_u = _unfused_forward(a_u, b_u, dw_u, w_u, sorted_token_idx, inv_map, offs, combine)
            assert torch.equal(out_f, out_u), f"forward mismatch for {combine.name} packed={packed}"

            out_f.backward(grad_out)
            out_u.backward(grad_out)

            assert fro_rel_err(a_f.grad, a_u.grad) < 2e-2, (combine.name, packed, "a_grad")
            if not packed:
                assert fro_rel_err(b_f.grad, b_u.grad) < 2e-2, (combine.name, packed, "b_grad")
            assert fro_rel_err(dw_f.grad, dw_u.grad) < 2e-2, (combine.name, packed, "down_w_grad")
            assert fro_rel_err(w_f.grad, w_u.grad) < 2e-2, (combine.name, packed, "w_grad")
            assert w_f.grad[::9].abs().max().item() > 0.0, "w=0 rows must still accumulate grad_weights"


def test_saved_activation_pruning_drops_expert_out_and_glu_out():
    # Pairwise-distinct widths (hidden=384, mid=128, 2*mid=256) so expert_out, glu_out, and gate_up never collide.
    n_tokens, num_experts, top_k, hidden, mid = 128, 4, 4, 384, 128
    _, sorted_token_idx, offs, inv_map = _make_routing(n_tokens, num_experts, top_k, seed=3)
    n_sorted = sorted_token_idx.numel()
    gu = torch.randn(n_sorted, 2 * mid, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    down = torch.randn(num_experts, mid, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = torch.rand(n_sorted, device=DEV, dtype=torch.bfloat16, requires_grad=True)

    saved_unfused: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_unfused.append(t) or t, lambda t: t):
        _unfused_forward(gu, None, down, w, sorted_token_idx, inv_map, offs, GluCombine.gelu_tanh())

    saved_fused: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_fused.append(t) or t, lambda t: t):
        _FusedGluDownUnpermute.apply(gu, None, down, w, sorted_token_idx, inv_map, offs, GluCombine.gelu_tanh())

    unfused_shapes = {tuple(t.shape) for t in saved_unfused}
    fused_shapes = {tuple(t.shape) for t in saved_fused}
    assert (n_sorted, hidden) in unfused_shapes and (n_sorted, mid) in unfused_shapes
    assert (n_sorted, hidden) not in fused_shapes, "expert_out must not be saved"
    assert (n_sorted, mid) not in fused_shapes, "glu_out must not be saved"

    unfused_bytes = sum(t.numel() * t.element_size() for t in {id(t): t for t in saved_unfused}.values())
    fused_bytes = sum(t.numel() * t.element_size() for t in {id(t): t for t in saved_fused}.values())
    expected_saving = n_sorted * (hidden + mid) * gu.element_size()
    assert unfused_bytes - fused_bytes == expected_saving, (unfused_bytes - fused_bytes, expected_saving)


def test_frozen_branches_and_strided_grad_out():
    n_tokens, num_experts, top_k, hidden, mid = 64, 4, 2, 128, 192
    _, sorted_token_idx, offs, inv_map = _make_routing(n_tokens, num_experts, top_k, seed=5)
    n_sorted = sorted_token_idx.numel()
    gen = torch.Generator(device=DEV).manual_seed(5)
    base_gu = torch.randn(n_sorted, 2 * mid, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.5
    base_down = torch.randn(num_experts, mid, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.1
    base_w = torch.rand(n_sorted, generator=gen, device=DEV, dtype=torch.bfloat16)
    wide_grad = torch.randn(n_tokens, hidden + 64, generator=gen, device=DEV, dtype=torch.bfloat16)
    grad_strided = wide_grad[:, :hidden]
    grad_contig = grad_strided.contiguous()
    assert grad_strided.stride() == (hidden + 64, 1)

    def run(*, gu_grad: bool, down_grad: bool, w_grad: bool, grad: torch.Tensor):
        gu = base_gu.clone().requires_grad_(gu_grad)
        dw = base_down.clone().requires_grad_(down_grad)
        w = base_w.clone().requires_grad_(w_grad)
        out = _FusedGluDownUnpermute.apply(gu, None, dw, w, sorted_token_idx, inv_map, offs, GluCombine.gelu_tanh())
        out.backward(grad)
        return gu.grad, dw.grad, w.grad

    full_gu, full_dw, full_w = run(gu_grad=True, down_grad=True, w_grad=True, grad=grad_contig)
    strided_gu, strided_dw, strided_w = run(gu_grad=True, down_grad=True, w_grad=True, grad=grad_strided)
    assert torch.equal(strided_gu, full_gu)
    assert torch.equal(strided_dw, full_dw)
    assert torch.equal(strided_w, full_w)

    # Frozen down_proj (attention-only LoRA): skips h_weighted and down_w GEMM, keeps exact gu/w grads.
    f_gu, f_dw, f_w = run(gu_grad=True, down_grad=False, w_grad=True, grad=grad_contig)
    assert f_dw is None and torch.equal(f_gu, full_gu) and torch.equal(f_w, full_w)

    # Frozen weights (frozen router): keeps exact gu/down_w grads.
    nw_gu, nw_dw, nw_w = run(gu_grad=True, down_grad=True, w_grad=False, grad=grad_contig)
    assert nw_w is None and torch.equal(nw_gu, full_gu) and torch.equal(nw_dw, full_dw)

    # Only down_proj trainable (no u GEMM needed).
    only_gu, only_dw, only_w = run(gu_grad=False, down_grad=True, w_grad=False, grad=grad_contig)
    assert only_gu is None and only_w is None and fro_rel_err(only_dw, full_dw) < 1e-2


def test_empty_dispatch_n_sorted_zero():
    n_tokens, num_experts, top_k, hidden, mid = 16, 4, 2, 128, 64
    sorted_token_idx = torch.empty(0, dtype=torch.long, device=DEV)
    offs = torch.zeros(num_experts, dtype=torch.int32, device=DEV)
    inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)

    gu = torch.empty(0, 2 * mid, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    dw = torch.randn(num_experts, mid, hidden, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w = torch.empty(0, device=DEV, dtype=torch.bfloat16, requires_grad=True)

    out = _FusedGluDownUnpermute.apply(gu, None, dw, w, sorted_token_idx, inv_map, offs, GluCombine.gelu_tanh())
    assert out.shape == (n_tokens, hidden) and torch.all(out == 0)
    out.sum().backward()
    assert gu.grad.shape == (0, 2 * mid)
    assert w.grad.shape == (0,)
    assert dw.grad.shape == dw.shape and torch.isfinite(dw.grad).all() and torch.all(dw.grad == 0)


def test_gather_grouped_mm_cuda_parity():
    n_tokens, num_experts, top_k, hidden, mid = 64, 4, 4, 128, 128
    _, sorted_token_idx, offs, inv_map = _make_routing(n_tokens, num_experts, top_k, seed=9)
    gen = torch.Generator(device=DEV).manual_seed(9)
    base_tok = torch.randn(n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.5
    base_gw = torch.randn(num_experts, hidden, mid, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.1
    base_uw = torch.randn(num_experts, hidden, mid, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.1
    grad_g = torch.randn(sorted_token_idx.numel(), mid, generator=gen, device=DEV, dtype=torch.bfloat16)
    grad_u = torch.randn(sorted_token_idx.numel(), mid, generator=gen, device=DEV, dtype=torch.bfloat16)

    # Single weight.
    t1, w1 = base_tok.clone().requires_grad_(True), base_gw.clone().requires_grad_(True)
    out1 = gather_grouped_mm(t1, w1, sorted_token_idx, inv_map, offs=offs)
    out1.backward(grad_g)
    t_ref, w_ref = base_tok.clone().requires_grad_(True), base_gw.clone().requires_grad_(True)
    out_ref = grouped_mm(t_ref.index_select(0, sorted_token_idx), w_ref, offs=offs)
    out_ref.backward(grad_g)
    assert torch.equal(out1, out_ref)
    assert fro_rel_err(t1.grad, t_ref.grad) < 1e-2
    assert torch.equal(w1.grad, w_ref.grad)

    # Dual weight (separate gate_proj + up_proj).
    td = base_tok.clone().requires_grad_(True)
    gwd, uwd = base_gw.clone().requires_grad_(True), base_uw.clone().requires_grad_(True)
    gd, ud = gather_dual_grouped_mm(td, gwd, uwd, sorted_token_idx, inv_map, offs=offs)
    torch.autograd.backward((gd, ud), (grad_g, grad_u))
    tr = base_tok.clone().requires_grad_(True)
    gwr, uwr = base_gw.clone().requires_grad_(True), base_uw.clone().requires_grad_(True)
    st = tr.index_select(0, sorted_token_idx)
    gr, ur = grouped_mm(st, gwr, offs=offs), grouped_mm(st, uwr, offs=offs)
    torch.autograd.backward((gr, ur), (grad_g, grad_u))
    assert torch.equal(gd, gr) and torch.equal(ud, ur)
    assert fro_rel_err(td.grad, tr.grad) < 1e-2
    assert torch.equal(gwd.grad, gwr.grad) and torch.equal(uwd.grad, uwr.grad)


def _build_gemma4_layer(
    num_experts: int, hidden: int, mid: int, top_k: int, *, fp32_experts: bool
) -> EPGemma4MoELayer:
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=hidden,
        intermediate_size=2 * mid,
        moe_intermediate_size=mid,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=num_experts,
        top_k_experts=top_k,
    )
    experts = Gemma4TextExperts(cfg)
    for p in experts.parameters():
        nn.init.normal_(p, std=0.05)
    ep_cfg = single_process_ep_config(
        num_experts, use_grouped_gemm=True, experts_fsdp_managed=False, fp32_experts=fp32_experts
    )
    return EPGemma4MoELayer(experts.to(DEV, torch.bfloat16), ep_cfg).to(DEV)


def _build_qwen3_layer(num_experts: int, hidden: int, mid: int, top_k: int) -> EPQwen3MoELayer:
    torch.manual_seed(1)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=hidden,
        intermediate_size=2 * mid,
        moe_intermediate_size=mid,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        hidden_act="silu",
    )
    block = Qwen3MoeSparseMoeBlock(cfg)
    for p in block.parameters():
        nn.init.normal_(p, std=0.05)
    ep_cfg = single_process_ep_config(
        num_experts, use_grouped_gemm=True, experts_fsdp_managed=False, fp32_experts=False
    )
    return EPQwen3MoELayer(block.to(DEV, torch.bfloat16), ep_cfg).to(DEV)


def test_ep_layers_end_to_end_recompute_fp32_experts_and_warmup():
    """Real EPGemma4MoELayer (fused gate_up, bf16 & fp32_experts) and EPQwen3MoELayer (separate gate/up) match
    the unfused path, prune saved activations under recompute, and compile zero new kernels past warm-up."""
    num_experts, hidden, mid, top_k = 4, 128, 192, 2
    kernel = fused_glu._glu_bwd_weighted_kernel

    for label, factory in (
        ("gemma4_bf16", lambda: _build_gemma4_layer(num_experts, hidden, mid, top_k, fp32_experts=False)),
        ("gemma4_fp32_experts", lambda: _build_gemma4_layer(num_experts, hidden, mid, top_k, fp32_experts=True)),
        ("qwen3_separate_glu", lambda: _build_qwen3_layer(num_experts, hidden, mid, top_k)),
    ):
        fused_layer = factory()
        ref_layer = factory()

        kernel.device_caches.clear()
        fused_layer._warm_expert_kernels(torch.device(DEV), torch.bfloat16, hidden, top_k)
        warm_binaries = len(kernel.device_caches[torch.cuda.current_device()][0])
        assert warm_binaries > 0, f"{label}: warm-up did not compile _glu_bwd_weighted_kernel"

        for n_tokens in (17, 64):
            experts, _, _, _ = _make_routing(n_tokens, num_experts, top_k, seed=n_tokens)
            gen = torch.Generator(device=DEV).manual_seed(n_tokens + 100)
            base_x = torch.randn(n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16) * 0.5
            base_w = torch.rand(n_tokens, top_k, generator=gen, device=DEV, dtype=torch.float32)
            grad_out = torch.randn(n_tokens, hidden, generator=gen, device=DEV, dtype=torch.bfloat16)

            fused_layer.zero_grad()
            ref_layer.zero_grad()
            x_f, w_f = base_x.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
            x_r, w_r = base_x.clone().requires_grad_(True), base_w.clone().requires_grad_(True)

            saved_fused: list[torch.Tensor] = []
            # Lower threshold to 0 so conditional sorted_tokens recompute is exercised at test batch size.
            with (
                patch.object(compute_mod, "_RECOMPUTE_SORTED_MIN_BYTES", 0),
                torch.autograd.graph.saved_tensors_hooks(lambda t: saved_fused.append(t) or t, lambda t: t),
            ):
                out_f = fused_layer._compute_experts_grouped(x_f, experts, w_f, torch.bfloat16, recv_counts=None)
            out_f.backward(grad_out)

            saved_ref: list[torch.Tensor] = []
            with (
                patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
                torch.autograd.graph.saved_tensors_hooks(lambda t: saved_ref.append(t) or t, lambda t: t),
            ):
                out_r = ref_layer._compute_experts_grouped(x_r, experts, w_r, torch.bfloat16, recv_counts=None)
            out_r.backward(grad_out)

            n_sorted = n_tokens * top_k
            unique_fused = list({id(t): t for t in saved_fused}.values())
            unique_ref = list({id(t): t for t in saved_ref}.values())
            assert not any(t.shape == (n_sorted, hidden) for t in unique_fused), (
                f"{label}: sorted_tokens or expert_out was saved"
            )
            mid_count = sum(1 for t in unique_fused if t.shape == (n_sorted, mid))
            # Packed GLU saves gate_up [n_sorted, 2*mid] (0 mid-width tensors); separate GLU saves gate & up (2) only.
            expected_mid_count = 0 if fused_layer._stores_fused_glu else 2
            assert mid_count == expected_mid_count, (
                f"{label}: expected {expected_mid_count} tensors of shape {(n_sorted, mid)}, got {mid_count}"
            )
            fused_bytes = sum(t.numel() * t.element_size() for t in unique_fused)
            ref_bytes = sum(t.numel() * t.element_size() for t in unique_ref)
            assert fused_bytes < ref_bytes - n_sorted * (hidden + mid) * 2, (label, fused_bytes, ref_bytes)

            assert fro_rel_err(out_f, out_r) < 2e-2, f"{label} n={n_tokens} output"
            assert fro_rel_err(x_f.grad, x_r.grad) < 3e-2, f"{label} n={n_tokens} x.grad"
            assert fro_rel_err(w_f.grad, w_r.grad) < 3e-2, f"{label} n={n_tokens} w.grad"
            for (name, pf), (_, pr) in zip(
                fused_layer.expert_named_params(), ref_layer.expert_named_params(), strict=True
            ):
                assert pf.grad.dtype == pf.dtype, f"{label} {name} grad dtype mismatch"
                assert fro_rel_err(pf.grad, pr.grad) < 3e-2, f"{label} n={n_tokens} {name}.grad"

        assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm_binaries, (
            f"{label}: step compiled a new _glu_bwd_weighted_kernel binary past warm-up"
        )


@gpu_test_main(exact_world_size=1, prefix="fused_moe_adjoint", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "fused_glu_down_unpermute_matches_unfused_packed_and_separate",
        test_fused_glu_down_unpermute_matches_unfused_packed_and_separate,
    )
    record_check(
        checks,
        "saved_activation_pruning_drops_expert_out_and_glu_out",
        test_saved_activation_pruning_drops_expert_out_and_glu_out,
    )
    record_check(checks, "frozen_branches_and_strided_grad_out", test_frozen_branches_and_strided_grad_out)
    record_check(checks, "empty_dispatch_n_sorted_zero", test_empty_dispatch_n_sorted_zero)
    record_check(checks, "gather_grouped_mm_cuda_parity", test_gather_grouped_mm_cuda_parity)
    record_check(
        checks,
        "ep_layers_end_to_end_recompute_fp32_experts_and_warmup",
        test_ep_layers_end_to_end_recompute_fp32_experts_and_warmup,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
