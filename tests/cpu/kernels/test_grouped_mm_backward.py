"""The ``halo/kernels/grouped_mm.py`` autograd wrapper, with a CPU reference for the CUDA-only ``F.grouped_mm``.
The reference enforces the kernel's matching-dtype and int32-offsets contracts, so a leak fails as on device."""

import pytest
import torch
import torch.nn.functional

from halo.kernels.grouped_mm import gather_dual_grouped_mm, gather_grouped_mm, grouped_mm
from halo.kernels.moe_permute import MoEGatherPermute, build_inv_map


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    """Mimics the kernel's contracts."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        # Offsets segment the shared dim (a's dim-1, b's dim-0) → stacked per-group [M, N].
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)  # int64 on purpose: forward must normalize to int32.
    return mat_a, mat_b, offs


def test_int64_offsets_are_normalized_and_grads_keep_input_dtype():
    mat_a, mat_b, offs = _inputs()
    out = grouped_mm(mat_a, mat_b, offs=offs)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert mat_a.grad is not None and mat_a.grad.dtype == torch.bfloat16
    assert mat_b.grad is not None and mat_b.grad.dtype == torch.bfloat16


def test_grouped_mm_skips_saving_operand_when_other_input_needs_no_grad():
    """Frozen expert weights (attention-only LoRA) must not keep ``mat_a`` alive across forward."""
    mat_a, mat_b, offs = _inputs()
    mat_b_frozen = mat_b.detach().requires_grad_(False)
    saved_frozen: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_frozen.append(t) or t, lambda t: t):
        out_frozen = grouped_mm(mat_a, mat_b_frozen, offs=offs)
    out_frozen.float().sum().backward()
    assert not any(t.shape == mat_a.shape for t in saved_frozen), "mat_a saved when mat_b needs no grad"

    ref_a, ref_b, _ = _inputs()
    grouped_mm(ref_a, ref_b, offs=offs).float().sum().backward()
    assert torch.equal(mat_a.grad, ref_a.grad)

    # Symmetric check: frozen input activation skips saving mat_b.
    mat_a_frozen = ref_a.detach().requires_grad_(False)
    mat_b_only = ref_b.detach().clone().requires_grad_(True)
    saved_a_frozen: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved_a_frozen.append(t) or t, lambda t: t):
        out_b = grouped_mm(mat_a_frozen, mat_b_only, offs=offs)
    out_b.float().sum().backward()
    assert not any(t.shape == mat_b_only.shape for t in saved_a_frozen), "mat_b saved when mat_a needs no grad"
    assert torch.equal(mat_b_only.grad, ref_b.grad)


def test_gather_grouped_mm_matches_permute_then_grouped_mm_and_saves_tokens():
    torch.manual_seed(1)
    recv_n, hidden, out_dim, top_k = 4, 8, 6, 3
    sorted_token_idx = torch.tensor([0, 2, 0, 1, 3, 2, 0, 1], dtype=torch.long)
    inv_map = build_inv_map(sorted_token_idx, recv_n, top_k)
    offs = torch.tensor([3, 8], dtype=torch.int64)
    base_tokens = torch.randn(recv_n, hidden, dtype=torch.bfloat16)
    base_w = torch.randn(2, hidden, out_dim, dtype=torch.bfloat16)
    grad_out = torch.randn(sorted_token_idx.numel(), out_dim, dtype=torch.bfloat16)

    tok_ref, w_ref = base_tokens.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
    out_ref = grouped_mm(MoEGatherPermute.apply(tok_ref, sorted_token_idx, inv_map), w_ref, offs=offs)
    out_ref.backward(grad_out)

    tok_got, w_got = base_tokens.clone().requires_grad_(True), base_w.clone().requires_grad_(True)
    saved: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        out_got = gather_grouped_mm(tok_got, w_got, sorted_token_idx, inv_map, offs=offs)
    out_got.backward(grad_out)

    assert torch.equal(out_got, out_ref)
    assert torch.equal(tok_got.grad, tok_ref.grad)
    assert torch.equal(w_got.grad, w_ref.grad)
    assert not any(t.shape == (sorted_token_idx.numel(), hidden) for t in saved), "sorted_tokens should not be saved"
    assert any(t.shape == (recv_n, hidden) for t in saved), "recv tokens should be saved for backward recompute"


def test_gather_dual_grouped_mm_matches_separate_projections_and_empty_dispatch():
    torch.manual_seed(2)
    recv_n, hidden, mid, top_k = 4, 8, 6, 3
    sorted_token_idx = torch.tensor([0, 2, 0, 1, 3, 2, 0, 1], dtype=torch.long)
    inv_map = build_inv_map(sorted_token_idx, recv_n, top_k)
    offs = torch.tensor([3, 8], dtype=torch.int32)
    base_tokens = torch.randn(recv_n, hidden, dtype=torch.bfloat16)
    base_gw = torch.randn(2, hidden, mid, dtype=torch.bfloat16)
    base_uw = torch.randn(2, hidden, mid, dtype=torch.bfloat16)
    grad_g = torch.randn(sorted_token_idx.numel(), mid, dtype=torch.bfloat16)
    grad_u = torch.randn(sorted_token_idx.numel(), mid, dtype=torch.bfloat16)

    tok_r = base_tokens.clone().requires_grad_(True)
    gw_r, uw_r = base_gw.clone().requires_grad_(True), base_uw.clone().requires_grad_(True)
    st_r = MoEGatherPermute.apply(tok_r, sorted_token_idx, inv_map)
    g_r, u_r = grouped_mm(st_r, gw_r, offs=offs), grouped_mm(st_r, uw_r, offs=offs)
    torch.autograd.backward((g_r, u_r), (grad_g, grad_u))

    tok_d = base_tokens.clone().requires_grad_(True)
    gw_d, uw_d = base_gw.clone().requires_grad_(True), base_uw.clone().requires_grad_(True)
    saved: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        g_d, u_d = gather_dual_grouped_mm(tok_d, gw_d, uw_d, sorted_token_idx, inv_map, offs=offs)
    torch.autograd.backward((g_d, u_d), (grad_g, grad_u))

    assert torch.equal(g_d, g_r) and torch.equal(u_d, u_r)
    assert torch.equal(tok_d.grad, tok_r.grad)
    assert torch.equal(gw_d.grad, gw_r.grad) and torch.equal(uw_d.grad, uw_r.grad)
    assert not any(t.shape == (sorted_token_idx.numel(), hidden) for t in saved)

    # Empty dispatch (0 sorted tokens) yields zero weight grads and zero token grads.
    empty_idx = torch.empty(0, dtype=torch.long)
    empty_inv = build_inv_map(empty_idx, recv_n, top_k)
    empty_offs = torch.zeros(2, dtype=torch.int32)
    tok_e = base_tokens.clone().requires_grad_(True)
    gw_e, uw_e = base_gw.clone().requires_grad_(True), base_uw.clone().requires_grad_(True)
    g_e, u_e = gather_dual_grouped_mm(tok_e, gw_e, uw_e, empty_idx, empty_inv, offs=empty_offs)
    (g_e.sum() + u_e.sum()).backward()
    assert g_e.shape == (0, mid) and u_e.shape == (0, mid)
    assert torch.equal(tok_e.grad, torch.zeros_like(tok_e))
    assert torch.equal(gw_e.grad, torch.zeros_like(gw_e)) and torch.equal(uw_e.grad, torch.zeros_like(uw_e))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
