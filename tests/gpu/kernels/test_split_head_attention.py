#!/usr/bin/env python
"""Correctness, determinism, single-compile and ``sdpa_flex_sliding`` integration tests for
``halo.kernels.split_head_attention`` (wide-head 512 global and 256 sliding-window FlashAttention)."""

import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.kernels import split_head_attention as sha
from halo.kernels.split_head_attention import split_head_attention, warm_split_head_kernels
from halo.models.attention import sdpa_flex_sliding
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err


def _rms_normed(*shape, dtype: torch.dtype = torch.bfloat16, generator: torch.Generator) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).to(dtype)


def _doc_mask(lengths: list[int], window: int | None) -> torch.Tensor:
    doc = torch.cat([torch.full((n,), i, device="cuda") for i, n in enumerate(lengths)])
    pos = torch.arange(doc.numel(), device="cuda")
    mask = (doc[:, None] == doc[None]) & (pos[None] <= pos[:, None])
    if window is not None:
        mask &= pos[:, None] - pos[None] < window
    return mask


def _cu_seqlens(rows: list[list[int]]) -> tuple[torch.Tensor, int]:
    lengths = [n for row in rows for n in row]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    return cu, max(lengths)


def _fp64_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    scale: float,
    window: int | None = None,
    rows: list[list[int]] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    batch, heads, seq, _ = q64.shape
    group = heads // k64.shape[1]
    if rows is None:
        rows = [[seq] for _ in range(batch)]
    masks = torch.stack([_doc_mask(lengths, window) for lengths in rows])[:, None]
    scores = (q64 @ k64.repeat_interleave(group, 1).transpose(-1, -2)) * scale
    probs = torch.softmax(scores.masked_fill(~masks, float("-inf")), dim=-1)
    out = (probs @ v64.repeat_interleave(group, 1)).transpose(1, 2)
    out.backward(grad.double())
    return out.detach(), (q64.grad.detach(), k64.grad.detach(), v64.grad.detach())


def _sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    scale: float,
    window: int | None = None,
    rows: list[list[int]] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    batch, heads, seq, _ = q2.shape
    group = heads // k2.shape[1]
    mask = None
    if rows is not None or window is not None:
        row_lens = rows if rows is not None else [[seq] for _ in range(batch)]
        mask = torch.stack([_doc_mask(lengths, window) for lengths in row_lens])[:, None]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(
            q2,
            k2.repeat_interleave(group, 1),
            v2.repeat_interleave(group, 1),
            attn_mask=mask,
            is_causal=mask is None,
            scale=scale,
        ).transpose(1, 2)
    out.backward(grad)
    return out.detach(), (q2.grad.detach(), k2.grad.detach(), v2.grad.detach())


def _assert_matches_fp64_within_sdpa_floor(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    *,
    scale: float,
    window: int | None = None,
    rows: list[list[int]] | None = None,
    label: str = "",
) -> None:
    ref_out, ref_grads = _fp64_reference(q, k, v, grad, scale=scale, window=window, rows=rows)
    sdpa_out, sdpa_grads = _sdpa_reference(q, k, v, grad, scale=scale, window=window, rows=rows)

    q_t, k_t, v_t = (t.detach().clone().requires_grad_() for t in (q, k, v))
    cu, max_len = _cu_seqlens(rows) if rows is not None else (None, None)
    out = split_head_attention(q_t, k_t, v_t, scale=scale, window_size=window, cu_seqlens=cu, max_seqlen=max_len)
    out.backward(grad)

    got_errs = [fro_rel_err(out, ref_out)] + [
        fro_rel_err(g, r) for g, r in zip((q_t.grad, k_t.grad, v_t.grad), ref_grads, strict=True)
    ]
    floor_errs = [fro_rel_err(sdpa_out, ref_out)] + [
        fro_rel_err(g, r) for g, r in zip(sdpa_grads, ref_grads, strict=True)
    ]
    for name, got, floor in zip(("out", "dq", "dk", "dv"), got_errs, floor_errs, strict=True):
        assert got <= 1.5 * floor + 2e-4, f"{label} {name}: triton {got:.2e} vs sdpa {floor:.2e}"


def test_wide_head_512_dense_parity():
    """Gemma 4 global geometry (16 Q / 2 KV, head_dim=512, scale=1.0, RMS-normed) at 1k, 2k, 4k and non-tile 1027."""
    for seq in (1024, 1027, 2048, 4096):
        gen = torch.Generator(device="cuda").manual_seed(seq)
        # Use 1 KV group (8 Q / 1 KV) at 4k so the fp64 [S, S] reference stays compact; 16/2 at 1k-2k.
        heads, kv_heads = (8, 1) if seq >= 4096 else (16, 2)
        q = _rms_normed(1, heads, seq, 512, generator=gen)
        k = _rms_normed(1, kv_heads, seq, 512, generator=gen)
        v = _rms_normed(1, kv_heads, seq, 512, generator=gen)
        grad = torch.randn(1, seq, heads, 512, device="cuda", dtype=torch.bfloat16, generator=gen)
        _assert_matches_fp64_within_sdpa_floor(q, k, v, grad, scale=1.0, label=f"d512_seq{seq}")
        torch.cuda.empty_cache()


def test_wide_head_512_16k_matches_sdpa():
    """At 16k (where mem-efficient SDPA hits its cliff), Triton matches SDPA on out, dq, dk and dv."""
    seq, heads, kv_heads, dim = 16384, 16, 2, 512
    gen = torch.Generator(device="cuda").manual_seed(16384)
    q = _rms_normed(1, heads, seq, dim, generator=gen).requires_grad_()
    k = _rms_normed(1, kv_heads, seq, dim, generator=gen).requires_grad_()
    v = _rms_normed(1, kv_heads, seq, dim, generator=gen).requires_grad_()
    grad = torch.randn(1, seq, heads, dim, device="cuda", dtype=torch.bfloat16, generator=gen)

    out = split_head_attention(q, k, v, scale=1.0)
    out.backward(grad)
    sdpa_out, (sdpa_dq, sdpa_dk, sdpa_dv) = _sdpa_reference(q, k, v, grad, scale=1.0)
    assert fro_rel_err(out, sdpa_out) < 2e-2
    assert fro_rel_err(q.grad, sdpa_dq) < 2e-2
    assert fro_rel_err(k.grad, sdpa_dk) < 2e-2
    assert fro_rel_err(v.grad, sdpa_dv) < 2e-2
    del q, k, v, grad, out, sdpa_out, sdpa_dq, sdpa_dk, sdpa_dv
    torch.cuda.empty_cache()


def test_wide_head_512_varlen_and_isolation():
    """Packed documents across B=1 and B=2 (including doc_len=1 and odd lengths) match fp64 and stay bitwise isolated."""
    rows = [[1000, 1, 527], [700, 828]]
    seq = sum(rows[0])
    gen = torch.Generator(device="cuda").manual_seed(42)
    q = _rms_normed(2, 8, seq, 512, generator=gen)
    k = _rms_normed(2, 1, seq, 512, generator=gen)
    v = _rms_normed(2, 1, seq, 512, generator=gen)
    grad = torch.randn(2, seq, 8, 512, device="cuda", dtype=torch.bfloat16, generator=gen)
    _assert_matches_fp64_within_sdpa_floor(q, k, v, grad, scale=1.0, rows=rows, label="d512_varlen")

    cu, max_len = _cu_seqlens(rows)
    with torch.no_grad():
        base = split_head_attention(q, k, v, scale=1.0, cu_seqlens=cu, max_seqlen=max_len)
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        q2[0, :, :1000] *= 2.0
        k2[0, :, :1000] -= 1.0
        v2[0, :, :1000] += 1.0
        moved = split_head_attention(q2, k2, v2, scale=1.0, cu_seqlens=cu, max_seqlen=max_len)
    assert not torch.equal(moved[0, :1000], base[0, :1000])
    assert torch.equal(moved[0, 1000:], base[0, 1000:])
    assert torch.equal(moved[1], base[1])


def test_sliding_256_dense_and_varlen_parity():
    """Gemma 4 sliding geometry (16 Q / 8 KV, head_dim=256, window=1024, scale=1.0) dense, odd length and packed."""
    for seq, rows in ((2048, None), (2053, None), (2048, [[1300, 748], [600, 1, 1447]])):
        batch = 1 if rows is None else len(rows)
        gen = torch.Generator(device="cuda").manual_seed(seq + batch)
        q = _rms_normed(batch, 16, seq, 256, generator=gen)
        k = _rms_normed(batch, 8, seq, 256, generator=gen)
        v = _rms_normed(batch, 8, seq, 256, generator=gen)
        grad = torch.randn(batch, seq, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
        _assert_matches_fp64_within_sdpa_floor(
            q, k, v, grad, scale=1.0, window=1024, rows=rows, label=f"d256_w1024_s{seq}_b{batch}"
        )


def test_narrow_heads_small_window_fp16_and_k_eq_v():
    """head_dim=64/128, window smaller than BLOCK_M (window=32), fp16, k is v aliasing, frozen k/v, and no_grad."""
    for dim, dtype, window in ((64, torch.bfloat16, 32), (128, torch.float16, 48), (512, torch.float16, None)):
        seq = 300
        gen = torch.Generator(device="cuda").manual_seed(dim)
        q = _rms_normed(1, 8, seq, dim, dtype=dtype, generator=gen)
        k = _rms_normed(1, 2, seq, dim, dtype=dtype, generator=gen)
        v = _rms_normed(1, 2, seq, dim, dtype=dtype, generator=gen)
        grad = torch.randn(1, seq, 8, dim, device="cuda", dtype=dtype, generator=gen)
        _assert_matches_fp64_within_sdpa_floor(
            q, k, v, grad, scale=dim**-0.5, window=window, label=f"d{dim}_{dtype}_w{window}"
        )

    # Gemma 4 attention_k_eq_v (k and v alias the same tensor) + frozen k/v + no_grad.
    gen = torch.Generator(device="cuda").manual_seed(99)
    q = _rms_normed(1, 8, 257, 512, generator=gen).requires_grad_()
    kv = _rms_normed(1, 2, 257, 512, generator=gen).requires_grad_()
    grad = torch.randn(1, 257, 8, 512, device="cuda", dtype=torch.bfloat16, generator=gen)
    out = split_head_attention(q, kv, kv, scale=1.0)
    out.backward(grad)
    q_ref = q.detach().double().requires_grad_()
    kv_ref = kv.detach().double().requires_grad_()
    scores = q_ref @ kv_ref.repeat_interleave(4, 1).transpose(-1, -2)
    mask = _doc_mask([257], None)
    ref_out = (torch.softmax(scores.masked_fill(~mask, float("-inf")), -1) @ kv_ref.repeat_interleave(4, 1)).transpose(
        1, 2
    )
    ref_out.backward(grad.double())
    assert fro_rel_err(out, ref_out) < 2e-2
    assert fro_rel_err(q.grad, q_ref.grad) < 2e-2
    assert fro_rel_err(kv.grad, kv_ref.grad) < 2e-2

    # Frozen k/v (LoRA on q_proj alone) and no_grad.
    q_only = q.detach().clone().requires_grad_()
    kv_frozen = kv.detach().clone().requires_grad_(False)
    out_q = split_head_attention(q_only, kv_frozen, kv_frozen, scale=1.0)
    out_q.backward(grad)
    assert q_only.grad is not None and kv_frozen.grad is None
    assert torch.equal(q_only.grad, q.grad)
    with torch.no_grad():
        out_ng = split_head_attention(q_only.detach(), kv_frozen, kv_frozen, scale=1.0)
    assert torch.equal(out_ng, out.detach())


def test_bitwise_determinism_both_gqa_modes():
    """Atomic-free backward repeats bit for bit in both per-Q-head split-GQA and fused-GQA modes."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    q = _rms_normed(1, 16, 513, 512, generator=gen)
    k = _rms_normed(1, 2, 513, 512, generator=gen)
    v = _rms_normed(1, 2, 513, 512, generator=gen)
    grad = torch.randn(1, 513, 16, 512, device="cuda", dtype=torch.bfloat16, generator=gen)
    # Test both split_gqa=True (high CTA floor) and split_gqa=False (CTA floor = 0).
    for cta_floor in (100_000, 0):
        runs = []
        with patch.object(sha, "_GQA_SPLIT_CTA_FLOOR", cta_floor):
            for _ in range(3):
                qt, kt, vt = (t.detach().clone().requires_grad_() for t in (q, k, v))
                out = split_head_attention(qt, kt, vt, scale=1.0)
                out.backward(grad)
                runs.append((out.detach(), qt.grad.detach(), kt.grad.detach(), vt.grad.detach()))
        for later in runs[1:]:
            for a, b in zip(runs[0], later, strict=True):
                assert torch.equal(a, b), f"non-deterministic result at cta_floor={cta_floor}"


def test_one_warmup_serves_all_lengths_and_layouts():
    """After warm_split_head_kernels, varying lengths, batches and token-major vs head-major layouts compile nothing."""
    device = torch.device("cuda:0")
    warm_split_head_kernels(device, torch.bfloat16, 16, 2, 512, window_size=None)
    warm_split_head_kernels(device, torch.bfloat16, 16, 8, 256, window_size=1024)
    before = sha.compiled_variants()
    for seq, batch, tok_major in ((128, 1, False), (513, 1, True), (1027, 2, False), (2048, 1, True)):
        if tok_major:
            q = torch.randn(batch, seq, 16, 512, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
            k = torch.randn(batch, seq, 2, 512, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
            v = torch.randn(batch, seq, 2, 512, device=device, dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
        else:
            q = torch.randn(batch, 16, seq, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(batch, 2, seq, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(batch, 2, seq, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        out = split_head_attention(q, k, v, scale=1.0)
        out.sum().backward()
        cu = torch.arange(0, (batch + 1) * seq, seq, dtype=torch.int32, device=device)
        out_v = split_head_attention(q, k, v, scale=1.0, cu_seqlens=cu, max_seqlen=seq)
        out_v.sum().backward()
    assert sha.compiled_variants() == before


def test_flex_sliding_dispatch_for_wide_and_sliding_backends():
    """flex_sliding_attention dispatches global 512 to Triton and sliding 256 to triton / fa2 / flex with parity."""
    seq, window = 2048, 1024
    gen = torch.Generator(device="cuda").manual_seed(123)
    # Global 512
    qg = _rms_normed(1, 16, seq, 512, generator=gen)
    kg = _rms_normed(1, 2, seq, 512, generator=gen)
    vg = _rms_normed(1, 2, seq, 512, generator=gen)
    gg = torch.randn(1, seq, 16, 512, device="cuda", dtype=torch.bfloat16, generator=gen)
    ref_g, (ref_dq, ref_dk, ref_dv) = _sdpa_reference(qg, kg, vg, gg, scale=1.0)
    calls = []
    real_sha = sdpa_flex_sliding.split_head_attention
    with (
        patch.dict(os.environ, {"HALO_WIDE_HEAD_ATTN": "triton"}),
        # Dispatch as off Hopper: on Hopper the wide-head kernels and chunked matmul attention take wide-head calls.
        patch.object(sdpa_flex_sliding, "is_hopper_gpu", lambda: False),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(
            sdpa_flex_sliding, "split_head_attention", lambda *a, **kw: calls.append(1) or real_sha(*a, **kw)
        ),
    ):
        qt, kt, vt = (t.detach().clone().requires_grad_() for t in (qg, kg, vg))
        out, _ = sdpa_flex_sliding.flex_sliding_attention(causal_attention(16, 2, 512), qt, kt, vt, None, scaling=1.0)
        out.backward(gg)
    assert calls == [1]
    assert fro_rel_err(out, ref_g) < 2e-2
    assert fro_rel_err(qt.grad, ref_dq) < 2e-2
    assert fro_rel_err(kt.grad, ref_dk) < 2e-2
    assert fro_rel_err(vt.grad, ref_dv) < 2e-2

    # Sliding 256 across all three selectable backends (triton, fa2, flex), single-doc and packed.
    qs = _rms_normed(1, 16, seq, 256, generator=gen)
    ks = _rms_normed(1, 8, seq, 256, generator=gen)
    vs = _rms_normed(1, 8, seq, 256, generator=gen)
    gs = torch.randn(1, seq, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    for rows in ([[seq]], [[1300, 748]]):
        mask = torch.stack([_doc_mask(lengths, window) for lengths in rows])[:, None]
        ref_s, (ref_sdq, ref_sdk, ref_sdv) = _sdpa_reference(qs, ks, vs, gs, scale=1.0, window=window, rows=rows)
        for backend in ("triton", "fa2", "flex"):
            # HALO_SLIDING_FA3=0 keeps a Hopper's "flex" on FlexAttention rather than FA3.
            with patch.dict(os.environ, {"HALO_SLIDING_ATTN_BACKEND": backend, "HALO_SLIDING_FA3": "0"}):
                qt, kt, vt = (t.detach().clone().requires_grad_() for t in (qs, ks, vs))
                out, _ = sdpa_flex_sliding.flex_sliding_attention(
                    causal_attention(16, 8, 256, sliding_window=window),
                    qt,
                    kt,
                    vt,
                    mask,
                    scaling=1.0,
                    sliding_window=window,
                )
                out.backward(gs)
            assert fro_rel_err(out, ref_s) < 2e-2, f"{backend} {rows} out"
            assert fro_rel_err(qt.grad, ref_sdq) < 2e-2, f"{backend} {rows} dq"
            assert fro_rel_err(kt.grad, ref_sdk) < 2e-2, f"{backend} {rows} dk"
            assert fro_rel_err(vt.grad, ref_sdv) < 2e-2, f"{backend} {rows} dv"


@gpu_test_main(exact_world_size=1, prefix="split_head_attention")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "wide_head_512_dense_parity", test_wide_head_512_dense_parity)
    record_check(checks, "wide_head_512_16k_matches_sdpa", test_wide_head_512_16k_matches_sdpa)
    record_check(checks, "wide_head_512_varlen_and_isolation", test_wide_head_512_varlen_and_isolation)
    record_check(checks, "sliding_256_dense_and_varlen_parity", test_sliding_256_dense_and_varlen_parity)
    record_check(checks, "narrow_heads_small_window_fp16_and_k_eq_v", test_narrow_heads_small_window_fp16_and_k_eq_v)
    record_check(checks, "bitwise_determinism_both_gqa_modes", test_bitwise_determinism_both_gqa_modes)
    record_check(checks, "one_warmup_serves_all_lengths_and_layouts", test_one_warmup_serves_all_lengths_and_layouts)
    record_check(
        checks,
        "flex_sliding_dispatch_for_wide_and_sliding_backends",
        test_flex_sliding_dispatch_for_wide_and_sliding_backends,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
