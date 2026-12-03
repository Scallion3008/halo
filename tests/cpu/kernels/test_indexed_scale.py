"""CPU parity for ``halo/kernels/indexed_scale.py`` and the ``Gemma4TextRouter`` patch against upstream
``transformers.models.gemma4.modeling_gemma4.Gemma4TextRouter.forward``."""

import pytest
import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

from halo.kernels.indexed_scale import indexed_scale
from halo.models.families import gemma4 as gemma4_family
from halo.models.gradient_checkpointing import patch_layer_forward


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("shape", [(0, 4), (1, 4), (37, 8), (3, 11, 4)])
def test_indexed_scale_matches_torch_indexing_forward_and_backward(dtype, shape):
    num_experts = 16
    gen = torch.Generator().manual_seed(len(shape) * 100 + (shape[0] if shape else 0))
    base_scale = torch.randn(num_experts, generator=gen, dtype=dtype)
    idx = torch.randint(0, num_experts, shape, generator=gen, dtype=torch.long)
    grad_out = torch.randn(shape, generator=gen, dtype=dtype)

    s_got = base_scale.clone().requires_grad_(True)
    out_got = indexed_scale(s_got, idx)
    assert out_got.dtype == dtype and torch.equal(out_got, base_scale[idx])
    out_got.backward(grad_out)

    # Compare against fp64: indexed_scale accumulates in fp32 (single rounding to bf16), avoiding the
    # sequential bf16 rounding drift of PyTorch's bf16 index_put_ backward.
    s_ref = base_scale.double().requires_grad_(True)
    s_ref[idx].backward(grad_out.double())
    assert s_got.grad.dtype == dtype
    if dtype == torch.bfloat16:
        torch.testing.assert_close(s_got.grad.double(), s_ref.grad, rtol=1e-2, atol=2e-2)
    else:
        torch.testing.assert_close(s_got.grad.double(), s_ref.grad, rtol=1e-5, atol=1e-6)


def test_indexed_scale_passes_fp64_gradcheck_and_handles_frozen_scale():
    scale = torch.randn(8, dtype=torch.float64, requires_grad=True)
    idx = torch.tensor([[0, 3, 7], [3, 0, 5]], dtype=torch.long)
    assert torch.autograd.gradcheck(lambda s: indexed_scale(s, idx), (scale,))

    frozen = torch.randn(8, dtype=torch.float32, requires_grad=False)
    out = indexed_scale(frozen, idx)
    assert not out.requires_grad and torch.equal(out, frozen[idx])


def test_gemma4_router_patch_matches_upstream_and_is_idempotent():
    """Patching ``Gemma4TextRouter.forward`` preserves outputs, dtypes, and every router gradient."""
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=16,
        top_k_experts=4,
    )
    torch.manual_seed(7)
    ref_router = Gemma4TextRouter(cfg)
    for p in ref_router.parameters():
        nn.init.normal_(p, std=0.2)
    patched_router = Gemma4TextRouter(cfg)
    patched_router.load_state_dict(ref_router.state_dict())

    hidden = torch.randn(29, 32, dtype=torch.float32)
    grad_w = torch.randn(29, 4, dtype=torch.float32)

    prev = modeling_gemma4.Gemma4TextRouter.forward
    try:
        patch_layer_forward(modeling_gemma4.Gemma4TextRouter, gemma4_family.UPSTREAM_ROUTER_FORWARD)
        x_ref = hidden.clone().requires_grad_(True)
        probs_ref, w_ref, idx_ref = ref_router(x_ref)
        w_ref.backward(grad_w)

        gemma4_family.apply_gemma4_patches()
        gemma4_family.apply_gemma4_patches()
        assert modeling_gemma4.Gemma4TextRouter.forward is gemma4_family._router_forward

        x_got = hidden.clone().requires_grad_(True)
        probs_got, w_got, idx_got = patched_router(x_got)
        w_got.backward(grad_w)

        assert probs_got.dtype == probs_ref.dtype and w_got.dtype == w_ref.dtype
        assert torch.equal(idx_got, idx_ref)
        torch.testing.assert_close(probs_got, probs_ref, rtol=0, atol=0)
        torch.testing.assert_close(w_got, w_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        for (name, p_got), (_, p_ref) in zip(
            patched_router.named_parameters(), ref_router.named_parameters(), strict=True
        ):
            assert p_got.grad is not None and p_ref.grad is not None, name
            torch.testing.assert_close(p_got.grad, p_ref.grad, rtol=1e-5, atol=1e-5)
    finally:
        patch_layer_forward(modeling_gemma4.Gemma4TextRouter, prev)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
