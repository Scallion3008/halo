#!/usr/bin/env python
"""The direct FA3 path gives transformers' ``flash_attention_3`` output and q/k/v gradients bit for bit, over a packed
varlen row and a dense batch, with and without a sliding window, and ``apply_family_patches`` installs it for a
``flash_attention_3`` load. The backward runs deterministic, so both paths reduce in one order."""

import sys
import types

import torch
from transformers import GptOssConfig
from transformers.integrations.flash_attention import flash_attention_forward
from transformers.modeling_utils import AttentionInterface

from halo.hardware import is_hopper_gpu
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.fa3_direct import fa3_direct_attention, fa3_direct_available
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.rank_log import log

# gpt-oss-20b's attention: 64 query heads over 8 KV heads of width 64.
Q_HEADS, KV_HEADS, HEAD_DIM = 64, 8, 64
SCALING = HEAD_DIM**-0.5
WINDOW = 128
# (batch, positions, document lengths of a packed row); a dense batch carries none.
SHAPES = ((1, 2048, (700, 1348)), (1, 1024, (1024,)), (3, 1024, None))


def _inputs(batch: int, positions: int, device) -> tuple[torch.Tensor, ...]:
    """q/k/v as gpt-oss hands them over, ``[B, H, S, D]`` views of ``[B, S, H, D]`` projections, and an output grad."""
    generator = torch.Generator(device=device).manual_seed(batch * positions)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=generator)

    q, k, v = (rand(batch, positions, heads, HEAD_DIM) for heads in (Q_HEADS, KV_HEADS, KV_HEADS))
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), rand(batch, positions, Q_HEADS, HEAD_DIM)


def _varlen(documents, device) -> dict:
    if documents is None:
        return {}
    cu = torch.tensor([0, *torch.tensor(documents).cumsum(0).tolist()], device=device, dtype=torch.int32)
    longest = max(documents)
    return {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": longest, "max_length_k": longest}


def _forward_backward(attention, inputs, window, varlen) -> list[torch.Tensor]:
    q, k, v = (x.detach().clone().requires_grad_() for x in inputs[:3])
    module = types.SimpleNamespace(
        is_causal=True, config=types.SimpleNamespace(_attn_implementation="flash_attention_3")
    )
    out, _ = attention(
        module, q, k, v, None, scaling=SCALING, sliding_window=window, s_aux=None, deterministic=True, **varlen
    )
    out.backward(inputs[3])
    return [out.detach(), q.grad, k.grad, v.grad]


def check_bitwise(device) -> None:
    mismatches = []
    for batch, positions, documents in SHAPES:
        inputs, varlen = _inputs(batch, positions, device), _varlen(documents, device)
        for window in (None, WINDOW):
            stock = _forward_backward(flash_attention_forward, inputs, window, varlen)
            direct = _forward_backward(fa3_direct_attention, inputs, window, varlen)
            equal = [torch.equal(a, b) for a, b in zip(stock, direct, strict=True)]
            log(f"  B={batch} S={positions} docs={documents} window={window}: out/dq/dk/dv equal {equal}")
            if not all(equal):
                mismatches.append((batch, positions, documents, window, equal))
    assert not mismatches, f"direct FA3 differs from the stock interface at {mismatches}"


def check_installed_for_fa3_loads() -> None:
    apply_family_patches(GptOssConfig(**TINY_GPTOSS_CONFIG), "flash_attention_3")
    installed = AttentionInterface._global_mapping["flash_attention_3"]
    assert installed is fa3_direct_attention, f"flash_attention_3 maps to {installed}"


@gpu_test_main(exact_world_size=1, prefix="fa3_direct_attention", partial_state=False)
def run(ctx) -> dict:
    if not (is_hopper_gpu() and fa3_direct_available()):
        log("SKIP: the direct FA3 path needs a Hopper GPU and FA3's CUDA build")
        sys.exit(0)
    torch.cuda.set_device(ctx.device)
    checks: dict[str, bool] = {}
    record_check(checks, "bitwise_vs_stock", lambda: check_bitwise(ctx.device))
    record_check(checks, "installed_for_fa3_loads", check_installed_for_fa3_loads)
    return {"checks": checks}


if __name__ == "__main__":
    run()
