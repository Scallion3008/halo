#!/usr/bin/env python
"""The fused query/key RMSNorm + RoPE kernel (``halo/kernels/qk_norm_rope.py``) against the eager sequence it replaces
(``F.rms_norm`` per head, then transformers' ``apply_rotary_pos_emb``): its formulas in float64, the kernels under
Triton's interpreter in a fresh process, their launch keys, their compile per target, and Qwen3 with the fused
attention forward installed."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import triton
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import qk_norm_rope as qk_norm_rope_kernels
from halo.kernels.qk_norm_rope import qk_norm_rope, warm_qk_norm_rope_kernels
from halo.models.families.qwen3 import install_qwen3_qk_norm_rope
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.repo import probe_findings
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

_MARKER = "QK_NORM_ROPE_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_qk_norm_rope import {check}
print({marker!r} + "|".join({check}({args})))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
_EPS = 1e-6
_Q_HEADS, _K_HEADS, _HEAD_DIM = 4, 2, 16
# (batch, seq_len, table batch): one token, a ragged last program, a whole number of programs, a shared table.
_SHAPES = ((1, 1, 1), (1, 13, 1), (3, 9, 3), (2, 8, 1), (1, 16, 1))
_COTANGENT_LAYOUTS = ("contiguous", "transposed", "expanded")
_FP32_TOLERANCE = 2e-5
# The eager form rounds to bf16 after the norm and each RoPE product, and the interpreter truncates the kernel's cast.
_BF16_TOLERANCE = 2**-4


def _inputs(dtype: torch.dtype, batch: int, seq_len: int, table_batch: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(batch * 1000 + seq_len)
    angles = torch.rand(table_batch, seq_len, _HEAD_DIM // 2, generator=generator, dtype=torch.float64) * 6.0
    angles = torch.cat((angles, angles), dim=-1)

    def leaf(*shape: int, shift: float = 0.0) -> torch.Tensor:
        values = torch.randn(*shape, generator=generator, dtype=torch.float64) + shift
        return values.to(dtype).requires_grad_()

    return {
        "q": leaf(batch, seq_len, _Q_HEADS, _HEAD_DIM),
        "k": leaf(batch, seq_len, _K_HEADS, _HEAD_DIM),
        "w_q": leaf(_HEAD_DIM, shift=1.0),
        "w_k": leaf(_HEAD_DIM, shift=1.0),
        "cos": angles.cos().to(dtype),
        "sin": angles.sin().to(dtype),
    }


def _eager(q, k, w_q, w_k, cos, sin) -> tuple[torch.Tensor, torch.Tensor]:
    normed_q = F.rms_norm(q, (_HEAD_DIM,), w_q, _EPS).transpose(1, 2)
    normed_k = F.rms_norm(k, (_HEAD_DIM,), w_k, _EPS).transpose(1, 2)
    return apply_rotary_pos_emb(normed_q, normed_k, cos, sin)


def _cotangents(outputs: tuple[torch.Tensor, ...], layout: str) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(7)
    if layout == "expanded":
        return tuple(torch.full((1, 1, 1, 1), 0.5, dtype=out.dtype).expand_as(out) for out in outputs)
    cotangents = []
    for out in outputs:
        shape = out.shape if layout == "contiguous" else out.transpose(1, 2).shape
        values = torch.randn(shape, generator=generator, dtype=torch.float64).to(out.dtype)
        cotangents.append(values if layout == "contiguous" else values.transpose(1, 2))
    return tuple(cotangents)


def _halves(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., : _HEAD_DIM // 2], x[..., _HEAD_DIM // 2 :]


def _formula_forward(x, w, cos, sin) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's forward for one of q and k, term for term: ``[B, heads, S, D]`` output and the saved ``rstd``."""
    (x1, x2), (w1, w2) = _halves(x), _halves(w)
    (c1, c2), (s1, s2) = _halves(cos[:, :, None]), _halves(sin[:, :, None])
    rstd = torch.rsqrt((x1 * x1 + x2 * x2).sum(-1, keepdim=True) / _HEAD_DIM + _EPS)
    u1, u2 = (x1 * rstd) * w1, (x2 * rstd) * w2
    return torch.cat((u1 * c1 - u2 * s1, u2 * c2 + u1 * s2), dim=-1).transpose(1, 2), rstd


def _formula_backward(dy, x, w, rstd, cos, sin) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's backward for one of q and k, term for term: ``dx`` and ``dw``."""
    (dy1, dy2), (x1, x2), (w1, w2) = _halves(dy.transpose(1, 2)), _halves(x), _halves(w)
    (c1, c2), (s1, s2) = _halves(cos[:, :, None]), _halves(sin[:, :, None])
    du1, du2 = dy1 * c1 + dy2 * s2, dy2 * c2 - dy1 * s1
    xh1, xh2 = x1 * rstd, x2 * rstd
    dw = torch.cat(((du1 * xh1).sum((0, 1, 2)), (du2 * xh2).sum((0, 1, 2))))
    m1, m2 = du1 * w1, du2 * w2
    dot = (m1 * xh1 + m2 * xh2).sum(-1, keepdim=True) / _HEAD_DIM
    return torch.cat((rstd * (m1 - xh1 * dot), rstd * (m2 - xh2 * dot)), dim=-1), dw


def _relative_gap(got: torch.Tensor, expected: torch.Tensor) -> float:
    return ((got.double() - expected.double()).abs().max() / expected.double().abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize(("batch", "seq_len", "table_batch"), _SHAPES)
def test_the_kernel_formulas_are_the_eager_sequence_and_its_gradients(batch, seq_len, table_batch):
    inputs = _inputs(torch.float64, batch, seq_len, table_batch)
    cos, sin = inputs["cos"], inputs["sin"]
    leaves = (inputs["q"], inputs["k"], inputs["w_q"], inputs["w_k"])
    eager = _eager(**inputs)
    cotangents = _cotangents(eager, "contiguous")
    expected = torch.autograd.grad(eager, leaves, cotangents)
    for index, name in enumerate(("q", "k")):
        x, w = inputs[name].detach(), inputs[f"w_{name}"].detach()
        out, rstd = _formula_forward(x, w, cos, sin)
        dx, dw = _formula_backward(cotangents[index], x, w, rstd, cos, sin)
        torch.testing.assert_close(out, eager[index], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(dx, expected[index], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(dw, expected[index + 2], rtol=1e-10, atol=1e-12)


def test_one_rounding_of_the_formulas_stays_within_bf16_noise_of_the_eager_sequence():
    inputs = _inputs(torch.bfloat16, 2, 33, 1)
    eager = _eager(**inputs)
    for index, name in enumerate(("q", "k")):
        fused, _ = _formula_forward(
            inputs[name].detach().float(), inputs[f"w_{name}"].detach().float(), inputs["cos"].float(), inputs["sin"].float()
        )  # fmt: skip
        gap = (fused.to(torch.bfloat16).float() - eager[index].float()).abs()
        assert gap.max() <= 2**-6 * eager[index].float().abs().max(), f"{name}: {gap.max().item()}"
        assert gap.mean() <= 2**-8 * eager[index].float().abs().mean(), f"{name}: {gap.mean().item()}"


def interpreted_kernel_findings() -> list[str]:
    """Outputs and all four gradients of the interpreted kernels against the eager sequence, per dtype, output layout,
    shape and incoming-gradient layout."""
    findings = []
    for dtype, tolerance in ((torch.float32, _FP32_TOLERANCE), (torch.bfloat16, _BF16_TOLERANCE)):
        for heads_first in (True, False):
            for batch, seq_len, table_batch in _SHAPES:
                for layout in _COTANGENT_LAYOUTS:
                    inputs = _inputs(dtype, batch, seq_len, table_batch)
                    leaves = (inputs["q"], inputs["k"], inputs["w_q"], inputs["w_k"])
                    eager = _eager(**inputs)
                    fused = qk_norm_rope(**inputs, eps=_EPS, heads_first=heads_first)
                    cotangents = _cotangents(eager, layout)
                    expected = torch.autograd.grad(eager, leaves, cotangents)
                    got = torch.autograd.grad(fused, leaves, cotangents)
                    case = f"{dtype} heads_first={heads_first} {(batch, seq_len, table_batch)} {layout}"
                    stored = fused[0] if heads_first else fused[0].transpose(1, 2)
                    if not stored.is_contiguous() or fused[0].shape != eager[0].shape:
                        findings.append(f"{case}: output layout {fused[0].shape} {fused[0].stride()}")
                    names = ("out_q", "out_k", "dq", "dk", "dw_q", "dw_k")
                    for name, ours, theirs in zip(names, (*fused, *got), (*eager, *expected), strict=True):
                        gap = _relative_gap(ours, theirs)
                        if ours.shape != theirs.shape or ours.dtype != theirs.dtype or not gap <= tolerance:
                            findings.append(f"{case}: {name} off by {gap:.3g} relative")
    return findings


def swapped_rotation_findings() -> list[str]:
    """The comparison's control: a table with ``sin`` negated is a rotation the other way, which it must report."""
    real_eager = _eager
    with mock.patch(f"{__name__}._eager", lambda q, k, w_q, w_k, cos, sin: real_eager(q, k, w_q, w_k, cos, -sin)):
        return interpreted_kernel_findings()


def launch_key_findings(specialize: bool = False) -> list[str]:
    """Launches whose Triton specialization the warm-up did not compile, over lengths of 1, off and on multiples of
    16, both table batches and unaligned storage. ``specialize`` rebuilds the kernels with Triton's default
    specialization, the control."""
    if specialize:
        for name in ("_qk_norm_rope_fwd_kernel", "_qk_norm_rope_bwd_kernel"):
            setattr(qk_norm_rope_kernels, name, triton.jit(getattr(qk_norm_rope_kernels, name).fn))
    kernels = (qk_norm_rope_kernels._qk_norm_rope_fwd_kernel, qk_norm_rope_kernels._qk_norm_rope_bwd_kernel)
    findings = []
    with recorded_launch_keys(kernels) as launches:
        warm_qk_norm_rope_kernels(
            torch.device("cpu"), torch.bfloat16, torch.bfloat16, _Q_HEADS, _K_HEADS, _HEAD_DIM, _EPS
        )
        warmed = {name: key for name, _, key in launches}
        warm_launches = len(launches)
        for heads_first in (True, False):
            for batch, seq_len, table_batch in (*_SHAPES, (1, 48, 1), (4, 32, 4)):
                inputs = _inputs(torch.bfloat16, batch, seq_len, table_batch)
                # One element into its storage, so no pointer sits on a 16-byte boundary.
                inputs = {
                    name: torch.cat((tensor.detach().flatten()[:1], tensor.detach().flatten()))[1:]
                    .view(tensor.shape)
                    .requires_grad_(tensor.requires_grad)
                    for name, tensor in inputs.items()
                }
                fused = qk_norm_rope(**inputs, eps=_EPS, heads_first=heads_first)
                torch.autograd.grad(fused, (inputs["q"], inputs["w_k"]), _cotangents(fused, "transposed"))
        for name, names, key in launches[warm_launches:]:
            moved = moved_arguments(names, key, warmed[name])
            if moved:
                findings.append(f"{name} specialized on {', '.join(moved)}")
    if len(launches) == warm_launches:
        findings.append("no launch recorded after the warm-up")
    return sorted(set(findings))


def _tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=_Q_HEADS,
        num_key_value_heads=_K_HEADS,
        head_dim=_HEAD_DIM,
    )
    model = Qwen3ForCausalLM(config)
    for module in model.modules():
        if type(module).__name__ == "Qwen3RMSNorm":
            torch.nn.init.normal_(module.weight, mean=1.0, std=0.2)
    return model


def _loss_and_grads(model: Qwen3ForCausalLM, input_ids: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
    model.zero_grad()
    logits = model(input_ids=input_ids, **kwargs).logits
    logits.float().logsumexp(-1).sum().backward()
    return {"logits": logits.detach()} | {name: param.grad.clone() for name, param in model.named_parameters()}


def fused_attention_findings() -> list[str]:
    """A tiny Qwen3 with the fused forward installed against its own upstream copy: logits and every parameter's
    gradient per attention implementation, with and without a cache, and under reentrant checkpointing."""
    findings = []
    upstream = _tiny_qwen3()
    fused = copy.deepcopy(upstream)
    single_gpu = SimpleNamespace(world_size=1, ep_size=1, pp_size=1, is_tp_mode=False, is_cp_mode=False)
    with mock.patch.object(torch.Tensor, "is_cuda", True):
        if install_qwen3_qk_norm_rope(upstream, SimpleNamespace(world_size=2)) != 0:
            findings.append("installed on a two-rank run")
        installed = install_qwen3_qk_norm_rope(fused, single_gpu)
        again = install_qwen3_qk_norm_rope(fused, single_gpu)
    if (installed, again) != (2, 2):
        findings.append(f"bound {installed} then {again} attention modules, expected 2 and 2")
    input_ids = torch.randint(0, 64, (2, 11), generator=torch.Generator().manual_seed(1))
    # (attention implementation, use_cache, checkpointed, fused launches): a reentrant checkpoint reruns each layer.
    cases = (("sdpa", False, False, 2), ("sdpa", True, False, 0), ("eager", False, False, 2), ("sdpa", False, True, 4))
    for implementation, use_cache, checkpointed, launches in cases:
        case = f"{implementation} use_cache={use_cache} checkpointed={checkpointed}"
        upstream.config._attn_implementation = fused.config._attn_implementation = implementation
        if checkpointed:
            for model in (upstream, fused):
                enable_scoped_gradient_checkpointing(model.train(), gradient_checkpointing_kwargs={})
        with mock.patch("halo.models.families.qwen3.qk_norm_rope", wraps=qk_norm_rope) as launch:
            got = _loss_and_grads(fused, input_ids, use_cache=use_cache)
        expected = _loss_and_grads(upstream, input_ids, use_cache=use_cache)
        if launch.call_count != launches:
            findings.append(f"{case}: {launch.call_count} fused launches, expected {launches}")
        for name, theirs in expected.items():
            gap = _relative_gap(got[name], theirs)
            if not gap <= 1e-4:
                findings.append(f"{case}: {name} off by {gap:.3g} relative")
    return findings


@pytest.mark.parametrize("check", ("interpreted_kernel_findings", "launch_key_findings", "fused_attention_findings"))
def test_the_interpreted_kernels_hold(check):
    assert probe_findings(_PROBE.format(check=check, marker=_MARKER, args=""), _MARKER) == []


def test_the_comparison_fails_a_rotation_the_other_way():
    findings = probe_findings(_PROBE.format(check="swapped_rotation_findings", marker=_MARKER, args=""), _MARKER)
    assert any("out_q" in finding for finding in findings) and any("dw_k" in finding for finding in findings), findings


def test_the_launch_key_check_fails_default_specialization():
    findings = probe_findings(_PROBE.format(check="launch_key_findings", marker=_MARKER, args="True"), _MARKER)
    assert any("seq_len" in finding for finding in findings), findings


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
def test_the_kernels_compile_for_every_target(target):
    head_dim = 128
    constexprs = {
        "eps": _EPS,
        "HALF_D": head_dim // 2,
        "FULL_D": head_dim,
        "BLOCK_S": qk_norm_rope_kernels._BLOCK_TOKENS,
        "BLOCK_HALF": triton.next_power_of_2(head_dim // 2),
    }
    for kernel in (qk_norm_rope_kernels._qk_norm_rope_fwd_kernel, qk_norm_rope_kernels._qk_norm_rope_bwd_kernel):
        signature = {
            name: "constexpr"
            if name in constexprs
            else ("*fp32" if name in ("rstd_ptr", "dw_ptr") else "*bf16")
            if name.endswith("_ptr")
            else "i32"
            for name in kernel.arg_names
        }
        used = {name: value for name, value in constexprs.items() if name in signature}
        asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=used), target=target).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} not compiled for sm_{target.arch}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
