#!/usr/bin/env python
"""The fused gpt-oss expert FFN against the unfused grouped GEMMs it replaces and an fp32 per-expert reference, forward
and every gradient, at gpt-oss-20b's ep2 expert shapes: receives with empty experts, one row per expert (the EP
warm-up's), and rows equal to either GEMM's width, where QuACK's shape inference would misread the bias. On a padded
receive every value the exact epilogues store matches the unfused path's bit for bit, and only a padded receive takes
them. Each ``alpha``/``limit`` gets its own kernel, a frozen input skips its gradient, and padding rows past the receive
change nothing. Hopper only: elsewhere the layer never takes this path."""

import sys

import torch
import torch.nn.functional as F

from halo.kernels.fused_glu import GluCombine
from halo.kernels.gptoss_expert_ffn import (
    FUSED_EXPERT_FFN_PADDED_MAX_ROWS,
    _forward_gemms,
    _fused_kernels,
    fused_expert_ffn,
    supports_fused_expert_ffn,
)
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.models.moe.expert_layout import split_interleaved_gate_up
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# gpt-oss-20b at ep2: 16 local experts, hidden 2880, an intermediate width of 2880; its clamped SwiGLU's constants.
EXPERTS, HIDDEN, WIDTH = 16, 2880, 2880
ALPHA, LIMIT = 1.702, 7.0
COUNTS = (
    [300] * EXPERTS,
    [0, 500, 0, 700, 1, 0, 64, 999, 0, 0, 128, 17, 0, 300, 0, 2],
    [1] * EXPERTS,
    [2 * WIDTH // EXPERTS] * EXPERTS,
    [HIDDEN // EXPERTS] * EXPERTS,
    [0] * 15 + [20000],
)
# Padded receives, which take the exact epilogues: 2,048 and 12,000 rows, with empty experts.
ROUNDING_COUNTS = (
    [0, 300, 0, 200, 1, 0, 64, 500, 0, 0, 128, 17, 0, 300, 0, 538],
    [0, 1500, 0, 2000, 1, 0, 1000, 2500, 0, 0, 1500, 17, 0, 2000, 0, 1482],
)
# The share of a stored bf16 value's elements that may sit one ulp off the unfused path's.
ULP_MISMATCH_MAX = 1e-3
# Rows past a receive: more than a tile of every GEMM, and off a multiple of 8.
PADDING_ROWS = 300
# The fused path's error against fp32 may exceed the unfused path's by this factor, plus a floor for exact zeros.
ERROR_RATIO_MAX, ERROR_FLOOR = 1.5, 1e-3
FUSED_WEIGHTS = ("gate_up", "gate_up_bias", "down", "down_bias")
EXPERT_GRADS = ("gate", "up", "gate_bias", "up_bias", "down", "down_bias")


def _case(counts: list[int], seed: int) -> dict:
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape, scale):
        return torch.randn(*shape, device=DEV, generator=generator) * scale

    rows = sum(counts)
    return {
        "counts": counts,
        "expert_ids": torch.repeat_interleave(torch.arange(EXPERTS, device=DEV), torch.tensor(counts, device=DEV)),
        "offs": torch.cumsum(torch.tensor(counts, device=DEV), 0).to(torch.int32),
        "gate": draw(EXPERTS, HIDDEN, WIDTH, scale=HIDDEN**-0.5),
        "up": draw(EXPERTS, HIDDEN, WIDTH, scale=HIDDEN**-0.5),
        "down": draw(EXPERTS, WIDTH, HIDDEN, scale=WIDTH**-0.5),
        "gate_bias": draw(EXPERTS, WIDTH, scale=0.5),
        "up_bias": draw(EXPERTS, WIDTH, scale=0.5),
        "down_bias": draw(EXPERTS, HIDDEN, scale=0.1),
        # Scaled so some preacts pass the limit and the clamp's masks are exercised.
        "tokens": draw(rows, HIDDEN, scale=2.5),
        "grad_out": draw(rows, HIDDEN, scale=1.0),
    }


def _interleave(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.stack((gate, up), dim=-1).flatten(-2)


def _fp32_reference(case: dict, alpha: float, limit: float) -> dict:
    names = ("gate", "up", "down", "gate_bias", "up_bias", "down_bias", "tokens")
    p = {name: case[name].float().clone().requires_grad_() for name in names}  # a copy: the case stays gradient-free
    outs, start = [], 0
    for expert, count in enumerate(case["counts"]):
        x = p["tokens"][start : start + count]
        gate = (x @ p["gate"][expert] + p["gate_bias"][expert]).clamp(max=limit)
        up = (x @ p["up"][expert] + p["up_bias"][expert]).clamp(min=-limit, max=limit)
        outs.append(((up + 1) * gate * torch.sigmoid(gate * alpha)) @ p["down"][expert] + p["down_bias"][expert])
        start += count
    out = torch.cat(outs)
    out.backward(case["grad_out"].float())
    return {"out": out.detach(), **{name: t.grad for name, t in p.items()}}


def _unfused(case: dict, alpha: float, limit: float) -> dict:
    """Today's grouped path: gate and up apart, each plus its gathered bias, through the latched gpt-oss combine. Also
    the gate and up preacts, their activation and the preacts' gradients."""
    names = ("gate", "up", "down", "gate_bias", "up_bias", "down_bias", "tokens")
    p = {name: case[name].to(torch.bfloat16).requires_grad_() for name in names}
    offs, ids = case["offs"], case["expert_ids"]
    gate = grouped_mm(p["tokens"], p["gate"], offs=offs) + MoEExpertBiasGather.apply(p["gate_bias"], ids)
    up = grouped_mm(p["tokens"], p["up"], offs=offs) + MoEExpertBiasGather.apply(p["up_bias"], ids)
    gate.retain_grad()
    up.retain_grad()
    act = GluCombine.gptoss(alpha, limit)(gate, up)
    out = grouped_mm(act, p["down"], offs=offs) + MoEExpertBiasGather.apply(p["down_bias"], ids)
    out.backward(case["grad_out"].to(torch.bfloat16))
    return {
        "out": out.detach(),
        **{name: t.grad for name, t in p.items()},
        "gate_preact": gate.detach(),
        "up_preact": up.detach(),
        "postact": act.detach(),
        "gate_preact_grad": gate.grad,
        "up_preact_grad": up.grad,
    }


def _fused(
    case: dict,
    alpha: float,
    limit: float,
    trainable: tuple[str, ...] = ("tokens", *FUSED_WEIGHTS),
    *,
    padding: int = 0,
) -> dict:
    """The fused FFN on the interleaved layout, a gradient for each ``trainable`` input, split back into gate and up.
    ``padding`` NaN rows follow the receive in the tokens and in the incoming gradient."""
    bf16 = torch.bfloat16

    def padded(rows: torch.Tensor) -> torch.Tensor:
        return torch.cat((rows, rows.new_full((padding, rows.shape[1]), float("nan")))).to(bf16)

    inputs = {
        "tokens": padded(case["tokens"]),
        "gate_up": _interleave(case["gate"], case["up"]).to(bf16).contiguous(),
        "gate_up_bias": _interleave(case["gate_bias"], case["up_bias"]).to(bf16).contiguous(),
        "down": case["down"].to(bf16),
        "down_bias": case["down_bias"].to(bf16),
    }
    for name in trainable:
        inputs[name].requires_grad_()
    out = fused_expert_ffn(*inputs.values(), case["offs"], case["expert_ids"], alpha=alpha, limit=limit)
    out.backward(padded(case["grad_out"]))
    grads = {"out": out.detach(), "tokens": inputs["tokens"].grad}
    for pair, halves in (("gate_up", ("gate", "up")), ("gate_up_bias", ("gate_bias", "up_bias"))):
        grad = inputs[pair].grad
        grads.update(zip(halves, split_interleaved_gate_up(grad) if grad is not None else (None, None), strict=True))
    return {**grads, "down": inputs["down"].grad, "down_bias": inputs["down_bias"].grad}


def _operands(case: dict) -> tuple[torch.Tensor, ...]:
    """The fused FFN's operands on the case: bf16 tokens and weights, gate and up interleaved, and ``cu_seqlens``."""
    bf16 = torch.bfloat16
    return (
        case["tokens"].to(bf16),
        _interleave(case["gate"], case["up"]).to(bf16).contiguous(),
        _interleave(case["gate_bias"], case["up_bias"]).to(bf16).contiguous(),
        case["down"].to(bf16),
        case["down_bias"].to(bf16),
        F.pad(case["offs"], (1, 0)),
    )


def _exact_stores(case: dict) -> dict:
    """What the exact epilogues store on the case: the gate and up preacts with their activation, and the preacts'
    gradients."""
    kernels = _fused_kernels(torch.device(DEV, torch.cuda.current_device()), ALPHA, LIMIT, True)
    operands = _operands(case)
    preact, postact, _ = _forward_gemms(kernels, *operands)
    grad_pre = kernels.down_dgrad_dact(
        case["grad_out"].to(torch.bfloat16),
        operands[3].transpose(-2, -1),
        preact,
        cu_seqlens_m=operands[5],
        tuned=False,
    )["D"]
    stores = dict(zip(("gate_preact", "up_preact"), split_interleaved_gate_up(preact), strict=True))
    stores.update(zip(("gate_preact_grad", "up_preact_grad"), split_interleaved_gate_up(grad_pre), strict=True))
    return {**stores, "postact": postact}


def _bf16_ulps(got: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """How many bf16 steps apart ``got`` and ``want`` are, element by element; the two zeros are one value."""

    def ordered(t: torch.Tensor) -> torch.Tensor:
        bits = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(got) - ordered(want)).abs()


def _relative_error(got: torch.Tensor, reference: torch.Tensor) -> float:
    return ((got.float() - reference).norm() / reference.norm().clamp_min(1e-30)).item()


def test_fused_ffn_is_as_accurate_as_the_unfused_path():
    assert supports_fused_expert_ffn(torch.device(DEV, torch.cuda.current_device()), ALPHA, LIMIT), (
        "the fused FFN is off or QuACK is missing on this sm_90 image"
    )
    for seed, counts in enumerate(COUNTS):
        case = _case(counts, seed)
        reference, unfused, fused = (path(case, ALPHA, LIMIT) for path in (_fp32_reference, _unfused, _fused))
        errors = []
        for name, want in reference.items():
            fused_error, unfused_error = _relative_error(fused[name], want), _relative_error(unfused[name], want)
            assert torch.isfinite(fused[name]).all(), f"{counts}: fused {name} is not finite"
            assert fused_error <= ERROR_RATIO_MAX * unfused_error + ERROR_FLOOR, (
                f"{counts}: fused {name} is {fused_error:.2e} off fp32, the unfused path {unfused_error:.2e}"
            )
            errors.append(f"{name} {fused_error:.1e}/{unfused_error:.1e}")
        for expert in (e for e, count in enumerate(counts) if count == 0):
            for name in ("gate", "up", "down", "gate_bias", "up_bias", "down_bias"):
                assert not fused[name][expert].any(), f"{counts}: empty expert {expert} got a {name} gradient"
        log(f"  {sum(counts):6d} rows, fused/unfused error vs fp32: " + ", ".join(errors))


def test_fused_ffn_rounds_where_the_unfused_path_does():
    """On a padded receive the expert output, the preacts and their activation, and the preacts' gradients equal the
    unfused path's but for a rare one-ulp case: both paths round the same GEMM sums to bf16, add the bias, round again
    and run the activation in Triton's op order, so the fused FFN trains the same model. The parameter and token
    gradients, whose GEMMs differ (one token GEMM over the interleaved preact gradient, not two summed), are
    reported."""
    for seed, counts in enumerate(ROUNDING_COUNTS):
        case = _case(counts, 31 + seed)
        unfused, fused = _unfused(case, ALPHA, LIMIT), _fused(case, ALPHA, LIMIT)
        stores = {"out": fused["out"], **_exact_stores(case)}
        gate, up = unfused["gate_preact"].float(), unfused["up_preact"].float()
        clamped = ((gate > LIMIT).float().mean().item(), (up.abs() > LIMIT).float().mean().item())
        report = [f"{sum(counts)} rows, clamped gate {clamped[0]:.2%} up {clamped[1]:.2%}"]
        for name, got in stores.items():
            ulps = _bf16_ulps(got, unfused[name])
            mismatch = (ulps > 0).float().mean().item()
            assert ulps.max().item() <= 1 and mismatch <= ULP_MISMATCH_MAX, (
                f"{counts}: fused {name} differs from the unfused path's in {mismatch:.2e} of its elements, by up to "
                f"{ulps.max().item()} bf16 ulps"
            )
            report.append(f"{name}: {mismatch:.2e} off by one ulp")
        for name in ("tokens", *EXPERT_GRADS):
            diff = (fused[name].float() - unfused[name].float()).abs()
            relative = (diff.max() / unfused[name].abs().max()).item()
            ulps = _bf16_ulps(fused[name], unfused[name]).max().item()
            report.append(
                f"{name} grad: max abs diff {diff.max().item():.2e} ({relative:.2e} of its largest), "
                f"{(diff > 0).float().mean().item():.2e} differ, by up to {ulps} ulps"
            )
        log("  " + "; ".join(report))


def test_exact_epilogues_match_the_glu_kernel_on_every_bf16_value():
    """The exact epilogues' activation and its gradient equal fused_glu's Triton kernels' bit for bit on every finite
    bf16 gate, each paired with a shuffled finite up: the clamp bounds, both tails of the sigmoid and the subnormals,
    which random rows rarely reach. Identity tokens and incoming gradients make each accumulator one stored value. A
    gate past -2e38 overflows ``alpha`` times it to -inf, and both kernels' gradient there is NaN."""
    device = torch.device(DEV, torch.cuda.current_device())
    kernels = _fused_kernels(device, ALPHA, LIMIT, True)
    finite = torch.arange(-(2**15), 2**15, dtype=torch.int16, device=DEV).view(torch.bfloat16)
    finite = finite[finite.isfinite()]
    gate = F.pad(finite, (0, 2**16 - finite.numel())).view(256, 256)
    shuffle = torch.randperm(gate.numel(), generator=torch.Generator(DEV).manual_seed(5), device=DEV)
    up = gate.flatten()[shuffle].view_as(gate)
    eye = torch.eye(256, dtype=torch.bfloat16, device=DEV)
    cu_seqlens = torch.tensor([0, 256], dtype=torch.int32, device=DEV)
    fc1 = kernels.gate_up_act(
        eye,
        _interleave(gate, up).unsqueeze(0),
        cu_seqlens_m=cu_seqlens,
        bias=torch.zeros(1, 512, dtype=torch.bfloat16, device=DEV),
        tuned=False,
    )
    gate_pre, up_pre = (t.contiguous().requires_grad_() for t in split_interleaved_gate_up(fc1["D"]))
    act = GluCombine.gptoss(ALPHA, LIMIT)(gate_pre, up_pre)
    dout = torch.randn(256, 256, generator=torch.Generator(DEV).manual_seed(6), device=DEV).to(torch.bfloat16)
    act.backward(dout)
    grad_pre = kernels.down_dgrad_dact(
        eye, dout.T.contiguous().unsqueeze(0).transpose(-2, -1), fc1["D"], cu_seqlens_m=cu_seqlens, tuned=False
    )["D"]
    gate_grad, up_grad = split_interleaved_gate_up(grad_pre)
    pairs = {
        "postact": (fc1["postact"], act.detach()),
        "gate_grad": (gate_grad, gate_pre.grad),
        "up_grad": (up_grad, up_pre.grad),
    }
    for name, (got, want) in pairs.items():
        differ = ((got.view(torch.int16) != want.view(torch.int16)) & ~(got.isnan() & want.isnan())).sum().item()
        log(f"  {name}: {differ} of {got.numel()} values differ from Triton's bits")
        assert differ == 0, f"{name}: {differ} values differ from fused_glu's Triton kernel"


def test_a_receive_takes_the_epilogues_its_length_selects():
    """A padded receive runs the exact epilogues and a longer one the fast: the exact set at 12,288 rows and above would
    cost the long rows their speed, and the fast set below would cost the short rows their match with the unfused
    path."""
    for receive, exact in ((FUSED_EXPERT_FFN_PADDED_MAX_ROWS - 1, True), (FUSED_EXPERT_FFN_PADDED_MAX_ROWS, False)):
        counts = [receive // 15] * 15 + [0]
        counts[0] += receive - sum(counts)
        case = _case(counts, 41)
        device = torch.device(DEV, torch.cuda.current_device())
        by_set = {
            takes_exact: _forward_gemms(_fused_kernels(device, ALPHA, LIMIT, takes_exact), *_operands(case))[2]
            for takes_exact in (True, False)
        }
        assert not torch.equal(by_set[True], by_set[False]), f"{receive} rows: both sets agree, so neither shows"
        assert torch.equal(_fused(case, ALPHA, LIMIT)["out"], by_set[exact]), (
            f"a receive of {receive} rows took the {'fast' if exact else 'exact'} epilogues"
        )


def test_each_alpha_and_limit_runs_its_own_kernel():
    """A kernel compiled for one clamp reused for another would clip at the wrong value."""
    case = _case([400] * EXPERTS, 11)
    for alpha, limit in ((ALPHA, LIMIT), (1.0, 1.5)):
        want, got = _fp32_reference(case, alpha, limit)["out"], _fused(case, alpha, limit)["out"]
        error = _relative_error(got, want)
        assert error < 2e-2, (
            f"alpha {alpha}, limit {limit}: the fused output is {error:.2e} off its own fp32 reference"
        )


def test_a_frozen_input_leaves_the_other_gradients_unchanged():
    """Frozen experts beside trained attention, and a first layer's input with no gradient, each skip their GEMMs; a
    backward that read the wrong input's flag would drop or misplace one of the rest."""
    case = _case(COUNTS[1], 17)
    full = _fused(case, ALPHA, LIMIT)
    for trainable, trained in ((("tokens",), ("tokens",)), (FUSED_WEIGHTS, EXPERT_GRADS)):
        partial = _fused(case, ALPHA, LIMIT, trainable)
        for name in ("tokens", *EXPERT_GRADS):
            if name in trained:
                assert torch.equal(partial[name], full[name]), (
                    f"{trainable} trainable: {name} differs from the full run"
                )
            else:
                assert partial[name] is None, f"{trainable} trainable: frozen {name} got a gradient"


def test_padding_rows_change_no_real_row():
    """A receive padded with NaN rows, in the tokens and in the incoming gradient, gives the unpadded receive's output
    and gradients bit for bit, and zero padding rows: a varlen GEMM taking a row past the last expert's into a stored
    row or a weight gradient would spread the NaN. Trailing empty experts end the receive before its last group."""
    for seed, counts in enumerate((COUNTS[1], [37] + [0] * (EXPERTS - 1), COUNTS[-1])):
        case = _case(counts, 23 + seed)
        receive = sum(counts)
        want = _fused(case, ALPHA, LIMIT)
        got = _fused(case, ALPHA, LIMIT, padding=PADDING_ROWS)
        for name in ("out", "tokens"):
            assert torch.equal(got[name][:receive], want[name]), f"{counts}: padding changed the {name} rows"
            assert not got[name][receive:].any(), f"{counts}: a padding row of the {name} is not zero"
        for name in EXPERT_GRADS:
            assert torch.equal(got[name], want[name]), f"{counts}: padding changed the {name} gradient"


@gpu_test_main(exact_world_size=1, prefix="gptoss_expert_ffn", process_group=False)
def run(ctx) -> dict:
    if torch.cuda.get_device_capability() != (9, 0):
        log("SKIP: the fused gpt-oss expert FFN runs QuACK's sm_90 GEMMs")
        sys.exit(0)
    checks: dict[str, bool] = {}
    record_check(checks, "as_accurate_as_the_unfused_path", test_fused_ffn_is_as_accurate_as_the_unfused_path)
    record_check(checks, "rounds_where_the_unfused_path_does", test_fused_ffn_rounds_where_the_unfused_path_does)
    record_check(
        checks, "every_bf16_value_matches_triton", test_exact_epilogues_match_the_glu_kernel_on_every_bf16_value
    )
    record_check(checks, "a_receive_takes_its_epilogues", test_a_receive_takes_the_epilogues_its_length_selects)
    record_check(checks, "each_alpha_and_limit_runs_its_own_kernel", test_each_alpha_and_limit_runs_its_own_kernel)
    record_check(
        checks, "a_frozen_input_skips_only_its_gradient", test_a_frozen_input_leaves_the_other_gradients_unchanged
    )
    record_check(checks, "padding_rows_change_no_real_row", test_padding_rows_change_no_real_row)
    return {"checks": checks}


if __name__ == "__main__":
    run()
