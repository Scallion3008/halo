#!/usr/bin/env python
"""The fused gpt-oss expert FFN against the unfused grouped GEMMs it replaces and an fp32 per-expert reference, forward
and every gradient, at gpt-oss-20b's ep2 expert shapes: receives with empty experts, one row per expert (the EP
warm-up's), and rows equal to either GEMM's width, where QuACK's shape inference would misread the bias. Each
``alpha``/``limit`` gets its own kernel, a frozen input skips its gradient, and padding rows past the receive change
nothing. Hopper only: elsewhere the layer never takes this path."""

import sys

import torch

from halo.kernels.fused_glu import GluCombine
from halo.kernels.gptoss_expert_ffn import fused_expert_ffn, supports_fused_expert_ffn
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
    """Today's grouped path: gate and up apart, each plus its gathered bias, through the latched gpt-oss combine."""
    names = ("gate", "up", "down", "gate_bias", "up_bias", "down_bias", "tokens")
    p = {name: case[name].to(torch.bfloat16).requires_grad_() for name in names}
    offs, ids = case["offs"], case["expert_ids"]
    gate = grouped_mm(p["tokens"], p["gate"], offs=offs) + MoEExpertBiasGather.apply(p["gate_bias"], ids)
    up = grouped_mm(p["tokens"], p["up"], offs=offs) + MoEExpertBiasGather.apply(p["up_bias"], ids)
    act = GluCombine.gptoss(alpha, limit)(gate, up)
    out = grouped_mm(act, p["down"], offs=offs) + MoEExpertBiasGather.apply(p["down_bias"], ids)
    out.backward(case["grad_out"].to(torch.bfloat16))
    return {"out": out.detach(), **{name: t.grad for name, t in p.items()}}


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
    record_check(checks, "each_alpha_and_limit_runs_its_own_kernel", test_each_alpha_and_limit_runs_its_own_kernel)
    record_check(
        checks, "a_frozen_input_skips_only_its_gradient", test_a_frozen_input_leaves_the_other_gradients_unchanged
    )
    record_check(checks, "padding_rows_change_no_real_row", test_padding_rows_change_no_real_row)
    return {"checks": checks}


if __name__ == "__main__":
    run()
