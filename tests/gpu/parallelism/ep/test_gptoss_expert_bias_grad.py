#!/usr/bin/env python
"""``MoEExpertBiasGather``'s atomic-free expert-bias gradient, a GEMM in place of the ``index_add_`` that serializes
under eids duplication (~12% of the step)."""

import torch

from halo.kernels.moe_permute import MoEExpertBiasGather
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

E, DIM, N = 32, 256, 512
# Expert counts and receive lengths off a multiple of 8, where the GEMM's layout decides its kernel; gpt-oss-20b at ep8
# holds 4 experts a rank.
UNALIGNED = ((4, 517), (12, 1023), (16, 49155))


def _case(dtype, device="cuda", empty_expert=None, experts=E, rows=N):
    """``eids`` need not be sorted (the GEMM backward is order-independent); sorted to mirror the real dispatch."""
    g = torch.Generator(device=device).manual_seed(0)
    eids = torch.randint(0, experts, (rows,), generator=g, device=device)
    if empty_expert is not None:
        eids = eids[eids != empty_expert]  # Guarantees one expert receives no tokens.
    eids = eids.sort().values
    bias = torch.randn(experts, DIM, generator=g, device=device, dtype=dtype)
    grad = torch.randn(eids.shape[0], DIM, generator=g, device=device, dtype=dtype)
    return bias, eids, grad


def _fp64_bias_grad(eids, grad, experts=E):
    """The fp64 sum of each expert's rows, and the fp32 rounding bound of a sum of that many."""
    want = torch.zeros(experts, DIM, device=grad.device, dtype=torch.float64).index_add_(0, eids, grad.double())
    magnitude = torch.zeros_like(want).index_add_(0, eids, grad.double().abs())
    return want, eids.numel() * 2**-24 * magnitude


def _reference_bias_grad(bias, eids, grad):
    b = bias.clone().requires_grad_(True)
    (b.index_select(0, eids) * grad).sum().backward()
    return b.grad


def _fix_bias_grad(bias, eids, grad):
    b = bias.clone().requires_grad_(True)
    (MoEExpertBiasGather.apply(b, eids) * grad).sum().backward()
    return b.grad


def test_forward_is_plain_gather():
    bias, eids, _ = _case(torch.bfloat16)
    out = MoEExpertBiasGather.apply(bias, eids)
    assert torch.equal(out, bias.index_select(0, eids))  # Byte-identical forward.


def test_bias_grad_matches_reference_fp32():
    bias, eids, grad = _case(torch.float32)
    (want, rounding), fix = _fp64_bias_grad(eids, grad), _fix_bias_grad(bias, eids, grad)
    assert bool(((fix.double() - want).abs() <= rounding).all()), (
        f"fp32 bias-grad error {max_abs_rel_err(fix, want):.2e}"
    )
    assert torch.equal(fix, _fix_bias_grad(bias, eids, grad)), "two runs of the bias gradient differ"


def test_bias_grad_matches_reference_bf16():
    bias, eids, grad = _case(torch.bfloat16)
    ref, fix = _reference_bias_grad(bias, eids, grad), _fix_bias_grad(bias, eids, grad)
    rel = max_abs_rel_err(fix, ref)
    assert rel < 5e-2, f"bf16 bias-grad rel error {rel:.2e} exceeds accumulation tolerance"


def test_bias_grad_at_unaligned_expert_counts_and_receives():
    """fp32 accumulation, then one rounding to the bias dtype: within the fp32 bound, plus half a bf16 ulp."""
    for experts, rows in UNALIGNED:
        for dtype in (torch.float32, torch.bfloat16):
            bias, eids, grad = _case(dtype, experts=experts, rows=rows)
            fix = _fix_bias_grad(bias, eids, grad)
            assert fix.shape == bias.shape and fix.dtype == dtype, f"{experts} experts: {fix.shape} {fix.dtype}"
            want, rounding = _fp64_bias_grad(eids, grad, experts)
            if dtype == torch.bfloat16:
                rounding = rounding + want.abs() * 2**-8
            assert bool(((fix.double() - want).abs() <= rounding).all()), (
                f"{experts} experts x {rows} rows {dtype}: bias-grad error {max_abs_rel_err(fix, want):.2e}"
            )


def test_empty_expert_gets_zero_grad():
    empty = 7
    bias, eids, grad = _case(torch.float32, empty_expert=empty)
    assert (eids == empty).sum() == 0
    fix = _fix_bias_grad(bias, eids, grad)
    assert fix[empty].abs().max().item() == 0.0


@gpu_test_main(prefix="gptoss_expert_bias_grad", partial_state=False)
def run(ctx):
    checks: dict[str, bool] = {}
    record_check(checks, "forward_is_plain_gather", test_forward_is_plain_gather)
    record_check(checks, "bias_grad_matches_reference_fp32", test_bias_grad_matches_reference_fp32)
    record_check(checks, "bias_grad_matches_reference_bf16", test_bias_grad_matches_reference_bf16)
    record_check(
        checks,
        "bias_grad_at_unaligned_expert_counts_and_receives",
        test_bias_grad_at_unaligned_expert_counts_and_receives,
    )
    record_check(checks, "empty_expert_gets_zero_grad", test_empty_expert_gets_zero_grad)
    return {"checks": checks}


if __name__ == "__main__":
    run()
