#!/usr/bin/env python
"""Halo's Triton RMSNorm in the Gemma casting mode stays within torch's fused kernel's error against fp64, forward and
backward, at Gemma 4's widths, an untuned one and row counts past a block edge, and rounds as the gemma mode does; a
frozen weight launches no weight gradient. After the load-time warm-up no row count, frozen weight or misaligned input
or weight compiles a kernel, and a norm the kernels do not take (weightless, under ``MIN_ROWS`` rows, or at a width the
warm-up skipped) keeps torch's kernel.
"""

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from halo.kernels import rms_norm
from halo.kernels.rms_norm import RMSNormFunction, warm_rms_norm_kernels
from halo.model_loading.liger.fused_modules import (
    _halo_rms_norm_class,
    native_rms_norm_forward,
    warm_halo_rms_norm_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

EPS = 1e-6
KERNELS = (rms_norm._rms_norm_forward, rms_norm._rms_norm_backward, rms_norm._weight_grad_sum)


def _reference(x, weight):
    """fp64 ``x * rsqrt(mean(x²) + eps) * w``."""
    x = x.double()
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return out * weight.double()


def _leaves(rows, width, *, dtype=torch.bfloat16, weight_dtype=torch.bfloat16, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, width, device="cuda", generator=generator) * 3 + 0.5).to(dtype).requires_grad_()
    weight = (1 + 0.1 * torch.randn(width, device="cuda", generator=generator)).to(weight_dtype).requires_grad_()
    grad = torch.randn(rows, width, device="cuda", generator=generator).to(dtype)
    return x, weight, grad


def _errors(fn, x, weight, grad, expected, expected_grads):
    x = x.detach().clone().requires_grad_()
    weight = weight.detach().clone().requires_grad_()
    out = fn(x, weight)
    out.backward(grad)
    errors = [fro_rel_err(out, expected), fro_rel_err(x.grad, expected_grads[0])]
    return [*errors, fro_rel_err(weight.grad, expected_grads[1])], out


def test_matches_fp64_no_worse_than_torch(rows, width, weight_dtype=torch.bfloat16):
    x, weight, grad = _leaves(rows, width, weight_dtype=weight_dtype)
    x64 = x.detach().double().requires_grad_()
    w64 = weight.detach().double().requires_grad_()
    expected = _reference(x64, w64)
    expected.backward(grad.double())
    expected_grads = (x64.grad, w64.grad)

    def native(x, weight):
        if weight.dtype != x.dtype:
            return torch.nn.functional.rms_norm(x.float(), (width,), weight.float(), EPS).type_as(x)
        return torch.nn.functional.rms_norm(x, (width,), weight, EPS)

    halo, out = _errors(lambda x, w: RMSNormFunction.apply(x, w, EPS), x, weight, grad, expected, expected_grads)
    torch_errors, _ = _errors(native, x, weight, grad, expected, expected_grads)
    assert out.dtype == x.dtype and out.shape == x.shape
    for label, got, floor in zip(("output", "dx", "dw"), halo, torch_errors, strict=False):
        assert got <= 1.5 * floor + 1e-6, f"{label}: halo {got:.2e} against torch's {floor:.2e}"


def test_the_output_rounds_as_the_gemma_mode_not_the_llama_mode():
    """Both modes stay within the fp64 bound; only the gemma mode's one rounding after the fp32 weight multiply matches
    Gemma 4's own norm output almost everywhere."""
    x, weight, _ = _leaves(8192, 2816)
    out = RMSNormFunction.apply(x, weight, EPS)
    xf = x.detach().float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    gemma = (normed * weight.detach().float()).to(x.dtype)
    llama = normed.to(x.dtype) * weight.detach()
    llama_mismatch = (llama != gemma).float().mean().item()
    assert llama_mismatch > 0.05, f"premise: the llama mode rounds apart on {llama_mismatch:.1%} of outputs only"
    mismatch = (out != gemma).float().mean().item()
    assert mismatch < 0.01, f"{mismatch:.1%} of outputs round apart from the gemma mode"


class _Unlaunchable:
    def __getitem__(self, grid):
        raise AssertionError("the weight-gradient sum launched")


def test_a_frozen_weight_launches_no_weight_gradient_and_the_input_gradient_holds():
    summed = rms_norm._weight_grad_sum
    rms_norm._weight_grad_sum = _Unlaunchable()
    try:
        x, weight, grad = _leaves(4096, 512)
        launched = False
        try:
            RMSNormFunction.apply(x, weight, EPS).backward(grad)
        except (AssertionError, RuntimeError) as error:
            launched = "the weight-gradient sum launched" in str(error)
        assert launched, "premise: a trained weight launches the weight-gradient sum"
        x.grad = None
        weight.requires_grad_(False)
        RMSNormFunction.apply(x, weight, EPS).backward(grad)
    finally:
        rms_norm._weight_grad_sum = summed
    x64 = x.detach().double().requires_grad_()
    _reference(x64, weight.double()).backward(grad.double())
    assert fro_rel_err(x.grad, x64.grad) < 1e-2


def test_a_second_row_count_and_a_misaligned_input_compile_nothing():
    """Row counts are not specialized and a misaligned view is copied, so after one call per width the kernels' caches
    hold still."""
    for kernel in KERNELS:
        kernel.device_caches.clear()
    device = torch.cuda.current_device()
    for width in (2816, 256):
        x, weight, grad = _leaves(8192, width)
        RMSNormFunction.apply(x, weight, EPS).backward(grad)
    compiled = sum(len(kernel.device_caches[device][0]) for kernel in KERNELS)
    assert compiled == 6, (
        f"premise: a forward, a backward and a weight-gradient sum per width compiled, not {compiled}"
    )
    for rows in (8191, 17, 1):
        for width in (2816, 256):
            x, weight, grad = _leaves(rows, width, seed=rows)
            RMSNormFunction.apply(x, weight, EPS).backward(grad)
    padded = torch.randn(4097 * 256 + 3, device="cuda").bfloat16()
    view = padded[3:].view(4097, 256).requires_grad_()  # 6 bytes past an aligned allocation
    _, weight, grad = _leaves(4097, 256)
    out = RMSNormFunction.apply(view, weight, EPS)
    out.backward(grad)
    view64, w64 = view.detach().double().requires_grad_(), weight.detach().double().requires_grad_()
    expected = _reference(view64, w64)
    expected.backward(grad.double())
    assert fro_rel_err(out, expected) < 1e-2 and fro_rel_err(view.grad, view64.grad) < 1e-2
    assert sum(len(kernel.device_caches[device][0]) for kernel in KERNELS) == compiled


def _compiled(device) -> int:
    return sum(len(kernel.device_caches[device][0]) for kernel in KERNELS)


def test_after_the_warm_up_no_launch_compiles_and_only_a_weighted_norm_of_min_rows_takes_the_kernels():
    """The warm-up takes each weighted norm's width, trained or frozen. A weightless norm, a call under ``MIN_ROWS``
    rows and a norm at a width the warm-up skipped run torch's kernel rather than compile a variant mid-run."""
    for kernel in KERNELS:
        kernel.device_caches.clear()
    rms_norm._warmed.clear()
    device = torch.cuda.current_device()
    norm = _halo_rms_norm_class(Gemma4RMSNorm)
    trained, frozen = norm(256, eps=EPS).cuda().bfloat16(), norm(256, eps=EPS).cuda().bfloat16()
    frozen.weight.requires_grad_(False)
    weightless = norm(256, eps=EPS, with_scale=False).cuda()
    warm_halo_rms_norm_kernels(torch.nn.ModuleList([trained, frozen, weightless]))
    warmed = _compiled(device)
    assert warmed == 4, f"premise: a forward, two backwards and one weight-gradient sum warmed, not {warmed}"
    misaligned = torch.zeros(257, device="cuda", dtype=torch.bfloat16)
    misaligned[1:] = 1.0
    unaligned = norm(256, eps=EPS).cuda().bfloat16()
    unaligned.weight = torch.nn.Parameter(misaligned[1:])  # 2 bytes past an aligned allocation
    unwarmed = norm(384, eps=EPS).cuda().bfloat16()
    for rows in (rms_norm.MIN_ROWS + 4097, rms_norm.MIN_ROWS, rms_norm.MIN_ROWS - 1):
        for module in (trained, frozen, unaligned, weightless, unwarmed):
            x = torch.randn(rows, 384 if module is unwarmed else 256, device="cuda").bfloat16().requires_grad_()
            weight = getattr(module, "weight", None) if getattr(module, "with_scale", True) else None
            expected = module in (trained, frozen, unaligned) and rows >= rms_norm.MIN_ROWS
            assert rms_norm.supports_rms_norm(x, weight) is expected, f"{rows} rows took the wrong kernel"
            out = module(x)
            out.backward(torch.ones_like(out))
            if not expected:
                assert torch.equal(out, native_rms_norm_forward(module, x))
    assert _compiled(device) == warmed, f"{_compiled(device) - warmed} kernel variant(s) compiled after the warm-up"


def test_the_warm_up_compiles_each_width_and_dtype_it_is_given():
    rms_norm._warmed.clear()
    warm_rms_norm_kernels(torch.device("cuda"), 512, torch.float32)
    x, weight = torch.randn(rms_norm.MIN_ROWS, 512, device="cuda"), torch.ones(512, device="cuda")
    assert rms_norm.supports_rms_norm(x, weight)
    assert not rms_norm.supports_rms_norm(x.bfloat16(), weight.bfloat16()), "a dtype the warm-up skipped took them"


@gpu_test_main(exact_world_size=1, prefix="rms_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    # Gemma 4's hidden, sliding and global norms (rows as at 8k tokens), an untuned width that pads its block, and row
    # counts that end inside a forward and a backward block.
    for rows, width in ((8192, 2816), (131072, 256), (131072, 512), (3000, 1000), (8191, 256), (4097, 512)):
        record_check(
            checks,
            f"matches_fp64_no_worse_than_torch[{rows}x{width}]",
            lambda: test_matches_fp64_no_worse_than_torch(rows, width),
        )
    record_check(
        checks,
        "an_fp32_weight_matches_fp64_no_worse_than_torch",
        lambda: test_matches_fp64_no_worse_than_torch(8192, 2816, weight_dtype=torch.float32),
    )
    record_check(
        checks,
        "the_output_rounds_as_the_gemma_mode_not_the_llama_mode",
        test_the_output_rounds_as_the_gemma_mode_not_the_llama_mode,
    )
    record_check(
        checks,
        "a_frozen_weight_launches_no_weight_gradient_and_the_input_gradient_holds",
        test_a_frozen_weight_launches_no_weight_gradient_and_the_input_gradient_holds,
    )
    record_check(
        checks,
        "a_second_row_count_and_a_misaligned_input_compile_nothing",
        test_a_second_row_count_and_a_misaligned_input_compile_nothing,
    )
    record_check(
        checks,
        "after_the_warm_up_no_launch_compiles_and_only_a_weighted_norm_of_min_rows_takes_the_kernels",
        test_after_the_warm_up_no_launch_compiles_and_only_a_weighted_norm_of_min_rows_takes_the_kernels,
    )
    record_check(
        checks,
        "the_warm_up_compiles_each_width_and_dtype_it_is_given",
        test_the_warm_up_compiles_each_width_and_dtype_it_is_given,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
