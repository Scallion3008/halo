#!/usr/bin/env python
"""The fused squared norm the clip takes on CUDA (``halo/kernels/squared_norm.py``) against a float64 sum and the
per-tensor norm it replaces, over a dense model's spread of gradient sizes."""

import torch

from halo.kernels import squared_norm
from halo.kernels.squared_norm import fused_squared_norm, supports_fused_squared_norm, warm_squared_norm_kernel
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq
from tests.common.harness import gpu_test_main, record_check

_PROGRAM = squared_norm._BLOCK_SIZE * squared_norm._BLOCKS_PER_PROGRAM
# Norm weights, a sub-block tail, block and program boundaries, and matrices of many programs; three launches.
SHAPES = (
    *((128,),) * 300,
    *((2560,),) * 300,
    (1,),
    (squared_norm._BLOCK_SIZE + 1,),
    (_PROGRAM,),
    (_PROGRAM + 1,),
    (2560, 9728),
    (1024, 2560),
    (5, 7, 11),
)


def _grads() -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(0)
    return [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for shape in SHAPES]


def _float64_sum(tensors: list[torch.Tensor]) -> torch.Tensor:
    return sum(tensor.double().square().sum() for tensor in tensors).to(torch.float32)


def test_fused_sum_matches_float64_and_the_per_tensor_norm():
    grads = _grads()
    assert len(grads) > 2 * squared_norm._TENSORS_PER_LAUNCH and supports_fused_squared_norm(grads)
    got = fused_squared_norm(grads)
    assert got.dtype is torch.float32 and got.shape == () and got.device == grads[0].device
    torch.testing.assert_close(got, _float64_sum(grads), rtol=1e-6, atol=0)
    per_tensor = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, dtype=torch.float32))).pow(2)
    torch.testing.assert_close(got, per_tensor, rtol=1e-5, atol=0)
    for grad in grads[-9:]:
        torch.testing.assert_close(fused_squared_norm([grad]), _float64_sum([grad]), rtol=1e-6, atol=0)


def test_the_clip_norm_takes_the_fused_sum():
    grads = _grads()
    launches = []
    kernel = squared_norm._squared_norm_kernel

    class _Counting:
        def __getitem__(self, grid):
            launches.append(grid)
            return kernel[grid]

    squared_norm._squared_norm_kernel = _Counting()
    try:
        got = local_grad_norm_sq(grads, device=grads[0].device)
        mixed = local_grad_norm_sq([*grads, grads[0].float()], device=grads[0].device)
    finally:
        squared_norm._squared_norm_kernel = kernel
    assert len(launches) == -(-len(grads) // squared_norm._TENSORS_PER_LAUNCH), launches
    torch.testing.assert_close(got, _float64_sum(grads), rtol=1e-6, atol=0)
    torch.testing.assert_close(mixed, _float64_sum([*grads, grads[0]]), rtol=1e-5, atol=0)


def test_a_non_finite_gradient_reaches_the_norm():
    for value, check in ((float("nan"), torch.isnan), (float("inf"), torch.isinf)):
        for index, position in ((0, 5), (-1, -1), (-3, 0), (-3, -1)):
            grads = _grads()
            grads[index].view(-1)[position] = value
            assert check(fused_squared_norm(grads)), f"{value} at {position} of tensor {index} was lost"


def test_one_compile_serves_every_gradient_list():
    """A variant first selected at a clip would compile mid-run."""
    kernel = squared_norm._squared_norm_kernel
    cache = kernel.device_caches[torch.cuda.current_device()][0]
    assert len(cache) == 1, f"the warm-up compiled {len(cache)} variants"
    grads = _grads()
    for subset in (grads, grads[:1], grads[1:258], grads[-4:], [grads[-1][:, :, 3:].contiguous()]):
        assert supports_fused_squared_norm(subset)
        fused_squared_norm(subset)
    assert len(cache) == 1, "a gradient list compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="squared_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    warm_squared_norm_kernel(torch.device("cuda", torch.cuda.current_device()))
    record_check(checks, "one_compile_serves_every_gradient_list", test_one_compile_serves_every_gradient_list)
    record_check(
        checks,
        "fused_sum_matches_float64_and_the_per_tensor_norm",
        test_fused_sum_matches_float64_and_the_per_tensor_norm,
    )
    record_check(checks, "the_clip_norm_takes_the_fused_sum", test_the_clip_norm_takes_the_fused_sum)
    record_check(checks, "a_non_finite_gradient_reaches_the_norm", test_a_non_finite_gradient_reaches_the_norm)
    return {"checks": checks}


if __name__ == "__main__":
    run()
