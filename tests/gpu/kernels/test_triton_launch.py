#!/usr/bin/env python
"""``halo.kernels.triton_launch.launch`` runs the compiled kernel Triton's own launch picked: the same output as
``kernel[grid]``, a new specialization through Triton, and every launch through Triton while a hook watches."""

import torch
import triton
import triton.language as tl
from triton import knobs

from halo.kernels.triton_launch import _COMPILED_ATTR, launch
from tests.common.harness import gpu_test_main, record_check


@triton.jit
def _scaled_copy_kernel(src_ptr, dst_ptr, n, scale, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask) * scale, mask=mask)


BLOCK = 128


def _run(src, n, scale, *, direct):
    dst = torch.full_like(src, -1.0)
    grid = (triton.cdiv(n, BLOCK),)
    if direct:
        launch(_scaled_copy_kernel, grid, src, dst, n, scale, BLOCK=BLOCK)
    else:
        _scaled_copy_kernel[grid](src, dst, n, scale, BLOCK=BLOCK)
    return dst


def _variants() -> int:
    return len(_scaled_copy_kernel.__dict__.get(_COMPILED_ATTR, {}))


def test_a_cached_launch_writes_what_triton_writes():
    src = torch.randn(1000, device="cuda")
    want = _run(src, 1000, 3.0, direct=False)
    for _ in range(2):  # the first launch goes through Triton, the second reuses its kernel
        got = _run(src, 1000, 3.0, direct=True)
        assert torch.equal(got, want), "a launch() writes other values than kernel[grid]"
    # Other launch scalars at the same specialization reuse the kernel.
    variants = _variants()
    assert torch.equal(_run(src, 999, 0.5, direct=True), _run(src, 999, 0.5, direct=False))
    assert _variants() == variants, "a scalar of the same specialization took a kernel of its own"


def test_a_new_specialization_goes_through_triton():
    base = torch.randn(1001, device="cuda")
    misaligned = base[1:]  # 4 bytes past the allocation: not divisible by 16, so Triton specializes anew
    variants = _variants()
    for _ in range(2):
        assert torch.equal(_run(misaligned, 1000, 2.0, direct=True), _run(misaligned, 1000, 2.0, direct=False))
    assert _variants() == variants + 1, "a misaligned pointer reused the aligned pointer's kernel"


def test_a_hook_watching_launches_sees_every_launch():
    src = torch.randn(256, device="cuda")
    _run(src, 256, 1.0, direct=True)
    seen = []

    def hook(metadata):
        seen.append(metadata.get()["name"])

    knobs.runtime.launch_enter_hook.add(hook)
    try:
        _run(src, 256, 1.0, direct=True)
    finally:
        knobs.runtime.launch_enter_hook.remove(hook)
    assert seen == ["_scaled_copy_kernel"], f"the launch hook saw {seen}"


def test_a_launch_runs_on_the_current_stream():
    src = torch.randn(1 << 16, device="cuda")
    _run(src, src.numel(), 2.0, direct=True)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        torch.cuda._sleep(10_000_000)
        dst = _run(src, src.numel(), 2.0, direct=True)
    side.synchronize()
    assert torch.equal(dst, src * 2.0), "the launch ran off the stream it was asked on"


@gpu_test_main(prefix="triton_launch", partial_state=False)
def run(ctx):
    checks: dict[str, bool] = {}
    record_check(checks, "a_cached_launch_writes_what_triton_writes", test_a_cached_launch_writes_what_triton_writes)
    record_check(checks, "a_new_specialization_goes_through_triton", test_a_new_specialization_goes_through_triton)
    record_check(checks, "a_hook_watching_launches_sees_every_launch", test_a_hook_watching_launches_sees_every_launch)
    record_check(checks, "a_launch_runs_on_the_current_stream", test_a_launch_runs_on_the_current_stream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
