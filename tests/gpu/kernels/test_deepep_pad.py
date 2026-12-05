#!/usr/bin/env python
"""Single-launch stride-aware Triton ``pad_hidden_dim`` matches eager padding across dtypes, widths, strided views,
empty tensors, and reuses one compiled binary across contiguous and strided row layouts."""

import torch

from halo.kernels import deepep_pad
from halo.kernels.deepep_pad import pad_hidden_dim, warm_pad_hidden_dim
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def _eager_pad(x: torch.Tensor, padded_hidden: int) -> torch.Tensor:
    out = x.new_empty((*x.shape[:-1], padded_hidden))
    out[..., : x.shape[-1]].copy_(x)
    out[..., x.shape[-1] :].zero_()
    return out


def test_pad_hidden_dim_cuda_matches_eager_contiguous_and_strided():
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for hidden, padded in ((2688, 2816), (2880, 3072), (255, 256), (257, 512)):
            for n_rows in (0, 1, 17, 4099):
                gen = torch.Generator(device=DEV).manual_seed(hidden + n_rows)
                # Contiguous 2D.
                x = torch.randn(n_rows, hidden, generator=gen, device=DEV, dtype=dtype)
                got = pad_hidden_dim(x, padded)
                want = _eager_pad(x, padded)
                assert got.is_contiguous() and torch.equal(got, want), (dtype, hidden, n_rows, "contig")

                # Sliced row-strided 2D view (the layout DeepEP _slice hands back).
                wide = torch.randn(n_rows, padded, generator=gen, device=DEV, dtype=dtype)
                sliced = wide[:, :hidden]
                assert n_rows == 0 or sliced.stride() == (padded, 1)
                got_s = pad_hidden_dim(sliced, padded)
                want_s = _eager_pad(sliced, padded)
                assert got_s.is_contiguous() and torch.equal(got_s, want_s), (dtype, hidden, n_rows, "sliced")

                # Arbitrary larger row stride (including non-multiple-of-8 stride).
                extra_stride = padded + 19
                wider = torch.randn(n_rows, extra_stride, generator=gen, device=DEV, dtype=dtype)
                arb = wider[:, :hidden]
                got_a = pad_hidden_dim(arb, padded)
                assert got_a.is_contiguous() and torch.equal(got_a, _eager_pad(arb, padded))

    # Non-unit trailing stride (transposed) and 3D input.
    transposed = torch.randn(2688, 37, device=DEV, dtype=torch.bfloat16).t()
    assert transposed.stride(-1) != 1
    assert torch.equal(pad_hidden_dim(transposed, 2816), _eager_pad(transposed, 2816))

    x3d = torch.randn(2, 13, 2688, device=DEV, dtype=torch.bfloat16)
    assert torch.equal(pad_hidden_dim(x3d, 2816), _eager_pad(x3d, 2816))


def test_pad_hidden_dim_one_compile_serves_contiguous_and_strided():
    kernel = deepep_pad._pad_hidden_kernel
    kernel.device_caches.clear()

    warm_pad_hidden_dim(2688, 2816, device=torch.device(DEV), dtype=torch.bfloat16)
    warm = _compiled_binaries(kernel)
    assert warm == 1, f"expected 1 warmed binary, got {warm}"

    for n_rows in (1, 17, 4096, 18432):
        contig = torch.randn(n_rows, 2688, device=DEV, dtype=torch.bfloat16)
        sliced = torch.randn(n_rows, 2816, device=DEV, dtype=torch.bfloat16)[:, :2688]
        wider = torch.randn(n_rows, 3072, device=DEV, dtype=torch.bfloat16)[:, :2688]
        for tensor in (contig, sliced, wider):
            out = pad_hidden_dim(tensor, 2816)
            assert out.shape == (n_rows, 2816) and out.is_contiguous()
            assert torch.equal(out[:, :2688], tensor)
            assert torch.count_nonzero(out[:, 2688:]) == 0

    assert _compiled_binaries(kernel) == warm, "row count or aligned row stride compiled a new binary"


def test_pad_hidden_dim_int64_offset():
    """``n_rows * row_stride`` past ``2**31`` must stay int64 (int32 wraps negative and illegal-accesses)."""
    n_rows, hidden, padded = 768_000, 2688, 2816
    assert n_rows * padded > 2**31
    wide = torch.zeros((n_rows, padded), device=DEV, dtype=torch.bfloat16)
    wide[-1, :hidden] = 3.5
    wide[-1, hidden:] = 9.0
    out = pad_hidden_dim(wide[:, :hidden], padded)
    assert torch.all(out[-1, :hidden] == 3.5)
    assert torch.all(out[-1, hidden:] == 0.0)


@gpu_test_main(exact_world_size=1, prefix="deepep_pad", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "pad_hidden_dim_cuda_matches_eager_contiguous_and_strided",
        test_pad_hidden_dim_cuda_matches_eager_contiguous_and_strided,
    )
    record_check(
        checks,
        "pad_hidden_dim_one_compile_serves_contiguous_and_strided",
        test_pad_hidden_dim_one_compile_serves_contiguous_and_strided,
    )
    if torch.cuda.mem_get_info()[1] / 2**30 >= 32:
        record_check(checks, "pad_hidden_dim_int64_offset", test_pad_hidden_dim_int64_offset)
    return {"checks": checks}


if __name__ == "__main__":
    run()
