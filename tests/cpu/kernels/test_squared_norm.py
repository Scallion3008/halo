#!/usr/bin/env python
"""The fused squared norm behind gradient clipping (``halo/kernels/squared_norm.py``): its launch table, what it
admits, the one variant it compiles, and the kernel against a float64 sum under Triton's interpreter in a fresh
process."""

import re

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature

from halo.kernels import squared_norm
from halo.kernels.squared_norm import (
    _BLOCK_SIZE,
    _BLOCKS_PER_PROGRAM,
    _TENSORS_PER_LAUNCH,
    _launch_plan,
    _squared_norm_kernel,
    fused_squared_norm,
    supports_fused_squared_norm,
    warm_squared_norm_kernel,
)
from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq
from tests.common.repo import probe_findings

_PROGRAM = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
# bf16 elements of the 16 bytes a tensor must start on.
_BOUNDARY = 16 // torch.bfloat16.itemsize
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
_GLOBAL_LOAD = re.compile(r"^\s+(?:@%p\d+\s+)?(ld\.global[\w.]*)", re.M)
_MARKER = "SQUARED_NORM_MISMATCHES:"
# Sub-block, block-boundary, program-boundary and multi-program tensors, laid out of address order so offsets from a
# launch's first tensor run both ways. At a cap of 4 the last launch is short of its table.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import squared_norm
from halo.kernels.squared_norm import fused_squared_norm

torch.Tensor.pin_memory = lambda self: self
block = squared_norm._BLOCK_SIZE
program = block * squared_norm._BLOCKS_PER_PROGRAM
numels = (1, 7, 128, block - 1, block, block + 1, 3 * block + 16, program - 1, program, program + 1)
numels += (2 * program + 3 * block + 5,)
starts, end = [], 0
for n in numels:
    starts.append(end)
    end += -(-n // {_BOUNDARY}) * {_BOUNDARY} + {_BOUNDARY}
storage = torch.randn(end, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(3))
order = torch.randperm(len(numels), generator=torch.Generator().manual_seed(4)).tolist()
tensors = [storage[starts[i] : starts[i] + numels[i]] for i in order]


def reference(group):
    return sum(tensor.double().square().sum() for tensor in group).to(torch.float32)


def differs(group):
    got = fused_squared_norm(group)
    return got.dtype is not torch.float32 or got.shape != () or not torch.allclose(
        got, reference(group), rtol=1e-6, atol=0
    )


findings = []
for cap in ({_TENSORS_PER_LAUNCH}, 4):
    squared_norm._TENSORS_PER_LAUNCH = cap
    if differs(tensors):
        findings.append(f"cap {{cap}}: the sum over every tensor differs")
    findings += [f"cap {{cap}}: {{t.numel()}} elements alone differ" for t in tensors if differs([t])]
    if differs([tensors[0], storage[:0], tensors[1]]):
        findings.append(f"cap {{cap}}: an empty tensor changed the sum")
    for value in (float("nan"), float("inf")):
        for tensor in tensors:
            # The last element sits in the short block, the first in a full one when the tensor has one.
            for position in (0, tensor.numel() - 1):
                kept = tensor[position].clone()
                tensor[position] = value
                got = fused_squared_norm(tensors)
                tensor[position] = kept
                if not (got.isnan() if value != value else got.isinf()):
                    findings.append(f"cap {{cap}}: {{value}} at {{position}} of {{tensor.numel()}}: {{got.item()}}")
if fused_squared_norm([storage[:0]]).item() != 0.0:
    findings.append("empty tensors alone do not sum to zero")
shifted = [storage[start + {_BOUNDARY} : start + {_BOUNDARY} + n] for start, n in zip(starts, numels)]
if torch.allclose(fused_squared_norm(shifted), reference(tensors), rtol=1e-6, atol=0):
    findings.append("tensors moved by one boundary summed like the originals: the comparison is blind")
print({_MARKER!r} + "|".join(findings))
"""


def _aligned(numels: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> list[torch.Tensor]:
    """Slices of one storage, each starting on a 16-byte boundary, one boundary apart."""
    per_boundary = 16 // dtype.itemsize
    starts, end = [], 0
    for n in numels:
        starts.append(end)
        end += -(-n // per_boundary) * per_boundary + per_boundary
    storage = torch.arange(end, dtype=torch.float32).to(dtype)
    assert storage.data_ptr() % 16 == 0
    return [storage[start : start + n] for start, n in zip(starts, numels, strict=True)]


@pytest.fixture
def warmed_cpu(monkeypatch):
    monkeypatch.setattr(squared_norm, "_warmed_devices", {torch.device("cpu")})


def test_plan_addresses_every_tensor_and_counts_its_programs(monkeypatch):
    monkeypatch.setattr(squared_norm, "_TENSORS_PER_LAUNCH", 4)
    numels = (1, _PROGRAM, _PROGRAM + 1, 5, 3 * _PROGRAM, 2 * _PROGRAM - 1)
    tensors = _aligned(numels)
    # The second launch's first tensor is not its lowest address.
    tensors[4], tensors[5] = tensors[5], tensors[4]

    table, programs = _launch_plan(tensors)

    assert table.dtype is torch.int64 and table.shape == (6, 3)
    assert programs == [1 + 1 + 2 + 1, 2 + 3]
    assert table[:, 0].tolist() == [0, 1, 2, 4, 0, 2]
    assert table[:, 1].tolist() == [t.numel() for t in tensors]
    bases = [tensors[0].data_ptr()] * 4 + [tensors[4].data_ptr()] * 2
    assert table[:, 2].tolist() == [(t.data_ptr() - base) // 2 for t, base in zip(tensors, bases, strict=True)]
    assert table[5, 2].item() < 0 and all(offset % _BOUNDARY == 0 for offset in table[:, 2].tolist())


def test_plan_refuses_what_the_kernel_would_misread():
    good, other = _aligned((64, 64))
    with pytest.raises(ValueError, match="16-byte boundary"):
        _launch_plan([good, other[1:]])
    with pytest.raises(ValueError, match="non-empty"):
        _launch_plan([good, other[:0]])


def test_a_device_the_warm_up_never_compiled_for_is_unsupported():
    assert not supports_fused_squared_norm(_aligned((64, 64)))


def test_the_warm_up_admits_no_host_device():
    warm_squared_norm_kernel(torch.device("cpu"))
    assert not squared_norm._warmed_devices


@pytest.mark.usefixtures("warmed_cpu")
def test_aligned_contiguous_bf16_tensors_are_supported():
    assert supports_fused_squared_norm(_aligned((64, 0, 1, _PROGRAM + 3)))
    assert not supports_fused_squared_norm([])


@pytest.mark.usefixtures("warmed_cpu")
@pytest.mark.parametrize(
    "other",
    [
        _aligned((64,), torch.float32)[0],
        _aligned((64,))[0][1:],
        _aligned((64,))[0].reshape(8, 8).t(),
        _aligned((64,))[0].requires_grad_(),
        nn.Parameter(_aligned((64,))[0], requires_grad=False),
        _aligned((64,))[0].to(torch.device("meta")),
    ],
    ids=("fp32", "misaligned", "strided", "in_autograd", "subclass", "other_device"),
)
def test_one_tensor_the_kernel_cannot_read_sends_the_list_to_the_per_tensor_norm(other):
    good = _aligned((64,))[0]
    assert supports_fused_squared_norm([good])
    assert not supports_fused_squared_norm([good, other])


def test_the_clip_norm_takes_the_fused_sum_only_where_supported(monkeypatch):
    shards = _aligned((64, 32))
    want = sum(shard.double().square().sum() for shard in shards).to(torch.float32)
    calls = []
    monkeypatch.setattr(grad_clipping, "fused_squared_norm", lambda tensors: calls.append(tensors) or want + 1)

    torch.testing.assert_close(local_grad_norm_sq(shards, device="cpu"), want, rtol=1e-6, atol=0)
    assert not calls

    monkeypatch.setattr(grad_clipping, "supports_fused_squared_norm", lambda tensors: True)
    got = local_grad_norm_sq(shards, device="cpu")
    assert got.item() == want.item() + 1 and calls == [shards]


def test_a_failing_fused_sum_raises_rather_than_fall_back(monkeypatch):
    def fail(tensors):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(grad_clipping, "supports_fused_squared_norm", lambda tensors: True)
    monkeypatch.setattr(grad_clipping, "fused_squared_norm", fail)
    with pytest.raises(RuntimeError, match="launch failed"):
        local_grad_norm_sq(_aligned((64,)), device="cpu")


def _launch_keys(monkeypatch, kernel) -> set[tuple]:
    """The binder's key for the warm-up's launch, then for one tensor (a count Triton would specialize as the constant
    1) and for three launches, the last short, whose partials slices start on and off a 16-byte boundary."""
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    bind = create_function_from_signature(kernel.signature, kernel.params, BaseBackend)
    keys = []

    class _Launcher:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                _, specialization, options = bind(*args, **kwargs)
                keys.append((tuple(specialization), tuple(sorted(options.items()))))

            return launch

    monkeypatch.setattr(squared_norm, "_squared_norm_kernel", _Launcher())
    warm = _aligned((_BLOCK_SIZE + 1,))
    squared_norm._launch_squared_norms(warm, *_launch_plan(warm))
    fused_squared_norm(_aligned((7,)))
    fused_squared_norm(_aligned((2 * _PROGRAM + 1, *(7,) * (2 * _TENSORS_PER_LAUNCH + 50))))
    assert len(keys) == 1 + 1 + 3
    return set(keys)


def test_every_launch_selects_the_variant_the_warm_up_compiled(monkeypatch):
    """A variant first selected at a clip would compile mid-run."""
    keys = _launch_keys(monkeypatch, _squared_norm_kernel)
    assert len(keys) == 1, keys


def test_the_variant_check_fails_its_negative_control(monkeypatch):
    assert len(_launch_keys(monkeypatch, triton.jit(_squared_norm_kernel.fn))) > 1


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize("aligned", (True, False), ids=("aligned_base", "unmarked_base"))
def test_full_blocks_load_eight_elements_at_once_only_from_an_aligned_base(target, aligned):
    """The 16-byte alignment the plan guarantees is what lets a thread read its 8 elements in one load; without the
    launcher's mark on ``base`` every load is one element, the per-tensor norm's cost many times over."""
    constexprs = {
        "TABLE_SIZE": _TENSORS_PER_LAUNCH,
        "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
        "BLOCK_SIZE": _BLOCK_SIZE,
    }
    signature = {
        "base": "*bf16",
        "index_table": "*i64",
        "partials": "*fp32",
        "num_tensors": "i32",
        **dict.fromkeys(constexprs, "constexpr"),
    }
    names = _squared_norm_kernel.arg_names
    attrs = {(names.index("base"),): [["tt.divisibility", 16]]} if aligned else {}
    source = ASTSource(fn=_squared_norm_kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    asm = triton.compile(source, target=target).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"

    loads = _GLOBAL_LOAD.findall(asm["ptx"])
    assert any(".v" in load for load in loads) == aligned, loads


def test_fused_sum_matches_the_float64_sum_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
