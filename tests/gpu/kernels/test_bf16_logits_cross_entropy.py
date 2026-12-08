#!/usr/bin/env python
"""The trained-rows head's loss over bf16 logits, bit for bit transformers' causal-LM loss through Liger's Triton
cross-entropy on their fp32 copy: the loss, the token accuracy torch's argmax gives and the bf16 logit gradient, at
gpt-oss's vocabulary, one block's and an odd one, under the sum and the mean, with ignored rows, tied maxima and an
upstream gradient other than 1. The kernel never reads the fp32 copy, so it allocates no plane past the logits', and a
step's target count compiles no new variant."""

import types

import torch
from transformers.loss import loss_utils

from halo.kernels.bf16_logits_cross_entropy import _backward_kernel, _forward_kernel, bf16_logits_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy as liger_cross_entropy_module
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# gpt-oss's vocabulary over 7 blocks, one block's (32000), and one off a multiple of 16, whose rows Triton loads
# unaligned.
CASES = ((201088, 1500), (32000, 2000), (50257, 1200))
# Upstream gradients: Liger skips its multiply at exactly 1; a negative one turns an ignored row's zeros to -0.
GRAD_SCALES = (1.0, 0.37, -2.5)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).view({torch.float32: torch.int32, torch.bfloat16: torch.int16}[t.dtype])


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    assert got.dtype == want.dtype and got.shape == want.shape, (
        f"{what}: {got.dtype}{got.shape} vs {want.dtype}{want.shape}"
    )
    differ = (_bits(got) != _bits(want)).sum().item()
    assert differ == 0, f"{what}: {differ} of {want.numel()} elements differ in their bits"


def _case(vocab: int, rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits of a trained model's spread, targets that are the argmax on a third of the rows, a tied maximum before
    and after the target on others, and ignored rows."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    logits = (torch.randn(rows, vocab, device=DEV, generator=generator) * 3.0).to(torch.bfloat16)
    targets = torch.randint(0, vocab, (rows,), device=DEV, generator=generator)
    row_max = logits.max(dim=-1).values
    hit = torch.arange(rows, device=DEV) % 3 == 0
    logits[hit, targets[hit]] = row_max[hit] + 1
    # Ties: the target shares the max with an earlier column on some rows and a later one on others.
    for row in range(1, rows, 7):
        target = int(targets[row])
        other = (target + vocab // 2) % vocab
        logits[row, [target, other]] = row_max[row] + 2
    targets[5::11] = LABEL_IGNORE_INDEX
    return logits, targets


def _reference(logits, targets, num_items, scale):
    """The trained-rows head's other path: transformers' loss under Halo's Liger patch, torch's argmax."""
    leaf = logits.detach().clone().requires_grad_()
    loss = loss_utils.ForCausalLMLoss(leaf, None, logits.shape[-1], num_items_in_batch=num_items, shift_labels=targets)
    trained = int((targets != LABEL_IGNORE_INDEX).sum())
    accuracy = (leaf.argmax(dim=-1) == targets).sum() / max(trained, 1)
    (loss * scale).backward()
    return loss.detach(), accuracy, leaf.grad


def _halo(logits, targets, num_items, scale):
    leaf = logits.detach().clone().requires_grad_()
    model = types.SimpleNamespace(loss_function=loss_utils.ForCausalLMLoss, vocab_size=logits.shape[-1])
    trained = int((targets != LABEL_IGNORE_INDEX).sum())
    # A non-leaf, as the head's GEMM output is: the gradient lands in its storage.
    loss, accuracy = liger_cross_entropy_module._trained_rows_loss(model, leaf * 1, targets, trained, num_items, True)
    (loss * scale).backward()
    return loss.detach(), accuracy, leaf.grad


def test_the_loss_accuracy_and_gradient_keep_their_bits():
    patch_loss_utils_cross_entropy()
    for case, (vocab, rows) in enumerate(CASES):
        logits, targets = _case(vocab, rows, seed=case)
        trained = int((targets != LABEL_IGNORE_INDEX).sum())
        for num_items in (torch.tensor(trained + 17, device=DEV), trained + 17, None):
            for scale in GRAD_SCALES:
                what = f"V={vocab} rows={rows} num_items={num_items!r} scale={scale}"
                want = _reference(logits, targets, num_items, scale)
                got = _halo(logits, targets, num_items, scale)
                _assert_same_bits(got[0], want[0], f"{what}: loss")
                assert torch.equal(got[1], want[1]), f"{what}: accuracy {got[1]} vs {want[1]}"
                _assert_same_bits(got[2], want[2], f"{what}: logit gradient")
        log(f"  V={vocab}: loss {float(want[0]):.6f}, accuracy {float(want[1]):.4f}, every bit equal")


def test_a_batch_with_no_target_scores_zero():
    patch_loss_utils_cross_entropy()
    logits, _ = _case(201088, 64, seed=7)
    targets = torch.full((64,), LABEL_IGNORE_INDEX, device=DEV)
    for num_items in (torch.tensor(5, device=DEV), None):
        want = _reference(logits, targets, num_items, 0.37)
        got = _halo(logits, targets, num_items, 0.37)
        for index, what in enumerate(("loss", "accuracy", "logit gradient")):
            _assert_same_bits(got[index].float(), want[index].float(), f"num_items={num_items!r}: {what}")


def test_hits_are_torch_argmax_hits():
    logits, targets = _case(201088, 1000, seed=11)
    _, hits = bf16_logits_cross_entropy(
        logits.clone(), targets, ignore_index=LABEL_IGNORE_INDEX, n_non_ignore=1000, mean=False
    )
    want = (logits.argmax(dim=-1) == targets) & (targets != LABEL_IGNORE_INDEX)
    assert torch.equal(hits, want), f"{(hits != want).sum().item()} rows disagree with torch's argmax"


def test_a_new_target_count_compiles_nothing():
    """The count differs every step; a multiple of 16, any other and 1 must all run the variants the first compiled."""
    logits, _ = _case(201088, 48, seed=5)
    device = logits.device.index

    def variants() -> tuple[int, int]:
        return tuple(len(kernel.device_caches[device][0]) for kernel in (_forward_kernel, _backward_kernel))

    first = None
    for trained in (32, 33, 1):
        targets = torch.full((48,), LABEL_IGNORE_INDEX, device=DEV)
        targets[:trained] = torch.arange(trained, device=DEV)
        leaf = logits.detach().clone().requires_grad_()
        for mean in (False, True):
            loss, _ = bf16_logits_cross_entropy(
                leaf * 1, targets, ignore_index=LABEL_IGNORE_INDEX, n_non_ignore=trained, mean=mean
            )
            loss.backward()
        torch.cuda.synchronize()
        first = first or variants()
        assert variants() == first, f"{trained} targets compiled new variants: {variants()} after {first}"


def test_no_fp32_plane_is_allocated():
    patch_loss_utils_cross_entropy()
    logits, targets = _case(201088, 2048, seed=3)
    plane = logits.numel() * 4
    leaf = logits.detach().clone().requires_grad_()
    model = types.SimpleNamespace(loss_function=loss_utils.ForCausalLMLoss, vocab_size=logits.shape[-1])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    loss, _ = liger_cross_entropy_module._trained_rows_loss(model, leaf * 1, targets, 2048, None, True)
    loss.backward()
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - start
    # The leaf * 1 copy and the leaf's gradient are bf16 planes, half an fp32 one each; the fp32 copy alone is one.
    assert extra < plane * 1.25, (
        f"the loss allocated {extra / 2**30:.2f} GiB past its input, an fp32 plane is {plane / 2**30:.2f}"
    )


@gpu_test_main(exact_world_size=1, prefix="bf16_logits_cross_entropy", process_group=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "loss_accuracy_and_gradient_keep_their_bits", test_the_loss_accuracy_and_gradient_keep_their_bits
    )
    record_check(checks, "a_batch_with_no_target_scores_zero", test_a_batch_with_no_target_scores_zero)
    record_check(checks, "hits_are_torch_argmax_hits", test_hits_are_torch_argmax_hits)
    record_check(checks, "a_new_target_count_compiles_nothing", test_a_new_target_count_compiles_nothing)
    record_check(checks, "no_fp32_plane_is_allocated", test_no_fp32_plane_is_allocated)
    return {"checks": checks}


if __name__ == "__main__":
    run()
