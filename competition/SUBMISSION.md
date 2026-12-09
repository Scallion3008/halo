# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: none
- Team lead: @Scallion3008
- Branch of the public fork that holds the final code: ar/grpo-stack-b3

## What changed and why

Offline GRPO full fine-tuning of Qwen3-4B on one GPU spent most of a step outside the matrix multiplies: padded attention, recomputed checkpointed layers, small host-dispatched kernels and kernel compiles in the middle of the run. The change removes each without changing what is trained:

- `OfflineGRPOTrainer` scores a batch of more than one row as padding-free packed rows through FlashAttention-3, with the family's head transform; batch 1 keeps SDPA.
- Gradient checkpointing is switched off for as many decoder layers as a VRAM budget allows.
- `LigerRMSNorm` becomes torch's native `rms_norm`, and the clip scale is applied inside the fused `AdamWBF16` step.
- Two new Triton kernels: Qwen3's Q/K RMSNorm plus RoPE in one launch per direction (`halo/kernels/qk_norm_rope.py`), and the clip norm as one multi-tensor fp32 sum of squares (`halo/kernels/squared_norm.py`).
- TRL's `selective_log_softmax` variants are compiled at load and the index it scores is a fresh contiguous tensor, so no step compiles a kernel mid-run.
- `unwrap_framework_wrappers` resolves a model's wrappers once instead of probing packages every step.

## Result

Samples per second per GPU, geometric mean over the row's two points: `5.76 → 22.0`, a gain of `3.8225` (`+282.25%`). Measured with `compare.py run` on `1× H200`, 100 steps, seed 42, 3 interleaved repeats per side after one discarded warm-up launch per side per point, base `bbf5821241d16218737b36fe9dba915892a99ee0`. Every check passed on every repeat: `finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`.

- `seq 6k, batch 1`: `3.13 → 11.6` (peak allocated `31.5 → 31.5 GiB`)
- `seq 6k, batch 8`: `10.6 → 41.6` (peak allocated `31.6 → 46.0 GiB`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

Needs `1× H200`; one launch takes about 2 minutes. The full result is `python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base bbf5821241d16218737b36fe9dba915892a99ee0`.

## What it builds on

Nothing beyond Halo's shipped dependencies (PyTorch, Triton, TRL, FlashAttention-3).

## Limits

- Peak allocated memory at `seq 6k, batch 8` rises from `31.6` to `46.0 GiB`: checkpointing is off for the layers the VRAM budget covers, and the budget assumes the process owns the GPU.
- Part of the batch-1 gain is one-time kernel compiles moved from the measured steps to load; a long run would not notice it.
- The step-1 gradient norm at `seq 6k, batch 8` is `1.3672` on the base and `1.3572` on the head: the fused Q/K kernel rounds to bf16 once after the rotation, and the clip norm is summed in fp32.
- The budgeted checkpointing and the fused clip norm apply to single-process runs only; the Q/K kernel covers Qwen3.
- Measured on `H200` only. The CPU convention tests and the GPU kernel tests were not rerun in the Halo image on the final commit.

## Acknowledgment

- Rules read and accepted by: @Scallion3008, 2026-12-02
- Rules read and accepted by: @N00bcak, 2026-12-03
- Rules read and accepted by: @waterpingy, 2026-12-03
