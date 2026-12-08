# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep2
- Best-use tracks: none
- Team lead: @waterpingy
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Eleven changes speed up the gpt-oss-20b SFT step with expert parallelism on Hopper.

- The expert FFN of a receive of 12,288 rows or more runs as QuACK varlen GEMMs whose epilogues add the expert biases,
  apply the clamped SwiGLU and, in the backward, its gradient (`halo/kernels/gptoss_expert_ffn.py`). The bias gathers,
  the activation pass and the gate/up split leave the step.
- AdamWBF16 launches up to 256 tensors per call on sm_90 and caps registers at 48, where 32 spilled
  (`halo/optimizers/adamw_bf16.py`): the shard step falls from 40.3 to 35.9 ms of GPU time.
- The expert-gradient divide of a single EP group, a 19 GB pass every step, folds into AdamWBF16's deferred gradient
  scale, and clipping scales the expert norms to match (`halo/trainers/parallelism/`). The divisor is a power of two,
  so the update is bit-identical.
- The expert-bias gradient builds its one-hot token-major, which keeps cuBLAS off its unaligned kernel
  (`halo/kernels/moe_permute.py`): 3.3x faster.
- gpt-oss's LM head projects only the rows that carry a label, about 75% of them (`halo/model_loading/liger/`).
- bf16 grouped GEMMs of 16K rows and more run on QuACK's varlen GEMM, bit-identical to torch's and 6 to 18% faster at
  gpt-oss's expert shapes (`halo/kernels/grouped_mm.py`).
- `ep_buffer_backend: auto` runs a job that is one 2-GPU Hopper EP group over DeepEP's V1 buffer at 96 SMs, where V2
  pads the 2880-wide hidden state to 3072 and runs on 22 SMs (`halo/distributed/expert_parallel/deepep/backends.py`).
- The local grad norm reduces each gradient shard of 2^24 elements or more on its own and the rest in one
  `_foreach_norm`: 9.1 to 6.0 ms over one rank's 19.5 GiB of gradients (`grad_clipping.py`).
- The EP router gradients all-reduce in one bucket per dtype at the end of each backward, where each of 48 per step
  stalled the compute stream (`halo/distributed/expert_parallel/moe_layer/grad_sync.py`).
- Under ZeRO-2 each FSDP2 group gathers the next one from its forward pre-hook, so a gather no longer runs alone after
  the EP dispatch has drained the device (`halo/distributed/fsdp.py`).
- Two host lookups leave the optimizer step: the clip's shard-group search and a DTensor alias built per parameter
  by the deferred-gradient sweep (`halo/trainers/parallelism/`).

## Result

10,735.1 to 12,590.6 tokens/s per GPU, +17.28%: the geometric mean over the row's points, on 2x H200, gpt-oss-20b,
seed 42, 3 interleaved repeats per side against base 70cd62be. Every point is outside noise and passed every check.

| Point | Base | This branch |
|---|---|---|
| seq 1k, batch 1 | 4,399.6 | 5,117.2 |
| seq 1k, largest batch (8) | 14,296.8 | 17,116.7 |
| seq 2k, batch 1 | 8,210.5 | 9,133.1 |
| seq 2k, largest batch (6) | 14,991.8 | 18,038.2 |
| seq 4k, batch 1 | 11,499.8 | 13,589.3 |
| seq 4k, largest batch (2) | 13,885.4 | 16,423.4 |
| seq 8k, batch 1 and largest batch (1) | 13,289.7 | 15,573.8 |

16k and 32k do not fit on two H200 for the base or this branch. The run's log, result and per-launch records are in
`competition/artifacts/ab-fe178375-vs-70cd62be/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 8192x1
```

2 GPUs, measured on H200; about 2 minutes per launch.

## What it builds on

Nothing beyond the libraries the Halo image already ships (QuACK, DeepEP).

## Limits

Measured only on 2x H200.

The fused expert FFN takes receives of 12,288 rows or more, so the 1k batch-1 point and most of 2k batch 1 run the
unfused path. Where it runs, it rounds once where the unfused path rounds after each GEMM and the
bias add, so the step-1 loss differs slightly from the base's: 4.445747 against 4.454865 at 8k tokens, batch 1. Every check
passed, and at 1k tokens, batch 1 the step-1 loss is bit-identical.

The V1 buffer is chosen only for a job that is one
node-local 2-GPU EP group on a Hopper GPU with at least 96 SMs; every other shape keeps V2, which was not re-measured.
The kit's largest batches at 1k and 2k sit at the base's memory limit: in some runs the base's search picked a batch it
then fit in only 1 of 3 repeats, which fails that point for any branch.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @waterpingy, 2026-12-02
