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

Eighteen changes speed up the gpt-oss-20b SFT step with expert parallelism on Hopper.

- The expert FFN of every bf16 receive runs as QuACK varlen GEMMs whose epilogues add the expert biases, apply the
  clamped SwiGLU and, in the backward, its gradient (`halo/kernels/gptoss_expert_ffn.py`). The bias gathers, the
  activation pass and the gate/up split leave the step. The epilogues round to bf16 where the unfused path does, so both
  train the same model. A receive under 12,288 rows is padded to a multiple of 256, so QuACK reuses its launch plans.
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
- ZeRO-2 FSDP2 units take decoder layers past two while their sharded parameters fit 640 MiB
  (`halo/distributed/fsdp.py`): each shard group costs the host about 2 ms a step, and gpt-oss-20b ep2's 12 groups of
  two layers become two of twelve. An untied head is gathered last, and the step starts the embedding group's gather
  behind the optimizer step (`halo/trainers/distributed_trainer.py`).
- The fused expert FFN pins one QuACK tile per GEMM at gpt-oss's shapes and launches its cached plans directly: 3 to 9%
  less layer GPU time, the same bits.
- The MoE layer's host work shrinks: profiler spans only while a profiler records, DeepEP V1 configs built once, the
  bias one-hot built once per backward, the metric counters kept as one matrix, and the sort and permute Triton kernels
  launched past Triton's per-launch Python.
- The step loop's host work shrinks: AdamWBF16 builds its launch tables once and starts a group once it holds 2^27
  elements; the clip's parameter list, the EP sweep's classification and the router aux weight's model are kept per
  model object.
- Attention's host work shrinks: FA3's C++ ops are called directly with the arguments transformers would pass, Liger's
  rotary implementation is resolved once, the router aux loss runs once over every layer's logits, and the padding
  mask's read is queued ahead of the forward.
- The trained-rows head takes its cross-entropy straight off the bf16 logits
  (`halo/kernels/bf16_logits_cross_entropy.py`), in Liger's block layout and reduction order, so loss, accuracy and
  gradient match Liger's bit for bit; the fp32 logits copy and the separate argmax leave the step: 19.5 to 5.0 ms
  forward and backward and 6.5 GiB less peak at 8,711 trained rows.
- More host work leaves the step: the trained-row count is read ahead of the backbone, Liger's rotary kernels launch
  directly, the MoE forward skips no-op autocast contexts, and the MoE metric and efficiency callbacks move their
  step-end work behind the optimizer.

## Result

10,228.7 to 13,653.4 tokens/s per GPU, +33.48%: the geometric mean over the 6 points both sides fit, on 2x H200, gpt-
oss-20b, seed 42, 3 interleaved repeats per side against base 70cd62be. Every point is outside noise and passed every
check.

| Point | Base | This branch |
|---|---|---|
| seq 1k, batch 1 | 4,521.2 | 7,144.5 |
| seq 1k, largest batch (12) | does not fit | 19,261.1 |
| seq 2k, batch 1 | 8,096.2 | 11,242.8 |
| seq 2k, largest batch (6) | 14,958.0 | 18,852.2 |
| seq 4k, batch 1 | 11,418.5 | 14,770.0 |
| seq 4k, largest batch (2) | 13,816.1 | 17,509.1 |
| seq 8k, batch 1 and largest batch (1) | 13,259.0 | 16,542.4 |

16k tokens, batch 1 fits on this branch (16,016.9 tokens/s per GPU, 126.5 GiB peak allocated) but not on the base, and
32k fits on neither. In this run the base's search picked 1k batch 12, which the base fit in none of its repeats, so
the gain covers the 6 points both sides fit; the run of 8e1a7201, this code without the kernels' one-variant change,
scored all 7 at +32.53%. The run's log, result and per-launch records are in
`competition/artifacts/ab-7e527d9a-vs-70cd62be/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 8192x1
```

2 GPUs, measured on H200; about 2 minutes per launch.

## What it builds on

Nothing beyond the libraries the Halo image already ships (QuACK, DeepEP).

## Limits

Measured only on 2x H200.

The fused FFN rounds where the unfused path does, so the step-1 loss equals the base's at every point both sides fit
but two, where it sits one fp32 ulp from it (above at 2k tokens, batch 1; below at 4k tokens, batch 2).

The V1 buffer is chosen only for a job that is one node-local 2-GPU EP group on a Hopper GPU with at least 96 SMs;
every other shape keeps V2, which was not re-measured.
The kit's largest batches at 1k and 2k sit at the base's memory limit: in some runs the base's search picks 1k batch
12, and at 1k batch 12 or 2k batch 6 the base then runs out of memory in some repeats, which fails the point for any
branch, or in all of them, which drops it (its fp32 logits copy, with fragmentation that varies with expert routing).
Three runs of an earlier version of this branch failed that way, each at one of those two points, with every check on
this branch passing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @waterpingy, 2026-12-02
