# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @Scallion3008
- Branch of the public fork that holds the final code: gemma4-opt
- Writeup: https://huggingface.co/spaces/adafactor-real/halo-competition-opt-gemma

## What changed and why

We optimized full-parameter SFT for Gemma 4 26B-A4B under expert parallelism across five subsystems:

- **Blackwell and Hopper hybrid attention:** Added CuTe DSL `tcgen05` fused 2CTA kernels for `D=512` global MLA (`halo/kernels/cute_d512_mla.py`) and `D=256` sliding-window attention (`halo/kernels/cute_attention.py`), backed by Triton split-head and Hopper FA3/chunked fallbacks plus a lazy causal mask bypass (`halo/models/attention/sdpa_flex_sliding.py`).
- **Fused softcapped LM-head cross-entropy:** Wired coarse-chunked Triton softcapped cross-entropy (`halo/kernels/chunked_head_loss.py`) through multimodal Liger dispatch (`halo/model_loading/liger/`) to avoid full `[B*S, V]` logit materialization, cutting peak allocated memory by up to 79.3 GiB and letting 32k context fit on 2x B300.
- **MoE kernels and DeepEP overlap:** Fused MoE GLU, `down_proj`, and weighted unpermute via linear-adjoint backward (`halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/`), replaced the eager router tail and scatter-add scale backward with a tie-exact hybrid router tail and `O(N)` `indexed_scale` backward (`halo/kernels/fused_router.py`, `halo/kernels/indexed_scale.py`), and overlapped dense MLPs with DeepEP dispatch and combine collectives.
- **Per-layer norms, RoPE, and small-batch paths:** Added Blackwell persistent and triple-consumer RMSNorm (`halo/kernels/rmsnorm.py`), tiled fused QKV norm+RoPE (`halo/kernels/qk_norm_rope.py`), fused residual `scalar_mul` (`halo/kernels/scalar_mul.py`), small-batch joint QKV/MLP projections (`halo/kernels/joint_linear.py`), and a text-only `Gemma4Model` fast path (`halo/models/families/gemma4.py`).
- **FSDP2, optimizer, and host launch overhead:** Coalesced FSDP2 ZeRO-2 units to six layers (`halo/distributed/fsdp.py`), added a fused multi-tensor Triton L2 grad-norm kernel (`halo/kernels/grad_norm.py`), dispatched hot Triton kernels directly via `CompiledKernel.run`, and streamlined `AdamWBF16` and callback syncs (`halo/optimizers/adamw_bf16.py`, `halo/trainers/`).

## Result

Geometric mean throughput across the 9 measured points of `gemma4-26b-a4b-sft-ep2` increases from 10,538.4 to 23,009.5 tokens/s/GPU, a gain of 2.1834x (+118.34%). All 9 measured points are outside noise, and all 7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) pass on every repeat. The run used 2x NVIDIA B300 SXM6 AC on `google/gemma-4-26B-A4B-it` and `HuggingFaceH4/ultrachat_200k` `train_sft` with seed 42, 25 steps, 1 discarded warm-up launch per side, and 3 interleaved repeats per side against base `cd5d8f79058feb1b85a57632cd79c3ebd96d9c00`.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Base GiB | Head GiB |
|---|---:|---:|---:|---:|
| seq 1k, batch 1 | 4,610.1 | 6,626.0 | 101.9 | 99.8 |
| seq 1k, largest batch that fits (16) | 16,610.4 | 33,708.5 | 231.0 | 163.2 |
| seq 2k, batch 1 | 8,685.3 | 14,973.5 | 101.8 | 99.8 |
| seq 2k, largest batch that fits (8) | 17,266.6 | 32,870.0 | 225.0 | 163.2 |
| seq 4k, batch 1 | 12,398.1 | 21,281.1 | 121.9 | 100.9 |
| seq 4k, largest batch that fits (5) | 11,417.7 | 32,624.8 | 261.9 | 182.6 |
| seq 8k, batch 1 | 10,396.0 | 27,126.5 | 151.6 | 121.6 |
| seq 8k, largest batch that fits (2) | 11,605.4 | 30,673.7 | 225.1 | 163.3 |
| seq 16k, batch 1 | 8,174.3 | 28,468.1 | 225.1 | 163.2 |
| seq 32k, batch 1 | OOM | 25,820.9 (unlocked) | - | 217.0 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 16384x1
```

Needs 2x B300 GPUs on one node in the Halo 1.3.0 Blackwell image. A cold run from an empty scratch root and HuggingFace cache takes about 8 minutes including model download and data build, and a warm run takes about 2 minutes.

## Platforms used

All five rounds of GPU profiling (Nsight Systems, Nsight Compute, and PyTorch memory traces), parallel kernel microbenchmarks, and parity screens ran on Modal 1x and 2x NVIDIA B300 SXM6 AC containers. The official 3-repeat `compare.py run gemma4-26b-a4b-sft-ep2` benchmark also ran on Modal 2x B300, backed by persistent Modal Volumes for model weights, canonical reference data, and resumable launch outputs.

## What it builds on

- [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention): FlashAttention-4 CuTe DSL (`flash_attn.cute`) primitives and SM100 2CTA forward, backward, and MLA base classes subclassed by `halo/kernels/cute_attention.py` and `halo/kernels/cute_d512_mla.py`, plus FA4 Blackwell `D=256` and `D=512` kernel design ideas.
- [Dao-AILab/quack](https://github.com/Dao-AILab/quack): `quack.rmsnorm` called by `halo/kernels/rmsnorm.py` as an optional Blackwell fallback for large non-2816 norms.
- [Sonic MoE](https://tridao.me/blog/2026/sonicmoe-blackwell/): linear-adjoint identity used in `halo/distributed/expert_parallel/moe_layer/compute.py` to avoid saving MoE `down_proj` outputs for router-weight backward.

## Limits

Official 3-repeat reference numbers cover only 2x B300 EP2 (`gemma4-26b-a4b-sft-ep2`). EP8, Hopper (H100/H200), B200, RTX 6000 PRO, 64k/128k contexts, multimodal image/audio training, and RL or LoRA paths were not officially benchmarked in this run. Median time from launch to the end of step 1 increases from 39.6-42.7 s to 70.4-75.2 s per fresh process because of CuTe DSL and Triton JIT compilation. Calls with fewer than 2,048 tokens (`seq 1k, batch 1`) stay on base SDPA for exact loss parity; joint QKV/MLP projections apply up to 4,096 tokens, and EP shared-MLP overlap applies from 8,192 tokens upward.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Scallion3008, 2026-12-02
- Rules read and accepted by: @N00bcak, 2026-12-03
- Rules read and accepted by: @waterpingy, 2026-12-03
