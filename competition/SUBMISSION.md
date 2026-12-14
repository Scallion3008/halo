# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal
- Team lead: @Scallion3008
- Branch of the public fork that holds the final code: nemotron3.5-opt
- Writeup: https://huggingface.co/spaces/adafactor-real/halo-competition-opt-nemotron

## What changed and why

Unmodified EP8 full-SFT of Nemotron 3.5 Lightning on 8x B200 bottlenecks on unfused Mamba-2 scans, redundant gradient-checkpointing recomputation, per-layer MoE routing and padding kernels, and small-batch FSDP2 and Python dispatch overhead. For the Mamba-2 mixer (`halo/kernels/mamba2_ssd.py`, `causal_conv1d_bwd.py`, `grouped_rms_norm_gated.py`, `halo/models/families/nemotron_h.py`), we wrote Blackwell Triton 3-kernel SSD forward/backward kernels, fused the conv1d/SSD/gated-RMSNorm autograd boundary, added an aligned width-4 SiLU conv1d backward, and removed checkpoint double-recompute.

For MoE and DeepEP (`halo/kernels/fused_relu2.py`, `moe_router.py`, `moe_route_sort.py`, `moe_permute.py`, `deepep_pad.py`, `halo/distributed/expert_parallel/`), we added a BF16 Tensor Core fused sigmoid top-k router and packed prefix-rank route sorting. We also fused relu2 with linear-adjoint expert backward, fused gather-reduce with DeepEP zero-padding, overlapped shared experts with DeepEP combine, and trimmed small-batch Python dispatch.

For the remaining memory and step-tail bottlenecks (`halo/kernels/chunked_head_loss.py`, `fused_rms_norm.py`, `halo/model_loading/liger/residual_norm.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/distributed/fsdp.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/`), we added coarse-chunked LM-head cross-entropy, fused cross-layer residual-add with RMSNorm, and `StepMemoryProbe`-guided selective gradient checkpointing. We also added parameter-byte ZeRO-2 FSDP2 unit sizing with forward AllGather prefetch, bucketed FP32 replicated gradient sync, deferred expert gradient scaling with fused L2 norm in `AdamWBF16`, unpadded mask elision, and coalesced step metric syncs.

## Result

Geometric mean throughput across the reference row rose from 9,035.4 to 25,737.8 tokens/s/GPU (2.8486x, +184.86%) on 8x NVIDIA B200. Measured on `nemotron-3.5-lightning-sft-ep8` against `base_commit` `cd5d8f79058feb1b85a57632cd79c3ebd96d9c00` for 25 steps at seed 42, with 1 interleaved repeat per side via `relaxed_repeats.py preview` per the organizer FAQ 1-repeat allowance (`competition/artifacts/nemotron-3.5-lightning-sft-ep8-result.json`). All 11 unique points (12 sweep points, with sequence length 32,768 max resolving to batch 1) passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, and `loss_band`.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Base / Head Peak (GiB) |
|---|---:|---:|---:|
| seq 1k, batch 1 | 2,657.5 | 6,013.6 | 35.9 / 35.9 |
| seq 1k, largest batch that fits (32) | 11,680.2 | 38,292.9 | 71.8 / 134.3 |
| seq 2k, batch 1 | 5,354.7 | 11,771.2 | 35.9 / 36.5 |
| seq 2k, largest batch that fits (20) | 11,813.9 | 37,381.4 | 82.6 / 132.9 |
| seq 4k, batch 1 | 9,098.2 | 22,184.6 | 36.3 / 43.0 |
| seq 4k, largest batch that fits (11) | 11,708.0 | 36,420.5 | 88.0 / 136.4 |
| seq 8k, batch 1 | 10,705.4 | 30,887.3 | 39.6 / 55.9 |
| seq 8k, largest batch that fits (6) | 11,398.6 | 35,274.6 | 93.3 / 136.0 |
| seq 16k, batch 1 | 10,970.1 | 33,958.5 | 50.3 / 81.5 |
| seq 16k, largest batch that fits (3) | 11,068.5 | 33,323.6 | 93.4 / 131.0 |
| seq 32k, batch 1 | 10,572.1 | 32,524.5 | 71.9 / 134.4 |
| seq 32k, largest batch that fits (1) | 10,572.1 | 32,524.5 | 71.9 / 134.4 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x11
```

Requires 8x NVIDIA B200 on one node inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with `scripts/benchmarks/reference/configs/nemotron-3.5-lightning-sft-ep8.yaml`. From an empty scratch root and HuggingFace cache, one `measure` run takes about 7 minutes. That combines the sweep's 162.3 s head or 205.9 s base launch with the 184.4 s model download and single-length dataset build.

## What it builds on

- [Accelerating Mamba-2 with High-Performance Forward Pass Kernels in NVIDIA CUDA Tile](https://developer.nvidia.com/blog/accelerating-mamba-2-with-high-performance-forward-pass-kernels-in-nvidia-cuda-tile/) (NVIDIA and Jane Street): cuTile Mamba-2 forward-pass kernel decomposition (`chunk_cumsum`, `fwd_pass_state`, `compute_out`) and Blackwell tile-layout design that inspired our Triton Mamba-2 SSD kernels.
- [NVIDIA/TileGym](https://github.com/NVIDIA/TileGym): 3-kernel forward/backward Blackwell Mamba-2 SSD algorithm structure, adapted to Triton 3.6.0 with Nemotron-H extensions (`dt_bias`, `dt_softplus`, `dt_limit`, `seq_idx` document resets, non-chunk-multiple lengths, `initial_states`) and a fused backward pass.
- [state-spaces/mamba](https://github.com/state-spaces/mamba): Dao & Gu Mamba-2 Structured State Space Duality chunked algorithm (arXiv:2405.21060) and grouped gated RMSNorm semantics reimplemented in our Blackwell Triton kernels.
- [Sonic MoE](https://tridao.me/blog/2026/sonicmoe-blackwell/): linear-adjoint identity used in `halo/distributed/expert_parallel/moe_layer/compute.py` and `halo/kernels/fused_relu2.py` to avoid saving MoE `down_proj` outputs for router-weight backward.

## Limits

Measurements cover 8x NVIDIA B200 with 180 GiB HBM and SM 10.0 for full SFT at EP8 up to sequence length 32,768 and the row's 49,152-token DeepEP cap. Sequence lengths 64k and 128k were not measured. The 1-repeat preview checks per-step `step1_loss` and `loss_band` floors without a multi-repeat noise band or `loss_mean`. Layer-type-aware selective gradient checkpointing uses up to 136.4 GiB peak allocated HBM vs 93.4 GiB on base to remove recomputation on 180 GiB GPUs, and `StepMemoryProbe` checkpoints more layers automatically on smaller memory budgets. Kernel tuning targets Blackwell SM 10.0 while preserving Hopper and fallback paths.

## Acknowledgment

- Rules read and accepted by: @Scallion3008, 2026-12-02
- Rules read and accepted by: @N00bcak, 2026-12-03
- Rules read and accepted by: @waterpingy, 2026-12-03
