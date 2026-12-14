# Nemotron 3.5 Lightning SFT optimization inventory

This document summarizes the optimizations landed on `nemotron3.5-opt` between `base_commit` (`cd5d8f79`) and `579dc447` for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` under Expert Parallelism (`nemotron-3.5-lightning-sft-ep8` on 8x NVIDIA B200). It is organized by subsystem as working material for the public writeup.

## Reference benchmark summary

Geometric mean throughput on `nemotron-3.5-lightning-sft-ep8` rises from 9,035.4 to 25,737.8 tokens/s/GPU, a gain of 2.8486x (+184.86%). All 11 unique points — covering all 12 sweep points, since sequence length 32,768 max resolves to batch 1 — pass `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, and `loss_band`. The run executed on 8x NVIDIA B200 with 180 GiB HBM and SM 10.0 inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` using `HuggingFaceH4/ultrachat_200k` `train_sft`, seed 42, 25 steps, 1 discarded warm-up launch per side, and 1 interleaved repeat per side via `relaxed_repeats.py preview` per the organizer Discord FAQ 1-repeat allowance. Full recordings are committed in `competition/artifacts/nemotron-3.5-lightning-sft-ep8-result.json`.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 2,657.5 | 6,013.6 | 2.263x | 35.9 | 35.9 |
| seq 1k, largest batch that fits (32) | 11,680.2 | 38,292.9 | 3.278x | 71.8 | 134.3 |
| seq 2k, batch 1 | 5,354.7 | 11,771.2 | 2.198x | 35.9 | 36.5 |
| seq 2k, largest batch that fits (20) | 11,813.9 | 37,381.4 | 3.164x | 82.6 | 132.9 |
| seq 4k, batch 1 | 9,098.2 | 22,184.6 | 2.438x | 36.3 | 43.0 |
| seq 4k, largest batch that fits (11) | 11,708.0 | 36,420.5 | 3.111x | 88.0 | 136.4 |
| seq 8k, batch 1 | 10,705.4 | 30,887.3 | 2.885x | 39.6 | 55.9 |
| seq 8k, largest batch that fits (6) | 11,398.6 | 35,274.6 | 3.095x | 93.3 | 136.0 |
| seq 16k, batch 1 | 10,970.1 | 33,958.5 | 3.096x | 50.3 | 81.5 |
| seq 16k, largest batch that fits (3) | 11,068.5 | 33,323.6 | 3.011x | 93.4 | 131.0 |
| seq 32k, batch 1 | 10,572.1 | 32,524.5 | 3.076x | 71.9 | 134.4 |
| seq 32k, largest batch that fits (1) | 10,572.1 | 32,524.5 | 3.076x | 71.9 | 134.4 |

## 1. Mamba-2 SSM mixer (SSD chunk scan, causal Conv1d backward, and grouped gated RMSNorm)

Nemotron 3.5 Lightning contains 23 Mamba-2 mixer layers alongside 23 MoE layers and 6 attention layers. Unmodified Halo ran fallback Mamba-2 chunk scans, an unaligned depthwise `causal_conv1d` backward, unfused grouped gated RMSNorm, and backward concatenation copies across separate autograd boundaries.

### Blackwell Triton 3-kernel Mamba-2 SSD forward and backward
- **Files:** `halo/kernels/mamba2_ssd.py`, `halo/models/families/nemotron_h.py`, `tests/gpu/kernels/test_mamba2_ssd.py`
- **Commits:** `213707d6`, `a8400179`, `38a12259`, `87669933`, `2dd162a0`
- **Mechanism:** Replaces the fallback chunk scan with a 3-kernel Blackwell Triton SSD implementation supporting Nemotron-H's `dt_bias`, `dt_softplus`, `dt_limit`, native `seq_idx` document resets, non-chunk-multiple lengths, and `initial_states`. Iterative rounds added 16-byte aligned batch strides, group-shared forward chunk scanning (`_chunk_scan_fwd_group_kernel`), 2-stage chunk-parallel state scans tuned for Blackwell (`_TWO_STAGE_TARGET_CTAS=512`, `maxnreg=128`, vectorized fixup cutting fixup time from 63.2 to 12.4 us), fused parameter reductions, and optional state recomputation. During gradient checkpointing, `_in_checkpoint_recompute_or_hook()` detects checkpoint recompute so the recomputed forward saves transient states directly for backward instead of recomputing them twice (cutting state-scan launches from 63 to 46 per step on `1024x48` and `4096x12`).

### Aligned channel-last width-4 SiLU causal Conv1d backward
- **Files:** `halo/kernels/causal_conv1d_bwd.py`, `tests/gpu/kernels/test_causal_conv1d_bwd.py`
- **Commits:** `66e6d9f5`, `9a850ca7`
- **Mechanism:** Replaces the slow `causal_conv1d` backward pass on Nemotron-H's width-4 SiLU depthwise convolution with a low-register, 4-way unrolled Blackwell Triton channel-last kernel supporting native `seq_idx` resets, 16-byte aligned vector loads and stores, direct pre-allocated `dx_out` writes, and an aligned trailing-dimension slice copy helper.

### Fused grouped gated RMSNorm and unified mixer autograd boundary
- **Files:** `halo/kernels/grouped_rms_norm_gated.py`, `halo/models/families/nemotron_h.py`, `tests/gpu/kernels/test_grouped_rms_norm_gated.py`, `tests/gpu/kernels/test_nemotron_mamba_mixer.py`
- **Commits:** `6ff3652b`, `08b5431d`, `0da750f6`, `65d59bc3`, `83698460`
- **Mechanism:** Implements fused Triton forward and backward kernels for Nemotron-H's grouped gated RMSNorm with token-scaled backward grids, 16-byte aligned strided access, and direct `dx_out`/`dgate_out` output views. `_Mamba2CausalConv1dSSDFunction` merges conv1d, SSD chunk scan, `A_log` exponentiation (`libdevice.exp`), grouped gated RMSNorm, and direct `d_gate`/`ddt` writes into a single autograd boundary, eliminating intermediate backward `torch.cat` allocations and copies.

## 2. Mixture of Experts (MoE compute, routing, sorting, and DeepEP overlap)

Nemotron 3.5 Lightning routes 128 experts across 8 GPUs (`ep8`) with `relu2` activations and a dense shared MLP per MoE layer.

### Fused `relu2` and linear-adjoint expert backward
- **Files:** `halo/kernels/fused_relu2.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`, `halo/distributed/expert_parallel/families/nemotron_h.py`, `tests/gpu/kernels/test_fused_relu2.py`
- **Commits:** `6a5fa44e`, `cbcdc82b`, `ac4967d9`
- **Mechanism:** Adds fused Triton `relu2` (`max(x, 0)^2`) forward/backward kernels and a linear-adjoint weighted MoE backward that recomputes activations in registers inside one pass, dropping `relu2_out` and `expert_out` from saved tensors. Wires `fused_relu2_linear` onto Nemotron-H `shared_experts` and lowers the `sorted_tokens` recompute expansion threshold so all EP8 MoE layers avoid redundant saved token buffers.

### BF16 Tensor Core fused sigmoid top-k router
- **Files:** `halo/kernels/moe_router.py`, `halo/distributed/expert_parallel/families/nemotron_h.py`, `tests/gpu/kernels/test_moe_router.py`, `tests/cpu/distributed/test_nemotron_router.py`
- **Commits:** `f2e54a0b`
- **Mechanism:** Replaces SIMT FP32 router GEMMs, `flat.float()` activation upcasts, and unfused `sigmoid + bias + topk + norm` ops with BF16-in/FP32-out Blackwell Tensor Core projections (using a 2-slice BF16 exact backward) paired with single-pass Triton sigmoid top-k routing.

### Packed prefix-rank route sort, vectorized permute, and fused DeepEP padding
- **Files:** `halo/kernels/moe_route_sort.py`, `halo/kernels/moe_permute.py`, `halo/kernels/deepep_pad.py`, `halo/distributed/expert_parallel/deepep/backends.py`, `tests/cpu/kernels/test_moe_route_sort.py`, `tests/gpu/kernels/test_moe_permute.py`, `tests/gpu/kernels/test_deepep_pad.py`
- **Commits:** `c7798b48`, `4bee6af4`, `02823b19`, `39eee695`, `cdc7a3b1`
- **Mechanism:** Adds 128-bit coalesced row-gather permute and atomic-free FP32 gather-reduce kernels, fuses DeepEP trailing-dimension zero-padding into `_gather_reduce_kernel` alongside a stride-aware Triton `pad_hidden_dim`/`unpad_hidden` pair, and replaces bitonic `tl.sort` passes in `_place_kernel` with 16-bit packed slot-order prefix ranks for `E_PAD <= 64` while keeping the bitonic fallback above 64. On B200 microbenchmarks, the packed sort is bitwise-exact and runs 7.69x faster at `4096x12` (272.1 to 35.4 us), 7.08x faster at `32768x1`, and 3.38x faster at `1024x1`.

### DeepEP shared-expert overlap and small-batch dispatch trimming
- **Files:** `halo/distributed/expert_parallel/moe_layer/layer.py`, `halo/distributed/expert_parallel/deepep/dispatcher.py`, `halo/distributed/expert_parallel/moe_layer/shared_experts_layer.py`, `tests/cpu/distributed/test_ep_shared_overlap.py`
- **Commits:** `7df1077b`, `49e55b90`, `b9a11f75`
- **Mechanism:** Overlaps shared-MLP forward and backward on a side CUDA stream beside DeepEP combine, defers gradient-checkpointing recompute, and vectorizes strided wire adds (`_strided_add_kernel`). Gates `can_overlap_shared` to `>= 2048` tokens per rank so tiny batches (`1024x1`, `2048x1`) skip side-stream event overhead, makes `self._perf` zero-cost when profiling is disabled, latches kernel warmup guards, and elides no-op `.contiguous()`, `.to()`, and `autocast` calls.

## 3. LM head cross-entropy, RMSNorm fusion, and selective gradient checkpointing

### Coarse-chunked Triton LM-head cross-entropy
- **Files:** `halo/kernels/chunked_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/fused_modules.py`, `tests/gpu/kernels/test_chunked_head_loss.py`
- **Commits:** `1e2c28ea`, `7df1c079`, `051179b8`, `d2b48985`, `4abde037`
- **Mechanism:** Routes plain CUDA bf16/fp16 `LigerForCausalLMLoss` through a coarse-chunked linear + cross-entropy path that projects once per chunk and runs a deterministic, zero-atomic Triton kernel computing loss and in-place logit gradients without materializing the full `[N, V]` logits tensor. Uses zero-sync backward scaling and B200-tuned Triton alignment, tile sizing, and GEMM chunk rows.

### Blackwell Triton RMSNorm and cross-layer residual-add fusion
- **Files:** `halo/kernels/fused_rms_norm.py`, `halo/model_loading/liger/residual_norm.py`, `tests/gpu/kernels/test_fused_rms_norm.py`, `tests/cpu/model_loading/test_nemotron_residual_norm.py`
- **Commits:** `f9a084d6`, `ebe4ba25`, `f32d35a0`
- **Mechanism:** Adds high-occupancy single-pass split-M Triton RMSNorm and fuses the cross-layer residual add into the next block's input RMSNorm across Nemotron-H decoder layers, cutting round-trip HBM reads and writes. Trims fast-path Python checks in `residual_norm.py` for unmasked batches.

### Layer-type-aware selective gradient checkpointing
- **Files:** `halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/gradient_checkpointing.py`, `halo/trainers/sft.py`, `tests/cpu/callbacks/test_selective_gradient_checkpointing.py`
- **Commits:** `4cd27aa6`, `68e5bcec`, `130541a0`, `579dc447`
- **Mechanism:** Replaces blanket gradient checkpointing of all 52 layers with `StepMemoryProbe` (default on via `HALO_AUTO_SELECTIVE_GC=1`), which measures activation memory per layer kind (`linear_attention`, `moe`, `attention`) at step 2 and checkpoints only the subset required to fit the GPU's HBM budget. Subsequent fixes removed a budget double-tax and backward peak overestimation (`130541a0`) and wrapped `StepMemoryProbe._measure` in thread-local `memory_probe_scope()` (`579dc447`) so transient Mamba-2 SSD states are not billed as retained activations (`+480 MiB/layer` phantom inflation fixed, dropping checkpointed layers from 19/23 to 17/23 on `4096x12` and 18/23 to 17/23 on `1024x48`). On 180 GiB B200, small and medium shapes (`1024x1` through `16384x2` and `32768x1`) drop to 0/52 checkpointed layers while max-batch shapes checkpoint only the necessary Mamba layers.

## 4. FSDP2 unit sizing, EP gradient sync, optimizer, and small-batch overhead

### Parameter-byte ZeRO-2 FSDP2 unit sizing and forward prefetch
- **Files:** `halo/distributed/fsdp.py`, `tests/cpu/parallelism/test_fsdp2_dynamic_units.py`, `tests/gpu/parallelism/test_fsdp2_dynamic_units_and_prefetch.py`
- **Commits:** `474102db`, `042d0bd7`
- **Mechanism:** Under ZeRO-2 (`reshard_after_forward=False`), sizes decoder FSDP2 units by parameter bytes (`HALO_FSDP_UNIT_TARGET_MIB=384`, floor 2, cap `min(10, len // 5)`), packing Nemotron-H's 52 non-EP decoder layers into 6 balanced units `[9, 9, 8, 9, 9, 8]`, or 8 total FSDP2 shard groups vs 28. Wires explicit forward AllGather prefetch (`HALO_FSDP_FORWARD_PREFETCH=1`) via `set_modules_to_forward_prefetch`, guarded against `is_bw()` re-unsharding. Verified on 2x B200 across all 6 gradient-checkpointing modes with `0.0e+00` max abs diff.

### Bucketed EP replicated gradient sync and `AdamWBF16` fusion
- **Files:** `halo/distributed/grad_reduce.py`, `halo/distributed/expert_parallel/moe_layer/grad_sync.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/grad_sync.py`, `tests/gpu/optimizers/test_deferred_expert_scale_and_norm.py`
- **Commits:** `30daa1ef`, `053c8d99`, `a879f07f`
- **Mechanism:** Buckets single-group EP replicated FP32 gradient all-reduces with foreach scatter/scale, caches `AdamWBF16` parameter metadata and packed pinned staging, defers `1/dp` expert gradient scaling directly into `AdamWBF16`, and fuses multi-tensor L2 gradient norm computation.

### Batched balancing, unpadded mask elision, and coalesced step syncs
- **Files:** `halo/callbacks/balancing.py`, `halo/callbacks/efficiency.py`, `halo/callbacks/moe_metrics.py`, `halo/trainers/distributed_trainer.py`, `halo/trainers/loop/dataloaders.py`, `halo/trainers/metrics/world_metrics.py`, `tests/cpu/trainers/test_step_sync_coalescing.py`
- **Commits:** `831fd81a`, `0e97eae7`, `cfe131b2`, `3ad31659`, `0ba73108`
- **Mechanism:** Caches MoE balancing routers, batches bias updates and sync-free histograms, and skips redundant `model.train()` module walks. Adds `_UnpaddedMaskTagger` in DataLoader workers to elide all-ones 2D `attention_mask` tensors at the start of `training_step` (after `recording.py` digest capture, preserving exact `batch_digests` and `layout_digests`). Coalesces logged-step trainer, efficiency, and MoE statistics into one `AllReduce_f64` and one DtoH sync (-4 host syncs per step on EP8), with host-only uniform attention FLOP accounting.

## 5. Iterative progression and numerical parity

Across four profiling and optimization rounds on 8x NVIDIA B200 EP8 (warm steps 4+, same-recipe smoke runs), step times fell steadily across both max-batch and small-batch shapes:

| Shape | Round 1 (`a8400179`) | Round 2 (`3edb444d`) | Round 3 (`3ad31659`) | Round 4 (`579dc447`) |
|---|---:|---:|---:|---:|
| `1024x1` | 225.0 ms | 238.3 ms | 218.3 ms | 168.3 ms (node A) / 111.7 ms (node B) |
| `4096x1` | 235.7 ms | 230.0 ms | 223.3 ms | 185.0 ms |
| `1024x48` | 2,034.0 ms | 1,576.0 ms | 1,394.0 ms | 1,362.0 ms |
| `4096x12` | 2,063.1 ms | 1,592.0 ms | 1,406.0 ms | 1,390.0 ms |
| `16384x2` | 1,384.1 ms | 1,058.0 ms | 944.0 ms | 944.0 ms |

Every optimization preserved training numerics: all 11 unique points in the `nemotron-3.5-lightning-sft-ep8` reference benchmark passed `finite_loss`, exact `batch_digests` and `layout_digests`, `order`, `data`, `step1_loss`, and per-step `loss_band` over 25 steps against unmodified `cd5d8f79`.

## 6. Platforms used

All profiling, kernel verification, dataset generation, and reference benchmarking ran on Modal using the stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image:

- **Profiling (Rounds 1 through 4):** Modal 8x NVIDIA B200 containers captured Nsight Systems (`nsys`), Nsight Compute (`ncu`), and PyTorch memory profiles, which were downloaded for offline CPU roofline analysis.
- **Parallel kernel development and unit testing:** Disjoint git worktrees validated custom kernels and distributed changes on Modal CPU containers (`ruff`, `pytest -m cpu`) and 1x/2x/8x NVIDIA B200 containers (`tests/gpu/`).
- **Reference benchmark:** Pinned model weights (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) and all 6 canonical `HuggingFaceH4/ultrachat_200k` datasets (`s1024` through `s32768`) were prepared on a CPU-only Modal container and cached on a Modal Volume (`halo-ar-runs`). The 1-repeat `relaxed_repeats.py preview` sweep ran on Modal 8x NVIDIA B200 containers backed by that volume, with `NVIDIA_VISIBLE_DEVICES` stripped from the driver environment so resumable `launching.py` cache identities remain stable across container restarts.

## 7. Third-party works and inspirations

The four external works our diff builds on are credited in `competition/submission.yaml` (`builds_on`):

- **[Accelerating Mamba-2 with High-Performance Forward Pass Kernels in NVIDIA CUDA Tile](https://developer.nvidia.com/blog/accelerating-mamba-2-with-high-performance-forward-pass-kernels-in-nvidia-cuda-tile/) (NVIDIA and Jane Street):** cuTile Mamba-2 forward-pass kernel decomposition (`chunk_cumsum`, `fwd_pass_state`, `compute_out`) and Blackwell tile-layout design that inspired our Triton Mamba-2 SSD kernels in `halo/kernels/mamba2_ssd.py`.
- **[NVIDIA/TileGym](https://github.com/NVIDIA/TileGym):** 3-kernel forward/backward Blackwell Mamba-2 SSD algorithm structure, adapted to Triton 3.6.0 with Nemotron-H extensions (`dt_bias`, `dt_softplus`, `dt_limit`, `seq_idx` document resets, non-chunk-multiple lengths, `initial_states`) and a fused backward pass.
- **[state-spaces/mamba](https://github.com/state-spaces/mamba) (Dao & Gu, arXiv:2405.21060):** Mamba-2 Structured State Space Duality chunked algorithm and grouped gated RMSNorm semantics reimplemented in `halo/kernels/mamba2_ssd.py` and `halo/kernels/grouped_rms_norm_gated.py`.
- **[Sonic MoE](https://tridao.me/blog/2026/sonicmoe-blackwell/):** linear-adjoint identity used in `halo/distributed/expert_parallel/moe_layer/compute.py` and `halo/kernels/fused_relu2.py` to avoid saving MoE `down_proj` outputs for router-weight backward.
