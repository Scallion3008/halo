# Gemma 4 26B-A4B SFT optimization inventory

This document summarizes every optimization landed on `gemma4-opt` between `base_commit` (`cd5d8f79`) and `4c4d06c4` for `google/gemma-4-26B-A4B-it` under Expert Parallelism (`gemma4-26b-a4b-sft-ep2` on 2x NVIDIA B300 SXM6 AC). It is organized by subsystem as working material for a public writeup.

## Official benchmark summary

Geometric mean throughput on `gemma4-26b-a4b-sft-ep2` rises from 10,538.4 to 23,009.5 tokens/s/GPU, a gain of 2.1834x (+118.34%). All 9 measured points are outside noise, and all 7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) pass on every repeat. The measurement ran on 2x NVIDIA B300 SXM6 AC using `HuggingFaceH4/ultrachat_200k` `train_sft`, seed 42, 25 steps, 1 discarded warm-up launch per side, and 3 interleaved repeats per side. Sequence length 32,768 at batch 1 fits at 25,820.9 tokens/s/GPU and 217.0 GiB where base Halo runs out of memory. Peak allocated memory drops by up to 79.3 GiB at max batch: from 261.9 to 182.6 GiB at 4,096x5, from 231.0 to 163.2 GiB at 1,024x16, and from 225.1 to 163.2 GiB at 16,384x1.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 4,610.1 | 6,626.0 | 1.437x | 101.9 | 99.8 |
| seq 1k, batch 16 | 16,610.4 | 33,708.5 | 2.029x | 231.0 | 163.2 |
| seq 2k, batch 1 | 8,685.3 | 14,973.5 | 1.724x | 101.8 | 99.8 |
| seq 2k, batch 8 | 17,266.6 | 32,870.0 | 1.904x | 225.0 | 163.2 |
| seq 4k, batch 1 | 12,398.1 | 21,281.1 | 1.716x | 121.9 | 100.9 |
| seq 4k, batch 5 | 11,417.7 | 32,624.8 | 2.857x | 261.9 | 182.6 |
| seq 8k, batch 1 | 10,396.0 | 27,126.5 | 2.609x | 151.6 | 121.6 |
| seq 8k, batch 2 | 11,605.4 | 30,673.7 | 2.643x | 225.1 | 163.3 |
| seq 16k, batch 1 | 8,174.3 | 28,468.1 | 3.483x | 225.1 | 163.2 |
| seq 32k, batch 1 | OOM | 25,820.9 | unlocked | - | 217.0 |

## 1. Hybrid attention (D=512 global, D=256 sliding window, and mask elimination)

Gemma 4 26B-A4B alternates 25 sliding-window attention layers (`head_dim=256`, window 1,024) with 5 global attention layers that tie `K=V` at `head_dim=512`. Stock Halo fell back to FlexAttention for sliding layers and eager or cuBLAS `O(S^2)` attention for `D=512` global layers, which dominated step time and activation memory at 4k to 32k tokens.

### Blackwell SM100/SM103 CuTe DSL `tcgen05` D=512 global MLA kernel
- **Files:** `halo/kernels/cute_d512_mla.py`, `halo/models/attention/sdpa_flex_sliding.py`
- **Commits:** `a004ea46`, `fc939650`, `1617304a`, `523d6b30`, `49db7de6`, `56201807`
- **Mechanism:** Implements fused 2CTA Blackwell `tcgen05` forward and backward kernels specialized for Gemma 4's `D=512` global layers (enabled by default via `HALO_CUTE_D512_MLA=1`). Backward splits the 512-dim head cleanly within SM100 TMEM limits, traverses `m_block` in descending order in `_D512Gemma4BackwardDKDVSm100` so neighboring CTAs stay in L2 lockstep on shared Q/dO tiles, parallelizes deterministic dW reduction (`_reduce_dw_deterministic_kernel`), and uses vectorized MLA prep and post-processing kernels.

### Blackwell SM100/SM103 CuTe DSL `tcgen05` D=256 sliding-window kernel
- **Files:** `halo/kernels/cute_attention.py`, `halo/models/attention/sdpa_flex_sliding.py`
- **Commits:** `a004ea46`, `fc939650`, `64c8da4c`, `4550bdfe`, `9cf997a4`, `cc50b240`
- **Mechanism:** Replaces FlexAttention on Blackwell `D=256` sliding layers with a fused 2CTA `tcgen05` forward and backward implementation. Backward uses zero-overlap TMEM allocation, delayed semaphore release, skip-zero dQ pruning outside the causal sliding band, semaphore-free parallel TMA dQ reduction in non-deterministic mode, cached per-shape kernel dispatch, and lazy `cu_seqlens` allocation to strip per-layer Python overhead.

### Blackwell Triton split-head D=512 and sliding-window fallback
- **Files:** `halo/kernels/split_head_attention.py`, `halo/models/attention/sdpa_flex_sliding.py`
- **Commits:** `df42c57f`, `debb4ee6`, `a268eb69`, `aaf6679e`, `c6f50c71`, `47987468`
- **Mechanism:** Provides a pure-Triton SM100+ path using TMA tensor descriptors, single-CTA split-head D=512 tiling that respects TMEM limits, transposed backward matmuls, warp specialization, and tuned `128x64`/`64x64` sliding tiles when CuTe kernels are disabled or unavailable. Small-budget global calls keep cuBLAS matmul where tile setup costs more than dense GEMMs.

### Short-sequence routing and parity floor
- **Files:** `halo/models/attention/sdpa_flex_sliding.py`
- **Commits:** `99bd1e09`, `4c4d06c4`
- **Mechanism:** When `seq_len <= sliding_window` (1,024 tokens), sliding attention reduces to standard causal attention. Calls with `batch * seq_len >= 2048` (`FA3_SLIDING_MIN_ROWS`, e.g. 1,024x16) route to flash SDPA/CuTe short-sliding kernels. Tiny calls below 2,048 tokens (`1,024x1`) remain on base SDPA because rounding differences on 25 short-sliding layers biased 24 of 24 measured steps upward on `1,024x1`.

### Lazy causal mask bypass and host-sync removal
- **Files:** `halo/models/attention/sdpa_flex_sliding.py`, `halo/trainers/sft.py`
- **Commits:** `8f509f83`, `5d0fc47a`, `895b37e9`
- **Mechanism:** Prevents Transformers and FSDP2/vision overlays from materializing `O(S^2)` dense `[B, 1, S, S]` causal masks via `_LazyCausalMask`. Tags all-ones CPU `attention_mask` tensors inside `_prepare_inputs` so `sdpa_flex_sliding` skips a GPU-to-CPU `.all().item()` synchronization on every forward pass.

### Hopper (SM90) attention path
- **Files:** `halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/wide_head_attention.py`
- **Commits:** `5e253bbc`, `49f22c17`, `693951c7`, `e61fb201`, `708f47b8`, `9a5f8bc2`, `2d1722c5`
- **Mechanism:** Routes Hopper `D=256` sliding layers at `>= 2048` rows to FlashAttention-3 varlen and runs unmasked global `D=512` layers past the matmul memory budget through chunked causal attention (`wide_head_attention.py`). Not benchmarked in the official B300 run.

## 2. Fused softcapped LM-head cross-entropy

Gemma 4 has a 262,144-token vocabulary with logit softcapping (`final_logit_softcapping=30.0`), wrapped inside the multimodal composite `Gemma4ForConditionalGeneration`. In base Halo, Liger's composite guard skipped fused cross-entropy on Gemma 4, forcing materialization of full `[B*S, 262144]` logits and gradients in HBM (20+ GiB at 16k tokens, OOM at 32k).

### Multimodal composite Liger wiring and unwrap cleanup
- **Files:** `halo/model_loading/liger/applier.py`, `cross_entropy.py`, `dispatch.py`, `family_specs.py`, `fused_modules.py`, `halo/trainers/sft.py`
- **Commits:** `e81d855f`, `d1671cdb`
- **Mechanism:** Extends Halo's Liger applier and family spec table to attach fused linear cross-entropy directly to the inner language model of multimodal composites (`Gemma4ForConditionalGeneration`). Removes a per-step composite LCE unwrap and redundant `model.train()` walk that stalled the host at the start of every training step.

### Coarse-chunked Triton softcapped cross-entropy kernel
- **Files:** `halo/kernels/chunked_head_loss.py`
- **Commits:** `1e2c28ea`, `98ef8e55`, `4f786645`
- **Mechanism:** Projects hidden states in 128-aligned row chunks sized to a 1 GiB working buffer (2,048 rows at `V=262,144` bf16) and runs a zero-atomic deterministic Triton forward+backward kernel that computes softcapped loss, argmax predictions, and in-place `dlogits` before backward projection. Eliminates full `[N, V]` logit storage, driving most of the 62 to 79 GiB peak-memory reduction and unlocking 32k context. Uses exact IEEE `libdevice.tanh`, `tl.exp`, and `tl.log` (after reverting `tanh.approx`/`exp2` in `4f786645` to preserve step-by-step loss parity).

## 3. Mixture-of-Experts kernels, router fusion, and DeepEP overlap

Each of Gemma 4's 30 decoder layers runs a parallel dense MLP alongside a 128-expert top-8 MoE routed across EP ranks via DeepEP. Profiling showed major bottlenecks in MoE activation memory, eager router/scale backward radix sorts, token permutation, and exposed DeepEP dispatch/combine stalls.

### Linear-adjoint fused MoE GLU, `down_proj`, and weighted unpermute
- **Files:** `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/kernels/moe_permute.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`
- **Commits:** `467b1a8e`, `c7798b48`, `bf332a32`, `d0e2a2cc`
- **Mechanism:** Fuses expert GeGLU activation, `down_proj` grouped GEMM, and weighted token unpermute using linear-adjoint recomputation in backward so intermediate expert MLP activations are not saved across layers. Widens unpermute backward tiles, skips sentinel loads in MoE gather-reduce, and dispatches hot permutation kernels directly via `CompiledKernel.run`.

### Tie-exact hybrid fused Gemma 4 router tail and `O(N)` `indexed_scale` backward
- **Files:** `halo/kernels/fused_router.py`, `halo/kernels/indexed_scale.py`, `halo/kernels/moe_route_sort.py`, `halo/distributed/expert_parallel/families/gemma4.py`
- **Commits:** `5f30989b`, `edf0c303`, `27950248`, `bfca694b`, `8f6e1d31`, `61de84e8`, `2c51d892`, `e891f135`, `4f786645`
- **Mechanism:** Base Gemma 4 router ran a 6-launch eager tail (`softmax` over 128 experts, `topk`, `sum`, `div`, `index_select`, `mul`) plus a radix-sort backward for `per_expert_scale`. Our hybrid kernel runs PyTorch's exact CUDA `torch.topk` (bf16 for `n_rows <= 2048`, fp32 for `n_rows >= 2049` to avoid slow bf16 `bitonicSortKVInPlace`), preserving CUDA's exact tie-breaking order across equal bf16 logits with zero expert index mismatches. A single direct-launch Triton tail then computes the 8-element softmax (`libdevice.exp`, `tl.div_rn`) and scaling via the denominator-cancellation identity `topk(softmax(z)) / sum(topk(softmax(z))) = softmax(z_I)`. Backward uses a two-kernel exact gradient plus an `O(N)` deterministic two-pass chunked Triton reduction (`indexed_scale.py`) in place of scatter-add radix sorting. In `moe_route_sort.py`, block slots are halved to 512 and the first placement sort is packed in `int32`.

### Dual-stream DeepEP overlap and dispatch streamlining
- **Files:** `halo/distributed/expert_parallel/families/gemma4.py`, `moe_layer/layer.py`, `moe_layer/compute.py`, `moe_layer/shared_experts_layer.py`, `deepep/dispatcher.py`, `deepep/backends.py`
- **Commits:** `7df1077b`, `831fd81a`, `2224b5e7`, `bf332a32`, `ef793588`, `60315377`, `f6e0d5bc`, `301778c0`, `7b4487e5`, `1031065c`
- **Mechanism:** Overlaps Gemma 4's parallel dense MLP with DeepEP `dispatch` and both forward and two-phase backward `combine` on a secondary CUDA stream. Dual-stream overlap is gated at `tokens >= 8192` (`_DEFAULT_SHARED_OVERLAP_MIN_TOKENS = 8192`, configurable via `HALO_EP_SHARED_OVERLAP_MIN_TOKENS`) so small batches skip event-sync overhead. Decouples the DeepEP capacity all-reduce onto a private CUDA stream, coalesces EP host token-count syncs, removes duplicate cache/KV forwarding, and trims per-layer Python dispatch overhead.

## 4. Layer normalization, QKV norm+RoPE, joint projections, and text-only fast path

Gemma 4 executes 6 RMSNorms per layer (pre and post attention, MLP, and MoE) alongside Q/K RMSNorm, partial or full RoPE, and per-layer residual scalar multiplications. Global layers use 50% partial RoPE and sliding layers use full RoPE. At batch size 1 and short sequence lengths, these elementwise ops and small linear launches dominated CPU launch time and HBM traffic.

### Blackwell persistent, residual-add, and triple-consumer RMSNorm
- **Files:** `halo/kernels/rmsnorm.py`, `halo/kernels/rms_norm.py`
- **Commits:** `bf90e643`, `e1f37bd1`, `27950248`, `65c67287`, `ef793588`, `a2de2abe`, `273c5c20`, `4f786645`
- **Mechanism:** Adds persistent SM100/SM103 kernels specialized for Gemma 4's hidden size `N=2816`: standalone RMSNorm, high-occupancy fused residual-add + RMSNorm, and fused triple-consumer RMSNorm with residual skip (`fused_triple_rms_norm_with_skip`) that produces normalized inputs for parallel dense MLP, MoE router, and MoE input in one pass with hoisted-weight 3-stage / 1-wave `dW` reduction in backward. Uses `tl.rsqrt` (matching CUDA `F.rms_norm`'s `rsqrtf`) and optional post-scale rounding (`w1_post_scale`, `W1_POST_ROUND`) for exact eager parity. Includes Hopper Triton RMSNorm overrides in `halo/kernels/rms_norm.py`.

### Fused QKV norm + partial/full RoPE + transpose
- **Files:** `halo/kernels/qk_norm_rope.py`, `halo/kernels/rotary.py`
- **Commits:** `bf90e643`, `fff5efb1`, `0da979e5`, `27950248`, `8f509f83`, `ebc61267`, `4c4fe40d`, `4f786645`
- **Mechanism:** Fuses Q/K RMSNorm (and V RMSNorm where present), partial/full RoPE, and `[B, S, H, D] -> [B, H, S, D]` transpose into tiled forward and backward Triton kernels, including a packed QKV variant (`fused_qkv_norm_rope_packed`) paired with joint QKV projection. Uses direct `CompiledKernel.run` dispatch, stream-keyed scratchpad reuse, and RTNE / no-FMA arithmetic (`_cast_rtne`, `_add_no_fma`, `_sub_no_fma`, `tl.rsqrt`) to match eager bf16 rounding.

### Fused residual `scalar_mul`
- **Files:** `halo/kernels/scalar_mul.py`
- **Commits:** `bf332a32`, `d0e2a2cc`
- **Mechanism:** Fuses Gemma 4's per-layer residual scalar multiply and addition into a single direct-launch Triton kernel.

### Small-batch joint QKV and Gate+Up projections and text-only `Gemma4Model` fast path
- **Files:** `halo/kernels/joint_linear.py`, `halo/models/families/gemma4.py`, `halo/distributed/expert_parallel/families/gemma4.py`
- **Commits:** `4c4fe40d`, `5027da11`, `e6257d14`, `9241c061`, `4e1a3ed8`
- **Mechanism:** Concatenates Q/K/V weights and dense Gate/Up weights into single cuBLAS GEMMs when `n_tokens <= 4096` (`_MAX_TOKENS = 4096`) to cut per-step matrix-multiply launch count on CPU-bound small shapes. Capping at 4,096 tokens avoids about 5 GB/step of `torch.cat` weight-copy traffic at large batches (where individual GEMMs already saturate Blackwell SMs) and avoids 44x larger `dx` drift observed on large-M concatenated backward GEMMs. `halo/models/families/gemma4.py` also adds a text-only forward path that skips vision/audio branches and multimodal mask overhead when no media inputs are present.

## 5. FSDP2, gradient clipping, `AdamWBF16`, and host-overhead elimination

After GPU kernel times dropped by 2 to 3x, host Python dispatch, FSDP2 group launches, gradient clipping, and optimizer tails became 20 to 35% of batch-1 step time.

### FSDP2 ZeRO-2 unit coalescing, media isolation, and AllGather plan caching
- **Files:** `halo/distributed/fsdp.py`, `halo/trainers/parallelism/grad_sync.py`, `mode_setup.py`, `halo/model_loading/model_preparation.py`
- **Commits:** `b51fcf3a`, `d1e43afa`, `220e2aa2`, `65e5cf6d`, `ae0d431c`
- **Mechanism:** Raises ZeRO-2 FSDP2 `LAYERS_PER_UNIT` from 2 to 6 (cutting 15 FSDP units down to 5 across 30 decoder layers), keeps unused vision/audio media towers isolated on text-only SFT with narrowed grad-presence syncs, caches AllGather plans over unified storage, and streamlines FSDP2 unit dtype casts.

### Fused multi-tensor Triton L2 grad-norm, deferred EP divide, and cached parameter memos
- **Files:** `halo/kernels/grad_norm.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/parameter_memos.py`, `halo/trainers/distributed_trainer.py`, `halo/trainers/loop/step_guard.py`, `halo/distributed/expert_parallel/moe_layer/grad_sync.py`
- **Commits:** `831fd81a`, `83241e32`, `1dcf1f02`, `220e2aa2`, `008d982f`
- **Mechanism:** Replaces per-parameter PyTorch norm calls with a fused multi-tensor Triton L2 grad-norm kernel dispatched directly via `CompiledKernel.run`, coalesces grad-norm all-reduces, defers EP expert gradient division into the clip/step path, caches parameter-set walks once per parameter set (`parameter_memos.py`), and eliminates repeated parameter list construction during `model.zero_grad()`.

### `AdamWBF16` direct launch, metadata caching, and Hopper tuning
- **Files:** `halo/optimizers/adamw_bf16.py`, `halo/optimizers/step_skip.py`, `halo/optimizers/stochastic_rounding.py`
- **Commits:** `30daa1ef`, `36537ffd`, `3923bbf1`, `71c86159`
- **Mechanism:** Caches parameter metadata and uses packed pinned staging buffers across optimizer steps, streamlines `step_skip`, dispatches the multi-tensor bf16 AdamW Triton kernel directly, and tunes Hopper (`sm_90`) launches to 256 tensors per batch with a 48-register cap.

### Direct Triton `CompiledKernel.run` dispatch and callback/metric sync coalescing
- **Files:** `halo/callbacks/efficiency.py`, `halo/callbacks/moe_metrics.py`, `halo/trainers/metrics/token_metrics.py`, `halo/trainers/metrics/world_metrics.py`, `halo/trainers/distributed_trainer.py`, `halo/kernels/{qk_norm_rope,moe_permute,scalar_mul,fused_router,grad_norm}.py`, `halo/optimizers/adamw_bf16.py`
- **Commits:** `831fd81a`, `ebc61267`, `d0e2a2cc`, `5a1277e7`, `1e603402`, `0c600dfe`
- **Mechanism:** Bypasses Triton's Python JIT wrapper on hot steady-state launches by caching `(device_cache_ref, ck.run, ck.function, ck.packed_metadata)` keyed by `(dev_idx, specialization)` and invoking `ck.run` directly. Coalesces `EfficiencyCallback.drain_step_work` into the log-step all-reduce, short-circuits `MoEMetricsCallback.on_step_end` when unwired, and batches step-metric reductions to avoid per-step host-device stalls.

## 6. Numerical parity engineering (passing all 7 reference checks)

The reference benchmark enforces `step1_loss`, per-step `loss_band`, and 24-step `loss_mean` tolerances across 3 interleaved repeats against unmodified Halo 1.3.0. Four specific fixes closed remaining parity gaps without sacrificing steady-state speed:

1. **`tl.rsqrt` vs `1.0 / tl.sqrt` in Blackwell RMSNorm (`4f786645`):** PyTorch CUDA `F.rms_norm` uses `rsqrtf`; switching the 3 forward `1.0 / tl.sqrt` divisions in `halo/kernels/rmsnorm.py` to `tl.rsqrt` centered `1,024x16` `loss_mean` and saved an instruction.
2. **Exact CUDA `torch.topk` tie-breaking in fused router (`4f786645`):** Equal bf16 router logits at step 1 caused left-biased Triton top-k to pick different experts than PyTorch CUDA `torch.topk`. Keeping `torch.topk` for expert selection (bf16 at `<=2048` rows, fp32 at `>=2049` rows) and running Triton only on the 8-element softmax+scale tail eliminated all index mismatches while keeping `4.8 to 7.9 ms/step` of router savings across 30 layers.
3. **Token-count cap on `joint_linear` (`4e1a3ed8`):** Above 4,096 tokens, concatenated backward GEMMs had 44x higher `dx` error than separate GEMMs and incurred unnecessary weight-copy traffic; capping `joint_linear` at `_MAX_TOKENS = 4096` both centered `4,096x5` `loss_mean` and sped up `1,024x16`, `4,096x5`, `8,192x1`, and `16,384x1` by 14 to 21 ms/step.
4. **Minimum row floor on short-sliding attention (`4c4d06c4`):** Gating `_try_short_sliding_attention` at `B * S >= FA3_SLIDING_MIN_ROWS` (`2048`) kept `1,024x1` on base SDPA and eliminated a persistent +0.018 step-loss bias across all 24 measured steps.

## 7. Platforms used

All GPU development, profiling, verification, and official benchmarking for `gemma4-opt` ran on Modal:

- **Profiling (Rounds 1 through 5):** Modal 2x NVIDIA B300 SXM6 AC containers (plus an initial 8x B300 baseline run and CPU-container dataset prep) captured Nsight Systems (`nsys`), Nsight Compute (`ncu`), and PyTorch memory profiles, which were downloaded for offline CPU analysis to conserve GPU time.
- **Parallel kernel development and parity screening:** Disjoint git worktrees tested individual kernels, microbenchmarks, and 3-step and 25-step numerical parity screens on Modal 1x and 2x B300 containers using the stock `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image.
- **Official reference benchmark:** The official 3-repeat `compare.py run gemma4-26b-a4b-sft-ep2` and `compare.py report` run executed on a Modal 2x NVIDIA B300 SXM6 AC container (1 hour 51 minutes wall time) backed by a persistent Modal Volume holding the pinned HuggingFace model snapshot, canonical reference datasets, and resumable per-launch recordings (with `NVIDIA_VISIBLE_DEVICES` unset in the driver environment so container restarts preserve `launching.py` cache identities).

## 8. Third-party libraries and inspirations

Both libraries below ship pre-installed in the Halo 1.3.0 Blackwell container image and are credited in `builds_on`:

- **[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (FlashAttention-4 / `flash_attn.cute`):** `halo/kernels/cute_attention.py` and `halo/kernels/cute_d512_mla.py` subclass and reuse `FlashAttentionForwardSm100`, `FlashAttentionBackwardSm100`, `FlashAttentionMLAForwardSm100`, `sm100_hd256_2cta_fmha_backward_dkdvkernel`, `sm100_hd256_2cta_fmha_backward_dqkernel`, and CuTe DSL pipeline/barrier/tile-scheduler helpers, and incorporate FA4 Blackwell `D=256` and `D=512` kernel design ideas.
- **[Dao-AILab/quack](https://github.com/Dao-AILab/quack) (`quack.rmsnorm`):** `halo/kernels/rmsnorm.py` calls `quack.rmsnorm` as an optional Blackwell fallback for large RMSNorm shapes outside our custom persistent `N=2816` Triton kernels.


