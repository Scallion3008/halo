# GPU SFT profile on 8x B300

Gemma 4 26B-A4B has the most GPU SFT optimization headroom of the three profiled models, followed closely by Nemotron 3.5 Lightning and then Muse Glimmer 30B. On one 8x NVIDIA B300 SXM6 AC node running the pinned FineWeb-Edu SFT reference rows, Gemma 4 leaves 27.56% of GPU-0 wall time idle at 4,096 tokens and runs at 16.67% MFU. At 16,384 tokens its step time jumps 5.35x from 412.4 ms to 2,207.3 ms, throughput drops 24.5%, and peak allocated memory climbs to 168.75 GiB.

Nemotron 3.5 Lightning starts at the lowest short-context efficiency of the three at 14.75% MFU and 9.18% sparse MFU. Its slowdown comes from an unfused FP32 Mamba-2 chunk scan and 1,152 unbucketed FP32 `all_reduce` kernels per two steps, though it scales cleanly to 16,384 tokens at 49.78 GiB peak allocated memory. Muse Glimmer 30B starts closest to hardware saturation at 95.31% GPU-0 active time, 28.60% MFU at 4k, and 34.86% MFU at 16k. Its dense MLP GEMMs already hit 94% to 96% SM throughput, so its headroom centers on its disabled Liger kernels and unfused 202k softcapped LM head.

Combined with the [CPU data processing and tokenization profile](../cpu/README.md), Gemma 4 26B-A4B ranks first for optimization headroom on both CPU and GPU SFT. Nemotron 3.5 Lightning is the main GPU alternative if you want one focused kernel target in the Mamba-2 scan plus EP gradient bucketing rather than a multi-part attention, communication, and memory overhaul.

## Measurement setup

Every measurement ran once per configuration on Modal using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with PyTorch `2.11.0+cu130` and checkout `cd5d8f79` overlaid at `/workspace`. Raw JSON artifacts live under `profiling-results/gpu/` as `modal_8xb300_sft_profile.json`, `modal_b300_ncu_roofline.json`, and one per-model JSON file.

- Cluster hardware: 8x NVIDIA B300 SXM6 AC GPUs, SM 10.3, 267.7 GiB HBM each, 1,100 W power limit, 2,032 MHz max SM clock. The pre-run NVLink check exited 0 across all 144 links with 0 unhealthy or down links.
- Reference rows and configs: `nemotron-3.5-lightning-sft-ep8` with `fp32_grad_reduce: true`, reentrant gradient checkpointing on, and Liger FLCE on; `gemma4-26b-a4b-sft-ep8` with `fp32_experts: false`, `attn_implementation: sdpa`, Liger on, and gradient checkpointing off; and `muse-glimmer-30b-sft-fsdp2` with `use_liger_kernel: false`, non-reentrant gradient checkpointing on, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Full-node SFT passes: each model ran a 9-step `4096x1` pass with `nsys` capture on steps 6 and 7 plus PyTorch CUDA memory history on step 8, and a 7-step `16384x1` pass with per-module CUDA-event hooks on step 5 and memory history on step 6. Gemma 4 and Muse Glimmer also ran a `4096x1` `torch.profiler` plus TraceLens pass; Nemotron skipped `torch.profiler` because CUPTI hangs under multi-GPU EP with FA4, as noted in `agent-docs/reference/debugging.md`.
- Steady-state reporting: steps 5 through 8 carry hook, `nsys`, or memory-snapshot overhead, so throughput, step time, MFU, and S-MFU tables report the mean of uninstrumented warm steps 3 and 4 from `driver` and `EfficiencyCallback`.
- Kernel roofline pass: 1x B300 `ncu --clock-control=none --profile-from-start=off --set roofline` profiled nine isolated single-layer forward+backward micro-targets. Eight succeeded; `gemma4_sliding_attn_4k` failed with a TorchDynamo dynamic-shape error inside synthetic `flex_attention`, so sliding-window attention numbers come from the real 8x B300 `nsys` and TraceLens captures instead.

## End-to-end 8x B300 SFT summary

Values below come from warm steps 3 and 4 of one run per shape. Peak memory and allocator fragmentation come from the PyTorch CUDA allocator snapshot on step 8 at `4096x1` and step 6 at `16384x1`.

| Metric (8x B300, one run) | Nemotron 3.5 Lightning (`ep8`) | Gemma 4 26B-A4B (`ep8`) | Muse Glimmer 30B (`fsdp2`) |
|---|---:|---:|---:|
| `4096x1` step time, warm steps 3 to 4 (ms) | 444.9 | 412.4 | 1,172.2 |
| `4096x1` throughput (tok/s/GPU) | 9,103 | 9,817 | 3,475 |
| `4096x1` MFU / S-MFU (%) | 14.75 / 9.18 | 16.67 / 12.93 | 28.60 / n/a |
| `4096x1` achieved / sparse TFLOPS | 331.9 / 206.5 | 375.1 / 291.0 | 643.5 / n/a |
| `4096x1` peak alloc / reserved (GiB) | 36.31 / 45.68 | 67.59 / 76.03 | 90.33 / 106.88 |
| `4096x1` inactive split / segments | 3.96 GiB / 374 | 16.17 GiB / 907 | 0.00 GiB / 4 |
| `16384x1` step time, warm steps 3 to 4 (ms) | 1,403.4 | 2,207.3 | 4,029.0 |
| `16384x1` throughput (tok/s/GPU) | 11,619 | 7,407 | 4,063 |
| `16384x1` MFU / S-MFU (%) | 20.70 / 13.59 | 14.57 / 11.75 | 34.86 / n/a |
| `16384x1` achieved / sparse TFLOPS | 465.7 / 305.7 | 327.7 / 264.3 | 784.3 / n/a |
| `16384x1` peak alloc / reserved (GiB) | 49.78 / 61.99 | 168.75 / 184.27 | 131.43 / 153.38 |
| `16384x1` inactive split / segments | 11.20 GiB / 284 | 32.06 GiB / 890 | 0.00 GiB / 6 |
| `16384x1` vs `4096x1` step-time ratio | 3.15x | 5.35x | 3.44x |

Two scaling contrasts stand out immediately. Nemotron and Muse Glimmer both gain throughput and MFU moving from 4k to 16k, while Gemma 4 drops 24.5% in tokens per second per GPU and jumps to 184.27 GiB reserved memory.

## Nsight Systems timeline at 4,096 tokens

The table below summarizes GPU-0 timeline intervals and kernel buckets across the two captured steps on 8x B300. Kernel bucket percentages use total GPU-0 kernel sum as the denominator; overlapping streams can make kernel sum exceed wall-clock busy time. CUDA API totals aggregate all 8 ranks over the two captured steps.

| `nsys` metric (`4096x1`, 2 steps) | Nemotron 3.5 Lightning | Gemma 4 26B-A4B | Muse Glimmer 30B |
|---|---:|---:|---:|
| GPU-0 window / busy / idle (ms) | 1,041.6 / 906.9 / 134.6 | 873.9 / 633.0 / 240.9 | 2,361.4 / 2,250.8 / 110.7 |
| GPU-0 active / idle (%) | 87.08 / 12.92 | 72.44 / 27.56 | 95.31 / 4.69 |
| GPU-0 kernel instances / mean us | 21,434 / 44.35 | 12,749 / 51.42 | 31,935 / 78.56 |
| Short kernels under 20 us (%) | 56.59 | 61.69 | 42.87 |
| GEMM, cuBLAS and CUTLASS (%) | 26.76 | 20.33 | 40.66 |
| Comm, NCCL and DeepEP (%) | 27.26 | 31.55 | 17.94 |
| Attention, FA4, SDPA, Flex (%) | 0.76 | 6.56 | 2.53 |
| Elementwise, reduce, copy, other (%) | 45.22 | 41.56 | 38.87 |
| `cudaStreamSynchronize` calls / avg us | 192 / 1,188.1 | 304 / 2,718.7 | 160 / 7,027.6 |
| `cudaStreamSynchronize` share of CUDA API (%) | 10.8 | 42.5 | 11.7 |
| `cudaLaunchKernel` calls / share of CUDA API (%) | 140,592 / 38.6 | 76,704 / 22.9 | 221,936 / 62.8 |

In the per-step `nsys` kernel table across all 8 GPUs:

- Gemma 4 puts 9.9% of all GPU kernel time in DeepEP `combine_impl`, 7.9% in DeepEP `dispatch_impl` forward and backward combined, 5.8% in `ncclDevKernel_AllGather_RING`, 5.2% in `triton_tem_fused_flex_attention_backward_1`, 4.2% in `GammaBetaBackwardCUDAKernelTemplate` for RMSNorm backward, 3.6% in `ncclDevKernel_ReduceScatter_bf16_RING`, and 2.2% in `layer_norm_grad_input_kernel_vectorized`. Its top three CUTLASS grouped GEMM kernels total only 7.5%.
- Nemotron puts 8.8% in `ncclDevKernel_AllReduce_f32_RING` across 1,152 instances, 8.4% in FP32 `direct_copy`, 6.5% in FP32 `MulFunctor`, 5.4% in `ncclDevKernel_ReduceScatter_f32_RING`, 3.5% in CUTLASS SM100 grouped GEMM, 3.2% in DeepEP `combine_impl`, 3.0% in FP32 sum reduction, 2.8% in `ncclDevKernel_AllGather_RING`, 2.7% in `masked_fill`, 2.6% in `cutlass_80_simt_sgemm`, 2.3% in DeepEP `dispatch_impl`, and 1.7% in `cutlass3x_sm100_simt_sgemm_f32`.
- Muse Glimmer puts 12.5% in `ncclDevKernel_ReduceScatter_bf16_RING`, 40.7% in SM103 `nvjet_sm103_tst_*_2cta` GEMMs, 8.8% plus 4.9% plus 2.4% in eager elementwise and copy kernels, 7.1% in `ncclDevKernel_AllGather_RING`, 2.5% in `chunk_cat_cuda_kernel`, and 1.5% in `split_with_sizes_copy`.

## TraceLens operator attribution at 4,096 tokens

TraceLens on the `torch.profiler` capture splits single-rank GPU kernel time by PyTorch operator. Because CUPTI adds host overhead, TraceLens idle percentages are higher than `nsys`, so use `nsys` for active/idle ratios and TraceLens for operator attribution.

| Model (`4096x1`, 1 step) | Direct compute (ms) | Exposed / total comm (ms) | Top TraceLens operators |
|---|---:|---:|---|
| Gemma 4 26B-A4B | 236.9 | 54.3 / 55.9 | `aten::mm` 37.0 ms (15.6%); `aten::_grouped_mm` 24.4 ms (10.3%); `aten::copy_` 21.3 ms (9.0%); `aten::_fused_rms_norm_backward` 20.7 ms (8.7%, 331 calls); `triton_tem_fused_flex_attention_backward_1` 16.9 ms (7.1%, 25 layers); `aten::mul` 15.0 ms (6.3%); `aten::masked_fill_` 7.4 ms (3.1%, 10 calls in 5 global layers); `aten::_index_put_impl_` 6.7 ms; `aten::_fused_rms_norm` 6.4 ms; `aten::bmm` 5.0 ms; `aten::_softmax` 4.7 ms; `triton_tem_fused_flex_attention_0` 4.4 ms |
| Muse Glimmer 30B | 1,027.7 | 91.6 / 176.3 | `aten::mm` 485.1 ms (47.2%); `aten::mul` 194.7 ms (18.9%, 4,349 calls); `aten::copy_` 97.6 ms (9.5%, 3,123 calls); `aten::_chunk_cat` 32.5 ms (3.2%); `aten::add_` 20.3 ms; `aten::mean` 20.1 ms; `FlashAttnVarlenFuncBackward` 19.5 ms (1.9%); `aten::pow` 18.8 ms; `aten::split_with_sizes_copy` 18.5 ms; `aten::sum` 18.3 ms; `aten::div` 16.5 ms; `aten::add` 15.2 ms; `FlashAttnVarlenFunc` 11.4 ms; `aten::silu` 8.1 ms; `aten::silu_backward` 5.5 ms |

Gemma 4 leaves 97% of its communication exposed in TraceLens, whereas FSDP2 on Muse Glimmer hides 48% of its collectives behind compute.

Note on per-module CUDA-event hooks: the block-timing callback attaches hooks at module boundaries, which causes two known attribution artifacts that `nsys` and TraceLens resolve. On Nemotron, the module regex grouped all 52 `NemotronHDecoderLayer` wrappers under `mamba`, inflating its label to 79.8% at 4k and 91.2% at 16k. On Muse Glimmer, non-reentrant checkpointing and FSDP2 pre-forward waits landed inside norm hooks, inflating `norm` to 43.4% at 4k and 48.5% at 16k. All optimization estimates below use `nsys`, TraceLens, and `ncu` kernel attribution instead.

## Nsight Compute SM 10.3 roofline counters

Each `ncu --clock-control=none --set roofline` run profiled one forward+backward step of an isolated layer on 1x B300.

| Isolated `ncu` target (1x B300) | Kernels | Top-15 sum (ms) | Dominant kernels and SM / DRAM throughput |
|---|---:|---:|---|
| `nemotron_mamba_scan_4k` | 35 | 1.10 | FP32 `MulFunctor` 156 us (29.0% SM / 31.7% DRAM); FP32 `direct_copy` 138 us (33.1% / 22.3%); `cutlass3x_sm100_simt_sgemm_f32` 106 us (62.2% / 30.4%, 0% Tensor Cores); two `masked_fill` 86 us each; `tensor_kernel_scan_outer_dim` 75 us (9.5% / 39.3%) |
| `nemotron_moe_grouped_gemm_4k` | 15 | 0.31 | Five CUTLASS SM100 grouped GEMMs at 40.5 to 64.2 us (22.7% to 51.6% SM / 27.6% to 58.5% DRAM) |
| `gemma4_global_attn_4k` | 20 | 5.99 | `SoftMaxForwardReg` 1.41 ms (81.8% SM / 19.5% DRAM); two `masked_fill` 0.70 ms each (52.6% / 40.8%); `direct_copy` 0.67 ms; `SoftMaxBackwardSmem` 0.52 ms (22.3% / 80.6%); `BinaryFunctor` 0.45 ms (7.7% / 91.6%) |
| `gemma4_global_attn_16k` | 8 | 239.58 | Legacy SM80 `fmha_cutlassB_bf16_aligned_128x64_k65536_sm80` 214.29 ms (17.89% SM / 15.11% DRAM); `fmha_cutlassF_..._sm80` 24.21 ms (62.55% / 18.68%) |
| `gemma4_sliding_attn_4k` | 0 | failed | TorchDynamo dynamic-shape error on synthetic `flex_attention` stub; real timings from 8x B300 TraceLens above |
| `gemma4_lm_head_262k_4k` | 15 | 14.93 | `nvjet_sm103` GEMM 3.41 ms (99.1% SM); `LogSoftmaxBwd` 2.66 ms (15.9% / 84.2%); `LogSoftmaxFwd` 2.62 ms (19.0% / 85.2%); two fp32 casts 1.34 ms each; `tanh` 0.81 ms; bf16 scale/copy kernels 2.16 ms |
| `muse_glimmer_attn_fa4_4k` | 19 | 0.73 | FA4 SM100 bwd 295 us (58.0% SM / 8.0% DRAM) and fwd 97 us (69.1% / 5.2%); Q/K RMSNorm fwd 94 us + bwd 79 us |
| `muse_glimmer_mlp_eager_4k` | 20 | 4.83 | Nine `nvjet_sm103_tst_*_2cta` GEMMs at 453 to 489 us (94.0% to 96.1% SM / 18.0% to 24.5% DRAM); `silu` 162 us |
| `muse_glimmer_head_202k_4k` | 15 | 13.82 | `nvjet_sm103` GEMM 4.73 ms (99.5% SM); `LogSoftmaxBwd` 2.08 ms (15.8% / 82.7%); `LogSoftmaxFwd` 2.04 ms (19.1% / 84.4%); two fp32 casts 1.03 ms each; `tanh` 0.62 ms; bf16 scale/copy kernels 1.80 ms |

## Peak memory breakdown

Peak allocation sites come from PyTorch's CUDA memory snapshot at `16384x1` step 6, where memory pressure separates the three models sharply.

| Model (`16384x1`, step 6) | Peak alloc / reserved (GiB) | Top peak allocation call sites |
|---|---:|---|
| Gemma 4 26B-A4B (`ep8`, GC off) | 168.75 / 184.27 | `grouped_mm.py:39` saved activations 30.64 GiB (60 blks); `moe_permute.py:136` 20.43 GiB (30 blks); unfused 262k LM head `ForCausalLMLoss` + `modeling_gemma4.py:2689-2690` 32.77 GiB (16.38 + 8.19 + 8.19); `_fused_glu_forward` 6.60 GiB; `sdpa_flex_sliding.py:176:_padded_rows` 6.40 GiB |
| Muse Glimmer 30B (`fsdp2`, GC on) | 131.43 / 153.38 | `fsdp.py:250:first_pre_forward` ZeRO-2 unsharded params 48.00 GiB (624 blks); unfused 202k head `fixed_cross_entropy` + `modeling_muse_glimmer.py:1165` + `compute_loss` 21.51 GiB (12.63 + 6.31 + 2.57); checkpointed layer inputs `modeling_muse_glimmer.py:392` 10.61 GiB |
| Nemotron 3.5 Lightning (`ep8`, GC on) | 49.78 / 61.99 | DeepEP `dispatch_forward` 8.64 GiB (176 blks); checkpointed layer inputs `modeling_nemotron_h.py:991` 4.28 GiB; FSDP `first_pre_forward` 1.97 GiB; DeepEP `combine_forward` 1.94 GiB; `_grouped_chunk_scan` 0.77 GiB. At `4096x1`, `grouped_mm_grads` peaks at 7.00 GiB and Liger FLCE holds logits to 0.67 GiB |

## Cross-model and generalizable optimizations

Competition rules forbid editing the reference benchmark configs under `scripts/benchmarks/reference/configs/`, so every candidate below targets Halo's code paths directly and preserves exact training numerics. Many of the highest-impact fixes generalize well beyond a single model family.

| Optimization | Halo code path | Direct targets here | Broader family reuse in Halo |
|---|---|---|---|
| Chunked SFT cross-entropy supporting `HeadTransform` and logit softcapping | `halo/models/head_transform.py`, `halo/kernels/logprobs.py`, `halo/model_loading/liger/cross_entropy.py` | Gemma 4 (32.8 GiB at 16k), Muse Glimmer (21.5 GiB at 16k) | Every multimodal composite or softcapped/scaled head where Liger FLCE is forced off (Gemma 4, Muse Glimmer, Muse Spark, Inkling) |
| Stochastic-rounding BF16 AdamW and optimizer step tail | `halo/optimizers/adamw_bf16.py`, `halo/trainers/sft.py` | Nemotron (27.9 ms/step, 6.3%), Gemma 4 (17.4 ms/step, 4.2%), Muse Glimmer (18.5 ms/step, 1.5%) | Every full-parameter BF16 SFT run using `_adam_bf16_sr_kernel` and `clip_grad_norm_` |
| EP routing, permute, and grouped GEMM micro-pipeline | `halo/distributed/expert_parallel/moe_layer/compute.py`, `halo/kernels/moe_permute.py`, `halo/kernels/grouped_mm.py` | Gemma 4 (51.1 GiB saved activations at 16k; radix sort, scatter, cat), Nemotron (7.0 GiB `grouped_mm_grads` at 4k) | Every EP MoE family (Gemma 4, Nemotron-H, Qwen3 MoE, DeepSeek-V4, GPT-OSS, Mistral 4, Laguna, Zaya) |
| DeepEP host-sync removal and compute-communication overlap | `halo/distributed/expert_parallel/deepep/backends.py`, `halo/distributed/expert_parallel/moe_layer/` | Gemma 4 (19 `cudaStreamSynchronize`/rank/step, 27.6% idle), Nemotron (shared-expert overlap, 2688 to 2816 padding) | Every EP MoE model using DeepEP `ElasticBuffer`, especially models with parallel dense MLPs or shared experts |
| Bucketed FP32 EP router and replicated-param gradient sync | `halo/distributed/expert_parallel/moe_layer/grad_sync.py` | Nemotron (1,152 `AllReduce_f32_RING`, 8.8% of GPU time) | Every EP MoE family with `fp32_grad_reduce: true` or replicated `shared_experts` |
| Wide-head (`head_dim=512`) and sliding-window varlen FA4 attention routing | `halo/models/attention/sdpa_flex_sliding.py` | Gemma 4 (238.5 ms/layer SM80 cliff at 16k; 25 sliding layers at 16.9 ms bwd) | Any model hitting `sdpa_flex_sliding`, including wide-head or sliding-window checkpoints |
| Selective activation checkpointing and memory-lean saved tensors | `halo/models/gradient_checkpointing.py`, `halo/kernels/grouped_mm.py`, `halo/kernels/moe_permute.py` | Nemotron (218 GiB unused HBM at 16k), Muse Glimmer (136 GiB unused), Gemma 4 (GC off, 51 GiB MoE activations) | Every SFT model running under `gradient_checkpointing: true` with large HBM headroom, or under `gradient_checkpointing: false` near OOM |
| Allocator fragmentation mitigation | `halo/distributed/expert_parallel/`, launch allocator settings | Gemma 4 (32.1 GiB inactive split, 890 segments), Nemotron (11.2 GiB, 284 segments) | Every variable-routing EP MoE run where per-step token counts vary across experts |
| Fused Blackwell RMSNorm backward and residual-add norm fusion | `halo/model_loading/liger/family_specs.py`, `halo/kernels/` | Gemma 4 (`aten::_fused_rms_norm_backward` 20.7 ms, 8.7% compute), Muse Glimmer (eager `1 + w` and Q/K norms) | Every family using `rms_norm_kernel="native"` or `1 + w` Gemma-style norms |
| Selective `torch.compile` on dense FSDP2 decoder layers | `halo/models/`, `halo/distributed/fsdp.py` | Muse Glimmer (377.8 ms/step eager elementwise ops) | Every pure dense FSDP2 model where `use_liger_kernel` is off or only partially covers custom norms and gates |
| FSDP2 ZeRO-2 flat-buffer packing and adaptive `reshard_after_forward` | `halo/distributed/fsdp.py` | Muse Glimmer (51.0 ms `aten::_chunk_cat`/`split`, 48.0 GiB unsharded params), Nemotron (1.0% FP32 `chunk_cat`) | Every FSDP2 ZeRO-2 run across dense and non-EP layers |
| Batched CPU data processing and tokenization pipeline | `halo/data/preprocessed/`, `halo/data/pipeline/` | All three models (see [CPU profile](../cpu/README.md)) | Every model in Halo running `data-processing` or `tokenization` |

The remaining model-specific kernels that do not generalize broadly are the Mamba-2 varlen SSD scan, `conv1d` plus SiLU, `NemotronHRMSNormGated`, and `relu2` fusion on Nemotron-H; `Gemma4TextMLP` plus `EPGemma4MoELayer` dual-stream overlap and `GemmaTokenizer` pickle/pre-split fixes on Gemma 4; and `MuseGlimmer`'s contraction regex pre-tokenizer and `qk_scale_factor` plus attention sigmoid gate on Muse Glimmer.

## Per-model candidate optimizations

### Gemma 4 26B-A4B (rank 1 in headroom)

Gemma 4 has the widest stack of compounding GPU and CPU bottlenecks, especially across the 1k to 32k sequence-length and max-batch sweep.

1. Replace the `head_dim=512` global attention fallback in `halo/models/attention/sdpa_flex_sliding.py`. At 4k, the 5 global layers run `_matmul_global_attention` under the 2 GiB `MATMUL_GLOBAL_BUDGET_BYTES` cap, allocating 7.68 GiB of score matrices and taking 5.99 ms per layer in `ncu`, mostly in `SoftMaxForwardReg`, two `masked_fill_` passes, and copies. At 16k, scores exceed 2 GiB and fall back to PyTorch mem-efficient SDPA, which invokes legacy SM80 CUTLASS kernels (`fmha_cutlassB_..._sm80`) at 17.89% SM and 238.5 ms per layer on 16k single-doc inputs. Replacing both paths with a Blackwell Triton or cuDNN `head_dim=512` varlen causal kernel removes both the 4k materialization cost and the 16k SM80 cliff. Generalizes to other wide-head models hitting `sdpa_flex_sliding`.
2. Add chunked fused cross-entropy with `final_logit_softcapping=30.0` for `Gemma4ForConditionalGeneration`. As noted in `agent-docs/models/gemma4.md`, Liger's fused loss is forced off under the multimodal wrapper, so the 262,144-vocab head runs unfused in `modeling_gemma4.py:2689-2694`. That head allocates 32.77 GiB at 16k and takes 11.5 ms in DRAM-bound `LogSoftmax`, fp32 cast, and `tanh` kernels at 4k. Routing the composite head through a chunked linear-plus-softcap-plus-CE kernel built on `halo/kernels/logprobs.py` eliminates about 32 GiB at 16k, prevents OOM at 32k, and cuts 8 to 10 ms at 4k and over 30 ms at 16k. Generalizes across multimodal composites and softcapped heads.
3. Cut the 27.56% GPU idle time and 31.55% unhidden communication overhead. Gemma 4 issues 19 `cudaStreamSynchronize` calls per rank per step, taking 42.5% of CUDA API time at 2.72 ms average, and leaves 97% of communication exposed in TraceLens. Auditing host syncs in `halo/distributed/expert_parallel/deepep/backends.py`, including the `cap.item()` capacity sync and dispatch metadata copies, attacks the 120 ms/step idle gap. Generalizes to all DeepEP models.
4. Overlap each layer's parallel dense `Gemma4TextMLP` with `EPGemma4MoELayer` communication. Every Gemma 4 decoder layer runs a dense MLP beside the sparse experts on the same residual input, yet both execute sequentially on one stream. Launching `Gemma4TextMLP` and FSDP2 gathers on a compute stream while DeepEP `dispatch` and `combine` execute hides the 17.8% DeepEP kernel time behind dense GEMM work. Partly generalizes to MoE families with shared experts (Nemotron-H, DeepSeek-V4, Qwen3.5 MoE).
5. Swap the 25 `head_dim=256` sliding-window layers from FlexAttention to Blackwell FA4 with `window_size=(512, 0)`. In TraceLens at 4k, `triton_tem_fused_flex_attention_backward_1` takes 16.90 ms, or 7.1% of compute, while `sdpa_flex_sliding._padded_rows` holds 6.40 GiB of tile-padded Q/K/V copies at 16k and rebuilds `BlockMask` metadata. Native varlen FA4 eliminates tile padding and cuts sliding backward time. Generalizes to sliding-window models with `head_dim <= 256`.
6. Speed up `Gemma4RMSNorm` backward (`20.69 ms`, 8.7% of TraceLens compute across 331 calls). In `nsys`, `GammaBetaBackwardCUDAKernelTemplate` takes 4.2% and `layer_norm_grad_input_kernel_vectorized` takes 2.2% of total GPU time. A fused Blackwell RMSNorm backward kernel and residual-add fusion cut DRAM round-trips across all 241 norms per step. Generalizes to every family using `rms_norm_kernel="native"`.
7. Prune or recompute EP MoE saved activations to lift max batch size. With `gradient_checkpointing: false`, `grouped_mm.py:39` holds 30.64 GiB, `moe_permute.py:136` holds 20.43 GiB, and `_fused_glu_forward` holds 6.60 GiB at 16k. Recomputing the cheap `moe_permute` scatter in backward instead of saving permuted activations and pruning redundant `grouped_mm` saved tensors frees tens of GiB and raises the largest batch size that fits across 4k to 32k. Generalizes to all EP MoE models.
8. Optimize EP routing, indexing, and concatenation micro-ops. In `nsys` and TraceLens at 4k, `aten::_index_put_impl_` and `indexing_backward_kernel_stride_1` take 6.66 ms (2.8% of compute), `aten::cat` and `CatArrayBatchedCopy` take 4.89 ms (2.1%), `_gather_reduce_kernel` takes 1.6% of GPU time, and `cub::DeviceRadixSort` runs 30 to 31 times per rank per step. Fusing routing scatter/gather and avoiding atomic scatter-add backward cuts launch overhead across all 30 layers. Generalizes to all EP MoE models.
9. Reduce caching allocator fragmentation (`32.06 GiB` inactive split across 890 segments at 16k) and optimize the optimizer-step NVTX range (`17.35 ms/step`, 4.2% of 4k step; `_adam_bf16_sr_kernel` 2.1%). Stabilizing temporary buffer shapes or enabling `expandable_segments` reclaims reserved memory, while vectorizing or fusing `_adam_bf16_sr_kernel` cuts step-tail latency. Both generalize across Halo.
10. Audit the frozen vision tower in `Gemma4ForConditionalGeneration` during text-only SFT to confirm it adds no unnecessary FSDP2 `AllGather_RING` (5.8%) or `ReduceScatter_bf16_RING` (3.6%) traffic or static VRAM overhead. Also see the [CPU profile](../cpu/README.md) for Gemma 4's 5.98 s `GemmaTokenizer` pickle stall and regex-free BPE cache opportunity.

### Nemotron 3.5 Lightning (rank 2 in headroom)

Nemotron's profile is highly concentrated, with a single kernel family and one collective hook covering more than half of non-GEMM GPU time.

1. Replace the pure-PyTorch FP32 Mamba-2 chunk scan in `halo/models/families/nemotron_h.py`. Nemotron runs 23 Mamba-2 layers under reentrant gradient checkpointing, executing 46 forward scans and 23 backward scans per step. `_grouped_chunk_scan` runs five FP32 `torch.einsum` calls and launches 35 unfused kernels per layer in `ncu`. In `nsys` at 4k, four SIMT FP32 SGEMM kernels (`cutlass_80_simt_sgemm` 2.6% and three `cutlass3x_sm100_simt_sgemm_f32` kernels at 1.7%, 1.7%, and 1.0%) take 7.0% of GPU time with 0% Tensor Core usage, alongside 45.22% in elementwise, copy, reduce, `masked_fill`, and `tensor_kernel_scan_outer_dim` kernels. A fused varlen Mamba-2 SSD chunk-scan Triton or CUDA kernel using Tensor Core BF16 or TF32 intra-chunk contractions targets 35% to 45% of total step time at both 4k and 16k. Model-specific to Nemotron-H and other Mamba-2 families.
2. Eliminate `_split_documents` and `_padded_stack` bucket padding inside `_document_chunk_scan` (`halo/models/families/nemotron_h.py`). On packed FineWeb-Edu rows, Halo currently splits every row into separate documents, pads and stacks them into length buckets, and loops `_grouped_chunk_scan` per bucket. Handling `seq_idx` state resets directly inside the fused varlen scan removes split/pad/scatter copies and padded compute waste. Model-specific to packed Mamba-2 training.
3. Fuse Mamba-2 `conv1d`, `silu`, and `in_proj` split when LoRA is off. Line 320 of `nemotron_h.py` pins `mamba2_split_conv1d_scan_combined = _no_fused_scan` to support LoRA and `seq_idx`, forcing eager `F.conv1d` plus `F.silu` plus tensor splits on 23 layers (69 passes/step under GC). A `seq_idx`-aware fused `causal_conv1d` plus SiLU path for full SFT removes those eager passes without breaking LoRA. Model-specific to Mamba-2.
4. Bucket the 1,152 unbucketed FP32 `all_reduce` calls in `halo/distributed/expert_parallel/moe_layer/grad_sync.py`. Because `nemotron-3.5-lightning-sft-ep8.yaml` sets `fp32_grad_reduce: true`, `router_grad_hook` fires a separate `ncclDevKernel_AllReduce_f32_RING` for every router and replicated `shared_experts` parameter across 23 MoE layers, making it the largest single kernel in `nsys` at 8.8% of GPU time. Coalescing those gradients into bucketed async `all_reduce` calls, or letting FSDP2 shard `shared_experts`, removes about 70 small ring reductions per step while preserving FP32 precision. Generalizes to every EP MoE family with replicated parameters or `fp32_grad_reduce: true`.
5. Fuse `relu2` (`F.relu(x).square()`) inside Nemotron's gateless MoE experts. `ncu` on `nemotron_moe_grouped_gemm_4k` shows five separate elementwise kernels (`clamp`, `pow`, `BinaryFunctor`, `AUnaryFunctor`) per MoE layer. Fusing `relu2` forward and backward into one Triton kernel or CUTLASS epilogue cuts four DRAM round-trips across all 23 MoE layers. Specific to `relu2` MoE families.
6. Fuse `NemotronHRMSNormGated` (`halo/model_loading/liger/family_specs.py`). Grouped gated RMSNorm stays eager because `fla`'s fused kernel does not reduce per group; a dedicated grouped Triton kernel removes multi-kernel norm overhead across 23 Mamba layers (69 passes/step under GC). Specific to grouped gated norms.
7. Apply budget-aware selective activation checkpointing on Nemotron's 218 GiB of unused VRAM. Nemotron peaks at 36.31 GiB at 4k and 49.78 GiB at 16k out of 267.7 GiB while `gradient_checkpointing: true` recomputes all 52 layers, doubling 23 Mamba scans and 23 MoE layers. Skipping recompute on high-cost, low-memory layers when memory headroom allows trades idle HBM for direct speedup while keeping loss and gradients bit-identical. Generalizes across all checkpointed models in Halo.
8. Optimize EP8 grouped GEMM utilization, DeepEP `2688 -> 2816` wire padding, and shared-expert overlap. The 16-expert grouped GEMMs run at 22.7% to 51.6% SM in `ncu`, DeepEP pads hidden width by 4.8% with an extra copy, and `shared_experts` runs sequentially with dispatch/combine. Overlapping shared-expert GEMMs with DeepEP and reducing the 11.20 GiB inactive-split fragmentation at 16k lifts both throughput and max batch size. Generalizes to all EP MoE models with shared experts.
9. Optimize FSDP2 FP32 gradient reduction (`ReduceScatter_f32_RING` 5.4% and `chunk_cat_cuda_kernel<float, BFloat16>` 1.0% in `nsys`) by overlapping FP32 casts and flat-buffer packing with backward. Generalizes to every FSDP2 model with `fp32_grad_reduce: true`.
10. Speed up the optimizer-step NVTX range (`27.86 ms/step`, 6.3% of 4k step; `_adam_bf16_sr_kernel` 2.0%) and audit `moe_balancing: bias_update` collective syncs. Generalizes across BF16 SFT and bias-balanced MoE models.

### Muse Glimmer 30B (rank 3 in headroom)

Muse Glimmer's dense GEMMs (94% to 96% SM) and FA4 attention (3.0% of compute) are already well tuned on B300, so speedups focus on removing eager PyTorch elementwise overhead, reclaiming HBM, and tuning FSDP2.

1. Enable selective `torch.compile` on `MuseGlimmerDecoderLayer` or fuse eager norms, RoPE, and SwiGLU in model code. Because `muse-glimmer-30b-sft-fsdp2.yaml` sets `use_liger_kernel: false` and `LigerFamilySpec` declares no roles, eager elementwise ops take 36.8% of TraceLens compute, or 377.8 ms/step at 4k: 194.7 ms in `aten::mul`, 97.6 ms in `aten::copy_`, 109.2 ms in norm and residual ops, and 13.6 ms in `silu`. Unlike EP MoE models where DeepEP blocks `torch.compile`, Muse Glimmer is dense FSDP2, so region-compiling `MuseGlimmerDecoderLayer` can fuse most of that 378 ms/step automatically without changing YAML flags. Generalizes to dense FSDP2 families.
2. Add chunked SFT cross-entropy reusing `MuseHeadTransform` (`halo/models/head_transform.py`). Halo already implements Muse Glimmer's 0.196 `output_multiplier` and `20 * tanh(x / 20)` softcap for chunked GRPO and distillation, yet SFT materializes the full 202,048-vocab logits tensor and fp32 cast. Reusing `MuseHeadTransform` in SFT reclaims 21.51 GiB at 16k and about 43 GiB at 32k, cuts about 9.1 ms of DRAM-bound head kernels at 4k, and raises max batch size. Generalizes to every `HeadTransform` model.
3. Fuse weightless Q/K RMSNorm, `qk_scale_factor` (3.87), and RoPE on the 39 sliding layers (and Q/K norm plus scale on the 13 full NoPE layers). In `ncu`, eager Q/K RMSNorm takes 173 us/layer against 392 us/layer for FA4 itself, or 44% of attention time, while `CatArrayBatchedCopy` for RoPE `torch.cat` takes 0.7% of `nsys` across 2,496 calls. Partly generalizes to Q/K-normed attention families.
4. Fuse residual-add with `1 + w` Gemma-2-style sandwich RMSNorms (208 norms per forward, 416 under GC). Combining residual addition, fp32 normalization, and `(1 + w)` scaling removes most of the 109.2 ms in `mean`/`pow`/`sum`/`div`/`add` and 97.6 ms in `copy_` casts. Generalizes to Gemma-style and `1 + w` sandwich-norm families.
5. Fuse the attention output sigmoid gate (`o_proj(attn_out * sigmoid(gate_proj(x)))`) across all 52 layers (104 forwards under GC), removing separate eager `sigmoid` and `mul` kernels. Model-specific to gated-attention decoders.
6. Apply selective activation checkpointing on Muse Glimmer's 136 to 177 GiB of spare HBM. Peak allocated memory is 90.33 GiB at 4k and 131.43 GiB at 16k out of 267.7 GiB while non-reentrant checkpointing recomputes all 52 layers of dense MLP GEMMs and FA4 attention. Checkpointing only enough layers to stay within budget trades unused HBM for direct step-time reduction while preserving exact training math. Generalizes to all checkpointed FSDP2 models.
7. Tune FSDP2 ZeRO-2 flat-buffer packing (`51.0 ms`, 5.0% of compute in `aten::_chunk_cat` and `split_with_sizes_copy`), `LAYERS_PER_UNIT` prefetch overlap (`91.6 ms` exposed out of `176.3 ms` total communication), and adaptive `reshard_after_forward` when large batches or 32k to 128k context push past the 48.00 GiB unsharded parameter footprint. Generalizes to all FSDP2 models.
8. Audit the frozen 1.92B vision tower and projector in text-only SFT to confirm they incur no unnecessary static VRAM, FSDP2 flat-buffer copies, or optimizer overhead, and optimize the optimizer-step NVTX range (`18.46 ms/step`, 1.5%). Also see the [CPU profile](../cpu/README.md) for Muse Glimmer's slow contraction regex (`6.21 s` per 2,000 rows single-threaded) and 4.33 s cold `load_s`.

## Recommended track choice

Choose `opt-gemma` for the highest total speedup ceiling across both CPU (`data-processing` and `tokenization`) and GPU (`sft-step-time`), plus strong cross-family reusability in chunked softcapped cross-entropy, DeepEP host-sync removal, `sdpa_flex_sliding` wide-head and FA4 routing, and EP memory reduction. Choose `opt-nemotron` if you prefer `sft-step-time` centered on one self-contained kernel rewrite, a varlen Tensor Core Mamba-2 SSD scan, paired with generalizable EP FP32 gradient bucketing and selective activation checkpointing. Choose `opt-meta` (`muse-glimmer-30b`) if you want a fast dense-FSDP2 prototype built on selective `torch.compile`, chunked `MuseHeadTransform` SFT loss, and selective activation checkpointing.
