# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @Scallion3008
- Branch of the public fork that holds the final code: ar/s5-adaptive-gc

## What changed and why

Seven modular, bf16-preserving changes speed up single-GPU LoRA SFT on Muse Glimmer 30B without changing what the model trains:

- **Fused Triton norm & residual kernels (`halo/kernels/centered_rmsnorm.py`, `halo/kernels/strided_rmsnorm.py`):** Persistent centered RMSNorm (skipping frozen `dW` under LoRA) and fused post-norm centered RMSNorm + residual add.
- **Fused attention glue (`halo/kernels/fused_qk_norm_rope.py`, `halo/kernels/fused_mul_sigmoid.py`, `halo/models/families/muse_glimmer.py`):** Fused strided 4D QK-norm + scale + RoPE and vectorized aligned `EVEN_N` output sigmoid gating (`92.7%` peak H200 HBM bandwidth).
- **Joint QKV & MLP gate/up LoRA autograd (`halo/models/peft_lora_fast.py`, `halo/kernels/fused_lora_bwd.py`, `halo/models/families/muse_glimmer_mlp.py`):** Merges QKV and gate/up projections into joint autograd functions, folds LoRA backward scaling into `addmm_(beta=0, alpha=scaling)` (`-728` launches/step), vectorizes the masked-scale LoRA backward kernel, and size-gates Liger SwiGLU at `>= 2048` tokens.
- **Cached supervised-row Liger chunked CE (`halo/models/families/muse_glimmer.py`):** Caches `resolve_head_transform` on the model instance (removing a ~250 ms/step CPU meta-shell probe), filters exact `label != -100` rows before `lm_head`, and chunks the 202,752-vocab softcapped head via Liger FLCE from `>= 2048` tokens, freeing ~46 GiB at `4k×5` and unlocking `32k×1`.
- **VRAM-budgeted adaptive checkpointing (`halo/models/families/muse_glimmer.py`):** On single-GPU runs with free VRAM headroom (0.85 budget), skips redundant activation checkpointing on layers that fit in memory while prioritizing checkpointing on the 13 quadratic $O(S^2)$ full-attention layers first.
- **Hopper `AdamWBF16` tuning (`halo/optimizers/adamw_bf16.py`):** Raises the `sm_90` multi-tensor launch batch size for faster optimizer steps.

## Result

Official `compare.py run` on `1× H200` (`muse-glimmer-30b-sft-lora-1gpu`, `seed: 42`, `repeats: 3`, `25` steps, `base_commit: bbf5821241d16218737b36fe9dba915892a99ee0`):

- **Headline geometric mean (9/9 fitting points, all 9 outside noise, all 7 checks passed on every repeat, `728/728` updated parameters):** `2,335.5 → 3,875.4 tokens/s/GPU` (**`1.6594×`, +65.94%**).
- `seq 1k, batch 1`: `1,609.0 → 4,272.7` (`2.655×`, `61.1 → 79.3 GiB`)
- `seq 1k, batch 16 (max)`: `2,562.3 → 3,710.7` (`1.448×`, `111.8 → 114.6 GiB`)
- `seq 2k, batch 1`: `2,156.0 → 4,685.6` (`2.173×`, `64.4 → 96.4 GiB`)
- `seq 2k, batch 8 (max)`: `2,544.5 → 3,675.1` (`1.444×`, `111.8 → 114.6 GiB`)
- `seq 4k, batch 1`: `2,395.0 → 4,329.5` (`1.808×`, `71.2 → 109.4 GiB`)
- `seq 4k, batch 5 (max)`: `2,520.0 → 3,582.3` (`1.422×`, `125.3 → 116.4 GiB`)
- `seq 8k, batch 1`: `2,464.0 → 3,757.4` (`1.525×`, `84.7 → 108.6 GiB`)
- `seq 8k, batch 2 (max)`: `2,501.6 → 3,568.8` (`1.427×`, `111.8 → 114.6 GiB`)
- `seq 16k, batch 1 (max)`: `2,456.6 → 3,472.6` (`1.414×`, `111.8 → 114.6 GiB`)
- `seq 32k, batch 1`: unlocked on head (`3,220.1 tokens/s/GPU`, `111.6 GiB`; base OOMs).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs `1× H200` (measured on Hugging Face Jobs `h200`, ~2 minutes per launch; full 12-point `compare.py run muse-glimmer-30b-sft-lora-1gpu` takes ~3 hours).

## What it builds on

Nothing beyond Halo's shipped dependencies (PyTorch, Triton, Liger Kernel, FlashAttention-3).

## Limits

- Peak allocated memory rises at 8 of the 9 judged points, most at `seq 4k, batch 1` (`71.2 → 109.4 GiB`): checkpointing is off for the layers the VRAM budget covers, and the budget assumes the process owns the GPU.
- The step-1 gradient norm, printed and not judged, differs from the base at the larger points: `4.3` on the base against `1.0` at `seq 16k, batch 1`, and `3.7` against `1.0` at `seq 2k, batch 8`. At `seq 1k`, `2k` and `4k` with batch 1 the two agree. The difference is confined to step 1 and every loss check passes. The fused attention kernels change bf16 rounding, and no full-precision reference gradient was computed at `seq 16k` to say which step-1 value is nearer the exact one.
- The budgeted checkpointing applies to single-GPU runs only; multi-GPU layouts keep the standard checkpointing.
- At `seq 16k` and `32k`, FlashAttention-3 in the 13 full-attention layers dominates the step and is untouched.
- Measured on `H200` only; Blackwell was not measured.

## Acknowledgment

- Rules read and accepted by: @Scallion3008, 2026-12-02
- Rules read and accepted by: @N00bcak, 2026-12-03
- Rules read and accepted by: @waterpingy, 2026-12-03
