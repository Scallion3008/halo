# CPU data processing and tokenization profile

Gemma 4 26B-A4B has the most CPU optimization headroom of the three profiled models, followed by Muse Glimmer 30B and Nemotron 3.5 Lightning. On one Modal 16-CPU gVisor container running the pinned 100,000-row FineWeb-Edu workload, Gemma 4 26B-A4B finished `data-processing` in 41.98 seconds at 58.1% CPU utilization and `tokenization` in 37.75 seconds at 57.8% CPU utilization. Nemotron 3.5 Lightning finished the same runs in 35.27 seconds at 67.4% utilization and 30.95 seconds at 72.0% utilization. Muse Glimmer 30B finished in 35.91 seconds at 63.3% utilization and 32.26 seconds at 66.6% utilization.

Gemma 4 26B-A4B consumes less total CPU time in `tokenization` than Nemotron, at 348.9 CPU-seconds against 356.3 CPU-seconds, yet takes 6.80 seconds longer in wall time. A 5.98-second single-threaded pickle stall inside `GemmaTokenizer` plus a 1.04-second per-worker unpickle leaves 15 of 16 cores idle during worker setup.

## Measurement setup

Every measurement ran once sequentially on the same Modal container with 16 pinned CPUs, 64 GiB RAM, `Linux-4.19.0-gvisor-x86_64`, and `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with checkout `cd5d8f79` overlaid at `/workspace`. Raw JSON results live under `profiling-results/cpu/` as `modal_cpu_profile.json` and one per-model file.

- Workload: `scripts/benchmarks/reference/compare.py measure` on each model's `*-data-processing-cpu16` and `*-tokenization-cpu16` row. All rows share `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` with `mode: text`, `pack_sequences: true`, `packing_strategy: bfd`, `max_length: 4096`, `tokenizer_backend: hf`, and 16 workers.
- Input sample: first 100,000 rows of `HuggingFaceFW/fineweb-edu` (`sample/10BT/000_00000.parquet`), totaling 287.3 MB, 479.9M characters, 4,799.3 characters per row, and 0 empty rows.
- Modal runs under gVisor, which adds syscall and filesystem overhead relative to bare-metal Linux. Absolute wall times are slower here than the native Linux single runs in `scripts/benchmarks/reference/rows.yaml` (27.5 s for Gemma 4, 23.3 s for Muse Glimmer, 20.7 s for Nemotron), while the ranking across models matches. Re-measure every optimization on bare-metal hardware with at least three repeats.

## Summary comparison

| Metric (16 pinned CPUs, one run) | Nemotron 3.5 Lightning | Gemma 4 26B-A4B | Muse Glimmer 30B |
|---|---:|---:|---:|
| `data-processing` wall time (s) | 35.27 | 41.98 | 35.91 |
| `data-processing` throughput (rows/s) | 2,835.4 | 2,382.0 | 2,785.0 |
| `data-processing` CPU time / utilization | 380.1 s (67.4%) | 390.1 s (58.1%) | 363.7 s (63.3%) |
| `tokenization` wall time (s) | 30.95 | 37.75 | 32.26 |
| `tokenization` load share `load_s` (s) | 2.48 | 3.94 | 4.33 |
| `tokenization` throughput (M tokens/s) | 3.38 | 2.74 | 3.13 |
| `tokenization` CPU time / utilization | 356.3 s (72.0%) | 348.9 s (57.8%) | 343.6 s (66.6%) |
| Output tokens (`tokenization` / packed) | 104.6M / 91.2M | 103.5M / 90.5M | 101.0M / 88.6M |
| Packed rows (`max_length: 4096`) | 22,345 | 22,159 | 21,713 |

### Data-processing stage breakdown

Stage durations come from `OperationClock` in `scripts/benchmarks/reference/preparation.py`.

| Stage (seconds, one run) | Nemotron 3.5 Lightning | Gemma 4 26B-A4B | Muse Glimmer 30B |
|---|---:|---:|---:|
| `load` (config, tokenizer, parquet, cache key) | 3.34 (9.5%) | 4.91 (11.7%) | 5.51 (15.3%) |
| `map operation (tokenizing train)` | 20.85 (59.1%) | 29.06 (69.2%) | 21.34 (59.4%) |
| `filter operation (filtering train)` | 6.93 (19.7%) | 5.95 (14.2%) | 6.48 (18.0%) |
| `packing the train split` | 3.58 (10.2%) | 1.56 (3.7%) | 1.99 (5.5%) |
| `write` (`save_to_disk` and `read_artifact`) | 0.52 (1.5%) | 0.47 (1.1%) | 0.55 (1.5%) |

### Tokenizer anatomy and micro-diagnostics

| Diagnostic (one run) | Nemotron 3.5 Lightning | Gemma 4 26B-A4B | Muse Glimmer 30B |
|---|---:|---:|---:|
| Tokenizer class | `TokenizersBackend` | `GemmaTokenizer` | `TokenizersBackend` |
| Model type / vocab / merges | BPE / 131,072 / 269,443 | BPE / 262,144 / 514,906 | BPE / 202,048 / 439,802 |
| `tokenizer.json` size (MB) | 17.08 | 32.17 | 28.13 |
| Cold `AutoTokenizer.from_pretrained` (s) | 1.09 | 1.92 | 1.72 |
| `ForkingPickler.dumps` time / size | 0.149 s / 7.45 MB | 5.983 s / 26.75 MB | 0.350 s / 12.65 MB |
| `ForkingPickler.loads` per worker (s) | 0.448 | 1.044 | 1.010 |
| Pre-tokenizer | Unicode regex (`fancy-regex`) + ByteLevel | `Replace(" " -> "▁")` then `Split(" ")` | Unicode regex (contractions) + ByteLevel |
| Single-thread 2,000 rows: `process_row` (s) | 5.55 | 4.95 | 6.21 |
| Single-thread 2,000 rows: `encode_batch` (s) | 4.23 | 4.44 | 4.58 |
| 16-thread `encode_batch` + Python loop, 100k rows (s) | 35.98 (2.91M tok/s) | 22.82 (4.54M tok/s) | 29.57 (3.41M tok/s) |
| Build Arrow `input_ids` (`int32`), 100k rows (s) | 3.57 | 3.44 | 3.59 |
| Build Arrow `attention_mask` (`int8`), 100k rows (s) | 6.02 | 4.36 | 5.13 |
| Single-CPU `_pack_bfd`, 10,000 rows (s) | 0.222 | 0.229 | 0.233 |

## Shared pipeline bottlenecks

These bottlenecks affect all three models because every CPU row runs the same pipeline (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/text_rows.py`, and `halo/data/pipeline/coordinated_map.py`).

### Redundant filter pass

`tokenize_dataset` calls `_drop_rejected_rows` via `coordinated_filter`, which runs a second 16-worker pass over the tokenized Arrow table. On FineWeb-Edu all 100,000 rows are non-empty, so this pass drops zero rows while taking 5.95 to 6.93 seconds. That represents 14% to 20% of `data-processing` and about 16% to 22% of `tokenization`. Filtering empty strings before tokenization, or inside a batched tokenize map using Arrow vector operations, eliminates this pass and its extra disk write.

### Row-by-row Python calls and discarded `attention_mask`

`build_text_row_processor` maps one row at a time (`batched=False`), invoking `PreTrainedTokenizerBase.__call__` 100,000 times and building `"attention_mask": [1] * len(ids)` for more than 100 million tokens. In single-process micro-benchmarks on 2,000 rows, Halo's `process_row` ran 11% to 36% slower than direct `backend_tokenizer.encode_batch`. Building the `attention_mask` Arrow array alone took 4.36 to 6.02 CPU-seconds for 100,000 rows and doubled Arrow serialization volume, yet `coordinated_pack` immediately drops `attention_mask` and `tokenization` digests `input_ids` alone.

### Multiple full-corpus disk passes and pack worker overhead

A `data-processing` bake reads and writes the full corpus several times on disk. `load_dataset("parquet")` converts the parquet file into an Arrow cache, `coordinated_map` writes tokenized Arrow shards, `coordinated_filter` writes filtered shards, `coordinated_pack` writes packed shards, and `save_to_disk` writes the final output. Direct `pyarrow.parquet.read_table` read the 287 MB sample in 1.04 seconds against 2.48 to 4.33 seconds for `load_s`.

For packing, single-CPU `_pack_bfd` packed 10,000 rows in 0.222 to 0.233 seconds. Extrapolated to 100,000 rows, that is about 2.25 CPU-seconds, or 0.14 seconds across 16 cores. `coordinated_pack` took 1.56 to 3.58 seconds wall time because of worker spawning, Arrow slicing, and shard concatenation. In `cProfile` on 10,000 rows, about half of `_pack_bfd`'s time went to Python `SegmentTree.add`, `remove`, and `search` calls, and 35% to `pyarrow.compute` slice and `take` calls. Fusing batched tokenization, empty-row filtering, and 1,000-row BFD packing per worker avoids intermediate Arrow writes and worker pool restarts while preserving exact TRL BFD output.

## Why Gemma 4 26B-A4B has the most headroom

On top of the shared pipeline savings, Gemma 4 26B-A4B has three tokenizer-specific opportunities that neither Nemotron nor Muse Glimmer matches.

1. Eliminate the 6-second tokenizer pickle stall. `_PickledOnceCallable.__reduce__` calls `ForkingPickler.dumps` on the captured tokenizer in the main process before dispatching map tasks. For `GemmaTokenizer`, `dumps` took 5.983 seconds for a 26.75 MB payload and each of the 16 workers spent 1.044 seconds in `loads`, compared with 0.149 seconds for Nemotron and 0.350 seconds for Muse Glimmer. Passing the tokenizer path so workers initialize directly, or running Rust multi-threaded tokenization in one process without pickling the tokenizer across workers, recovers 6 to 7 seconds on Gemma 4 immediately.
2. Exploit Gemma 4's regex-free BPE structure. Nemotron and Muse Glimmer run complex Unicode regular expressions with negative lookaheads (`fancy-regex`) before BPE, which dominated their 16-thread single-process Rayon check at 35.98 s and 29.57 s against 22.82 s for Gemma 4. Gemma 4 uses no regex pre-tokenizer: its normalizer replaces ASCII `" "` with `"▁"`, and its pre-tokenizer then splits on `" "`, which never matches after normalization. Because nothing splits the normalized text, each 4,800-character document enters Rust BPE as one unique sequence and misses `tokenizers`' internal word-level BPE cache. Inspecting the 514,906 merges for characters or `"▁"` boundaries that never appear inside a merged token allows provably exact pre-splitting into short chunks. That restores word-level cache hits and enables faster parallel BPE encoding with bit-identical token IDs.
3. Cut cold load time on the 32 MB `tokenizer.json`. Cold `AutoTokenizer.from_pretrained` took 1.92 seconds on Gemma 4 with 262,144 vocabulary entries against 1.09 seconds on Nemotron. Skipping redundant `AutoConfig` or Python dictionary materialization during text-mode tokenization cuts more wall time on Gemma 4 than on the smaller tokenizers.

Muse Glimmer 30B ranks second in headroom because of its heavy regex pre-tokenizer (6.21 s per 2,000 rows single-threaded) and highest `load_s` at 4.33 s. A faster DFA pre-tokenizer plus the shared pipeline fixes would yield strong gains there. Nemotron 3.5 Lightning starts closest to saturation on CPU at 72.0% utilization, 0.15 s pickle, and 2.48 s load, leaving less tokenizer-specific slack.

## Recommended optimization order

If you stay on `opt-gemma` for `data-processing` or `tokenization`, attack these four items in order and verify `content_sha256` after each step:

1. Bypass tokenizer pickling and switch text tokenization to batched encoding. Keep tokenization in one process using Rayon or initialize workers directly from `model_name_or_path` without `ForkingPickler.dumps(tokenizer)`, and call `backend_tokenizer.encode_batch` on Arrow string chunks instead of row-by-row `tokenizer(text)`.
2. Drop `attention_mask` creation on packed text paths and remove the separate `filter` pass. Filter empty strings before encoding and build `pa.ListArray` directly from flat `int32` buffers instead of constructing per-row Python `[1] * len(ids)` lists.
3. Read local parquet directly via PyArrow and fuse BFD packing into the batched pipeline for `data-processing`. Pack each 1,000-row batch in memory with a vectorized or compiled BFD kernel matching TRL's `on_seq_length_overflow="truncate"` tie-breaking, then write the final Arrow output once.
4. Build a provably exact fast BPE path for Gemma 4's `"▁"`-normalized text. Check which boundaries cannot cross any merge in Gemma 4's 514,906-merge table, split at those boundaries to restore word-cache hits or run a flat-array BPE encoder, and verify bit-identical `content_sha256` across all 100,000 rows.

Keep the reference benchmark constraints from `scripts/benchmarks/reference/preparation.py` in mind as you implement. Every launch starts cold with an empty `HF_DATASETS_CACHE`, `HOME`, and `TMPDIR`, stays within `1.05 * 16 * seconds + 1.0` CPU-seconds on the 16 pinned CPUs, and emits bit-identical `input_ids` and `seq_lengths` digests.
