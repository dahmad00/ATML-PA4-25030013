# Task 2 — Efficient Attention and Context Memory

Python/PyTorch implementation of PA4 Task 2, Parts A–C. Run from a RunPod PyTorch image with a working CUDA PyTorch installation. The directory is **Task2**, alongside **atml-pa4-datasets**, **Task1**, and **Task3**.

## Setup

From the common parent directory (where those four folders reside):

```bash
cd Task2
python -m pip install -r requirements.txt
cd ../atml-pa4-datasets
# Install any additional dataset-repository dependencies according to its README.
# If the repo includes requirements.txt:
if [ -f requirements.txt ]; then python -m pip install -r requirements.txt; fi
python scripts/setup_data.py --public
cd ../Task2
# Reapply required Transformers and Hub versions if the dataset setup changed them.
python -m pip install -r requirements.txt
python run.py data
```

The assignment's prefix-bank preparation (`python scripts/setup_data.py --prefix-banks` from the dataset repository on a CUDA GPU) is for Task 3, not necessary for Task 2.

PyTorch is intentionally omitted from requirements.txt: use the RunPod image's CUDA-matched build. The exact course environment lock is not included in the supplied PDF; the other direct dependencies are pinned to compatible versions and the required Transformers 4.57.1/Hub 0.36.2 versions are fixed. Follow the course lock for other packages if it is available. No flash-attn, bitsandbytes, pandas, seaborn, or PEFT is needed.

## Dataset interface

The course repository was not supplied with this coding request, so its exact Python signatures, split seeds, filename and JSONL field names could not be verified. The code uses the existing **staff generator and frozen JSONL**, not substitute datasets. Run `python run.py data` first. It prints matching paths, generator signatures and candidate JSONL keys. Check the staff README/manifests and set these keys in config.yaml when auto-discovery is insufficient:

- `data.mqar_generator`: relative path to the supplied generator Python file; `data.mqar_callable`: its function name. The adapter supports common batch and single-example signatures including K, sequence length, regime, split, seed/RNG and example index. If the staff function has a different signature, adapt only `MQARData.batch` and `normalize_mqar` in data.py. For batch functions, the initial fixed evaluation call uses the supplied split seed, and later batches use deterministic SeedSequence-derived seeds. For per-example functions, the adapter derives a seed from split seed, K, regime and example index. If the repository specifies a different exact seed/index schedule, honor that schedule in the adapter.
- `data.split_seeds`: use the staff-provided values, e.g. YAML mapping `{train: <staff train seed>, dev: <staff dev seed>, test: <staff test seed>}`. The adapter recognizes module constants SPLIT_SEEDS/SEEDS or TRAIN_SEED/DEV_SEED/TEST_SEED, and permits split-based generators. Do not invent new held-out seeds. If the staff generator expects a split name like "validation" or "final_test", adapt the split argument.
- MQAR normalizer accepts per-example dicts with token IDs, query positions and answers (128–191), or a length-256 label array with ignored filler positions; also supports common tuple/batch forms. It derives a missing source position from the matching key in the initial key/value pairs, not from query distance assumptions. Sampled invariant checks are required before training; every returned example validates distinct keys/values, supervision and legal distances. The fixed eval selections are written as compressed NPZ files, preserving tokens, positions, answers and distances. If staff metadata defines the source as the value rather than the key, normalize it consistently with the staff distance convention before use.
- `data.retrieval`: relative path to the final 180-prompt retrieval JSONL. Use `data.retrieval_fields` to map field names for prompt, final question, answer, gold spans, ID and factorial factors. By default, char offsets are relative to the untemplated user message; set evidence_unit to token for spans already in rendered chat-token coordinates. When the staff data has separate context and question, set prompt_template to the exact staff template (default: context + two newlines + question). Existing messages (including system messages) are preserved. If annotations are in a separate file, join them by staff case ID in retrieval_rows; never derive gold evidence from the target code. The code checks the 18 cells of 10 prompts and maps the supplied annotations through tokenizer offsets.

## Running the experiments

```bash
# A: exact attention validation + ten-repeat forward/backward benchmarks
python run.py a

# B: all 42 runs, including controlled intervention, then kernel resource sweep
python run.py b
python run.py b-bench

# C: Qwen full-cache validation, 180 x 6 paired retrieval experiments
python run.py c

# C: synchronized packed encode/unpack and decode-step measurements
python run.py c-bench

# Analysis and plots from stored results (can also run between parts)
python run.py analysis
```

Or `python run.py all` for the whole pipeline. To run B in smaller batches, in this order:

```bash
python run.py b --architectures dense
python run.py b --architectures window
python run.py b --architectures linear
python run.py b --architectures dilated
python run.py b --architectures intervention
```

Use `python run.py validate` for the numerical and cache tests without a full benchmark/training run. The CPU workspace used for code creation did not contain PyTorch, Transformers, CUDA or the dataset repository, so the CUDA execution and staff adapter have not been run end to end. Syntax and offline result-analysis checks are separate from measuring real GPU outcomes.

## Experimental design

**A.** Dense explicit FP32 score/softmax/value computation with inputs/outputs in the chosen dtype; tiled online softmax accumulates m/l/o in FP32. Both are mixed-precision references for FP16 I/O, not fused half-precision CUDA kernels. SDPA uses its actual dtype/backend; profiler names record actual dispatch. Dense FP32 comparisons at lengths <=2048 (configurable) use the same rounded inputs and upstream gradient as the tested dtype. Every causal row has at least one valid position, so all-masked rows do not occur; future perturbations and extreme finite scores are tested. Tiled autograd retains tile intermediates in backward. Timings in ms include synchronization, three warmups, ten repetitions; allocated and reserved bytes are distinct, as are baseline/incremental allocations. An out-of-memory or unsupported condition is recorded.

**B.** Identical two-layer pre-norm 128-width Transformers, four heads, 4x MLP, learned token embeddings, fixed sinusoidal positions, 64 possible output values, same-position supervision only. Dense uses SDPA; sliding/dilated use dense boolean masks, not optimized sparse kernels. Two local plus two dilation-4 heads in every block. Linear ELU+1 uses chunk-32 diagonal causal weights plus FP32 running matrix/vector summaries, avoiding a length-by-feature-by-feature prefix tensor; the persistent theoretical state is per sequence. The theoretical receptive field for a two-layer W64 network is 126 positions. FP32 training, AdamW, 4500 updates, batch 32, peak LR 0.0008, warmup 200, linear decay to 15%, clip 1.0, seeds 6304–6306. Evaluation includes all test K/near/far/mixed cells and dense test-only window masking. All training curves, checkpoint-update dev results, per-query predictions, NLL and exact distances are saved. The inference sweep isolates operator execution on identical random Q/K/V, without model/MLP overhead.

**Intervention.** K16 linear baseline, curriculum only: pick near or far as the first 1500-update regime by highest mean final development accuracy across baseline seeds, then mixed for 3000 updates. This is an easier-first associative-binding hypothesis, recorded before intervention training/test evaluation. No additional parameters/state or change in inference computation. Selection is on the dev stream only. An inconclusive or negative result is valid.

**Checkpoint storage.** At every scheduled checkpoint, evaluate then overwrite `outputs/checkpoints/latest.pt` with current model and optimizer state. After final test scoring, write a completed-run marker. Completed runs are skipped; re-running an interrupted current run resumes from its latest scheduled checkpoint. Only **one** training checkpoint exists, so older models cannot be reloaded; their per-query outputs, losses, measurements and seed metadata remain available. This intentionally differs from the assignment's request to preserve every final checkpoint (the user prioritizes storage). To repeat with a changed config, use a fresh outputs directory or archive/delete results yourself; do not mix results. Do not commit raw checkpoints or HF model cache.

**C.** Qwen2.5-1.5B-Instruct FP16 with Transformers SDPA; initial model revision is resolved then pinned in outputs/logs/qwen.json and reused. The prompt is split at the final question; the pre-question context is prefilled in full, and the fixed suffix stays uncompressed during its forward call. Physical cache coordinates are kept separate from original absolute RoPE positions. Eviction policies use a shared sorted selection across all heads/layers (8 sinks, 64 recent). Question scores are layer/head/question-position mean FP32 attention from rotary-transformed query projections to prefill cache keys, masked causally against the entire context plus observation suffix. No gold information used. Hybrid uses exact byte-constrained largest legal FP16 selection and INT2 channel-K/token-V groups for the remainder. Low entries are stored after the sorted explicit FP16 selection; past-token order does not change attention to already rotary-positioned keys, and the query suffix/decode append in chronological order after all cached past entries. The INT4 methods use matched residual convention, and all low-bit methods flush appended tokens into complete 64-token groups.

Quantization uses group size 64, FP16 offset equal to the group minimum, FP16 scale equal to (max-min)/(2^bits-1) rounded to half (clamped away from zero), nearest-integer rounding and unsigned clipping; no separate integer zero point. INT4 packs two nibbles per byte and INT2 four two-bit integers per byte. Byte counts are actual tensor payload sizes including scales, offsets, padding, residual and shared int32 indices for eviction/hybrid; fixed layout headers/shapes are configuration-derived and Python objects/allocator overhead are not serialized cache payload. No quantized attention kernel: unpack and dequantize into FP16 for ordinary SDPA. Quantized payloads stay packed between calls; persistent explicit retained indices and metadata are counted; diagnostic masks are saved separately. Peak allocated GPU bytes include the model and active execution temporaries, not just packed bytes. Initial prefill, importance pass, packing, question and generation costs are separate. Independent packed encode/decode and matched-shape decode-step benchmarks use synthetic Qwen-shaped FP16 caches for batch 1, 8 and contexts 2048, 4096. The fixed answer extractor matches the first standalone five-digit sequence; teacher forcing scores the gold code's tokenization after the unchanged chat suffix, and logit KL is computed from the full-cache reference on aligned gold prefixes. Report both unconditional and full-reference-correct conditional accuracy. Shared suffix/generated-token FP16 byte equivalents and actual live packed-cache bytes are saved separately (groups may flush into compression). At generation termination, the final selected token has not been fed back through the model and is not part of the live cache.

## Results

- `outputs/checkpoints/latest.pt`: sole rolling checkpoint.
- `outputs/results/`: validation, exact-operator timing/backend status, B validation and test accuracy, distance counts and fixed selection NPZs, C per-prompt metrics and packing benchmarks, summary CSV/JSON, paired prompt-bootstrap intervals, aligned generations.
- `outputs/predictions/`: per-query MQAR predictions with correct values and positions; raw retrieval generations and token IDs.
- `outputs/cache_stats/`: per-case evidence spans, importance scores, retention/FP16 selections and encoded prompt IDs for the full reference.
- `outputs/logs/`: training step losses, LR, gradient norm, timings, model revision, environment and configuration.
- `outputs/figures/`: latency and memory curves, training/development curves, load-distance heatmaps, cache quality/storage and timing plots.

The primary C bootstrap uses 2,000 paired resamples; per-cell diagnostics are descriptive. Failed conditions are preserved, and incomplete paired sample counts are explicitly reported. Figures and aggregated CSVs are derived from saved per-query/per-prompt results, not invented results.

## Attribution

Original code written with ChatGPT coding assistance for this assignment; no copied external implementation. Methods are based on the Task 2 specification and required readings: Dao et al. (FlashAttention, 2022), Beltagy et al. (Longformer, 2020), Katharopoulos et al. (Transformers are RNNs, 2020), Arora et al. (Zoology, 2024), Li et al. (SnapKV, 2024), Liu et al. (KIVI, 2024). Use the course-provided MQAR and retrieval datasets as supplied. Hugging Face Qwen2.5 and version-specific cache APIs from https://huggingface.co/docs/transformers/v4.57.1/cache_explanation and https://huggingface.co/docs/transformers/v4.57.1/internal/generation_utils; PyTorch SDPA calls use the built-in API. The simplified importance policy and layouts are inspired by SnapKV/KIVI, not full reproductions of their specialized engines. Cite the actual course datasets and versions and write your own experimental interpretation and report.
