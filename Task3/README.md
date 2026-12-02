# Task 3 — Draft-model distillation and exact speculative decoding

Implementation for ATML PA4 Task 3. Designed for a CUDA RunPod PyTorch template (Python 3.10–3.12, existing CUDA-enabled PyTorch >= 2.4). It uses the original Qwen2.5-1.5B-Instruct target, Qwen2.5-0.5B-Instruct draft, and four independently trained LoRA adapters.

## Layout

Place `Task3` beside the existing dataset repository:

```text
parent/
├── atml-pa4-datasets/
└── Task3/
    ├── run.py
    ├── config.yaml
    └── ...
```

## Setup and execution

From the parent directory:

```bash
unzip Task3.zip
cd Task3
pip install -r requirements.txt

python prepare_data.py
python run.py validate
python run.py benchmark --label original
python run.py train
python run.py banks
python run.py evaluate
python run.py benchmark --label trained
python run.py analysis
python check_progress.py
```

Run stages sequentially. To stop automatically on errors, use `&&` between stage commands. If updating an existing installation, use `unzip -o Task3.zip` from the parent directory; this replaces code, not existing output files. Do not repeat completed training or benchmarks. The checker uses saved files and expected counts and does not load models or require GPU access.

`prepare_data.py` runs the course's public-data and supplied-prefix-bank setup. It incorporates the compatibility workaround needed by Transformers 4.57.1: remove the unsupported `generator` keyword from `GenerationMixin.generate` and seed PyTorch with that generator's initial seed. It leaves the course script untouched. If the locked prefix file already exists, it skips prefix generation. Use `python prepare_data.py --public` or `python prepare_data.py --prefix-banks` to run only one preparation stage. The latter uses a CUDA GPU and can take several minutes with no progress bar.

Alternatively, after data preparation, `python run.py all` runs the entire experimental pipeline. Use `--label off_policy_6304`, `off_policy_6305`, `on_policy_6304`, or `on_policy_6305` with training, bank generation, evaluation or benchmarking to run only that condition. `--label trained` selects all four trained students. Complete all banks before evaluation. Analysis expects all five main conditions and the unmerged adapter diagnostic.

Transformers (4.57.1) and huggingface_hub (0.36.2) match the assignment. NumPy 2.1.3 is compatible with the RunPod PyArrow build reported by the user. PyTorch is intentionally omitted to preserve the template's CUDA build. The full official course lock was not supplied; the remaining direct dependencies are pinned.

## Data

`config.yaml` uses the exact course repository paths observed on RunPod:

- `data/public_manifests/gsm8k_train_ids.jsonl`
- `data/public_manifests/gsm8k_test_ids.jsonl`
- `data/short_form/short_train.jsonl`
- `data/short_form/short_test.jsonl`
- `data/prefix_banks/prefix_banks_locked.jsonl.gz`

The GSM8K manifests contain ordered `row_index` values and are resolved against the corresponding official GSM8K main split, preserving the fixed selection. The compressed prefix bank contains all three policies in a single file. Records use `bank`, `domain`, `position`, `prompt`, `prompt_id`, `response_prefix_token_ids`, `source_generation_seed` and `source_length`. The loader maps each record to its test prompt by normalized text rather than assuming that course prompt IDs equal dataset row indices. Bank positions are one-based next-token positions: position 2 contains one response token. Own-policy generation and KL scoring use the same convention, including the empty response prefix at position 1.

The fixed count checks ensure 500/300 training prompts and 60/30/30 held-out test prompts. The common bank schema now comes directly from the supplied course-file example. No random replacement data or fabricated prefix banks are used.

## Implementation details

- Temperature 1, top-p 1, full-vocabulary stochastic sampling, model EOS IDs, common chat template. No sampling filters or task-specific generation prompts are introduced.
- FP16 frozen backbones; FP32 LoRA parameters/AdamW state, autocast and dynamic gradient scaling. Forward KL is summed across full-vocabulary response-prefix distributions and normalized by the exact update token count. Responses are split at update boundaries, and excess category tokens are discarded at the quota. The optimizer receives 40,000 supervised tokens (30,000 math and 10,000 short-form) in 157 attempted updates, including the final 64-token update. Overflowed updates are recorded.
- Exact stochastic speculative decoding uses DynamicCache and explicit absolute cache positions. A rejected token is replaced by a draw from the positive residual; an all-accepted block receives a target bonus token unless EOS or the cap prevents it. Cache rollback discards rejected proposals. The most recent committed token is deferred into the next target verification, so one target forward verifies each round. Its steady-state input block can be gamma+1 tokens; isolated measurements record both gamma and gamma+1, and analysis reports both idealized projections. The draft similarly catches up with missing committed tokens before proposing again.
- Batch size 1 avoids padded decoding; optional masks remove padding before the cache loop. Validation uses absolute logit tolerance 0.25 and relative tolerance 0.03 for measured FP16 variation, and checks equivalence against masked model forwarding and real-cache rollback, EOS, truncation, one-token rounds, full acceptance and bonus paths. The Markov test uses 100,000 length-three sequences with multi-proposal verification and the same acceptance/residual routines as the real sampler.
- Prefix metrics are per saved prefix; summaries weight each scored prefix equally. Own-policy banks are generated and frozen separately for all four trained students. Every draft evaluates the exact same banks. The target/speculative comparison uses matched prompt/position IDs where available, not identical token trajectories.
- Benchmark times use CUDA synchronization and count prefill separately (the last prompt token is deferred into the first decode/verification). Warmup is excluded. Pair target-only and speculative runs using the same prompt and repetition seed, and alternate run order. Report wall-clock latency, throughput, actual forward counts, timing components, accepted/examined and accepted/proposed, and output IDs. Peak GPU allocation for paired measurements includes both resident models; incremental peak memory is also saved. Isolated timings use warmed fixed context lengths with five repetitions.
- Standalone answer accuracy has two repetitions and separate response caps (512 math, 32 short). GSM8K extracts the final marked answer, boxed answer or last numeric value and normalizes decimals; unextractable and truncated outputs are flagged independently. Short-form answers use exact stripped matching (structural equality for JSON references). Format compliance uses supplied regex or numeric/date patterns; for unrecognized formats it conservatively falls back to exact matching. If the course data defines other explicit format rules, encode those rules in `evaluation.py` before running the tests.
- Full merged checkpoints are **not** written to disk. Four small final LoRA adapters preserve the four trained states. Each is merged into a fresh FP16 backbone in memory, measured on a fixed probe set, then released. This intentionally obeys the storage constraint instead of storing one full merged checkpoint per condition. Hugging Face caches the two original pretrained backbones. No intermediate optimizer/model checkpoints are saved.

## Saved artifacts

| Folder | Contents |
|---|---|
| outputs/checkpoints | Four small final LoRA adapter directories; no duplicate merged weights |
| outputs/rollouts | Teacher frozen training pools, per-presentation source IDs, actual rollout and scored response tokens, seeds, quotas, termination, own-student held-out rollouts |
| outputs/prefix_banks | Frozen supplied bank selections and four trained-student banks |
| outputs/results | Environment, selected prompts, Markov joint frequencies, cache validation, training totals, merge errors, answers, per-prefix metrics, paired per-prompt and per-round benchmarks, isolated costs, warmup |
| outputs/logs | Token-indexed optimizer updates, losses, overflow status, gradient clipping, learning rate, timing, memory |
| outputs/figures | Loss curves, expected acceptance, workload acceptance, projected vs measured speedup |

`analysis.py` generates CSV summaries, aligned prefix-level disagreements, seed dispersion, paired prompt-bootstrap confidence intervals, expected vs empirical acceptance, distributional consistency, workload/length breakdowns, standalone accuracy, matched continuations, and deployment break-even versus target-only and the original draft. A missing break-even value means there is no positive saving or no feasible acceptance threshold. Compare per-request latency savings with equal EOS/cap settings; separate the fixed-length diagnostic.

The validation command records model revision hashes, GPU, CUDA, PyTorch, Transformers, precision, attention backend and config. For a subsequent reproduction, set teacher/student revisions to the recorded commit hashes. Preserve outputs/results, outputs/logs and the config when reporting experiments.

## Attribution

- Algorithm: Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding* (ICML 2023), https://arxiv.org/abs/2211.17192.
- Distillation: Zhou et al., *DistillSpec: Improving Speculative Decoding via Knowledge Distillation* (2024), https://arxiv.org/abs/2310.08461; Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (2024), https://arxiv.org/abs/2306.13649.
- LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2022), https://arxiv.org/abs/2106.09685.
- Library APIs: Hugging Face Transformers DynamicCache and Qwen2 model APIs, https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation and https://huggingface.co/docs/transformers/v4.57.1/en/internal/generation_utils; PEFT LoRA, PyTorch, datasets, SciPy, NumPy, tqdm, matplotlib.
- Code generated with ChatGPT coding assistance based on the supplied PA4 specification and library APIs; no external sampler implementation copied. Verify, understand and adapt all code before submitting. The code does not write the assignment report.

## Validation status

The user reported successful Markov and real-cache validation, original-draft benchmarks, all four training runs, and generation of the course supplied prefix file on RunPod after applying the fixes consolidated here. Python syntax, synthetic bank ingestion and analysis smoke checks were performed locally; the complete revised pipeline was not run end-to-end on a GPU during preparation. Run `python run.py validate` before timing/training and `python check_progress.py` at the end. Outputs in the ZIP are empty; no fabricated experimental results are included.
