import json
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
c = yaml.safe_load((ROOT / "config.yaml").read_text())
O = ROOT / c["output"]
seeds = c["seeds"]
hp = c["sampling"]
quotas = c["training"]["quotas"]
trained = [f"{m}_{s}" for m in c["methods"] for s in seeds]
labels = ["original"] + trained
status = []


def rows(path):
    try:
        with (O / path).open() as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return []


def read(path):
    try:
        return json.loads((O / path).read_text())
    except (OSError, ValueError):
        return {}


def exists(path):
    p = O / path
    return p.is_file() and p.stat().st_size > 0


def check(name, condition, detail=""):
    status.append(bool(condition))
    print(f"{'[DONE]' if condition else '[PENDING]':10} {name:43} {detail}")


def main():
    tests = rows("results/test_prompts.jsonl")
    test_ids = {r["id"] for r in tests}
    ntest = 120
    reps = hp["repetitions"]
    total = sum(quotas.values())
    updates = (total+c["training"]["update_tokens"]-1)//c["training"]["update_tokens"]

    print("\n=== DATA AND VALIDATION ===")
    root = ROOT / c["data"]["root"]
    check("Course manifests and supplied bank", all((root / c["data"][k]).is_file()
        for k in ("math_train","math_test","short_train","short_test","prefix_bank")))
    check("Test prompt IDs", len(tests)==len(test_ids)==ntest, f"{len(tests)}/{ntest}")
    markov = read("results/markov.json")
    check("Markov tests", markov.get("correct", {}).get("p_value", 0) >= .01
          and markov.get("incorrect_p_residual", {}).get("p_value", 1) < .01)
    cache = read("results/cache_tests.json")
    check("Cache validation", len(cache.get("metrics", []))==2 and len(cache.get("cases", []))>=7)
    check("Environment metadata", exists("results/environment.json"))

    print("\n=== TRAINING ===")
    for seed in seeds:
        n = len(rows(f"rollouts/teacher_{seed}.jsonl"))
        check(f"Teacher rollouts {seed}", n==800, f"{n}/800")
    for label in trained:
        result = read(f"results/training_{label}.json")
        logs = rows(f"logs/{label}.jsonl")
        presentations = rows(f"rollouts/{label}_train.jsonl")
        scored = Counter()
        for r in presentations:
            scored[r["category"]] += r["teacher_scored_tokens"]
        checkpoint = any(exists(f"checkpoints/{label}/{f}") for f in
                         ("adapter_model.safetensors","adapter_model.bin"))
        check(label, result.get("quota")==quotas and scored==quotas
              and result.get("updates")==updates and len(logs)==updates
              and logs[-1]["tokens"]==total and checkpoint
              and exists(f"checkpoints/{label}/adapter_config.json"),
              f"{sum(scored.values())}/{total} tokens | {len(logs)}/{updates} updates")

    print("\n=== PREFIX BANKS ===")
    supplied = rows("prefix_banks/supplied.jsonl")
    all_prefixes = supplied.copy()
    banks = ("teacher","original","speculative")
    for bank in banks:
        selected = [r for r in supplied if r["bank"]==bank]
        n = len(selected)
        check(f"Supplied {bank} bank", n>0 and all(
            len(r["response_ids"])==r["position"]-1 for r in selected), f"{n} prefixes")
    for label in trained:
        bank = rows(f"prefix_banks/{label}.jsonl")
        rollouts = rows(f"rollouts/{label}_heldout.jsonl")
        all_prefixes.extend(bank)
        expected = sum(min(hp["prefix_positions"],min(64,len(r["response_ids"])))
                       + max(0,min(192,len(r["response_ids"]))-64) for r in rollouts)
        check(f"Prefix bank {label}", len(rollouts)==ntest and expected>0
              and len(bank)==expected and {r["id"] for r in rollouts}==test_ids
              and all(len(r["response_ids"])==r["position"]-1 for r in bank),
              f"{len(rollouts)}/{ntest} prompts | {len(bank)}/{expected} prefixes")
        check(f"Merge validation {label}", exists(f"results/merge_{label}.json"))

    print("\n=== EVALUATION ===")
    prefix_ids = {r["prefix_id"] for r in all_prefixes}
    expected_answers = {(pid,rep) for pid in test_ids for rep in range(reps)}
    check("Unique bank prefix IDs", len(prefix_ids)==len(all_prefixes)>0)
    for label in labels:
        prefix = rows(f"results/prefix_{label}.jsonl")
        answers = rows(f"results/answers_{label}.jsonl")
        check(f"KL/TV evaluation {label}", len(prefix)==len(all_prefixes)>0
              and {r["prefix_id"] for r in prefix}==prefix_ids,
              f"{len(prefix)}/{len(all_prefixes)} prefixes")
        check(f"Answer accuracy {label}", len(answers)==ntest*reps
              and {(r["id"],r["rep"]) for r in answers}==expected_answers,
              f"{len(answers)}/{ntest*reps}")

    print("\n=== BENCHMARKS ===")
    isolated_count = len(hp["isolated_lengths"])*(1+2*len(hp["gammas"])+2)*hp["timing_repetitions"]
    for label in labels + [f"off_policy_{seeds[0]}_unmerged"]:
        benchmark = rows(f"results/benchmark_{label}.jsonl")
        isolated = rows(f"results/isolated_{label}.jsonl")
        wrapper = label.endswith("_unmerged")
        expected = (ntest+(0 if wrapper else hp["fixed_math_prompts"]))*reps*len(hp["gammas"])
        keys = {(r["id"],r["workload"],r["gamma"],r["rep"]) for r in benchmark}
        expected_eos = {(pid,"eos",g,rep) for pid in test_ids for g in hp["gammas"] for rep in range(reps)}
        check(label, len(benchmark)==len(keys)==expected and expected_eos<=keys,
              f"{len(benchmark)}/{expected} paired runs")
        check(f"Isolated timing {label}", len(isolated)==isolated_count,
              f"{len(isolated)}/{isolated_count}")
        check(f"Warmup {label}", len(rows(f"results/warmup_{label}.jsonl"))==
              (1 if wrapper else 2)*len(hp["gammas"])*2)

    print("\n=== ANALYSIS ===")
    tables = ("prefix_summary.csv","answer_summary.csv","isolated_summary.csv","benchmark_summary.csv",
              "paired_differences.csv","on_minus_off_paired.csv","expected_vs_empirical.csv",
              "deployment_break_even.csv","training_curves.csv","aligned_prefixes.csv","disagreements.csv",
              "target_spec_consistency.csv","seed_dispersion.csv","training_costs.json","matched_continuations.json")
    figures = ["learning_curves.png","prefix_acceptance.png"] + [
        f"{name}_gamma{g}.png" for g in hp["gammas"] for name in ("workload_acceptance","speedup")]
    for file in tables:
        check(file, exists(f"results/{file}"))
    for file in figures:
        check(file, exists(f"figures/{file}"))
    print(f"\nCompleted checks: {sum(status)}/{len(status)}")
    print("ALL STEPS COMPLETE" if all(status) else "SOME STEPS ARE INCOMPLETE")
    return 0 if all(status) else 1


if __name__ == "__main__":
    raise SystemExit(main())
