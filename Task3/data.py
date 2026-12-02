import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from utils import out, read_rows, write_rows

def manifest(c, key):
    path = Path(c["data"]["root"]) / c["data"][key]
    print(f"{key}: {path}")
    return path


def load_records(path):
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt") as f:
            return [json.loads(line) for line in f if line.strip()]
    return read_rows(path)


def pick(row, *keys, default=None):
    return next((row[k] for k in keys if k in row and row[k] is not None), default)


def prompts(c, split):
    from datasets import load_dataset
    result = []
    for category in ("math", "short"):
        path = manifest(c, f"{category}_{split}")
        rows = load_records(path)
        if category == "math" and any(not isinstance(r, dict) or pick(r, "question", "prompt", "prompt_text", "messages", "input") is None for r in rows):
            ds = load_dataset("openai/gsm8k", "main", split=split)
            rows = [dict(ds[int(i)], id=str(i)) for r in rows
                    for i in [pick(r, "row_index", "id", "idx", "index", "dataset_id", "row_id", "example_id", "question_id") if isinstance(r, dict) else r]]
        for i, row in enumerate(rows):
            source = str(pick(row, "id", "example_id", "source_id", "prompt_id", "question_id", "idx", "index", default=i))
            prompt = pick(row, "prompt", "prompt_text", "messages", "question", "instruction", "input")
            if "instruction" in row and "input" in row and not any(k in row for k in ("prompt", "messages", "question")):
                prompt = row["instruction"] + "\n" + str(row["input"])
            answer = pick(row, "answer", "expected_answer", "expected_output", "target", "output", "response", "gold", "label", "reference", "expected", "gold_answer", "reference_answer", "target_answer", "gold_output")
            family = str(pick(row, "template_family", "family", "template", "template_id", "template_name", default=""))
            shift = str(pick(row, "domain", "group", "subset", "split", "template_split", "template_status", "template_type", default="")).lower()
            shifted = pick(row, "held_out", "heldout", "is_heldout", "unseen_template", "is_unseen", default=False)
            domain = "math" if category == "math" else "shifted" if shifted is True or any(k in shift for k in ("unseen", "heldout", "held_out", "held-out", "shift", "novel")) else "familiar"
            result.append(dict(id=f"{category}:{source}", source_id=source, category=category,
                               domain=domain, prompt=prompt, answer=answer, family=family,
                               format=pick(row, "format_regex", "answer_format", "format"), manifest=str(path), row=i))
    if split == "test":
        train = load_records(manifest(c, "short_train"))
        families = {str(pick(r, "template_family", "family", "template", "template_id", "template_name", default="")) for r in train}
        for r in result:
            if r["category"] == "short" and r["family"] and r["family"] not in families:
                r["domain"] = "shifted"
        assert len(result) == 120 and sum(r["domain"] == "math" for r in result) == 60
        assert sum(r["domain"] == "shifted" for r in result) == 30, "Map the held-out template-family field in data.py."
    else:
        assert sum(r["category"] == "math" for r in result) == 500 and len(result) == 800
    write_rows(out(c, f"results/{split}_prompts.jsonl"), result)
    return result


def rollout_prefixes(rows, bank, seed, limit=32):
    result = []
    for r in rows:
        ids = r["response_ids"]
        positions = list(range(1, min(64, len(ids)) + 1))
        positions = sorted(random.Random(f"{seed}:{r['id']}").sample(positions, min(limit, len(positions))))
        positions += list(range(65, min(192, len(ids)) + 1))
        for pos in positions:
            result.append(dict(bank=bank, prefix_id=f"{bank}:{r['id']}:{pos}",
                               id=r["id"], domain=r["domain"], position=pos,
                               prompt_ids=r["prompt_ids"], response_ids=ids[:pos-1]))
    return result


def bank_name(name):
    name = name.lower()
    if "spec" in name:
        return "speculative"
    if "teacher" in name or "target" in name:
        return "teacher"
    if any(x in name for x in ("original", "student", "draft")):
        return "original"
    raise ValueError(f"Unknown bank: {name}")


def supplied_banks(c, tests, tok):
    from model import prompt_ids

    path = Path(c["data"]["root"]) / c["data"]["prefix_bank"]
    lookup = {" ".join(str(r["prompt"]).split()): r for r in tests}
    tokens = {r["id"]: prompt_ids(tok, r["prompt"]) for r in tests}
    groups = defaultdict(dict)

    for r in load_records(path):
        bank = bank_name(r["bank"])
        test = lookup.get(" ".join(str(r["prompt"]).split()))
        if test is None:
            raise ValueError(f"Unmatched bank prompt: {r['prompt_id']}")
        pos = int(r["position"])
        response = r["response_prefix_token_ids"]
        if len(response) != pos - 1:
            raise ValueError(f"Invalid prefix position: {bank} {r['prompt_id']} {pos}")
        pid = f"{bank}:{test['id']}:{pos}"
        if pid in groups[bank, test["id"]] and groups[bank, test["id"]][pid]["response_ids"] != response:
            pid += f":{r['source_generation_seed']}"
        groups[bank, test["id"]][pid] = dict(
            bank=bank, prefix_id=pid, source_id=r["prompt_id"], id=test["id"],
            domain=test["domain"], position=pos, prompt_ids=tokens[test["id"]],
            response_ids=response, source_generation_seed=r["source_generation_seed"],
            source_length=r["source_length"])

    result = []
    for (bank, pid), records in groups.items():
        rows = sorted(records.values(), key=lambda r: r["position"])
        short = [r for r in rows if 1 <= r["position"] <= 64]
        long = [r for r in rows if 65 <= r["position"] <= 192]
        result.extend(random.Random(f"{c['seed']}:{pid}").sample(
            short, min(c["sampling"]["prefix_positions"], len(short))) + long)
    counts = Counter(r["bank"] for r in result)
    assert {"teacher", "original"} <= set(counts), counts
    write_rows(out(c, "prefix_banks/supplied.jsonl"), result)
    print("Loaded prefix banks:", dict(counts))
    return result
