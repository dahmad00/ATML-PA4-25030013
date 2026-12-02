from tqdm import tqdm

from data import rollout_prefixes
from model import prompt_ids
from sampling import generate, speculative
from utils import now, out, read_rows, rng, write_rows


def rollout(model, tok, row, cap, eos, seed):
    ids = prompt_ids(tok, row["prompt"])
    start = now()
    response, info = generate(model, ids, cap, eos, rng(seed))
    return dict(id=row["id"], source_id=row["source_id"], domain=row["domain"],
                category=row["category"], prompt_ids=ids, response_ids=response,
                rollout_seed=seed, termination="eos" if info["eos"] else "cap",
                teacher_scored_tokens=0, seconds=now()-start)


def teacher_pool(c, teacher, tok, train, eos, seed):
    rows = [rollout(teacher, tok, row, c["training"]["caps"][row["category"]], eos, seed*10000+i)
            for i, row in enumerate(tqdm(train, desc=f"Teacher rollouts {seed}"))]
    write_rows(out(c, f"rollouts/teacher_{seed}.jsonl"), rows)
    return rows


def own_bank(c, model, tok, tests, eos, label):
    rows = [rollout(model, tok, r, c["sampling"]["long_cap"],
                    eos, c["seed"]*10000+i) for i, r in enumerate(tqdm(tests, desc=f"Bank {label}"))]
    for row in rows:
        row["checkpoint"] = label
    write_rows(out(c, f"rollouts/{label}_heldout.jsonl"), rows)
    bank = rollout_prefixes(rows, label, c["seed"], c["sampling"]["prefix_positions"])
    write_rows(out(c, f"prefix_banks/{label}.jsonl"), bank)


def speculative_bank(c, teacher, draft, tok, tests, eos, supplied):
    path = out(c, "rollouts/speculative_heldout.jsonl")
    rows = read_rows(path) if path.exists() else []

    if len(rows) != len(tests):
        rows = []
        seeds = {r["id"]: r["source_generation_seed"]
                 for r in supplied if r["bank"] == "teacher"}

        for i, r in enumerate(tqdm(tests, desc="Speculative bank")):
            ids = prompt_ids(tok, r["prompt"])
            seed = seeds.get(r["id"], c["seed"] + i)
            start = now()

            response, info = speculative(
                teacher, draft, ids, c["sampling"]["long_cap"],
                eos, 4, rng(seed)
            )

            rows.append(dict(
                id=r["id"],
                source_id=r["source_id"],
                domain=r["domain"],
                prompt_ids=ids,
                response_ids=response,
                rollout_seed=seed,
                checkpoint="original",
                gamma=4,
                termination="eos" if info["eos"] else "cap",
                seconds=now()-start
            ))

        write_rows(path, rows)

    bank = rollout_prefixes(
        rows, "speculative", c["seed"],
        c["sampling"]["prefix_positions"]
    )
    write_rows(out(c, "prefix_banks/speculative.jsonl"), bank)
    return bank
