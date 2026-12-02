import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent


def config(path):
    c = yaml.safe_load(Path(path).read_text())
    c["output"] = str(ROOT / c["output"])
    c["data"]["root"] = str(ROOT / c["data"]["root"])
    for folder in ("checkpoints", "rollouts", "prefix_banks", "results", "logs", "figures"):
        (Path(c["output"]) / folder).mkdir(parents=True, exist_ok=True)
    return c


def out(c, name):
    return Path(c["output"]) / name


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng(seed, device="cuda"):
    return torch.Generator(device=device).manual_seed(int(seed))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def now():
    sync()
    return time.perf_counter()


def tensor(ids):
    return torch.tensor([ids], dtype=torch.long, device="cuda")


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False))


def write_rows(path, rows):
    with Path(path).open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def append(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def labels(c):
    return ["original"] + [f"{m}_{s}" for m in c["methods"] for s in c["seeds"]]


def length_bin(n):
    return "1-16" if n <= 16 else "17-32" if n <= 32 else "33-64" if n <= 64 else "65-192" if n <= 192 else "193+"
