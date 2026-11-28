import gzip
import hashlib
import json
import re
from pathlib import Path

from tqdm.auto import tqdm


def read_manifest(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def dump_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, default=str) + "\n")


class Data:
    def __init__(self, config, tokenizer):
        self.cfg, self.tok = config, tokenizer
        self.root = Path(config["data_dir"])
        self.out = Path(config["output_dir"]) / "calibration"

    def manifest(self, kind):
        spec = self.cfg["data"][kind]
        path = self.root / spec["manifest"]
        rows = read_manifest(path)
        dump_json(self.out / f"{kind}_manifest.json",
                  dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       spec=spec, seed=self.cfg["seed"], rows=len(rows)))
        return rows

    def windows(self, kind):
        rows = []
        for i, row in enumerate(tqdm(self.manifest(kind), desc=f"Prepare {kind}")):
            tokens = row["token_ids"]
            first, stop = row.get("score_target_offsets", [1, len(tokens)])
            assert 1 <= first < stop <= len(tokens) <= 512
            assert stop-first == row.get("scored_tokens", stop-first)
            rows.append(dict(id=f"{row['source_row']}:{row['token_offset']}", ordinal=i,
                             source_id=row["source_row"], token_start=row["token_offset"],
                             raw_text_sha256=row["raw_text_sha256"], tokens=tokens,
                             score_start=first, score_end=stop))
        c = self.cfg["calibration"]
        if kind in ("calibration", "development"):
            assert len(rows) == c["sequences" if kind == "calibration" else "dev_sequences"]
            assert all(len(r["tokens"]) == c["sequence_length"] for r in rows)
        else:
            assert sum(r["score_end"]-r["score_start"] for r in rows) == self.cfg["evaluation"]["scored_tokens"]
        dump_jsonl(self.out / f"{kind}_windows.jsonl", rows)
        return rows

    def hellaswag(self):
        def clean(s):
            return re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace("  ", " ")

        examples = []
        for i, row in enumerate(tqdm(self.manifest("hellaswag"), desc="Prepare HellaSwag")):
            raw = row["example"]
            context = clean(raw["activity_label"] + ": " + raw["ctx_a"] + " " + raw["ctx_b"].capitalize())
            choices = [clean(c) for c in raw["endings"]]
            trailing = len(context) - len(context.rstrip())
            delimiter = " " * (trailing + 1)
            context = context.rstrip()
            context_ids = self.tok.encode(context, add_special_tokens=False)
            candidates = []
            for choice in choices:
                ids = self.tok.encode(context + delimiter + choice, add_special_tokens=False)
                boundary_split = ids[:len(context_ids)] != context_ids
                if boundary_split:
                    ids = context_ids + self.tok.encode(delimiter + choice, add_special_tokens=False)
                candidates.append(dict(text=choice, tokens=ids, score_start=len(context_ids),
                                       chars=len(choice), boundary_split=boundary_split))
            examples.append(dict(id=str(row["source_row_index"]), ordinal=i, order=row["order"],
                                 source_sha256=row["source_sha256"], context=context, delimiter=delimiter,
                                 candidates=candidates, label=int(raw["label"])))
        assert len(examples) == self.cfg["evaluation"]["hellaswag_full"]
        dump_jsonl(self.out / "hellaswag_examples.jsonl", examples)
        dump_json(self.out / "hellaswag_protocol.json", dict(task="hellaswag", version="1.0",
                  context="activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize(), cleaned",
                  delimiter="single space plus any trailing context spaces",
                  token_boundary="joint tokenization; separate continuation encoding if the context prefix changes",
                  normalization="character count of cleaned ending without delimiter",
                  reference="EleutherAI lm-evaluation-harness hellaswag task v1.0"))
        return examples
