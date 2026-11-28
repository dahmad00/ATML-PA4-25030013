import math

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def loss_for_targets(model, hidden, ids, start, stop, chunk):
    total = 0.
    for a in range(start, stop, chunk):
        b = min(a + chunk, stop)
        logits = model.lm_head(hidden[a-1:b-1]).float()
        total += F.cross_entropy(logits, ids[a:b], reduction="sum").item()
    return total


@torch.inference_mode()
def perplexity(bundle, windows, chunk, desc):
    records = []
    model = bundle.model
    for row in tqdm(windows, desc=desc, leave=False):
        ids = torch.tensor(row["tokens"], device=bundle.device)
        hidden = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
        a, b = row["score_start"], row["score_end"]
        nll = loss_for_targets(model, hidden, ids, a, b, chunk)
        records.append(dict(id=row["id"], ordinal=row["ordinal"], nll=nll,
                            scored_tokens=b-a, mean_nll=nll/(b-a)))
    count = sum(r["scored_tokens"] for r in records)
    mean = sum(r["nll"] for r in records) / count
    return dict(scored_tokens=count, windows=len(records), mean_nll=mean, perplexity=math.exp(mean)), records


@torch.inference_mode()
def hellaswag(bundle, examples, chunk, desc):
    records = []
    model = bundle.model
    for row in tqdm(examples, desc=desc, leave=False):
        candidates = row["candidates"]
        longest = max(len(c["tokens"]) for c in candidates)
        ids = torch.full((4, longest), bundle.tokenizer.pad_token_id or bundle.tokenizer.eos_token_id, dtype=torch.long, device=bundle.device)
        mask = torch.zeros_like(ids)
        for i, c in enumerate(candidates):
            length = len(c["tokens"])
            ids[i, :length] = torch.tensor(c["tokens"], device=bundle.device)
            mask[i, :length] = 1
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        scores = [-loss_for_targets(model, hidden[i], ids[i], c["score_start"], len(c["tokens"]), chunk)
                  for i, c in enumerate(candidates)]
        normalized = [s/c["chars"] for s, c in zip(scores, candidates)]
        pred = max(range(4), key=scores.__getitem__)
        pred_norm = max(range(4), key=normalized.__getitem__)
        records.append(dict(id=row["id"], ordinal=row["ordinal"], label=row["label"],
                            candidate_loglikelihoods=scores, candidate_normalized_loglikelihoods=normalized,
                            candidate_chars=[c["chars"] for c in candidates],
                            candidate_tokens=[len(c["tokens"])-c["score_start"] for c in candidates],
                            prediction=pred, prediction_norm=pred_norm,
                            correct=int(pred == row["label"]), correct_norm=int(pred_norm == row["label"])))
    n = len(records)
    return dict(examples=n, accuracy=sum(r["correct"] for r in records)/n,
                acc_norm=sum(r["correct_norm"] for r in records)/n), records


@torch.inference_mode()
def verify_scoring(bundle, windows, examples, chunk):
    checks = {}
    for name, row in [(suite, rows[0]) for suite, rows in windows.items()] + [
            (f"hellaswag_candidate_{i}", dict(tokens=c["tokens"], score_start=c["score_start"],
                                             score_end=len(c["tokens"])))
            for i,c in enumerate(examples[0]["candidates"])]:
        ids = torch.tensor([row["tokens"]], device=bundle.device)
        a,b = row["score_start"],row["score_end"]
        direct = bundle.model(input_ids=ids,use_cache=False).logits[0,a-1:b-1].float()
        expected = -direct.log_softmax(-1).gather(1,ids[0,a:b,None]).sum().item()
        hidden = bundle.model.model(input_ids=ids,use_cache=False).last_hidden_state[0]
        actual = loss_for_targets(bundle.model,hidden,ids[0],a,b,chunk)
        difference = abs(actual-expected)/(b-a)
        checks[name] = dict(reference_nll=expected,chunked_nll=actual,scored_tokens=b-a,
                            absolute_mean_nll_difference=difference,passed=difference<0.02)
        assert difference<0.02, (name, difference)
    return checks
