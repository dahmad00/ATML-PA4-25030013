import time

import torch
from transformers import DynamicCache

from utils import sync, tensor


def probabilities(logits):
    return logits.float().softmax(-1)


def draw(p, generator):
    return torch.multinomial(p, 1, generator=generator).squeeze(-1)


def accept_prob(p, q, token):
    p_x = p.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    q_x = q.gather(-1, token.unsqueeze(-1)).squeeze(-1)
    return (p_x / q_x.clamp_min(torch.finfo(q.dtype).tiny)).clamp(max=1)


def residual(p, q):
    r = (p - q).clamp_min(0)
    return r / r.sum(-1, keepdim=True)


class Cache:
    def __init__(self, model):
        self.model = model
        self.cache = DynamicCache(config=model.config)
        self.calls = 0

    @property
    def length(self):
        return self.cache.get_seq_length()

    def forward(self, ids, keep=0):
        x = tensor(ids)
        pos = torch.arange(self.length, self.length + len(ids), device=x.device)
        output = self.model(input_ids=x, past_key_values=self.cache, cache_position=pos,
                            use_cache=True, logits_to_keep=keep)
        self.cache = output.past_key_values
        self.calls += 1
        return output.logits[0]

    def crop(self, length):
        self.cache.crop(length)


class Timer:
    def __init__(self, enabled):
        self.enabled = enabled

    def stamp(self):
        if self.enabled:
            sync()
        return time.perf_counter()


@torch.no_grad()
def generate(model, prompt, cap, eos, generator, timed=False, attention_mask=None):
    if attention_mask is not None:
        prompt = [x for x,m in zip(prompt,attention_mask) if m]
    timer = Timer(timed)
    start = timer.stamp()
    cache = Cache(model)
    cache.forward(prompt[:-1], keep=1)
    prefill = timer.stamp() - start
    response, steps = [], []
    pending = prompt[-1]
    while len(response) < cap:
        t = timer.stamp()
        logits = cache.forward([pending], keep=1)[-1]
        forward = timer.stamp() - t
        t = timer.stamp()
        pending = int(draw(probabilities(logits), generator))
        sampling = timer.stamp() - t
        response.append(pending)
        if timed:
            steps.append(dict(target_seconds=forward, sampling_seconds=sampling))
        if pending in eos:
            break
    elapsed = timer.stamp() - start
    return response, dict(seconds=elapsed, prefill_seconds=prefill, decode_seconds=elapsed-prefill,
        target_passes=cache.calls-1, prefill_target_passes=1, eos=bool(response[-1] in eos),
        truncated=len(response)==cap and response[-1] not in eos, rounds=steps)


@torch.no_grad()
def speculative(target, draft, prompt, cap, eos, gamma, generator, timed=False, verify_cache=False, attention_mask=None):
    if attention_mask is not None:
        prompt = [x for x,m in zip(prompt,attention_mask) if m]
    timer = Timer(timed)
    start = timer.stamp()
    t, d = Cache(target), Cache(draft)
    s = timer.stamp()
    t.forward(prompt[:-1], keep=1)
    target_prefill = timer.stamp() - s
    s = timer.stamp()
    d.forward(prompt[:-1], keep=1)
    draft_prefill = timer.stamp() - s
    prefill = timer.stamp() - start
    history, response, rounds = list(prompt), [], []
    accepted = examined = proposed = 0
    while len(response) < cap:
        rstart = timer.stamp()
        k = min(gamma, cap-len(response))
        pending = history[d.length:]
        proposals, qs = [], []
        s = timer.stamp()
        for _ in range(k):
            q = probabilities(d.forward(pending, keep=1)[-1])
            token = int(draw(q, generator))
            qs.append(q)
            proposals.append(token)
            pending = [token]
            if token in eos:
                break
        draft_time = timer.stamp() - s
        s = timer.stamp()
        pending = history[t.length:]
        ps = probabilities(t.forward(pending + proposals, keep=len(proposals)+1))
        target_time = timer.stamp() - s
        s = timer.stamp()
        a, e, emitted = 0, 0, []
        for i, token in enumerate(proposals):
            e += 1
            z = torch.tensor(token, device=ps.device)
            if torch.rand((), device=ps.device, generator=generator) < accept_prob(ps[i], qs[i], z):
                a += 1
                emitted.append(token)
                if token in eos:
                    break
            else:
                emitted.append(int(draw(residual(ps[i], qs[i]), generator)))
                break
        bonus = a == len(proposals) and len(response)+a < cap and emitted[-1] not in eos
        if bonus:
            emitted.append(int(draw(ps[a], generator)))
        sampling_time = timer.stamp() - s
        s = timer.stamp()
        committed = len(history)+a
        t.crop(committed)
        d.crop(min(d.length, committed))
        history.extend(emitted)
        response.extend(emitted)
        rollback = timer.stamp() - s
        if verify_cache:
            for cache in (t, d):
                actual = cache.length
                pending = history[actual:]
                if pending:
                    logits = cache.forward(pending, keep=1)[-1]
                    reference = cache.model(tensor(history), use_cache=False, logits_to_keep=1).logits[0, -1]
                    torch.testing.assert_close(logits.float(), reference.float(), atol=0.25, rtol=0.03)
                    cache.crop(actual)
        accepted += a
        examined += e
        proposed += len(proposals)
        rounds.append(dict(accepted=a, examined=e, proposed=len(proposals), emitted=len(emitted),
                           bonus=bonus, rejected=a<len(proposals), draft_seconds=draft_time,
                           target_seconds=target_time, sampling_seconds=sampling_time,
                           rollback_seconds=rollback, round_seconds=timer.stamp()-rstart,
                           target_cache=t.length, draft_cache=d.length))
        if response[-1] in eos:
            break
    elapsed = timer.stamp() - start
    return response, dict(seconds=elapsed, prefill_seconds=prefill, target_prefill_seconds=target_prefill,
        draft_prefill_seconds=draft_prefill, decode_seconds=elapsed-prefill,
        target_passes=t.calls-1, draft_passes=d.calls-1, prefill_target_passes=1, prefill_draft_passes=1,
        accepted=accepted, examined=examined, proposed=proposed, verifications=len(rounds),
        eos=response[-1] in eos, truncated=len(response)==cap and response[-1] not in eos, rounds=rounds)
