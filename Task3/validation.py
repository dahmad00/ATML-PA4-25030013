import itertools

import numpy as np
import torch
from scipy.stats import chisquare
from tqdm import tqdm

from sampling import Cache, accept_prob, draw, residual, speculative
from model import prompt_ids
from utils import out, rng, save, tensor


def markov(c, n=100000):
    p = torch.tensor([[.25,.35,.40],[.65,.20,.15],[.15,.65,.20],[.20,.25,.55]])
    q = torch.tensor([[.60,.25,.15],[.15,.65,.20],[.50,.15,.35],[.60,.20,.20]])
    truth = np.array([p[0,a]*p[a+1,b]*p[b+1,d] for a,b,d in itertools.product(range(3), repeat=3)], dtype=float)
    results = {}
    for wrong in tqdm([False, True], desc="Markov joint-distribution tests"):
        g = rng(c["seed"], "cpu")
        state = torch.zeros(n, dtype=torch.long)
        code = torch.zeros_like(state)
        length = torch.zeros_like(state)
        for _ in range(3):
            for remaining in (1, 2, 3):
                active = torch.where(length == 3-remaining)[0]
                if not len(active):
                    continue
                k = min(2, remaining)
                states, proposals = [], []
                h = state[active]
                for _ in range(k):
                    states.append(h)
                    proposal = draw(q[h], g)
                    proposals.append(proposal)
                    h = proposal+1
                live = torch.ones(len(active), dtype=torch.bool)
                for h,proposal in zip(states,proposals):
                    ix = torch.where(live)[0]
                    if not len(ix):
                        break
                    pp,qq = p[h[ix]],q[h[ix]]
                    proposed = proposal[ix]
                    accepted = torch.rand(len(ix),generator=g) < accept_prob(pp,qq,proposed)
                    rejected = ~accepted
                    emitted = proposed.clone()
                    if rejected.any():
                        emitted[rejected] = draw(pp[rejected] if wrong else residual(pp[rejected],qq[rejected]),g)
                    target = active[ix]
                    code[target] = code[target]*3+emitted
                    state[target] = emitted+1
                    length[target] += 1
                    live[ix[rejected]] = False
                bonus = active[live & (length[active]<3)]
                if len(bonus):
                    token = draw(p[state[bonus]],g)
                    code[bonus] = code[bonus]*3+token
                    state[bonus] = token+1
                    length[bonus] += 1
        assert torch.all(length==3)
        counts = torch.bincount(code, minlength=27).numpy()
        expected = n*truth/truth.sum()
        chi, pv = chisquare(counts, expected)
        results["incorrect_p_residual" if wrong else "correct"] = dict(
            chi_square=float(chi), p_value=float(pv), n=n, min_expected=float(expected.min()),
            joint=[dict(sequence=list(seq), probability=float(pr), expected=float(ex), observed=int(ob))
                   for seq,pr,ex,ob in zip(itertools.product(range(3), repeat=3), truth, expected, counts)])
    save(out(c, "results/markov.json"), results)
    assert results["correct"]["p_value"] >= .01 and results["incorrect_p_residual"]["p_value"] < .01
    return results


@torch.no_grad()
def cache_tests(c, teacher, student, tok, tests, eos):
    ids = prompt_ids(tok, tests[0]["prompt"])
    metrics = []
    for name, model in tqdm([("target",teacher),("draft",student)], desc="Split-prefill and rollback"):
        ref = model(tensor(ids), use_cache=False).logits[0].float()
        cache = Cache(model)
        split = len(ids)//2
        first = cache.forward(ids[:split]).float()
        second = cache.forward(ids[split:]).float()
        err = (torch.cat([first,second])-ref).abs()
        torch.testing.assert_close(torch.cat([first,second]), ref, atol=.25, rtol=.03)
        cache.crop(split)
        assert cache.length == split
        again = cache.forward(ids[split:]).float()
        torch.testing.assert_close(again, second, atol=.25, rtol=.03)
        padded = tensor([tok.pad_token_id or tok.eos_token_id]*3+ids)
        mask = torch.ones_like(padded)
        mask[:,:3] = 0
        pos = (mask.cumsum(-1)-1).clamp_min(0)
        padded_logits = model(padded, attention_mask=mask, position_ids=pos, use_cache=False).logits[0,3:].float()
        torch.testing.assert_close(padded_logits, ref, atol=.25, rtol=.03)
        metrics.append(dict(model=name, split_max_error=err.max().item(),
                            rollback_max_error=(again-second).abs().max().item(),
                            padded_max_error=(padded_logits-ref).abs().max().item()))
    cases = []
    for g, cap in tqdm([(1,1),(2,3),(4,7),(4,1)], desc="Speculative cache tests"):
        response, stats = speculative(teacher,student,ids,cap,eos,g,rng(c["seed"]),verify_cache=True)
        assert len(response)<=cap
        cases.append(dict(gamma=g,cap=cap,response=response,stats=stats))
    padded = [tok.pad_token_id or tok.eos_token_id]*3+ids
    base, _ = speculative(teacher,student,ids,7,eos,4,rng(c["seed"]))
    response, stats = speculative(teacher,student,padded,7,eos,4,rng(c["seed"]),
                                  attention_mask=[0]*3+[1]*len(ids))
    assert response == base
    cases.append(dict(case="padding_mask",response=response,stats=stats))
    response, stats = speculative(teacher,teacher,ids,7,set(),4,rng(c["seed"]),verify_cache=True)
    assert stats["accepted"]==stats["examined"] and stats["rounds"][0]["bonus"]
    cases.append(dict(case="full_acceptance",response=response,stats=stats))
    response, stats = speculative(teacher,teacher,ids,8,set(range(teacher.config.vocab_size)),4,rng(c["seed"]))
    assert len(response)==1 and stats["eos"] and not stats["rounds"][0]["bonus"]
    cases.append(dict(case="forced_eos",response=response,stats=stats))
    save(out(c,"results/cache_tests.json"),dict(metrics=metrics,cases=cases))
