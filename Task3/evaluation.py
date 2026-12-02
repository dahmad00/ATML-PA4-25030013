import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation

import torch
import torch.nn.functional as F
from tqdm import tqdm

from model import prompt_ids
from sampling import generate
from utils import out, rng, tensor, write_rows


@torch.no_grad()
def prefix_metrics(c, teacher, student, bank, label):
    groups = defaultdict(list)
    for r in bank:
        groups[(r["bank"],r["id"])].append(r)
    results = []
    for _, rows in tqdm(groups.items(), desc=f"Prefix KL {label}"):
        remaining = sorted(rows, key=lambda r:-r["position"])
        while remaining:
            longest = remaining[0]
            prefix = longest["response_ids"]
            same = [r for r in remaining if prefix[:len(r["response_ids"])]==r["response_ids"]
                    and r["prompt_ids"]==longest["prompt_ids"]]
            ids = tensor(longest["prompt_ids"]+prefix)
            positions = torch.tensor([len(longest["prompt_ids"])+len(r["response_ids"])-1 for r in same], device=ids.device)
            p = F.log_softmax(teacher(ids,use_cache=False,logits_to_keep=positions).logits[0].float(),dim=-1)
            q = F.log_softmax(student(ids,use_cache=False,logits_to_keep=positions).logits[0].float(),dim=-1)
            pp, qq = p.exp(), q.exp()
            f = (pp*(p-q)).sum(-1)
            rev = (qq*(q-p)).sum(-1)
            tv = .5*(pp-qq).abs().sum(-1)
            p_max, p_id = pp.max(-1)
            q_max, q_id = qq.max(-1)
            metrics = torch.stack([f,rev,tv,p_max,q_max,p_id.float(),q_id.float()],dim=-1).cpu().tolist()
            for r,(fwd,back,d,pmax,qmax,pi,qi) in zip(same,metrics):
                results.append(dict(label=label,bank=r["bank"],prefix_id=r["prefix_id"],id=r["id"],
                    domain=r["domain"],position=r["position"],forward_kl=fwd,reverse_kl=back,
                    tv=d,expected_acceptance=1-d,greedy_agreement=int(pi==qi),
                    target_argmax=int(pi),draft_argmax=int(qi),target_max_prob=pmax,draft_max_prob=qmax))
            done = {r["prefix_id"] for r in same}
            remaining = [r for r in remaining if r["prefix_id"] not in done]
    write_rows(out(c,f"results/prefix_{label}.jsonl"),results)


def math_answer(text):
    final = re.search(r"####\s*([^\n]+)",str(text))
    if not final:
        final = re.search(r"(?:final answer|answer is|answer:)\s*\$?([^\n]+)",str(text),re.I)
    if not final:
        boxed = re.search(r"\\boxed\{([^}]+)\}",str(text))
        final = boxed
    fragment = final.group(1) if final else str(text).strip()
    numbers = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?",fragment)
    if not numbers:
        return None
    try:
        return str(Decimal(numbers[-1].replace(",","")).normalize())
    except InvalidOperation:
        return None


def extraction(text, answer, fmt):
    target = str(answer).strip()
    text = text.strip()
    if isinstance(answer,(dict,list)):
        try:
            return json.loads(text)==answer, True
        except json.JSONDecodeError:
            return False, False
    if isinstance(fmt,str) and fmt.startswith("^"):
        compliant = bool(re.fullmatch(fmt,text))
    elif re.fullmatch(r"[-+]?\d+(?:\.\d+)?",target):
        compliant = bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?",text))
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}",target):
        compliant = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}",text))
    else:
        compliant = text == target
    return text == target, compliant


def answer_accuracy(c, model, tok, tests, eos, label):
    results = []
    for rep in range(c["sampling"]["repetitions"]):
        for i,r in enumerate(tqdm(tests,desc=f"Answers {label} rep {rep+1}")):
            ids = prompt_ids(tok,r["prompt"])
            response, info = generate(model,ids,c["sampling"]["answer_caps"][r["category"]],
                                      eos,rng(c["seed"]+rep*10000+i))
            text = tok.decode(response,skip_special_tokens=True)
            if r["category"]=="math":
                predicted, gold = math_answer(text), math_answer(r["answer"])
                correct = predicted is not None and predicted==gold
                compliance = None
            else:
                predicted, gold = text.strip(),r["answer"]
                correct,compliance = extraction(text,gold,r["format"])
            results.append(dict(label=label,id=r["id"],domain=r["domain"],rep=rep,
                answer=gold,predicted=predicted,correct=correct,format_compliance=compliance,
                unextractable=predicted is None,response_ids=response,text=text,
                eos=info["eos"],truncated=info["truncated"],tokens=len(response)))
    write_rows(out(c,f"results/answers_{label}.jsonl"),results)
