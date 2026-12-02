import random

import torch
from tqdm import tqdm

from model import prompt_ids
from sampling import Cache, generate, speculative
from utils import now, out, rng, write_rows


def measured(fn):
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    response, info = fn()
    info["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    info["incremental_gpu_bytes"] = info["peak_gpu_bytes"]-baseline
    info["tokens"] = len(response)
    info["tokens_per_second"] = len(response)/info["seconds"]
    info["decode_tokens_per_second"] = len(response)/info["decode_seconds"]
    return response, info


def isolated(c, teacher, draft, tok, label):
    hp = c["sampling"]
    tokens = tok.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    results = []
    conditions = [(length, role, k) for length in hp["isolated_lengths"]
                  for role, ks in (("target",[1]+hp["gammas"]+[g+1 for g in hp["gammas"]]),("draft",[1,2]))
                  for k in ks]
    with torch.no_grad():
        for length,role,k in tqdm(conditions,desc=f"Isolated forwards {label}"):
            model = teacher if role=="target" else draft
            for rep in range(hp["timing_repetitions"]+1):
                sequence = (tokens*((length+k)//len(tokens)+1))[:length+k]
                cache = Cache(model)
                cache.forward(sequence[:length],keep=1)
                t = now()
                cache.forward(sequence[length:],keep=k)
                elapsed = now()-t
                if rep:
                    results.append(dict(label=label,prompt_length=length,role=role,input_tokens=k,
                                        rep=rep,seconds=elapsed))
    write_rows(out(c,f"results/isolated_{label}.jsonl"),results)


def benchmark(c,teacher,draft,tok,tests,eos,label,wrapper=False):
    hp = c["sampling"]
    results, warm = [], []
    fixed = random.Random(c["seed"]).sample([r for r in tests if r["category"]=="math"],hp["fixed_math_prompts"])
    workloads = [("eos",tests,eos),("fixed",fixed,set())]
    if wrapper:
        workloads = [("eos",tests,eos)]
    for workload,rows,stop in workloads:
        for gamma in hp["gammas"]:
            ids = prompt_ids(tok,rows[0]["prompt"])
            for mode in ("target","speculative"):
                t = now()
                for w in range(2):
                    if mode=="target":
                        generate(teacher,ids,hp["speed_cap"],stop,rng(c["seed"]+w),timed=True)
                    else:
                        speculative(teacher,draft,ids,hp["speed_cap"],stop,gamma,rng(c["seed"]+w),timed=True)
                warm.append(dict(label=label,workload=workload,gamma=gamma,mode=mode,
                                 warmup_repetitions=2,seconds=now()-t))
            for rep in range(hp["repetitions"]):
                for i,row in enumerate(tqdm(rows,desc=f"{label} {workload} γ={gamma} rep={rep+1}")):
                    ids = prompt_ids(tok,row["prompt"])
                    sd = c["seed"]+rep*100000+int(tests.index(row))
                    order = ["target","speculative"] if (i+rep+gamma//2+sum(map(ord,label)))%2==0 else ["speculative","target"]
                    paired = {}
                    for mode in order:
                        if mode=="target":
                            response,info = measured(lambda:generate(teacher,ids,hp["speed_cap"],stop,rng(sd),True))
                        else:
                            response,info = measured(lambda:speculative(teacher,draft,ids,hp["speed_cap"],stop,gamma,rng(sd),True))
                            info.update(accept_examined=info["accepted"]/info["examined"],
                                        accept_proposed=info["accepted"]/info["proposed"],
                                        mean_accepted_prefix=info["accepted"]/info["verifications"],
                                        target_passes_per_token=info["target_passes"]/len(response),
                                        draft_passes_per_token=info["draft_passes"]/len(response))
                            for key in ("draft","target","sampling","rollback"):
                                info[f"{key}_seconds"] = sum(r[f"{key}_seconds"] for r in info["rounds"])
                            info["host_seconds"] = info["decode_seconds"]-sum(info[f"{k}_seconds"] for k in ("draft","target","sampling","rollback"))
                        paired[mode] = dict(info,response_ids=response,text=tok.decode(response,skip_special_tokens=True))
                    a,b = paired["target"],paired["speculative"]
                    results.append(dict(label=label,workload=workload,id=row["id"],domain=row["domain"],
                        gamma=gamma,rep=rep,seed=sd,prompt_length=len(ids),order=order,target=a,speculative=b,
                        speedup=b["tokens_per_second"]/a["tokens_per_second"],
                        latency_saving=a["seconds"]-b["seconds"]))
                write_rows(out(c,f"results/benchmark_{label}.jsonl"),results)
    write_rows(out(c,f"results/warmup_{label}.jsonl"),warm)
    isolated(c,teacher,draft,tok,label)
