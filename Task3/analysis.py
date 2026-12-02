import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from utils import labels, length_bin, out, read_rows, save


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def mean(xs):
    return float(np.mean(xs))


def bootstrap(rows, metric, seed, n):
    by_prompt = defaultdict(list)
    for r in rows:
        by_prompt[r["id"]].append(metric(r))
    values = np.array([mean(v) for v in by_prompt.values()])
    if not len(values):
        return {}
    gen = np.random.default_rng(seed)
    means = values[gen.integers(0,len(values),size=(n,len(values)))].mean(1)
    return dict(mean=mean(values),low=float(np.quantile(means,.025)),high=float(np.quantile(means,.975)),prompts=len(values))


def break_even(c,v,g):
    cost = g*c+v
    if cost >= g+1:
        return None
    if cost <= 1:
        return 0.0
    lo,hi = 0.,1.
    for _ in range(50):
        a = (lo+hi)/2
        if 1+sum(a**j for j in range(1,g+1)) > cost:
            hi=a
        else:
            lo=a
    return hi


def analyze(c):
    prefix, bench, answers, costs, loss = [],[],[],[],[]
    isolated = []
    for label in tqdm(labels(c),desc="Loading saved results"):
        prefix += read_rows(out(c,f"results/prefix_{label}.jsonl"))
        bench += read_rows(out(c,f"results/benchmark_{label}.jsonl"))
        answers += read_rows(out(c,f"results/answers_{label}.jsonl"))
        isolated += read_rows(out(c,f"results/isolated_{label}.jsonl"))
        if label!="original":
            row = json.loads(out(c,f"results/training_{label}.json").read_text())
            row.update(json.loads(out(c,f"results/merge_{label}.json").read_text()))
            costs.append(row)
            loss.extend(dict(r,label=label) for r in read_rows(out(c,f"logs/{label}.jsonl")))
    wrapper = f"off_policy_{c['seeds'][0]}_unmerged"
    if out(c,f"results/benchmark_{wrapper}.jsonl").exists():
        bench += read_rows(out(c,f"results/benchmark_{wrapper}.jsonl"))
        isolated += read_rows(out(c,f"results/isolated_{wrapper}.jsonl"))
    for r in prefix:
        r["position_bin"] = length_bin(r["position"])
    metrics = ("forward_kl","reverse_kl","tv","expected_acceptance","greedy_agreement")
    prefix_summary = []
    for keys in [("label","bank"),("label","bank","domain"),("label","bank","domain","position_bin")]:
        for k, rows in grouped(prefix,keys).items():
            prefix_summary.append(dict(zip(keys,k),n=len(rows),**{m:mean([r[m] for r in rows]) for m in metrics}))
    table(out(c,"results/prefix_summary.csv"),prefix_summary)
    trades = []
    for k,rows in grouped(answers,("label","domain")).items():
        valid = [r["format_compliance"] for r in rows if r["format_compliance"] is not None]
        trades.append(dict(label=k[0],domain=k[1],n=len(rows),
            accuracy=mean([r["correct"] for r in rows]),format_compliance=mean(valid) if valid else None,
            eos_rate=mean([r["eos"] for r in rows]),truncated_rate=mean([r["truncated"] for r in rows]),
            unextractable_rate=mean([r["unextractable"] for r in rows]),mean_tokens=mean([r["tokens"] for r in rows])))
    table(out(c,"results/answer_summary.csv"),trades)
    iso = {k:mean([r["seconds"] for r in rows]) for k,rows in grouped(isolated,("label","prompt_length","role","input_tokens")).items()}
    table(out(c,"results/isolated_summary.csv"),[dict(label=k[0],prompt_length=k[1],role=k[2],input_tokens=k[3],mean_seconds=v) for k,v in iso.items()])
    n = c["sampling"]["bootstrap"]
    seed = c["seed"]
    summary = []
    for r in bench:
        r["output_bin"] = length_bin(r["speculative"]["tokens"])
    for keys in [("label","workload","gamma"),("label","workload","gamma","domain"),
                 ("label","workload","gamma","domain","output_bin")]:
        for k,rows in tqdm(grouped(bench,keys).items(),desc="Paired bootstrap"):
            label,work,g = k[:3]
            spec = [r["speculative"] for r in rows]
            base = [r["target"] for r in rows]
            alpha = sum(r["accepted"] for r in spec)/sum(r["examined"] for r in spec)
            lengths = c["sampling"]["isolated_lengths"]
            nearest = [min(lengths,key=lambda x:abs(x-r["prompt_length"])) for r in rows]
            cc = mean([iso[label,l,"draft",1]/iso[label,l,"target",1] for l in nearest])
            vv = mean([iso[label,l,"target",g]/iso[label,l,"target",1] for l in nearest])
            actual_v = mean([iso[label,l,"target",g+1]/iso[label,l,"target",1] for l in nearest])
            result = dict(zip(keys,k),n=len(rows),accepted_examined=alpha,
                accepted_proposed=sum(r["accepted"] for r in spec)/sum(r["proposed"] for r in spec),
                mean_accepted_prefix=sum(r["accepted"] for r in spec)/sum(r["verifications"] for r in spec),
                target_passes_per_token=sum(r["target_passes"] for r in spec)/sum(r["tokens"] for r in spec),
                draft_passes_per_token=sum(r["draft_passes"] for r in spec)/sum(r["tokens"] for r in spec),
                target_tokens_per_second=mean([r["tokens_per_second"] for r in base]),
                speculative_tokens_per_second=mean([r["tokens_per_second"] for r in spec]),
                target_latency_seconds=mean([r["seconds"] for r in base]),spec_latency_seconds=mean([r["seconds"] for r in spec]),
                mean_output_tokens=mean([r["tokens"] for r in spec]),eos_rate=mean([r["eos"] for r in spec]),
                truncation_rate=mean([r["truncated"] for r in spec]),target_eos_rate=mean([r["eos"] for r in base]),
                target_truncation_rate=mean([r["truncated"] for r in base]),
                peak_gpu_bytes=max(r["peak_gpu_bytes"] for r in spec),target_peak_gpu_bytes=max(r["peak_gpu_bytes"] for r in base),
                c=cc,v_gamma=vv,v_actual_gamma_plus_one=actual_v,
                predicted_speedup=(1+sum(alpha**j for j in range(1,g+1)))/(g*cc+vv),
                predicted_actual_block_speedup=(1+sum(alpha**j for j in range(1,g+1)))/(g*cc+actual_v),
                break_even_alpha=break_even(cc,vv,g),break_even_alpha_actual_block=break_even(cc,actual_v,g),
                savings_vs_target_seconds=mean([r["latency_saving"] for r in rows]))
            for part in ("prefill","decode","draft","target","sampling","rollback","host"):
                result[f"mean_{part}_seconds"]=mean([r[f"{part}_seconds"] for r in spec])
            for name,fn in (("speedup",lambda r:r["speedup"]),("acceptance",lambda r:r["speculative"]["accept_examined"])):
                interval=bootstrap(rows,fn,seed,n)
                result.update({f"{name}_{k}":v for k,v in interval.items()})
            summary.append(result)
    table(out(c,"results/benchmark_summary.csv"),summary)
    orig = {(r["id"],r["workload"],r["gamma"],r["rep"]):r for r in bench if r["label"]=="original"}
    comparisons = []
    for r in bench:
        if r["label"]=="original":
            continue
        b = orig[r["id"],r["workload"],r["gamma"],r["rep"]]
        comparisons.append(dict(label=r["label"],id=r["id"],domain=r["domain"],gamma=r["gamma"],workload=r["workload"],
            speedup_difference=r["speedup"]-b["speedup"],
            acceptance_difference=r["speculative"]["accept_examined"]-b["speculative"]["accept_examined"],
            savings_vs_original_seconds=b["speculative"]["seconds"]-r["speculative"]["seconds"]))
    comparison_summary = []
    for keys in [("label","workload","gamma"),("label","workload","gamma","domain")]:
        for k,rows in grouped(comparisons,keys).items():
            row = dict(zip(keys,k))
            for m in ("speedup_difference","acceptance_difference","savings_vs_original_seconds"):
                row.update({f"{m}_{x}":y for x,y in bootstrap(rows,lambda r:r[m],seed,n).items()})
            comparison_summary.append(row)
    table(out(c,"results/paired_differences.csv"),comparison_summary)
    indexed = {(r["label"],r["id"],r["workload"],r["gamma"],r["rep"]):r for r in bench}
    policy_pairs = []
    for r in bench:
        if not r["label"].startswith("on_policy_"):
            continue
        sd = r["label"].rsplit("_",1)[1]
        off = indexed[("off_policy_"+sd,r["id"],r["workload"],r["gamma"],r["rep"])]
        policy_pairs.append(dict(seed=sd,id=r["id"],domain=r["domain"],workload=r["workload"],gamma=r["gamma"],
            speedup_difference=r["speedup"]-off["speedup"],
            acceptance_difference=r["speculative"]["accept_examined"]-off["speculative"]["accept_examined"]))
    policy_summary = []
    for keys in [("seed","workload","gamma"),("seed","workload","gamma","domain")]:
        for k,rows in grouped(policy_pairs,keys).items():
            row = dict(zip(keys,k))
            for m in ("speedup_difference","acceptance_difference"):
                row.update({f"{m}_{x}":y for x,y in bootstrap(rows,lambda r:r[m],seed,n).items()})
            policy_summary.append(row)
    table(out(c,"results/on_minus_off_paired.csv"),policy_summary)
    expected_actual = []
    for s in summary:
        if s["workload"]!="eos" or "domain" not in s or "output_bin" in s:
            continue
        for p in prefix_summary:
            if p["label"]==s["label"] and p.get("domain")==s["domain"] and "position_bin" not in p:
                expected_actual.append(dict(label=s["label"],domain=s["domain"],gamma=s["gamma"],bank=p["bank"],
                    forward_kl=p["forward_kl"],reverse_kl=p["reverse_kl"],tv=p["tv"],
                    expected_acceptance=p["expected_acceptance"],empirical_acceptance=s["accepted_examined"],
                    target_passes_per_token=s["target_passes_per_token"]))
    table(out(c,"results/expected_vs_empirical.csv"),expected_actual)
    deployments = []
    for r in costs:
        for s in summary:
            if s["label"]!=r["label"] or s["workload"]!="eos" or "domain" in s:
                continue
            upfront = r["seconds"]+r["merge_seconds"]
            vs_target = s["savings_vs_target_seconds"]
            vs_orig = next(x["savings_vs_original_seconds_mean"] for x in comparison_summary if
                x["label"]==r["label"] and x["workload"]=="eos" and x["gamma"]==s["gamma"] and "domain" not in x)
            deployments.append(dict(label=r["label"],gamma=s["gamma"],upfront_seconds=upfront,
                savings_vs_target_seconds=vs_target,savings_vs_original_seconds=vs_orig,
                requests_vs_target=upfront/vs_target if vs_target>0 else None,
                requests_vs_original=upfront/vs_orig if vs_orig>0 else None))
    table(out(c,"results/deployment_break_even.csv"),deployments)
    save(out(c,"results/training_costs.json"),costs)
    table(out(c,"results/training_curves.csv"),loss)
    common = grouped(prefix,("bank","prefix_id"))
    aligned = []
    for k,rows in common.items():
        if len(rows)!=len(labels(c)):
            continue
        item = dict(bank=k[0],prefix_id=k[1],id=rows[0]["id"],domain=rows[0]["domain"],position=rows[0]["position"])
        for r in rows:
            item.update({f"{r['label']}_{m}":r[m] for m in metrics+("target_argmax","draft_argmax")})
        aligned.append(item)
    table(out(c,"results/aligned_prefixes.csv"),aligned)
    table(out(c,"results/disagreements.csv"),sorted(aligned,key=lambda r:-r["original_tv"])[:30])
    consistency = []
    for k,rows in grouped(prefix,("label","domain","position_bin")).items():
        a=[r for r in rows if r["bank"]=="teacher"]
        b=[r for r in rows if r["bank"]=="speculative"]
        ga,gb=grouped(a,("id","position")),grouped(b,("id","position"))
        paired=[]
        for key in sorted(ga.keys()&gb.keys()):
            paired.append(dict(id=key[0],**{m:mean([r[m] for r in ga[key]])-mean([r[m] for r in gb[key]]) for m in metrics}))
        if paired:
            row=dict(label=k[0],domain=k[1],position_bin=k[2],n_matched_positions=len(paired))
            for m in metrics:
                row.update({m+"_teacher_minus_speculative_"+x:y for x,y in bootstrap(paired,lambda r:r[m],seed,n).items()})
            consistency.append(row)
    table(out(c,"results/target_spec_consistency.csv"),consistency)
    dispersion = []
    for r in prefix_summary:
        if not r["label"].endswith(str(c["seeds"][0])):
            continue
        other=r["label"].rsplit("_",1)[0]+"_"+str(c["seeds"][1])
        matches=[s for s in prefix_summary if s["label"]==other and all(s.get(k)==r.get(k) for k in ("bank","domain","position_bin"))]
        if matches:
            dispersion.append(dict(method=r["label"].rsplit("_",1)[0],bank=r["bank"],domain=r.get("domain"),
                position_bin=r.get("position_bin"),**{m+"_seed_std":float(np.std([r[m],matches[0][m]],ddof=1)) for m in metrics}))
    table(out(c,"results/seed_dispersion.csv"),dispersion)
    save(out(c,"results/matched_continuations.json"),[r for r in bench if r["id"] in sorted({x["id"] for x in bench})[:8] and r["rep"]==0])
    plot(c,loss,prefix_summary,summary)


def plot(c,loss,prefix,bench):
    for label,rows in grouped(loss,("label",)).items():
        plt.plot([r["tokens"] for r in rows],[r["loss"] for r in rows],label=label[0],alpha=.8)
    plt.xlabel("Teacher-scored response tokens"); plt.ylabel("Forward KL (nats/token)")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(out(c,"figures/learning_curves.png"),dpi=180); plt.close()
    rows=[r for r in prefix if "domain" not in r and r["bank"] in ("teacher","original","speculative")]
    for bank in ("teacher","original","speculative"):
        b=[r for r in rows if r["bank"]==bank]
        plt.plot([r["label"] for r in b],[r["expected_acceptance"] for r in b],"o-",label=bank)
    plt.ylabel("Expected one-token acceptance"); plt.xticks(rotation=30,ha="right")
    plt.legend(); plt.tight_layout(); plt.savefig(out(c,"figures/prefix_acceptance.png"),dpi=180); plt.close()
    for g in c["sampling"]["gammas"]:
        workloads=[r for r in bench if "domain" in r and "output_bin" not in r and r["workload"]=="eos" and r["gamma"]==g]
        for domain in ("math","familiar","shifted"):
            subset=[r for r in workloads if r["domain"]==domain]
            plt.plot([r["label"] for r in subset],[r["accepted_examined"] for r in subset],"o-",label=domain)
        plt.ylabel("Accepted / examined"); plt.xticks(rotation=30,ha="right"); plt.legend(); plt.tight_layout()
        plt.savefig(out(c,f"figures/workload_acceptance_gamma{g}.png"),dpi=180); plt.close()
        rows=[r for r in bench if "domain" not in r and r["workload"]=="eos" and r["gamma"]==g]
        x=np.arange(len(rows))
        plt.bar(x-.2,[r["speedup_mean"] for r in rows],.4,label="Measured")
        plt.bar(x+.2,[r["predicted_speedup"] for r in rows],.4,label="Projected")
        plt.axhline(1,color="gray",lw=1); plt.xticks(x,[r["label"] for r in rows],rotation=30,ha="right")
        plt.ylabel("Speedup"); plt.legend(); plt.tight_layout()
        plt.savefig(out(c,f"figures/speedup_gamma{g}.png"),dpi=180); plt.close()
