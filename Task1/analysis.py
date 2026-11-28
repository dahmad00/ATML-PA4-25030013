import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm

from data import dump_json, dump_jsonl

PAIRS = [("P3_50","P2_50"), ("P3_75","P2_75"), ("Q3_4","Q2_4"), ("Q3_3","Q2_3"),
         ("P2_50","P1_50"), ("P2_25","P1_25"), ("P2_75","P1_75"),
         ("P3_2of4","P2_50"), ("Q2_8","Q1_8"), ("Q2_4","Q1_4"), ("Q2_3","Q1_3")]
SUITES = ("wikitext","c4","hellaswag")
COMPONENTS = ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(path, rows):
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)


def paired(a, b, suite, samples, seed):
    left = {r["ordinal"]:r for r in a}
    right = {r["ordinal"]:r for r in b}
    keys = sorted(left.keys() & right.keys())
    assert all(left[k]["id"] == right[k]["id"] for k in keys)
    n = len(keys)
    rng = np.random.default_rng(seed)
    indices = rng.integers(n, size=(samples,n))
    if suite == "hellaswag":
        results = {}
        for metric, field in (("accuracy","correct"), ("acc_norm","correct_norm")):
            x = np.array([left[k][field] for k in keys])
            y = np.array([right[k][field] for k in keys])
            delta = x-y
            d = delta[indices].mean(1)
            results[metric] = interval(x.mean(), y.mean(), d)
        return n, results
    tokens = np.array([left[k]["scored_tokens"] for k in keys])
    assert all(left[k]["scored_tokens"] == right[k]["scored_tokens"] for k in keys)
    x = np.array([left[k]["nll"] for k in keys])
    y = np.array([right[k]["nll"] for k in keys])
    den = tokens[indices].sum(1)
    xboot, yboot = x[indices].sum(1)/den, y[indices].sum(1)/den
    xx, yy = x.sum()/tokens.sum(), y.sum()/tokens.sum()
    return n, dict(mean_nll=interval(xx,yy,xboot-yboot),
                   perplexity=interval(math.exp(xx),math.exp(yy),np.exp(xboot)-np.exp(yboot)))


def interval(a, b, samples):
    lo, hi = np.quantile(samples,[.025,.975])
    return dict(method_value=float(a),reference_value=float(b),difference=float(a-b),ci95_low=float(lo),ci95_high=float(hi))


def pooled_error(errors):
    return sum(r["sse"] for r in errors.values()) / max(sum(r["energy"] for r in errors.values()),1e-20)


def matrix(mapping):
    layers = sorted({int(n.split(".")[2]) for n in mapping})
    grid = np.full((len(layers),len(COMPONENTS)), np.nan)
    for name, val in mapping.items():
        grid[layers.index(int(name.split(".")[2])), COMPONENTS.index(name.rsplit(".",1)[-1])] = val
    return grid, layers


def heatmap(mapping, path, title, colorbar, vmin=None, vmax=None):
    grid, layers = matrix(mapping)
    fig, ax = plt.subplots(figsize=(7,9), layout="constrained")
    im = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(COMPONENTS)), [n.replace("_proj","") for n in COMPONENTS])
    ax.set_yticks(range(len(layers)), layers)
    ax.set(ylabel="Transformer block", title=title)
    fig.colorbar(im, ax=ax, label=colorbar)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def quality_plots(metrics, figures):
    for kind, label, xkey, filename in (
        ("prune","Eligible-weight sparsity (%)","sparsity","pruning_quality"),
        ("quant","Estimated packed model storage (MiB)","total_packed_bytes","quantization_quality")):
        fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
        for family in sorted({r["plan"]["family"] for r in metrics.values() if r["plan"]["kind"]==kind}):
            rows = [(n,r) for n,r in metrics.items() if r["plan"]["kind"]==kind and r["plan"]["family"]==family]
            rows.sort(key=lambda v:v[1]["storage"][xkey])
            x = [r["storage"][xkey]*(100 if kind=="prune" else 2**-20) for _,r in rows]
            for ax, suite in zip(axes,SUITES):
                vals = [r[suite]["perplexity"] if suite!="hellaswag" else r["hellaswag_512"]["acc_norm"]*100
                        for _,r in rows]
                ax.plot(x, vals, marker="o", label=family)
                ax.set(xlabel=label, ylabel="Perplexity" if suite!="hellaswag" else "Accuracy norm (%)",
                       title=suite if suite!="hellaswag" else "HellaSwag (paired subset)")
                if "FP16" in metrics:
                    base = metrics["FP16"]
                    value = base[suite]["perplexity"] if suite!="hellaswag" else base["hellaswag_512"]["acc_norm"]*100
                    ax.axhline(value,color="gray",linestyle=":",linewidth=1)
        for ax in axes:
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        fig.savefig(figures/f"{filename}.png",dpi=180)
        plt.close(fig)


def correlation(x, y):
    a,b = np.asarray(x),np.asarray(y)
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and a.std()>0 and b.std()>0 else None


def analyze(out, cfg):
    out = Path(out)
    results, figures, calib = (out/n for n in ("results","figures","calibration"))
    all_metrics = {p.parent.name:read_json(p) for p in sorted(results.glob("*/metrics.json"))}
    metrics = {n:r for n,r in all_metrics.items() if r["status"]=="completed"}
    write_csv(results/"run_status.csv",[dict(condition=n,status=r["status"],error=r.get("error",""))
                                         for n,r in all_metrics.items()])
    if not metrics:
        return
    scores = {n:{s:read_jsonl(results/n/f"{s}.jsonl") for s in SUITES} for n in metrics}
    calibration_errors = read_json(calib/"reconstruction_errors.json")
    development_errors = read_json(calib/"development_errors.json")
    summary = []
    for name,r in metrics.items():
        s = r["storage"]
        subset = scores[name]["hellaswag"][:cfg["evaluation"]["hellaswag_subset"]]
        r["hellaswag_512"] = dict(examples=len(subset),accuracy=np.mean([e["correct"] for e in subset]),
                                  acc_norm=np.mean([e["correct_norm"] for e in subset]))
        row = dict(condition=name,family=r["plan"]["family"],
                   target=r["plan"].get("target_sparsity",r["plan"].get("target_bits",16)),
                   sparsity=s["sparsity"],nonzero_fraction=s["nonzero_fraction"],
                   nonzeros=s["eligible_nonzeros"],packed_bytes=s["total_packed_bytes"],
                   fp16_bytes=s["dense_fp16_bytes"],nominal_bits=s["nominal_bits_per_eligible_weight"],
                   structured_2of4_packed_bytes=s.get("structured_2of4_packed_bytes"),
                   effective_bits=s["effective_packed_bits_per_eligible_weight"],
                   compression_ratio=s["compression_ratio"],compression_seconds=r["compression_seconds"],
                   restore_seconds=r["restore_seconds"],evaluation_seconds=r["evaluation_seconds"],
                   calibration_relative_mse=pooled_error(calibration_errors[name]) if name in calibration_errors else 0.,
                   development_relative_mse=pooled_error(development_errors[name]) if name in development_errors else 0.,
                   peak_gpu_bytes=r["benchmark"]["peak_allocated_gpu_bytes"],
                   compression_peak_gpu_bytes=r["compression_peak_allocated_gpu_bytes"],
                   evaluation_peak_gpu_bytes=r["evaluation_peak_allocated_gpu_bytes"],
                   hellaswag_n=r["hellaswag"]["examples"],hellaswag_accuracy=r["hellaswag"]["accuracy"],
                   hellaswag_acc_norm=r["hellaswag"]["acc_norm"],
                   hellaswag_512_accuracy=r["hellaswag_512"]["accuracy"],
                   hellaswag_512_acc_norm=r["hellaswag_512"]["acc_norm"])
        for suite in ("wikitext","c4"):
            row.update({f"{suite}_{k}":v for k,v in r[suite].items()})
        for length,t in r["benchmark"]["lengths"].items():
            row[f"prefill_{length}_ms"] = 1000*t["prefill_median_seconds"]
            row[f"decode_{length}_64_ms"] = 1000*t["decode_median_seconds"]
            row[f"decode_{length}_ms_per_token"] = t["decode_ms_per_token"]
        summary.append(row)
    write_csv(results/"summary.csv",summary)
    pairs = PAIRS + [(n,"FP16") for n in metrics if n!="FP16"]
    intervals = []
    for method, reference in tqdm(pairs, desc="Paired bootstrap"):
        if method not in metrics or reference not in metrics:
            continue
        for suite in SUITES:
            n, values = paired(scores[method][suite],scores[reference][suite],suite,
                               cfg["analysis"]["bootstrap_samples"],cfg["seed"])
            for metric,values_ in values.items():
                intervals.append(dict(condition=method,reference=reference,suite=suite,
                                      metric=metric,paired_examples=n,
                                      bootstrap_samples=cfg["analysis"]["bootstrap_samples"],**values_))
    write_csv(results/"paired_bootstrap.csv",intervals)
    quality_plots(metrics,figures)
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax, metric in zip(axes, ("prefill_512_ms", "decode_512_64_ms")):
        for row in summary:
            x,y = row["packed_bytes"]/2**20,row[metric]
            ax.scatter(x,y,s=15)
            ax.annotate(row["condition"],(x,y),fontsize=6)
        ax.set(xlabel="Estimated packed model storage (MiB)",ylabel=metric)
    fig.savefig(figures/"storage_vs_latency.png",dpi=180)
    plt.close(fig)

    sensitivity = read_json(calib/"sensitivity.json")
    plans = read_json(out/"allocations"/"plans.json")
    heatmap({n:math.log10(max(v,1e-12)) for n,v in sensitivity["pruning"].items()},
            figures/"pruning_sensitivity.png","Wanda 50% sensitivity","log10 relative MSE")
    for b in (2,3,4,8):
        heatmap({n:math.log10(max(v[str(b)],1e-12)) for n,v in sensitivity["quantization"].items()},
                figures/f"quant_sensitivity_{b}.png",f"AWQ INT{b} reconstruction sensitivity","log10 relative MSE")
    for name in ("P3_50","P3_75","Q3_4","Q3_3"):
        plan=plans[name]
        alloc=read_json(out/"allocations"/f"{name}.json")
        field="sparsity" if plan["kind"]=="prune" else "bits"
        values={n:v[field] for n,v in alloc["projections"].items()}
        heatmap(values,figures/f"{name}_allocation.png",f"{name} allocation",field,
                0.1 if field=="sparsity" else 2,0.85 if field=="sparsity" else 8)

    for rate in (25,50,75):
        p1, p2 = calibration_errors[f"P1_{rate}"], calibration_errors[f"P2_{rate}"]
        heatmap({n:math.log10(max(p2[n]["relative_mse"],1e-12)/max(v["relative_mse"],1e-12))
                 for n,v in p1.items()}, figures/f"wanda_vs_magnitude_{rate}.png",
                f"Wanda vs magnitude ({rate}% sparsity)", "log10(Wanda error / magnitude error)")

    correlations = {}
    for name in ("P3_50","P3_75","Q3_4","Q3_3"):
        alloc=read_json(out/"allocations"/f"{name}.json")["projections"]
        is_prune=name.startswith("P")
        sens=sensitivity["pruning"] if is_prune else {n:v[name[-1]] for n,v in sensitivity["quantization"].items()}
        correlations[name]=dict(sensitivity_vs_allocation_pearson=correlation(
            [sens[n] for n in alloc],[v["sparsity" if is_prune else "bits"] for v in alloc.values()]))
    diagnostic=[]
    for kind in ("prune","quant"):
        rows=[r for r in summary if metrics[r["condition"]]["plan"]["kind"]==kind]
        correlations[kind]={m:correlation([r["calibration_relative_mse"] for r in rows],[r[m] for r in rows])
                            for m in ("development_relative_mse","wikitext_mean_nll","c4_mean_nll","hellaswag_512_acc_norm")}
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
        for ax,m in zip(axes,("wikitext_mean_nll","c4_mean_nll","hellaswag_512_acc_norm")):
            for r in rows:
                ax.scatter(r["calibration_relative_mse"],r[m],s=15)
                ax.annotate(r["condition"],(r["calibration_relative_mse"],r[m]),fontsize=6)
            ax.set(xscale="symlog",xlabel="Pooled calibration relative MSE",ylabel=m)
        fig.savefig(figures/f"{kind}_reconstruction_vs_quality.png",dpi=180)
        plt.close(fig)
        for r in rows:
            name=r["condition"]
            if name not in calibration_errors:
                continue
            for n,v in calibration_errors[name].items():
                diagnostic.append(dict(condition=name,projection=n,calibration_relative_mse=v["relative_mse"],
                                       development_relative_mse=development_errors[name][n]["relative_mse"]))
    dump_json(results/"correlations.json",correlations)
    write_csv(results/"projection_errors.csv",diagnostic)

    examples=read_jsonl(calib/"hellaswag_examples.jsonl")
    indexed={n:{r["ordinal"]:r for r in s["hellaswag"]} for n,s in scores.items()}
    fixed=range(min(cfg["analysis"]["qualitative_cases"],len(examples)))
    def case(i):
        example=examples[i]
        return dict(id=example["id"],ordinal=i,context=example["context"],label=example["label"],
                    endings=[c["text"] for c in example["candidates"]],
                    scores={n:s[i] for n,s in indexed.items() if i in s})
    dump_jsonl(results/"qualitative_fixed.jsonl",[case(i) for i in fixed])
    flips=[]
    for method,reference in PAIRS[:4]:
        if method in indexed and reference in indexed:
            a,b=indexed[method],indexed[reference]
            for change in (1,-1):
                selected=[i for i in sorted(a.keys()&b.keys()) if a[i]["correct_norm"]-b[i]["correct_norm"]==change][:5]
                flips.extend(dict(method=method,reference=reference,correctness_change=change,**case(i)) for i in selected)
    dump_jsonl(results/"qualitative_flips.jsonl",flips)
