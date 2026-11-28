import argparse
import json
import math
from pathlib import Path
import traceback

import torch
import yaml
from tqdm.auto import tqdm

from allocation import allocate_bits, allocate_sparsity
from benchmark import accounting, benchmark, elapsed, memory, start_timer
from calibration import collect, probes, reconstruction_diagnostics, verify_folding
from data import Data, dump_json, dump_jsonl, read_manifest
from evaluation import hellaswag, perplexity, verify_scoring
from model import Model
from pruning import prune, zero_count
from quantization import needs_compensation, packed_bytes, packing_diagnostic, reconstruct


def build_plans(bundle, cfg, pruning_sensitivity, quant_errors):
    shapes = {n: list(m.weight.shape) for n, m in bundle.layers.items()}
    group = cfg["group_size"]
    plans = {"FP16": dict(kind="baseline", family="FP16", full=True)}
    for method in ("P1", "P2"):
        for rate in (0.25, 0.5, 0.75):
            plans[f"{method}_{int(rate*100)}"] = dict(
                kind="prune", family=method, full=rate==0.5, target_sparsity=rate,
                wanda=method=="P2", structured=False,
                zeros={n: zero_count(s, rate) for n, s in shapes.items()})
    for rate in (0.5, 0.75):
        zeros = allocate_sparsity(shapes, pruning_sensitivity, rate, cfg["sparsity_bounds"])
        plans[f"P3_{int(rate*100)}"] = dict(kind="prune", family="P3", full=rate==0.5,
                                        target_sparsity=rate, wanda=True, structured=False, zeros=zeros)
    plans["P3_2of4"] = dict(kind="prune", family="2:4", full=False, target_sparsity=0.5,
                            wanda=True, structured=True, zeros={n: math.prod(s)//2 for n,s in shapes.items()})
    for method in ("Q1", "Q2"):
        for bits in (8, 4, 3):
            plans[f"{method}_{bits}"] = dict(kind="quant", family=method, full=bits in (3,4),
                                           target_bits=bits, awq=method=="Q2", bits=dict.fromkeys(shapes,bits))
    for bits in (4, 3):
        allocation, budget = allocate_bits(shapes, quant_errors, bits, group, bundle.counts["uncompressed_bytes"])
        plans[f"Q3_{bits}"] = dict(kind="quant", family="Q3", full=True, awq=True,
                                  target_bits=bits, bits=allocation, budget=budget)
    return plans


def compressed_weight(w, name, plan, artifacts, execution=False):
    if plan["kind"] == "prune":
        norm = artifacts["norm"][name] if plan["wanda"] else None
        return prune(w, plan["zeros"][name], norm, plan["structured"])
    if plan["kind"] == "quant":
        bits = plan["bits"][name]
        scale = artifacts["scales"][name][bits] if plan["awq"] else None
        divisor = None
        if plan["awq"] and name.endswith(".up_proj"):
            down = name.replace(".up_proj", ".down_proj")
            divisor = artifacts["scales"][down][plan["bits"][down]]
        folded_down = plan["awq"] and name.endswith(".down_proj") and execution
        result = reconstruct(w, bits, artifacts["group_size"], scale, divisor, not folded_down)
        return result.float() * divisor.to(w.device).float()[:, None] if divisor is not None and not execution else result
    return w


def prepare(bundle, data, cfg, out):
    c = cfg["calibration"]
    cal, dev = data.windows("calibration"), data.windows("development")
    torch.cuda.reset_peak_memory_stats()
    start = start_timer()
    stats, positions = collect(bundle, cal, c["reconstruction_rows_per_sequence"], "Calibration activations")
    activation_seconds = elapsed(start)
    start = start_timer()
    prune_sensitivity, quant_errors, scales, diag = probes(bundle, stats, c)
    fold_checks = verify_folding(bundle, stats, scales)
    probe_seconds = elapsed(start)
    start = start_timer()
    plans = build_plans(bundle, c, prune_sensitivity, quant_errors)
    allocation_seconds = elapsed(start)
    artifacts = dict(norm={n:s["norm"] for n,s in stats.items()}, scales=scales,
                     rms={n:s["rms"] for n,s in stats.items()},
                     mean_abs={n:s["mean_abs"] for n,s in stats.items()},
                     group_size=c["group_size"])
    start = start_timer()
    adaptive = {n:p for n,p in plans.items() if (n.startswith("P3_") and n!="P3_2of4") or p.get("awq")}
    errors = reconstruction_diagnostics(bundle, stats, adaptive, artifacts, compressed_weight, "Final calibration reconstruction")
    for name, plan in plans.items():
        if name in errors or name == "FP16":
            continue
        if plan["kind"] == "prune":
            errors[name] = {n:d["pruning"][name] for n,d in diag.items()}
        else:
            errors[name] = {n:d["quantization"][plan["bits"][n]]["awq" if plan["awq"] else "uniform"]
                            for n,d in diag.items()}
    error_seconds = elapsed(start)
    del stats
    start = start_timer()
    dev_stats, dev_positions = collect(bundle, dev, c["reconstruction_rows_per_sequence"],
                                       "Development activations")
    dev_errors = reconstruction_diagnostics(bundle, dev_stats, plans, artifacts, compressed_weight,
                                             "Development reconstruction diagnostics")
    dev_seconds = elapsed(start)
    del dev_stats
    directory = out / "calibration"
    torch.save(artifacts, directory / "activation_stats.pt")
    dump_json(directory / "probes.json", diag)
    dump_json(directory / "folding_check.json", fold_checks)
    dump_json(directory / "packing_check.json",
              packing_diagnostic(next(iter(bundle.layers.values())).weight, c["group_size"]))
    dump_json(directory / "sensitivity.json", dict(pruning=prune_sensitivity, quantization=quant_errors,
              rule="capped inverse square-root of P2 probe relative MSE; AWQ marginal relative MSE gain per packed byte"))
    dump_json(directory / "reconstruction_errors.json", errors)
    dump_json(directory / "development_errors.json", dev_errors)
    dump_json(directory / "sample_positions.json", dict(calibration=positions, development=dev_positions))
    timing = dict(activation_seconds=activation_seconds, probe_seconds=probe_seconds,
                  allocation_seconds=allocation_seconds, reconstruction_seconds=error_seconds,
                  development_seconds=dev_seconds, peak_allocated_gpu_bytes=memory())
    timing["total_seconds"] = sum(v for k,v in timing.items() if k.endswith("_seconds"))
    dump_json(directory / "timing.json", timing)
    token_stream = [t for row in cal for t in row["tokens"]]
    dump_json(directory / "benchmark_prompts.json",
              {str(n):token_stream[:n] for n in cfg["benchmark"]["prompt_lengths"]})
    dump_json(out / "allocations" / "plans.json", plans)
    for name, plan in plans.items():
        if plan["kind"] == "prune":
            size = {n:m.weight.numel() for n,m in bundle.layers.items()}
            target = round(sum(size.values())*plan["target_sparsity"])
            dump_json(out / "allocations" / f"{name}.json",
                      dict(target_zeros=target, allocated_zeros=sum(plan["zeros"].values()),
                           projections={n:dict(weights=size[n], zeros=z, sparsity=z/size[n])
                                        for n,z in plan["zeros"].items()}))
            assert sum(plan["zeros"].values()) == target
        elif plan["kind"] == "quant":
            parts = {n:dict(bits=b, weights=bundle.layers[n].weight.numel(),
                            packed_bytes=packed_bytes(bundle.layers[n].weight.shape,b,c["group_size"],needs_compensation(n,plan["awq"])))
                     for n,b in plan["bits"].items()}
            total = bundle.counts["uncompressed_bytes"]+sum(v["packed_bytes"] for v in parts.values())
            dump_json(out / "allocations" / f"{name}.json",
                      dict(total_packed_bytes=total, uncompressed_bytes=bundle.counts["uncompressed_bytes"],
                           budget=plan.get("budget"), projections=parts))
    dump_json(directory / "prepared.json", dict(config=cfg, model=bundle.metadata))


@torch.inference_mode()
def apply(bundle, plan, artifacts):
    if plan["kind"] == "baseline":
        return
    for name, module in tqdm(bundle.layers.items(), desc="Compress projections", leave=False):
        module.weight.copy_(compressed_weight(module.weight, name, plan, artifacts, execution=True))


def evaluate(bundle, data, cfg, out, selected, overwrite):
    directory = out / "calibration"
    artifacts = torch.load(directory / "activation_stats.pt", map_location="cpu", weights_only=True)
    plans = json.loads((out / "allocations" / "plans.json").read_text())
    prompts = json.loads((directory / "benchmark_prompts.json").read_text())
    windows = {n:read_manifest(directory / f"{n}_windows.jsonl")
               if (directory / f"{n}_windows.jsonl").exists() else data.windows(n)
               for n in ("wikitext", "c4")}
    examples_path = directory / "hellaswag_examples.jsonl"
    examples = read_manifest(examples_path) if examples_path.exists() else data.hellaswag()
    ecfg = cfg["evaluation"]
    chunk = ecfg["logits_chunk"]
    for name in tqdm(selected or list(plans), desc="Compression experiments"):
        plan = plans[name]
        dest = out / "results" / name
        dest.mkdir(parents=True, exist_ok=True)
        file = dest / "metrics.json"
        if file.exists() and not overwrite and json.loads(file.read_text()).get("status") == "completed":
            continue
        result = dict(condition=name, plan=plan, status="running", model_revision=bundle.revision)
        dump_json(file, result)
        try:
            start = start_timer()
            bundle.restore()
            result["restore_seconds"] = elapsed(start)
            torch.cuda.reset_peak_memory_stats()
            start = start_timer()
            apply(bundle, plan, artifacts)
            result["compression_seconds"] = elapsed(start) if plan["kind"] != "baseline" else 0.
            result["compression_peak_allocated_gpu_bytes"] = memory()
            result["storage"] = accounting(bundle, plan, artifacts["group_size"])
            if plan["kind"] == "prune":
                result["mask_budget"] = dict(target_zeros=sum(plan["zeros"].values()),
                                             effective_zeros=result["storage"]["eligible_weights"]
                                             -result["storage"]["eligible_nonzeros"])
                result["mask_budget"]["matches"] = result["mask_budget"]["target_zeros"] == result["mask_budget"]["effective_zeros"]
            if "budget" in plan:
                result["byte_budget"] = dict(limit=plan["budget"]["budget_bytes"],
                                            packed=result["storage"]["total_packed_bytes"],
                                            matches=result["storage"]["total_packed_bytes"]<=plan["budget"]["budget_bytes"])
            if name == "FP16":
                start = start_timer()
                result["scoring_verification"] = verify_scoring(bundle, windows, examples, chunk)
                result["verification_seconds"] = elapsed(start)
            result["benchmark"] = benchmark(bundle, prompts, cfg["benchmark"])
            torch.cuda.reset_peak_memory_stats()
            start = start_timer()
            for suite, rows in windows.items():
                result[suite], scores = perplexity(bundle, rows, chunk, f"{name} {suite}")
                dump_jsonl(dest / f"{suite}.jsonl", scores)
                dump_json(file, result)
            n = ecfg["hellaswag_full"] if plan["full"] else ecfg["hellaswag_subset"]
            result["hellaswag"], scores = hellaswag(bundle, examples[:n], chunk, f"{name} HellaSwag")
            dump_jsonl(dest / "hellaswag.jsonl", scores)
            result["evaluation_seconds"] = elapsed(start)
            result["evaluation_peak_allocated_gpu_bytes"] = memory()
            result["status"] = "completed"
        except Exception as exc:
            result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
            tqdm.write(f"{name} failed: {exc}")
        dump_json(file, result)
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--stage", choices=["all","prepare","evaluate","analysis"], default="all")
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key, value in (("data_dir", args.data_dir), ("output_dir", args.output_dir)):
        if value is not None:
            cfg[key] = value
    out = Path(cfg["output_dir"])
    for sub in ("calibration","allocations","results","figures"):
        (out/sub).mkdir(parents=True, exist_ok=True)
    if args.stage == "analysis":
        from analysis import analyze
        analyze(out, cfg)
        return
    lock = json.loads((Path(cfg["data_dir"]) / cfg["revision_lock"]).read_text())
    cfg["revision"] = lock["revisions"]["model_base"]
    dump_json(out / "source_revisions.json", lock)
    prepared = out / "calibration" / "prepared.json"
    previous = json.loads(prepared.read_text()) if prepared.exists() else None
    if previous:
        assert previous["config"] == cfg, "Use a new output directory for a changed configuration."
    torch.set_float32_matmul_precision("highest")
    bundle = Model(cfg, revision=previous["model"]["revision"] if previous else None)
    data = Data(cfg, bundle.tokenizer)
    dump_json(out / "model_metadata.json", bundle.metadata)
    if args.stage in ("prepare","all") and previous is None:
        prepare(bundle, data, cfg, out)
    if args.stage in ("all","evaluate"):
        assert prepared.exists(), "Run --stage prepare first."
        evaluate(bundle, data, cfg, out, args.conditions, args.overwrite)
    if args.stage == "all":
        from analysis import analyze
        analyze(out, cfg)


if __name__ == "__main__":
    main()
