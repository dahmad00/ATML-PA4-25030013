import time

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from pruning import prune, score_statistics, zero_count
from quantization import BITS, awq_scale, reconstruct


@torch.inference_mode()
def collect(bundle, windows, rows_per_sequence, desc):
    stats = {n: dict(sq=torch.zeros(m.in_features, device=bundle.device),
                     absolute=torch.zeros(m.in_features, device=bundle.device), x=[])
             for n, m in bundle.layers.items()}
    positions = []

    def capture(name):
        def hook(module, args):
            x = args[0].reshape(-1, module.in_features).detach()
            f = x.float()
            state = stats[name]
            state["sq"] += f.square().sum(0)
            state["absolute"] += f.abs().sum(0)
            state["x"].append(x[indices].cpu())
        return hook

    handles = [m.register_forward_pre_hook(capture(n)) for n, m in bundle.layers.items()]
    count = 0
    try:
        for row in tqdm(windows, desc=desc):
            ids = torch.tensor([row["tokens"]], device=bundle.device)
            indices = ((torch.arange(rows_per_sequence, device=bundle.device) + .5)
                       * ids.shape[1] / rows_per_sequence).long()
            positions.append(dict(id=row["id"], ordinal=row["ordinal"], positions=indices.tolist()))
            bundle.model.model(input_ids=ids, use_cache=False)
            count += ids.numel()
    finally:
        for handle in handles:
            handle.remove()
    return {n: dict(norm=s["sq"].sqrt().cpu(), mean_abs=(s["absolute"] / count).cpu(),
                    rms=(s["sq"] / count).sqrt().cpu(), x=torch.cat(s["x"]), input_tokens=count)
            for n, s in stats.items()}, positions


def reference_output(x, weight):
    return F.linear(x.float(), weight.float())


def error(x, weight, reference):
    difference = reference_output(x, weight) - reference
    sse = difference.square().sum().item()
    energy = reference.square().sum().item()
    return dict(sse=sse, energy=energy, mse=sse/reference.numel(),
                relative_mse=sse/max(energy, 1e-20))


@torch.inference_mode()
def probes(bundle, stats, config):
    group = config["group_size"]
    sensitivity, quant_error, scales, diagnostics = {}, {}, {}, {}
    for n, module in tqdm(bundle.layers.items(), desc="Sensitivity and AWQ scale search"):
        w = module.weight
        state = stats[n]
        x = state["x"].to(w.device)
        norm = state["norm"].to(w.device)
        ref = reference_output(x, w)
        pruning = {}
        for rate in sorted({0.25, 0.5, 0.75, config["pruning_probe"]}):
            for method in ("P1", "P2"):
                t = time.perf_counter()
                pruned = prune(w, zero_count(w.shape, rate), norm if method == "P2" else None)
                pruning[f"{method}_{int(rate*100)}"] = dict(error(x, pruned, ref),
                                                           seconds=time.perf_counter()-t)
        pruning["P3_2of4"] = error(x, prune(w, w.numel()//2, norm, structured=True), ref)
        sensitivity[n] = pruning[f"P2_{int(config['pruning_probe']*100)}"]["relative_mse"]
        qresults, scales[n], quant_error[n] = {}, {}, {}
        for bits in BITS:
            t = time.perf_counter()
            uniform = dict(error(x, reconstruct(w, bits, group), ref), seconds=time.perf_counter()-t)
            t = time.perf_counter()
            grid, best = [], None
            for alpha in config["awq_alphas"]:
                scale = awq_scale(state["mean_abs"], alpha).to(w.device)
                distorted = error(x, reconstruct(w, bits, group, scale), ref)
                entry = dict(alpha=alpha, **distorted)
                grid.append(entry)
                if best is None or entry["relative_mse"] < best["relative_mse"]:
                    best, best_scale = entry, scale
            search_seconds = time.perf_counter()-t
            full = F.linear(x.float() / best_scale.float(), w.float() * best_scale.float())
            preservation = ((full-ref).square().sum()/ref.square().sum().clamp_min(1e-20)).item()
            assert preservation < 1e-8, (n, bits, preservation)
            scales[n][bits] = best_scale.cpu()
            quant_error[n][bits] = best["relative_mse"]
            qresults[bits] = dict(uniform=uniform, awq=best, grid=grid,
                                 fp32_rescaling_relative_mse=preservation, search_seconds=search_seconds)
        diagnostics[n] = dict(shape=list(w.shape), pruning=pruning, quantization=qresults,
                              scores=score_statistics(w, norm), input_tokens=state["input_tokens"],
                              reconstruction_rows=len(x))
    return sensitivity, quant_error, scales, diagnostics


@torch.inference_mode()
def reconstruction_diagnostics(bundle, stats, plans, artifacts, compressed_weight, desc):

    by_condition = {name: {} for name in plans if name != "FP16"}
    for n, module in tqdm(bundle.layers.items(), desc=desc):
        w = module.weight
        x = stats[n]["x"].to(w.device)
        ref = reference_output(x, w)
        for name in by_condition:
            transformed = compressed_weight(w, n, plans[name], artifacts)
            by_condition[name][n] = error(x, transformed, ref)
    return by_condition


@torch.inference_mode()
def verify_folding(bundle, stats, scales):
    errors = {}
    for name, down in tqdm(bundle.layers.items(), desc="Check AWQ MLP folding"):
        if not name.endswith(".down_proj"):
            continue
        up_name = name.replace(".down_proj", ".up_proj")
        gate = bundle.layers[name.replace(".down_proj", ".gate_proj")]
        up = bundle.layers[up_name]
        assert up.bias is None and down.in_features == up.out_features
        x = stats[up_name]["x"][:4].to(bundle.device).float()
        gate_output = F.silu(F.linear(x, gate.weight.float()))
        ref = F.linear(gate_output * F.linear(x, up.weight.float()), down.weight.float())
        errors[name] = {}
        for b, scale in scales[name].items():
            s = scale.to(bundle.device).float()
            scaled_up = F.linear(x, up.weight.float()/s[:,None])
            rescaled = F.linear(gate_output*scaled_up, down.weight.float()*s)
            rel = ((rescaled-ref).square().sum()/ref.square().sum().clamp_min(1e-20)).item()
            assert rel < 1e-8, (name,b,rel)
            errors[name][b] = rel
    return errors
