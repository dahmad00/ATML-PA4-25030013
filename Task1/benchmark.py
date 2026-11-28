import math
import statistics
import time

import torch
from tqdm.auto import tqdm

from quantization import needs_compensation, storage


def sync():
    torch.cuda.synchronize()


def start_timer():
    sync()
    return time.perf_counter()


def elapsed(start):
    sync()
    return time.perf_counter() - start


def memory():
    return torch.cuda.max_memory_allocated()


@torch.inference_mode()
def accounting(bundle, plan, group_size):
    counts = bundle.counts
    rows = {}
    eligible = counts["eligible"]
    for name, module in tqdm(bundle.layers.items(), desc="Storage accounting", leave=False):
        w = module.weight
        n = w.numel()
        nnz = int(torch.count_nonzero(w))
        kind = plan["kind"]
        if kind == "prune":
            parts = dict(mask_bytes=math.ceil(n/8), value_bytes=2*nnz)
            nominal = 16
        elif kind == "quant":
            nominal = plan["bits"][name]
            parts = storage(w.shape, nominal, group_size, needs_compensation(name, plan["awq"]))
        else:
            nominal, parts = 16, dict(value_bytes=2*n)
        rows[name] = dict(shape=list(w.shape), weights=n, nonzeros=nnz, nominal_bits=nominal,
                          packed_bytes=sum(parts.values()), **parts)
        if plan.get("structured"):
            groups = n//4
            rows[name]["structured_pattern_bytes"] = math.ceil(3*groups/8)
            rows[name]["structured_value_bytes"] = 4*groups
    nnz = sum(r["nonzeros"] for r in rows.values())
    packed = counts["uncompressed_bytes"] + sum(r["packed_bytes"] for r in rows.values())
    result = dict(eligible_weights=eligible, eligible_nonzeros=nnz, nonzero_fraction=nnz/eligible,
                sparsity=1-nnz/eligible, dense_fp16_bytes=counts["fp16_bytes"],
                uncompressed_bytes=counts["uncompressed_bytes"], total_packed_bytes=packed,
                compression_ratio=counts["fp16_bytes"]/packed,
                nominal_bits_per_eligible_weight=(16*nnz/eligible if plan["kind"]=="prune" else
                    sum(r["weights"]*r["nominal_bits"] for r in rows.values())/eligible),
                effective_packed_bits_per_eligible_weight=(packed-counts["uncompressed_bytes"])*8/eligible,
                estimate=plan["kind"]!="baseline", execution="dense FP16 (original)" if plan["kind"]=="baseline" else "dense FP16 (zeroed or dequantized weights)",
                representation=("bitmask + FP16 nonzeros (per-projection byte alignment)" if plan["kind"] == "prune"
                                else ("group-packed integer codes + FP16 scales + UINT8 zero points"
                                      + (" + FP16 channel scales (down_proj folded into up_proj group scales)"
                                         if plan.get("awq") else ""))
                                if plan["kind"] == "quant" else "dense FP16"),
                projections=rows)
    if plan.get("structured"):
        result["structured_2of4_packed_bytes"] = counts["uncompressed_bytes"] + sum(
            r["structured_pattern_bytes"]+r["structured_value_bytes"] for r in rows.values())
        result["structured_representation"] = "3-bit index of 2-of-4 pattern + two FP16 values per quartet"
    return result


@torch.inference_mode()
def benchmark(bundle, prompts, config):
    model = bundle.model
    torch.cuda.reset_peak_memory_stats()
    output = {}
    for length in config["prompt_lengths"]:
        ids = torch.tensor([prompts[str(length)]], device=bundle.device)
        prefill, decode = [], []
        runs = config["warmups"] + config["repetitions"]
        for i in tqdm(range(runs), desc=f"Latency {length}", leave=False):
            t = start_timer()
            result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            p = elapsed(t)
            cache = result.past_key_values
            token = result.logits[:, -1:].argmax(-1)
            del result
            t = start_timer()
            for _ in range(config["decode_tokens"]):
                result = model(input_ids=token, past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                token = result.logits[:, -1:].argmax(-1)
            d = elapsed(t)
            del result, cache, token
            if i >= config["warmups"]:
                prefill.append(p)
                decode.append(d)
        output[str(length)] = dict(prefill_seconds=prefill, decode_seconds=decode,
                                   prefill_median_seconds=statistics.median(prefill),
                                   prefill_mean_seconds=statistics.mean(prefill),
                                   decode_median_seconds=statistics.median(decode),
                                   decode_mean_seconds=statistics.mean(decode),
                                   decode_ms_per_token=1000*statistics.median(decode)/config["decode_tokens"],
                                   decode_tokens_per_second=config["decode_tokens"]/statistics.median(decode),
                                   warmups=config["warmups"], repetitions=config["repetitions"],
                                   decode_tokens=config["decode_tokens"], batch_size=1)
    return dict(lengths=output, peak_allocated_gpu_bytes=memory(),
                timing_unit="seconds", timing="CUDA synchronized wall-clock; fixed greedy cache decode")
