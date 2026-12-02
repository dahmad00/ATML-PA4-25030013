from collections import defaultdict
import random
import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

from generation import rollout, teacher_pool
from model import adapter_path, init_lora, load
from utils import append, now, out, save, seed_all, tensor


def train(c, teacher, tok, rows, eos, method, seed):
    label = f"{method}_{seed}"
    seed_all(seed)
    start = now()
    student = init_lora(c, load(c, "student"))
    params = [p for p in student.parameters() if p.requires_grad]
    hp = c["training"]
    optim = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    pool = {}
    costs = defaultdict(float)
    costs["initialization"] = now()-start
    if method == "off_policy":
        t = now()
        pool = {r["id"]: r for r in teacher_pool(c, teacher, tok, rows, eos, seed)}
        costs["teacher_generation"] = now()-t
    order = {k: [r for r in rows if r["category"] == k] for k in hp["quotas"]}
    for k in order:
        random.Random(seed).shuffle(order[k])
    used = dict.fromkeys(order, 0)
    cursor = dict.fromkeys(order, 0)
    total = sum(hp["quotas"].values())
    seen = accumulated = step = skipped = presentation = 0
    loss_sum = 0.0
    update_target = min(hp["update_tokens"], total)
    logs = out(c, f"logs/{label}.jsonl")
    presentations = out(c, f"rollouts/{label}_train.jsonl")
    for path in (logs, presentations):
        path.write_text("")
    optim.zero_grad(set_to_none=True)
    bar = tqdm(total=total, desc=label, unit="tok")
    while seen < total:
        for cat in order:
            remaining = hp["quotas"][cat]-used[cat]
            if remaining == 0:
                continue
            row = order[cat][cursor[cat] % len(order[cat])]
            cursor[cat] += 1
            t = now()
            if method == "on_policy":
                student.eval()
                record = rollout(student, tok, row, hp["caps"][cat], eos, seed*100000+presentation)
                costs["student_generation"] += now()-t
            else:
                record = dict(pool[row["id"]])
            response = record["response_ids"][:remaining]
            count = len(response)
            record.update(presentation=presentation, teacher_scored_tokens=count,
                          scored_response_ids=response, quota_truncation=count<len(record["response_ids"]))
            append(presentations, record)
            presentation += 1
            offset = 0
            student.train()
            while offset < count:
                n = min(count-offset, update_target-accumulated)
                ids = tensor(record["prompt_ids"]+response[:offset+n-1])
                t = now()
                with torch.no_grad():
                    p = teacher(ids, use_cache=False, logits_to_keep=n).logits.float()
                    p = F.log_softmax(p, dim=-1)
                costs["teacher_scoring"] += now()-t
                t = now()
                with torch.autocast("cuda", dtype=torch.float16):
                    q = student(ids, use_cache=False, logits_to_keep=n).logits.float()
                loss = F.kl_div(F.log_softmax(q, dim=-1), p, reduction="sum", log_target=True)
                scaler.scale(loss/update_target).backward()
                loss_sum += loss.detach().item()
                del p, q, loss
                costs["student_forward_backward"] += now()-t
                offset += n
                seen += n
                accumulated += n
                used[cat] += n
                bar.update(n)
                if accumulated == update_target:
                    t = now()
                    scaler.unscale_(optim)
                    norm = torch.nn.utils.clip_grad_norm_(params, hp["clip"])
                    before = scaler.get_scale()
                    scaler.step(optim)
                    scaler.update()
                    overflow = scaler.get_scale() < before
                    skipped += int(overflow)
                    step += 1
                    optim.zero_grad(set_to_none=True)
                    costs["optimizer"] += now()-t
                    append(logs, dict(update=step, tokens=seen, category_tokens=dict(used),
                        update_tokens=accumulated, loss=loss_sum/accumulated if math.isfinite(loss_sum) else None, lr=hp["lr"],
                        grad_norm=float(norm) if torch.isfinite(norm) else None, overflow=overflow,
                        seconds=now()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated()))
                    bar.set_postfix(loss=f"{loss_sum/accumulated:.4f}", updates=step)
                    accumulated = 0
                    loss_sum = 0.0
                    update_target = min(hp["update_tokens"], total-seen)
    bar.close()
    student.save_pretrained(adapter_path(c, label))
    save(out(c, f"results/training_{label}.json"), dict(label=label, seed=seed, method=method,
        quota=used, updates=step, skipped_updates=skipped, successful_updates=step-skipped,
        presentations=presentation, adapter_parameters=sum(p.numel() for p in params),
        total_parameters=sum(p.numel() for p in student.parameters()),
        seconds=now()-start, peak_gpu_bytes=torch.cuda.max_memory_allocated(), costs=dict(costs)))
    del student, optim
    torch.cuda.empty_cache()
