import argparse

import torch

from benchmark import benchmark
from data import prompts, supplied_banks
from distillation import train
from evaluation import answer_accuracy, prefix_metrics
from generation import own_bank, speculative_bank
from model import eos_ids, load, load_draft, metadata, prompt_ids, tokenizers
from utils import config, labels, out, read_rows, save, seed_all, write_rows
from validation import cache_tests, markov


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["validate","train","banks","evaluate","benchmark","analysis","all"])
    p.add_argument("--config",default="config.yaml")
    p.add_argument("--label",default="all")
    args = p.parse_args()
    c = config(args.config)
    if args.stage=="analysis":
        from analysis import analyze
        analyze(c)
        return
    seed_all(c["seed"])
    selected = labels(c) if args.label=="all" else labels(c)[1:] if args.label=="trained" else [args.label]
    if any(label not in labels(c) for label in selected):
        p.error(f"Unknown label: {args.label}")
    if args.stage in ("validate","all"):
        markov(c)
    teacher = load(c,"teacher")
    tok, student_tok = tokenizers(c)
    eos = eos_ids(tok,teacher)
    tests = prompts(c,"test")
    for r in tests:
        assert prompt_ids(tok,r["prompt"]) == prompt_ids(student_tok,r["prompt"])
    probe = [prompt_ids(tok,r["prompt"]) for r in [*tests[:2],*tests[-2:]]]
    if args.stage in ("validate","all"):
        draft = load(c,"student")
        assert teacher.config.vocab_size==draft.config.vocab_size
        assert eos==eos_ids(student_tok,draft)
        metadata(c,teacher,draft,tok)
        cache_tests(c,teacher,draft,tok,tests,eos)
        if args.stage=="all" and "original" in selected:
            benchmark(c,teacher,draft,tok,tests,eos,"original")
        del draft
        torch.cuda.empty_cache()
    if args.stage in ("train","all"):
        rows = prompts(c,"train")
        for r in rows:
            assert prompt_ids(tok,r["prompt"])==prompt_ids(student_tok,r["prompt"])
        for label in selected:
            if label!="original":
                method,seed = label.rsplit("_",1)
                train(c,teacher,tok,rows,eos,method,int(seed))
    if args.stage in ("banks","all"):
        bank = supplied_banks(c,tests,tok)
        if not any(r["bank"] == "speculative" for r in bank):
            draft = load(c,"student")
            bank.extend(speculative_bank(c,teacher,draft,tok,tests,eos,bank))
            write_rows(out(c,"prefix_banks/supplied.jsonl"),bank)
            del draft
            torch.cuda.empty_cache()
        for label in selected:
            if label=="original":
                continue
            draft,merge = load_draft(c,label,probe=probe)
            save(out(c,f"results/merge_{label}.json"),merge)
            own_bank(c,draft,tok,tests,eos,label)
            del draft
            torch.cuda.empty_cache()
    if args.stage in ("evaluate","all"):
        bank = read_rows(out(c,"prefix_banks/supplied.jsonl"))
        for label in labels(c)[1:]:
            bank.extend(read_rows(out(c,f"prefix_banks/{label}.jsonl")))
        for label in selected:
            draft,_ = load_draft(c,label)
            prefix_metrics(c,teacher,draft,bank,label)
            answer_accuracy(c,draft,tok,tests,eos,label)
            del draft
            torch.cuda.empty_cache()
    if args.stage in ("benchmark","all"):
        for label in selected:
            if args.stage=="all" and label=="original":
                continue
            draft, info = load_draft(c,label,probe=probe)
            if info:
                save(out(c,f"results/merge_benchmark_{label}.json"),info)
            benchmark(c,teacher,draft,tok,tests,eos,label)
            del draft
            torch.cuda.empty_cache()
        wrapper_label = f"off_policy_{c['seeds'][0]}"
        if wrapper_label in selected:
            draft,_ = load_draft(c,wrapper_label,merge=False)
            benchmark(c,teacher,draft,tok,tests,eos,wrapper_label+"_unmerged",wrapper=True)
            del draft
            torch.cuda.empty_cache()
    if args.stage=="all":
        from analysis import analyze
        analyze(c)


if __name__=="__main__":
    main()
