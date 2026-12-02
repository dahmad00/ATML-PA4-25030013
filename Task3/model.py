import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import now, out, save, tensor


def tokenizers(c):
    t = AutoTokenizer.from_pretrained(c["teacher"], revision=c["teacher_revision"])
    s = AutoTokenizer.from_pretrained(c["student"], revision=c["student_revision"])
    assert t.get_vocab() == s.get_vocab()
    return t, s


def prompt_ids(tok, prompt):
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def eos_ids(tok, model):
    ids = model.generation_config.eos_token_id
    return set(ids if isinstance(ids, list) else [ids]) | {tok.eos_token_id}


def load(c, role):
    return AutoModelForCausalLM.from_pretrained(
        c[role], revision=c[f"{role}_revision"], torch_dtype=torch.float16,
        attn_implementation=c["attention_backend"],
    ).cuda().eval().requires_grad_(False)


def init_lora(c, student):
    p = c["lora"]
    model = get_peft_model(student, LoraConfig(
        r=p["r"], lora_alpha=p["alpha"], lora_dropout=p["dropout"],
        target_modules=p["targets"], bias="none", task_type="CAUSAL_LM"
    ))
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return model


def adapter_path(c, label):
    return out(c, f"checkpoints/{label}")


def load_draft(c, label, merge=True, probe=None):
    base = load(c, "student")
    if label == "original":
        return base, {}
    model = PeftModel.from_pretrained(base, adapter_path(c, label)).eval()
    if not merge:
        return model, {}
    with torch.inference_mode():
        batch = [tensor(ids) for ids in probe] if probe is not None else []
        before = [model(x,use_cache=False,logits_to_keep=1).logits.float() for x in batch]
        start = now()
        model = model.merge_and_unload().eval()
        info = {"merge_seconds": now() - start}
        if before:
            errors = [(a-model(x,use_cache=False,logits_to_keep=1).logits.float()).abs()
                      for a,x in zip(before,batch)]
            info.update(max_abs_logit_error=max(e.max().item() for e in errors),
                        mean_abs_logit_error=sum(e.sum().item() for e in errors)/sum(e.numel() for e in errors),
                        probe_prompt_ids=probe, compared_logits=sum(e.numel() for e in errors))
    return model, info


def metadata(c, teacher, student, tok):
    save(out(c, "results/environment.json"), {
        "teacher": c["teacher"], "student": c["student"],
        "teacher_revision": teacher.config._commit_hash,
        "student_revision": student.config._commit_hash,
        "tokenizer": tok.name_or_path, "tokenizer_init": str(tok.init_kwargs),
        "eos_ids": sorted(eos_ids(tok, teacher)), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "precision": "FP16",
        "attention_backend": c["attention_backend"],
        "teacher_parameters": sum(p.numel() for p in teacher.parameters()),
        "student_parameters": sum(p.numel() for p in student.parameters()),
        "config": c,
    })
