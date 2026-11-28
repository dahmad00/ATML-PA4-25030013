import random

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers

PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eligible(model):
    return {name: module for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
            and name.startswith("model.layers.")
            and name.rsplit(".", 1)[-1] in PROJECTIONS}


def parameter_counts(model, layers):
    seen, counts = set(), {"total": 0, "eligible": 0, "fp16_bytes": 0,
                           "uncompressed_bytes": 0}
    compressed = {id(layer.weight) for layer in layers.values()}
    for p in model.parameters():
        key = (p.untyped_storage().data_ptr(), p.storage_offset(), p.numel())
        if key in seen:
            continue
        seen.add(key)
        size = p.numel() * p.element_size()
        counts["total"] += p.numel()
        counts["fp16_bytes"] += size
        if id(p) in compressed:
            counts["eligible"] += p.numel()
        else:
            counts["uncompressed_bytes"] += size
    assert len(layers) == 7 * model.config.num_hidden_layers
    assert counts["eligible"] == sum(m.weight.numel() for m in layers.values())
    return counts


class Model:
    def __init__(self, config, revision=None):
        seed_everything(config["seed"])
        repo = config["model"]
        cfg = AutoConfig.from_pretrained(repo, revision=revision or config["revision"])
        self.revision = cfg._commit_hash or revision or config["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=self.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, revision=self.revision, dtype=torch.float16,
            attn_implementation=config["attention_backend"]).eval().to(config["device"])
        self.layers = eligible(self.model)
        self.original = {name: m.weight.detach().to("cpu", copy=True) for name, m in self.layers.items()}
        self.counts = parameter_counts(self.model, self.layers)
        self.device = next(self.model.parameters()).device
        self.metadata = dict(model=repo, revision=self.revision,
                             tokenizer=self.tokenizer.name_or_path,
                             tokenizer_class=type(self.tokenizer).__name__,
                             torch=torch.__version__, transformers=transformers.__version__,
                             cuda=torch.version.cuda, device=str(self.device),
                             gpu=torch.cuda.get_device_name(self.device),
                             compute_capability=list(torch.cuda.get_device_capability(self.device)),
                             sdpa_backends=dict(flash=torch.backends.cuda.flash_sdp_enabled(),
                                                efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                                                math=torch.backends.cuda.math_sdp_enabled()),
                             dtype="float16", attention_backend=self.model.config._attn_implementation,
                             tied_embeddings=self.model.get_input_embeddings().weight.data_ptr()
                             == self.model.get_output_embeddings().weight.data_ptr(),
                             parameters=self.counts,
                             projections={n: list(m.weight.shape) for n, m in self.layers.items()},
                             seed=config["seed"])

    @torch.inference_mode()
    def restore(self):
        for name, module in self.layers.items():
            module.weight.copy_(self.original[name])
