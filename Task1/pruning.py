import math

import torch


def zero_count(shape, sparsity):
    return round(math.prod(shape) * sparsity)


def scores(weight, norm=None):
    s = weight.float().abs()
    return s if norm is None else s * norm.to(weight.device)


def prune(weight, zeros, norm=None, structured=False):
    s = scores(weight, norm)
    out, width = weight.shape
    if structured:
        indices = s.view(out, -1, 4).argsort(dim=-1, stable=True)[..., :2]
        result = weight.clone().view(out, -1, 4)
        result.scatter_(-1, indices, 0)
        return result.view_as(weight)
    base, remainder = divmod(int(zeros), out)
    result = weight.clone()
    k = base + bool(remainder)
    if k:
        indices = s.argsort(dim=1, stable=True)[:, :k]
        if base:
            result.scatter_(1, indices[:, :base], 0)
        if remainder:
            result[:remainder].scatter_(1, indices[:remainder, base:k], 0)
    return result


def score_statistics(weight, norm):
    result = {}
    for name, score in (("magnitude", scores(weight)), ("wanda", scores(weight, norm))):
        log = score.clamp_min(1e-12).log10().clamp(-12, 8)
        result[name] = dict(hist=torch.histc(log, bins=80, min=-12, max=8).cpu().tolist(),
                            min=score.min().item(), max=score.max().item(),
                            mean=score.mean().item())
    result["log10_bin_edges"] = torch.linspace(-12, 8, 81).tolist()
    return result
