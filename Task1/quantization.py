import math

import torch
import torch.nn.functional as F

BITS = (2, 3, 4, 8)


def quantize(weight, bits, group_size=128):
    rows, cols = weight.shape
    pad = (-cols) % group_size
    grouped = F.pad(weight.float(), (0, pad)).reshape(rows, -1, group_size)
    low = grouped.amin(-1, keepdim=True).clamp(max=0)
    high = grouped.amax(-1, keepdim=True).clamp(min=0)
    levels = 2 ** bits - 1
    scale = ((high - low) / levels).clamp_min(2 ** -24).half()
    s = scale.float()
    zero = (-low / s).round().clamp(0, levels).to(torch.uint8)
    q = ((grouped / s).round() + zero.float()).clamp(0, levels).to(torch.uint8)
    return q, scale.squeeze(-1), zero.squeeze(-1)


def dequantize(q, scale, zero, cols):
    return ((q.float() - zero.unsqueeze(-1).float()) * scale.unsqueeze(-1).float()).flatten(1)[:, :cols]


def reconstruct(weight, bits, group_size=128, channel_scale=None, row_divisor=None, compensate=True):
    w = weight.float()
    if channel_scale is not None:
        w = w * channel_scale.to(w.device).float()
    q, s, z = quantize(w, bits, group_size)
    if row_divisor is not None:
        s = (s.float() / row_divisor.to(w.device).float()[:, None]).clamp_min(2**-24).half()
    result = dequantize(q, s, z, weight.shape[1])
    if channel_scale is not None and compensate:
        result /= channel_scale.to(w.device).float()
    return result.to(weight.dtype)


def awq_scale(mean_abs, alpha):
    scale = mean_abs.float().clamp_min(1e-6).pow(alpha)
    scale /= (scale.min() * scale.max()).sqrt()
    return scale.clamp(1e-3, 1e3).half()


def pack(q, bits):
    flat = q.flatten(0, -2).to(torch.int64)
    n, g = flat.shape
    padded = F.pad(flat, (0, (-g) % 8)).view(n, -1, 8)
    shifts = torch.arange(8, device=q.device) * bits
    words = (padded << shifts).sum(-1)
    offsets = 8 * torch.arange(bits, device=q.device)
    packed = ((words.unsqueeze(-1) >> offsets) & 255).to(torch.uint8).flatten(1)
    return packed[:, :math.ceil(g * bits / 8)].contiguous()


def unpack(packed, bits, group_size=128):
    n = packed.shape[0]
    bytes_ = F.pad(packed.to(torch.int64), (0, (-packed.shape[1]) % bits)).view(n, -1, bits)
    offsets = 8 * torch.arange(bits, device=packed.device)
    words = (bytes_ << offsets).sum(-1)
    shifts = torch.arange(8, device=packed.device) * bits
    q = ((words.unsqueeze(-1) >> shifts) & (2 ** bits - 1)).to(torch.uint8)
    return q.flatten(1)[:, :group_size]


def storage(shape, bits, group_size=128, awq=False):
    rows, cols = shape
    groups = rows * math.ceil(cols / group_size)
    return dict(code_bytes=groups * math.ceil(group_size * bits / 8),
                scale_bytes=groups * 2, zero_point_bytes=groups,
                compensation_bytes=cols * 2 if awq else 0)


def packed_bytes(shape, bits, group_size=128, awq=False):
    return sum(storage(shape, bits, group_size, awq).values())


def needs_compensation(name, awq):
    return awq and not name.endswith(".down_proj")


def packing_diagnostic(weight, group_size):
    results = {}
    for bits in BITS:
        q, scale, zero = quantize(weight[:2, :group_size+3], bits, group_size)
        codes = pack(q, bits)
        restored = unpack(codes, bits, group_size).view_as(q)
        assert torch.equal(q, restored)
        expected = storage(weight[:2, :group_size+3].shape, bits, group_size)
        actual = dict(code_bytes=codes.numel(), scale_bytes=scale.numel()*2,
                      zero_point_bytes=zero.numel(), compensation_bytes=0)
        assert actual == expected
        results[bits] = dict(roundtrip=True, **actual)
    return results
