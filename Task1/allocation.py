import math

import numpy as np

from quantization import BITS, needs_compensation, packed_bytes


def allocate_sparsity(shapes, sensitivity, target, bounds):
    names = list(shapes)
    size = np.array([math.prod(shapes[n]) for n in names], dtype=np.int64)
    importance = np.array([sensitivity[n] for n in names])
    priority = 1 / np.sqrt(np.maximum(importance, 1e-12))
    lo, hi = bounds
    minimum, maximum = np.ceil(lo * size).astype(np.int64), np.floor(hi * size).astype(np.int64)
    budget = round(target * int(size.sum()))
    a, b = 0., hi / priority.min()
    for _ in range(80):
        mid = (a + b) / 2
        desired = np.clip(mid * priority * size, minimum, maximum)
        if desired.sum() < budget:
            a = mid
        else:
            b = mid
    desired = np.clip(b * priority * size, minimum, maximum)
    zeros = np.floor(desired).astype(np.int64)
    remainder = budget - int(zeros.sum())
    for i in np.argsort(-(desired - zeros), kind="stable"):
        if remainder and zeros[i] < maximum[i]:
            zeros[i] += 1
            remainder -= 1
    assert remainder == 0 and int(zeros.sum()) == budget
    return {n: int(z) for n, z in zip(names, zeros)}


def allocate_bits(shapes, errors, target, group_size, excluded_bytes):
    cost = {n: {b: packed_bytes(shape, b, group_size, needs_compensation(n, True)) for b in BITS}
            for n, shape in shapes.items()}
    budget = excluded_bytes + sum(c[target] for c in cost.values())
    bits = dict.fromkeys(shapes, min(BITS))
    used = excluded_bytes + sum(cost[n][b] for n, b in bits.items())
    upgrades = []
    while True:
        candidates = []
        for n, current in bits.items():
            for b in BITS:
                delta = cost[n][b] - cost[n][current]
                gain = errors[n][current] - errors[n][b]
                if b > current and gain > 0 and used + delta <= budget:
                    candidates.append((gain / delta, n, b, delta, gain))
        if not candidates:
            break
        ratio, n, b, delta, gain = max(candidates)
        upgrades.append(dict(projection=n, from_bits=bits[n], to_bits=b, added_bytes=delta,
                             predicted_gain=gain, gain_per_byte=ratio))
        bits[n] = b
        used += delta
    assert used <= budget
    return bits, dict(budget_bytes=budget, packed_bytes=used,
                      unused_bytes=budget-used, upgrades=upgrades)
