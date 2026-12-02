import math
import torch
import torch.nn.functional as F


def dense(q, k, v):
    d = q.size(-1)
    s = q.float() @ k.float().transpose(-1, -2) / math.sqrt(d)
    mask = torch.ones(s.shape[-2:], device=q.device, dtype=torch.bool).tril()
    return (s.masked_fill(~mask, -torch.inf).softmax(-1) @ v.float()).to(q.dtype)


def tiled(q, k, v, tile=128):
    n, d = q.shape[-2:]
    result = []
    for i in range(0, n, tile):
        qi = q[..., i:i+tile, :].float()
        shape = (*qi.shape[:-1], 1)
        m = qi.new_full(shape, -torch.inf)
        l = qi.new_zeros(shape)
        o = torch.zeros_like(qi)
        rows = torch.arange(i, min(i+tile, n), device=q.device)[:, None]
        for j in range(0, min(i+tile, n), tile):
            kj, vj = k[..., j:j+tile, :].float(), v[..., j:j+tile, :].float()
            cols = torch.arange(j, min(j+tile, n), device=q.device)
            s = (qi @ kj.transpose(-1, -2) / math.sqrt(d)).masked_fill(cols > rows, -torch.inf)
            new_m = torch.maximum(m, s.amax(-1, keepdim=True))
            p = (s-new_m).exp()
            a = (m-new_m).exp()
            l, o, m = a*l+p.sum(-1, keepdim=True), a*o+p@vj, new_m
        result.append(o/l)
    return torch.cat(result, -2).to(q.dtype)


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def sparse_mask(t, device, window=64, dilation=4, mixed=False):
    p = torch.arange(t, device=device)
    delta = p[:, None]-p[None, :]
    local = (delta >= 0) & (delta < window)
    if not mixed:
        return local
    dil = (delta >= 0) & (delta < window*dilation) & (delta % dilation == 0)
    return torch.stack([local, local, dil, dil])[None]


def sparse(q, k, v, window=64, dilation=4, mixed=False):
    mask = sparse_mask(q.size(-2), q.device, window, dilation, mixed)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def linear(q, k, v, chunk=32, eps=1e-6):
    q, k = F.elu(q.float())+1, F.elu(k.float())+1
    dtype = v.dtype
    v = v.float()
    d = q.size(-1)
    s = q.new_zeros((*q.shape[:2], d, d))
    z = q.new_zeros((*q.shape[:2], d, 1))
    out = []
    for i in range(0, q.size(-2), chunk):
        a, b, c = q[..., i:i+chunk, :], k[..., i:i+chunk, :], v[..., i:i+chunk, :]
        weights = (a @ b.transpose(-1, -2)).tril()
        out.append((a@s + weights@c)/(a@z + weights.sum(-1, keepdim=True)+eps))
        s = s + b.transpose(-1, -2)@c
        z = z + b.sum(-2).unsqueeze(-1)
    return torch.cat(out, -2).to(dtype)


def operator(name, cfg):
    if name == 'dense':
        return sdpa
    if name in ('window', 'dilated'):
        return lambda q,k,v: sparse(q,k,v,cfg['window'],cfg['dilation'],name=='dilated')
    return lambda q,k,v: linear(q,k,v,cfg['linear_chunk'])


def theoretical(name, t, h=4, d=32, w=64, dilation=4, layers=2):
    local = sum(min(i+1,w) for i in range(t))
    dil = sum(min(i//dilation+1,w) for i in range(t))
    pairs = {'dense': h*t*(t+1)//2, 'window': h*local,
             'dilated': h//2*(local+dil), 'linear': None, 'intervention': None}[name]
    if name in ('linear','intervention'):
        state = h*d*(d+1)*4
    elif name=='dilated':
        state = 2*d*4*(h//2*min(t,w)+h//2*min(t,(w-1)*dilation+1))
    else:
        state = 2*h*d*(t if name=='dense' else min(t,w))*4
    return dict(architecture=name,length=t,pairs_per_layer=pairs,pairs_total=None if pairs is None else pairs*layers,
                state_bytes_per_layer=state,state_bytes_total=state*layers,
                mean_candidates_per_head=None if pairs is None else pairs/(h*t),
                max_candidates_per_head=None if pairs is None else (t if name=='dense' else min(t,w)),
                actual_mask='dense boolean' if name in ('window','dilated') else None,
                linear_chunk=32 if name in ('linear','intervention') else None,
                state_note='FP32 hypothetical recurrent decoding state, per sequence; actual forward allocation measured separately')
