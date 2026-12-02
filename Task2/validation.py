import torch
import torch.nn.functional as F
from attention import dense,tiled,sdpa,linear,sparse
from quantization import pack,unpack
from kv_cache import StoredCache,forward,layers_of


def errors(a,b):
    diff=(a.float()-b.float()).abs()
    return dict(max_abs=diff.max().item(),rmse=diff.square().mean().sqrt().item(),
                relative_l2=(diff.norm()/b.float().norm().clamp_min(1e-12)).item())


def output_grad(fn,inputs,upstream):
    q,k,v=[x.detach().requires_grad_(True) for x in inputs]
    out=fn(q,k,v)
    grads=torch.autograd.grad(out,(q,k,v),upstream.to(out.dtype))
    return out.detach(),tuple(g.detach() for g in grads)


def compare(fn,inputs,upstream,reference):
    out,grad=output_grad(fn,inputs,upstream)
    return dict(output=errors(out,reference[0]),gradients={n:errors(a,b) for n,a,b in zip('qkv',grad,reference[1])},
                finite=bool(torch.isfinite(out).all() and all(torch.isfinite(g).all() for g in grad)))


def validate_attention(device):
    torch.manual_seed(6304)
    result=[]
    for dtype in (torch.float32,torch.float16):
        for scale in (1.,20.):
            x=[(torch.randn(2,4,97,32,device=device)*scale).to(dtype) for _ in range(3)]
            upstream=torch.randn(x[0].shape,device=device)
            ref=output_grad(dense,[a.float() for a in x],upstream)
            for name,fn in [('dense',dense),('sdpa',sdpa),*[(f'tiled_{t}',lambda q,k,v,t=t:tiled(q,k,v,t)) for t in (16,32,64,128)]]:
                try:
                    r=compare(fn,x,upstream,ref)
                    changed=[a.clone() for a in x]
                    changed[1][...,49:,:]+=10
                    changed[2][...,49:,:]-=10
                    causal=errors(fn(*x)[...,:49,:],fn(*changed)[...,:49,:])
                    result.append(dict(operator=name,dtype=str(dtype),scale=scale,causality=causal,**r))
                except (RuntimeError,NotImplementedError) as e:
                    result.append(dict(operator=name,dtype=str(dtype),scale=scale,status='unsupported',error=str(e)))
    q,k,v=[torch.randn(1,4,97,32,device=device) for _ in range(3)]
    kernel=((F.elu(q)+1)@(F.elu(k)+1).transpose(-1,-2)).tril()
    ref=kernel@v/(kernel.sum(-1,keepdim=True)+1e-6)
    result.append(dict(operator='linear',output=errors(linear(q,k,v),ref)))
    for name,fn in [('window',sparse),('dilated',lambda q,k,v:sparse(q,k,v,mixed=True)),('linear',linear)]:
        target=fn(q,k,v)
        k2,v2=k.clone(),v.clone()
        k2[...,49:,:]+=20
        v2[...,49:,:]-=20
        result.append(dict(operator=name,causality=errors(target[...,:49,:],fn(q,k2,v2)[...,:49,:])))
    return result


@torch.inference_mode()
def validate_cache(model,tokenizer,cfg):
    device=next(model.parameters()).device
    ids=tokenizer('A simple cache correctness example. The next number is',return_tensors='pt').input_ids.to(device)
    split=ids.size(1)//2
    direct=forward(model,ids,logits_to_keep=ids.size(1)).logits.float()[:,split:]
    pref=forward(model,ids[:,:split])
    state=StoredCache(layers_of(pref.past_key_values),'full')
    # Validate full retention by reconstructing a separate DynamicCache without changing any entry.
    rebuilt=StoredCache([(k.clone(),v.clone()) for k,v in state.decode()],'full')
    actual=forward(model,ids[:,split:],rebuilt.decode(),split,logits_to_keep=ids.size(1)-split).logits.float()
    r=dict(split=errors(actual,direct),finite=bool(torch.isfinite(actual).all()),tokens=[])
    torch.testing.assert_close(actual,direct,atol=cfg['validation_atol'],rtol=cfg['validation_rtol'])
    a=actual[:,-1:]
    b=direct[:,-1:]
    rebuilt=StoredCache(layers_of(forward(model,ids).past_key_values),'full')
    for j in range(8):
        t=a.argmax(-1)
        r['tokens'].append(dict(step=j,token=int(t.item()),reference=int(b.argmax(-1).item()),error=errors(a,b)))
        assert torch.equal(t,b.argmax(-1))
        ids=torch.cat([ids,t],1)
        a=rebuilt.step(model,t,ids.size(1)-1)
        b=forward(model,ids).logits.float()
        torch.testing.assert_close(a,b,atol=cfg['validation_atol'],rtol=cfg['validation_rtol'])
    for bits in (2,4):
        values=torch.arange(64,device=device).remainder(1<<bits).byte()
        assert torch.equal(unpack(pack(values,bits),bits).byte(),values)
    # Synthetic layout, residual, append and exact packed accounting.
    layers=[tuple(torch.randn(1,2,1025,128,device=device,dtype=torch.float16) for _ in range(2))]
    scores=torch.rand(1025,device=device)
    cache_checks=[]
    for policy in ('full','sink_recent','question','int4_token','int4_channel','hybrid'):
        s=StoredCache(layers,policy,scores)
        before=s.decode()[0][0].size(-2)
        s.append([(k[...,:64,:],v[...,:64,:]) for k,v in layers])
        assert s.decode()[0][0].size(-2)==before+64
        cache_checks.append(dict(policy=policy,initial_bytes=s.initial_bytes,budget=s.budget,live_bytes=s.bytes))
    r['packed_checks']=cache_checks
    return r
