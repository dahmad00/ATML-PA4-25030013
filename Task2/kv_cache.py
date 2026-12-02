import math
import time
import torch
from quantization import QuantizedLayer,uniform_bytes,nbytes,full_bytes

POLICIES=('full','sink_recent','question','int4_token','int4_channel','hybrid')


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def layers_of(cache):
    return [(layer.keys,layer.values) for layer in cache.layers]


def cache_of(layers):
    from transformers import DynamicCache
    return DynamicCache(layers)


def forward(model,ids,layers=None,absolute=0,logits_to_keep=1):
    physical=0 if layers is None else layers[0][0].size(-2)
    pos=torch.arange(physical,physical+ids.size(1),device=ids.device)
    rotary=torch.arange(absolute,absolute+ids.size(1),device=ids.device)[None].expand(ids.size(0),-1)
    return model(input_ids=ids,past_key_values=None if layers is None else cache_of(layers),
                 position_ids=rotary,cache_position=pos,use_cache=True,logits_to_keep=logits_to_keep)


def select(scores,length,n,sinks=8,recent=64):
    device=scores.device
    safe=torch.cat([torch.arange(sinks,device=device),torch.arange(length-recent,length,device=device)])
    middle=torch.arange(sinks,length-recent,device=device)
    keep=middle[scores[middle].argsort(descending=True)[:n-safe.numel()]]
    return torch.cat([safe,keep]).sort().values


@torch.inference_mode()
def question_importance(model,context,suffix):
    from transformers.models.qwen2.modeling_qwen2 import rotate_half
    length=context[0][0].size(-2)
    projected={}
    hooks=[layer.self_attn.q_proj.register_forward_hook(lambda m,i,o,j=j:projected.__setitem__(j,o))
           for j,layer in enumerate(model.model.layers)]
    try:
        out=forward(model,suffix,context,length)
    finally:
        for hook in hooks:
            hook.remove()
    pos=torch.arange(length,length+suffix.size(1),device=suffix.device)[None]
    cos,sin=model.model.rotary_emb(model.model.embed_tokens(suffix),pos)
    scores=torch.zeros(length,device=suffix.device,dtype=torch.float32)
    for j,(k,_) in enumerate(layers_of(out.past_key_values)):
        h=model.config.num_attention_heads
        q=projected[j].reshape(1,suffix.size(1),h,-1).transpose(1,2)
        q=q*cos[:,None]+rotate_half(q)*sin[:,None]
        kk=k.repeat_interleave(h//k.size(1),dim=1)
        s=q.float()@kk.float().transpose(-1,-2)/math.sqrt(k.size(-1))
        mask=torch.arange(k.size(-2),device=k.device)[None,:]>pos[0,:,None]
        scores+=s.masked_fill(mask,-torch.inf).softmax(-1)[...,:length].mean((0,1,2))
    return scores/len(context)


class StoredCache:
    def __init__(self,layers,policy,scores=None,sinks=8,recent=64):
        self.policy=policy
        self.length=layers[0][0].size(-2)
        self.channels=full_bytes(layers)//(2*self.length)
        self.budget=uniform_bytes(self.length,self.channels,4)
        self.original_bytes=full_bytes(layers)
        self.indices=None
        self.high=[]
        self.chunks=[]
        self.tail=[]
        self.bits=2 if policy=='hybrid' else 4
        self.layout='token' if policy=='int4_token' else 'channel'
        device=layers[0][0].device
        ids=torch.arange(self.length,device=device)
        self.fp16_positions=ids.tolist()
        self.retained=self.fp16_positions
        if policy=='full':
            self.high=list(layers)
        elif policy in ('sink_recent','question'):
            n=min(self.length,self.budget//(2*self.channels+4))
            if n>=self.length:
                self.high=list(layers)
            else:
                rank=ids.float() if policy=='sink_recent' else scores
                keep=select(rank,self.length,n,sinks,recent)
                self.indices=keep.int()
                self.fp16_positions=self.retained=keep.tolist()
                self.high=[(k.index_select(-2,keep),v.index_select(-2,keep)) for k,v in layers]
        else:
            if policy=='hybrid':
                n=max(n for n in range(sinks+recent,self.length+1)
                      if 2*self.channels*n+4*n+uniform_bytes(self.length-n,self.channels,2)<=self.budget)
                keep=select(scores,self.length,n,sinks,recent)
                self.indices=keep.int()
                mask=torch.ones(self.length,dtype=torch.bool,device=device)
                mask[keep]=False
                low=ids[mask]
                self.high=[(k.index_select(-2,keep),v.index_select(-2,keep)) for k,v in layers]
                rest=[(k.index_select(-2,low),v.index_select(-2,low)) for k,v in layers]
            else:
                keep=ids[:0]
                low=ids
                rest=layers
            nlow=low.numel()
            end=nlow//64*64
            self.fp16_positions=torch.cat([keep,low[end:]]).sort().values.tolist()
            self.tail=[(k[...,end:,:].contiguous().clone(),v[...,end:,:].contiguous().clone()) for k,v in rest]
            if end:
                self.chunks.append([QuantizedLayer(k[...,:end,:],v[...,:end,:],self.bits,self.layout) for k,v in rest])
        self.initial_bytes=self.bytes
        self.initial_tail_bytes=full_bytes(self.tail)
        if policy!='full':
            assert self.initial_bytes<=self.budget

    @property
    def bytes(self):
        return full_bytes(self.high)+full_bytes(self.tail)+sum(q.bytes for chunk in self.chunks for q in chunk)+(nbytes(self.indices) if self.indices is not None else 0)

    @property
    def quantized(self):
        return self.policy in ('int4_token','int4_channel','hybrid')

    def decode(self):
        if not self.quantized:
            return self.high
        parts=[self.high] if self.high else []
        parts += [[q.decode() for q in chunk] for chunk in self.chunks]
        parts.append(self.tail)
        return [tuple(torch.cat(xs,dim=-2) for xs in zip(*layer)) for layer in zip(*parts)]

    def append(self,new):
        if not self.quantized:
            self.high=[(torch.cat((k,a),-2),torch.cat((v,b),-2)) for (k,v),(a,b) in zip(self.high,new)]
            return
        self.tail=[(torch.cat((k,a),-2),torch.cat((v,b),-2)) for (k,v),(a,b) in zip(self.tail,new)]
        n=self.tail[0][0].size(-2)//64*64
        if n:
            self.chunks.append([QuantizedLayer(k[...,:n,:],v[...,:n,:],self.bits,self.layout) for k,v in self.tail])
            self.tail=[(k[...,n:,:].contiguous().clone(),v[...,n:,:].contiguous().clone()) for k,v in self.tail]

    def step(self,model,ids,absolute):
        layers=self.decode()
        out=forward(model,ids,layers,absolute)
        n=ids.size(1)
        self.append([(k[...,-n:,:],v[...,-n:,:]) for k,v in layers_of(out.past_key_values)])
        return out.logits.float()

    def reconstruction(self,original):
        if not self.quantized:
            return None,None
        # Quantized positions follow the sorted complement of the explicit FP16 selection.
        if self.policy=='hybrid':
            mask=torch.ones(self.length,device=original[0][0].device,dtype=torch.bool)
            mask[self.indices.long()]=False
            order=torch.cat([self.indices.long(),mask.nonzero().flatten()])
        else:
            order=torch.arange(self.length,device=original[0][0].device)
        err=[0.,0.]
        den=[0,0]
        for a,b in zip(original,self.decode()):
            for i,(x,y) in enumerate(zip(a,b)):
                diff=x.index_select(-2,order).float()-y.float()
                err[i]+=diff.square().sum().item()
                den[i]+=diff.numel()
        return tuple(math.sqrt(a/b) for a,b in zip(err,den))
