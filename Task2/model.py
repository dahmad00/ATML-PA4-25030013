import math
import torch
from torch import nn
from attention import operator


class Block(nn.Module):
    def __init__(self, cfg, name):
        super().__init__()
        w, h = cfg['width'], cfg['heads']
        self.h, self.d = h, w//h
        self.norm1, self.norm2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.out = nn.Linear(w,3*w), nn.Linear(w,w)
        self.mlp = nn.Sequential(nn.Linear(w,cfg['mlp_multiplier']*w), nn.GELU(), nn.Linear(cfg['mlp_multiplier']*w,w))
        self.cfg, self.name = cfg, name

    def forward(self,x,mask=None):
        b,t,w=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(b,t,3,self.h,self.d).permute(2,0,3,1,4)
        a=operator(mask or self.name,self.cfg)(q,k,v)
        x=x+self.out(a.transpose(1,2).reshape(b,t,w))
        return x+self.mlp(self.norm2(x))


class MQARModel(nn.Module):
    def __init__(self,cfg,name):
        super().__init__()
        w=cfg['width']
        self.embed=nn.Embedding(cfg['vocab'],w)
        p=torch.arange(cfg['length'])[:,None]
        a=p*torch.exp(-math.log(10000)*torch.arange(0,w,2)/w)
        pos=torch.stack((a.sin(),a.cos()),-1).flatten(1)
        self.register_buffer('pos',pos,persistent=False)
        self.blocks=nn.ModuleList(Block(cfg,name) for _ in range(cfg['layers']))
        self.norm,self.head=nn.LayerNorm(w),nn.Linear(w,64)

    def forward(self,x,queries,mask=None):
        x=self.embed(x)+self.pos[:x.size(1)]
        for layer in self.blocks:
            x=layer(x,mask)
        return self.head(self.norm(x[torch.arange(x.size(0),device=x.device)[:,None],queries]))


def load_qwen(cfg,device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import model_info
    name,rev=cfg['model'],cfg['revision']
    revision=model_info(name,revision=rev).sha if rev=='main' else rev
    tokenizer=AutoTokenizer.from_pretrained(name,revision=revision)
    model=AutoModelForCausalLM.from_pretrained(name,revision=revision,dtype=torch.float16,attn_implementation='sdpa').to(device).eval()
    return model,tokenizer,revision
