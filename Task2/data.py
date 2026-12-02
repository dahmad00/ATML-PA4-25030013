import re
import gzip
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path
import numpy as np
import torch


def read_jsonl(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        return [json.loads(s) for s in f if s.strip()]


def pick(row,*names):
    for name in names:
        if name is not None and name in row:
            return row[name]
    raise KeyError(f'Missing {names}; available fields: {list(row)}')


def load_module(path,root):
    sys.path[:0]=[str(root.resolve()),str(path.parent.resolve())]
    spec=importlib.util.spec_from_file_location('staff_mqar',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


class MQARData:
    def __init__(self,cfg):
        self.cfg=cfg
        self.root=Path(cfg['root'])
        paths=sorted(p for p in self.root.rglob('*.py') if 'mqar' in p.stem.lower() and 'test' not in p.stem.lower())
        path=self.root/cfg['mqar_generator'] if cfg['mqar_generator'] else next(iter(paths),None)
        if path is None:
            raise FileNotFoundError('Set data.mqar_generator to the supplied MQAR generator')
        mod=self.mod=load_module(path,self.root)
        names=['generate_example','generate_mqar_example','sample_mqar','sample_example','make_example','generate_mqar','generate_sequence','generate_mqar_batch','generate_batch','generate_dataset','generate','sample']
        self.fn=getattr(mod,cfg['mqar_callable']) if cfg['mqar_callable'] else next((getattr(mod,n) for n in names if callable(getattr(mod,n,None))),None)
        if self.fn is None:
            raise ValueError(f'Set data.mqar_callable; available: {[n for n in dir(mod) if callable(getattr(mod,n)) and not n.startswith("_")]}')
        self.sig=inspect.signature(self.fn)
        seeds=cfg['split_seeds'] or getattr(mod,'SPLIT_SEEDS',None) or getattr(mod,'SEEDS',None)
        if not isinstance(seeds,dict):
            seeds={s:getattr(mod,s.upper()+'_SEED',None) for s in ('train','dev','test')}
        self.seeds={s:next((seeds[n] for n in aliases if n in seeds and seeds[n] is not None),None)
                    for s,aliases in [('train',('train','training')),('dev',('dev','validation','val')),('test',('test','final_test'))]}
        if any(v is None for v in self.seeds.values()) and 'split' not in self.sig.parameters:
            raise ValueError('Set data.split_seeds to the staff-supplied train/dev/test seeds; do not invent new test splits')
        self.path=path
        self._eval={}
        self.staff_batch=any(n in self.sig.parameters for n in ('batch_size','n_examples','num_examples','n_sequences','num_sequences','num_samples','n_samples','n'))

    def metadata(self):
        return dict(generator=str(self.path),sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),callable=self.fn.__name__,signature=str(self.sig),split_seeds=self.seeds,stream='batch generator uses supplied seed at start=0; later batches/single examples use SeedSequence([split_seed,K,regime_index,start_or_index])')

    def batch(self,split,k,regime,start,count,device='cpu'):
        examples=[]
        base=self.seeds[split]
        indices=[start] if self.staff_batch else range(start,start+count)
        for i in indices:
            seed=int(base) if base is not None and self.staff_batch and i==0 else int(np.random.SeedSequence([int(base or 0),k,{'near':0,'far':1,'mixed':2}[regime],i]).generate_state(1)[0])
            rng=np.random.default_rng(seed)
            opts=dict(k=k,K=k,num_pairs=k,n_pairs=k,num_kv_pairs=k,num_associations=k,context_size=k,
                      regime=regime,distance_regime=regime,distance_mode=regime,mode=regime,
                      seq_len=256,sequence_length=256,length=256,T=256,L=256,vocab_size=256,window=64,W=64,
                      seed=seed,rng=rng,random_state=rng,split=('development' if split=='dev' else split),index=i,idx=i,example_id=i,
                      batch_size=count,n_examples=count,num_examples=count,n_sequences=count,num_sequences=count,num_samples=count,n_samples=count,n=count,offset=start,start=start)
            if base is None:
                opts={key:value for key,value in opts.items() if key not in ('seed','rng','random_state') or key in self.sig.parameters and self.sig.parameters[key].default is inspect.Parameter.empty}
            raw=self.fn(**{p:opts[p] for p in self.sig.parameters if p in opts})
            if self.staff_batch:
                examples.extend(normalize_mqar(r,k,regime) for r in split_batch(raw,count))
            else:
                examples.append(normalize_mqar(raw,k,regime))
        x,q,y,s,d=zip(*examples)
        return tuple(torch.as_tensor(np.stack(v),dtype=torch.long,device=device) for v in (x,q,y,s,d))

    def fixed(self,split,k,regime,count):
        key=(split,k,regime,count)
        if key not in self._eval:
            self._eval[key]=self.batch(split,k,regime,0,count)
            path=Path(f'outputs/results/mqar_{split}_k{k}_{regime}_selection.npz')
            np.savez_compressed(path,**{name:t.numpy().astype(np.int16) for name,t in zip(('tokens','query_positions','answers','source_positions','distances'),self._eval[key])})
        return self._eval[key]

    def validate(self):
        for name in ('check_invariants','validate_generator','test_invariants'):
            fn=getattr(self.mod,name,None)
            if callable(fn) and not inspect.signature(fn).parameters:
                fn()
        for split in ('train','dev','test'):
            for k in (4,8,16):
                for regime in ('near','far','mixed'):
                    _,_,_,_,distance=self.batch(split,k,regime,0,16)
                    if regime=='far':
                        assert len(torch.unique(distance))>1 and bool((distance%4!=0).any())
        return dict(self.metadata(),invariants='passed sampled train/dev/test examples; far distances vary and include nonmultiples of four')


def split_batch(raw,count):
    if isinstance(raw,list) and len(raw)==count and isinstance(raw[0],(dict,tuple)):
        return raw
    if isinstance(raw,tuple) and len(raw)==3 and isinstance(raw[2],dict):
        raw=dict(raw[2],tokens=raw[0],labels=raw[1])
    if isinstance(raw,tuple) and len(raw)==3 and isinstance(raw[2],list):
        return [dict(raw[2][i],tokens=raw[0][i],labels=raw[1][i]) for i in range(count)]
    if isinstance(raw,tuple) and len(raw)==5:
        raw=dict(zip(('tokens','query_positions','answers','source_positions','distances'),raw))
    if isinstance(raw,dict):
        batched={key:value for key,value in raw.items() if hasattr(value,'__len__') and not isinstance(value,(str,dict)) and len(value)==count}
        if batched:
            return [{key:value[i] for key,value in batched.items()} for i in range(count)]
    if count==1:
        return [raw]
    raise ValueError('Adapt split_batch to the staff generator batch format')


def normalize_mqar(raw,k,regime):
    if isinstance(raw,list) and len(raw)==1:
        raw=raw[0]
    if isinstance(raw,tuple):
        # Common staff interface: tokens, labels, metadata.
        if len(raw)==3 and isinstance(raw[2],dict):
            raw=dict(raw[2],tokens=raw[0],labels=raw[1])
        elif len(raw)==5:
            raw=dict(zip(('tokens','query_positions','answers','source_positions','distances'),raw))
        elif len(raw)==2 and isinstance(raw[1],dict):
            raw=dict(raw[1],tokens=raw[0])
        else:
            raise ValueError('Adapt normalize_mqar to the staff generator tuple format')
    x=np.asarray(pick(raw,'tokens','input_ids','inputs','input','x','sequence')).reshape(-1)
    meta=raw.get('query_metadata',raw.get('queries',raw.get('metadata')))
    if isinstance(meta,list) and meta and isinstance(meta[0],dict):
        q=np.array([pick(m,'query_position','query_pos','position') for m in meta])
        y=np.array([pick(m,'answer_id','answer','value') for m in meta])
        s=np.array([pick(m,'source_position','source_pos','key_position','key_pos') for m in meta])
    else:
        labels=np.asarray(pick(raw,'answers','answer_ids','target_values','labels','targets','y','values')).reshape(-1)
        if len(labels)==256:
            q=np.flatnonzero((labels>=128)&(labels<=191))
            y=labels[q]
        else:
            q=np.asarray(pick(raw,'query_positions','query_pos','query_indices','queries')).reshape(-1)
            y=labels
        # Source positions are recoverable exactly from the known key-value prefix, never from query position.
        source={int(x[j]):j for j in range(0,2*k,2)}
        s=np.array([source[int(x[j])] for j in q])
    d=q-s
    assert len(x)==256 and len(q)==k and len(set(q))==k and min(q)>=2*k
    assert len(set(x[:2*k:2]))==k and len(set(x[1:2*k:2]))==k
    assert np.all((x[:2*k:2]>=64)&(x[:2*k:2]<=127)) and np.all((x[1:2*k:2]>=128)&(x[1:2*k:2]<=191))
    assert np.all(x[q]==x[s]) and np.all(y==x[s+1])
    filler=np.delete(x,np.r_[np.arange(2*k),q])
    assert np.all((filler>=2)&(filler<=63))
    assert regime!='near' or np.all(d<64)
    assert regime!='far' or np.all((d>=128)&(d<=250))
    return x,q,y,s,d


def retrieval_rows(cfg):
    root=Path(cfg['root'])
    paths=sorted(p for p in root.rglob('*.jsonl') if 'retrieval' in str(p.relative_to(root)).lower() and not any(x in p.stem.lower() for x in ('dev','train','calibration')))
    path=root/cfg['retrieval'] if cfg['retrieval'] else next((p for p in paths if len(read_jsonl(p))==180),None)
    if path is None:
        raise FileNotFoundError('Set data.retrieval to the supplied 180-case final retrieval JSONL')
    rows=read_jsonl(path)
    assert len(rows)==180, f'Expected frozen 180 prompts, got {len(rows)}'
    fields=cfg['retrieval_fields']
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    for i,r in enumerate(rows):
        r={**r.get('metadata',{}),**r}
        prompt=pick(r,fields['prompt'],'messages','prompt','text','input','context')
        messages=prompt if isinstance(prompt,list) else None
        tail=prompt[r['evidence_char_end']:]
        matches=list(re.finditer(r'(?im)^\s*(?:final question|question|query|task)\s*:',tail))
        if not matches:
            matches=list(re.finditer(r'(?m)^[^\n]*\?[^\n]*',tail))
        if matches:
            question=tail[matches[-1].start():].strip()
        else:
            question=tail.strip().split('\n\n')[-1]
        if isinstance(prompt,list):
            prompt=next(m['content'] for m in reversed(prompt) if m['role']=='user')
        if question not in prompt:
            prompt=cfg.get('prompt_template','{context}\n\n{question}').format(context=prompt,question=question)
            if messages:
                next(m for m in reversed(messages) if m['role']=='user')['content']=prompt
        answer=str(pick(r,fields['answer'],'answer','gold_answer','target_code','code','target','gold_code'))
        spans=[(r['evidence_char_start'],r['evidence_char_end'])]
        if isinstance(spans,dict):
            spans=[spans]
        if len(spans)==2 and isinstance(spans[0],(int,float)):
            spans=[spans]
        spans=[(int(pick(s,'start','char_start','token_start','start_char','start_token')),int(pick(s,'end','char_end','token_end','end_char','end_token'))) if isinstance(s,dict) else tuple(s) for s in spans]
        yield dict(id=str(r.get(fields.get('id') or 'id',r.get('case_id',i))),prompt=prompt,messages=messages,question=question,answer=answer,spans=spans,
                   context_length=pick(r,fields.get('context_length'),'context_length','context_tokens','length','length_bucket','context_len','approx_context_tokens'),
                   evidence_location=pick(r,fields.get('evidence_location'),'evidence_location','evidence_position','position','location'),
                   distractors=pick(r,fields.get('distractors'),'distractors','num_distractors','distractor_count','n_distractors'),
                   source=str(path),source_sha256=digest)


def encode_prompt(row,tokenizer,unit,device):
    text=tokenizer.apply_chat_template(row['messages'] or [dict(role='user',content=row['prompt'])],tokenize=False,add_generation_prompt=True)
    prefix=text.index(row['prompt'])
    boundary=prefix+row['prompt'].rindex(row['question'])
    enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    offsets=enc['offset_mapping']
    cut=next(i for i,(a,b) in enumerate(offsets) if b>boundary)
    if unit=='char':
        evidence=[i for i,(a,b) in enumerate(offsets[:cut]) if any(a<end+prefix and b>start+prefix for start,end in row['spans'])]
    elif unit=='token':
        evidence=sorted({i for start,end in row['spans'] for i in range(start,end) if i<cut})
    else:
        raise ValueError('evidence_unit must be char or token (chat-token coordinates)')
    assert evidence and cut>72
    ids=torch.tensor(enc['input_ids'],device=device)[None]
    return ids[:,:cut],ids[:,cut:],evidence,text


def inspect_data(cfg):
    root=Path(cfg['root'])
    for p in sorted(root.rglob('*')):
        if p.is_file() and ('mqar' in p.name.lower() or 'retrieval' in p.name.lower() or 'seed' in p.name.lower()):
            print(p.relative_to(root))
            if p.suffix=='.jsonl':
                with p.open() as f:
                    row=json.loads(f.readline())
                print('  fields:',list(row))
            elif p.suffix=='.py':
                print('  functions:',[s.strip() for s in p.read_text().splitlines() if s.startswith('def ') or 'SEED' in s and '=' in s][:30])
