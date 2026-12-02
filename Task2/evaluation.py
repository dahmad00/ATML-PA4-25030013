import json
import re
from collections import Counter
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from tqdm import tqdm
from kv_cache import POLICIES,StoredCache,forward,layers_of,question_importance,sync
from data import retrieval_rows,encode_prompt


def append(path,row):
    with open(path,'a') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')


@torch.inference_mode()
def mqar_eval(model,data,cfg,meta,update,split,ks):
    model.eval()
    count=cfg['data']['dev_examples' if split=='dev' else 'test_examples']
    bs=cfg['training']['batch']
    device=cfg['device']
    for k in ks:
        for regime in ('near','far','mixed'):
            tensors=data.fixed(split,k,regime,count)
            for mask in ('native','window') if split=='test' and meta['architecture']=='dense' else ('native',):
                totals={}
                losses=0.
                path='outputs/predictions/mqar.jsonl'
                for start in tqdm(range(0,count,bs),desc=f'{split} K{k} {regime} {mask}',leave=False):
                    x,q,y,s,d=(v[start:start+bs].to(device) for v in tensors)
                    logits=model(x,q,None if mask=='native' else mask)
                    nll=F.cross_entropy(logits.flatten(0,1),(y-128).flatten(),reduction='none').reshape_as(y)
                    pred=logits.argmax(-1)+128
                    ok=pred.eq(y)
                    losses+=nll.sum().item()
                    for lo,hi in ((0,256),(0,32),(32,64),(64,128),(128,256)):
                        sel=(d>=lo)&(d<hi)
                        a,b=totals.get((lo,hi),(0,0))
                        totals[lo,hi]=(a+(ok&sel).sum().item(),b+sel.sum().item())
                    if split=='test':
                        append(path,dict(meta,update=update,mask=mask,test_k=k,regime=regime,start=start,
                                         query_positions=q.tolist(),source_positions=s.tolist(),distances=d.tolist(),
                                         targets=y.tolist(),predictions=pred.tolist(),nll=nll.tolist()))
                correct,n=totals[0,256]
                append(f'outputs/results/mqar_{split}.jsonl',dict(meta,update=update,mask=mask,test_k=k,regime=regime,
                       accuracy=correct/n,correct=correct,n=n,loss=losses/n,chance_label=1/64,chance_present=1/k,
                       distance=[dict(lo=lo,hi=hi,correct=a,n=b,accuracy=a/b if b else None)
                                 for (lo,hi),(a,b) in totals.items() if (lo,hi)!=(0,256)]))


def timed(fn):
    sync()
    t=time.perf_counter()
    out=fn()
    sync()
    return out,time.perf_counter()-t


def kl(p,q):
    p=p.log_softmax(-1)
    q=q.log_softmax(-1)
    return (p.exp()*(p-q)).sum(-1).mean().item()


@torch.inference_mode()
def evaluate_cache(cfg,model,tokenizer):
    c=cfg['cache']
    rows=list(retrieval_rows(cfg['data']))
    cells=Counter((r['context_length'],r['evidence_location'],r['distractors']) for r in rows)
    assert len(cells)==18 and all(n==10 for n in cells.values()) and len({r['id'] for r in rows})==180
    warmed=set()
    seen=set()
    path=Path('outputs/results/retrieval.jsonl')
    if path.exists():
        seen={(r['id'],r['policy']) for r in (json.loads(s) for s in path.read_text().splitlines()) if r.get('status')=='ok'}
    for row in tqdm(rows,desc='Retrieval prompts'):
        if all((row['id'],p) in seen for p in POLICIES):
            continue
        context,suffix,evidence,text=encode_prompt(row,tokenizer,cfg['data']['evidence_unit'],cfg['device'])
        length=context.size(1)
        gold=tokenizer.encode(row['answer'],add_special_tokens=False)
        bucket=row['context_length']
        if bucket not in warmed:
            dummy=layers_of(forward(model,context).past_key_values)
            warm_scores=question_importance(model,dummy,suffix)
            for p in POLICIES:
                warm=StoredCache(dummy,p,warm_scores,c['sinks'],c['recent'])
                z=warm.step(model,suffix,length)
                warm.step(model,z.argmax(-1),length+suffix.size(1))
                del warm,z
            del dummy,warm_scores
            warmed.add(bucket)
            sync()
        torch.cuda.reset_peak_memory_stats()
        pref,prefill=timed(lambda:forward(model,context))
        raw=layers_of(pref.past_key_values)
        del pref
        prefill_peak=torch.cuda.max_memory_allocated()
        reference=StoredCache(raw,'full')
        ref=reference.step(model,suffix,length)
        ref_logits=[ref]
        for j,t in enumerate(gold[:-1]):
            ref_logits.append(reference.step(model,torch.tensor([[t]],device=context.device),length+suffix.size(1)+j))
        del reference
        importance,score_time=timed(lambda:question_importance(model,raw,suffix))
        del raw
        for policy in tqdm(POLICIES,desc=row['id'],leave=False):
            if (row['id'],policy) in seen:
                continue
            base=dict(id=row['id'],policy=policy,status='ok',encoded_context=length,encoded_prompt=length+suffix.size(1),
                      question_tokens=suffix.size(1),context_length=row['context_length'],evidence_location=row['evidence_location'],
                      distractors=row['distractors'],answer=row['answer'],prefill_s=prefill,prefill_peak_allocated=prefill_peak)
            state=teacher=raw=logits=z=None
            try:
                torch.cuda.reset_peak_memory_stats()
                pref,prefill=timed(lambda:forward(model,context))
                raw=layers_of(pref.past_key_values)
                del pref
                base.update(prefill_s=prefill,prefill_peak_allocated=torch.cuda.max_memory_allocated())
                torch.cuda.reset_peak_memory_stats()
                state,encode_s=timed(lambda:StoredCache(raw,policy,importance,c['sinks'],c['recent']))
                krmse,vrmse=state.reconstruction(raw)
                fp16=state.fp16_positions
                retained=state.retained
                coverage=len(set(evidence)&set(retained))/len(evidence)
                high_coverage=len(set(evidence)&set(fp16))/len(evidence)
                selected=state.indices.tolist() if state.indices is not None else fp16
                selected_coverage=len(set(evidence)&set(selected))/len(evidence)
                initial=state.initial_bytes
                encode_peak=torch.cuda.max_memory_allocated()
                nll=teacher_kl=0.
                teacher=StoredCache(raw,policy,importance,c['sinks'],c['recent'])
                del raw
                raw=None
                z=teacher.step(model,suffix,length)
                for j,t in enumerate(gold):
                    nll-=z[0,-1].log_softmax(-1)[t].item()
                    teacher_kl+=kl(ref_logits[j],z)
                    if j<len(gold)-1:
                        z=teacher.step(model,torch.tensor([[t]],device=context.device),length+suffix.size(1)+j)
                del teacher,z
                torch.cuda.reset_peak_memory_stats()
                logits,question_s=timed(lambda:state.step(model,suffix,length))
                divergence=kl(ref,logits)
                question_bytes=state.bytes
                eos=model.generation_config.eos_token_id
                eos={eos} if isinstance(eos,int) else set(eos or [])
                decoded=[]
                token_times=[]
                for j in range(c['max_new_tokens']):
                    token=int(logits[0,-1].argmax().item())
                    decoded.append(token)
                    if token in eos or token==tokenizer.eos_token_id:
                        break
                    if j+1<c['max_new_tokens']:
                        logits,dt=timed(lambda:state.step(model,torch.tensor([[token]],device=context.device),length+suffix.size(1)+j))
                        token_times.append(dt)
                generated=tokenizer.decode(decoded,skip_special_tokens=True)
                match=re.search(r'(?<!\d)\d{5}(?!\d)',generated)
                extracted=match.group() if match else None
                record=dict(base,correct=extracted==row['answer'],extracted=extracted,nll=nll/len(gold),nll_sum=nll,nll_tokens=len(gold),
                            logit_kl=divergence,teacher_forced_kl=teacher_kl/len(gold),retained_evidence=coverage,fp16_evidence=high_coverage,explicit_selection_evidence=selected_coverage,k_rmse=krmse,v_rmse=vrmse,
                            budget_bytes=state.budget,packed_bytes=initial,full_bytes=state.original_bytes,
                            packed_fraction=initial/state.original_bytes,metadata_index_bytes=0 if state.indices is None else state.indices.numel()*4,
                            initial_fp16_tail_bytes=state.initial_tail_bytes,cache_after_question_bytes=question_bytes,
                            live_cache_bytes=state.bytes,net_decode_cache_growth_bytes=state.bytes-initial,
                            shared_uncompressed_suffix_bytes=2*state.channels*suffix.size(1),
                            shared_uncompressed_generated_bytes=2*state.channels*len(token_times),
                            encode_s=encode_s,encode_peak_allocated=encode_peak,score_s=score_time if policy in ('question','hybrid') else 0.,
                            question_s=question_s,decode_s=sum(token_times),decode_steps=len(token_times),
                            generated_tokens=len(decoded),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved())
                append('outputs/predictions/retrieval.jsonl',dict(id=row['id'],policy=policy,generated=generated,
                       generated_ids=decoded,answer=row['answer'],extracted=extracted,question=row['question']))
                append('outputs/cache_stats/retrieval.jsonl',dict(id=row['id'],policy=policy,evidence_positions=evidence,
                       retained_positions=retained,fp16_positions=fp16,explicit_selection=selected,budget_bytes=state.budget,packed_bytes=initial,live_cache_bytes=state.bytes,importance=importance.tolist() if policy in ('question','hybrid') else None,
                       context_ids=context[0].tolist() if policy=='full' else None,suffix_ids=suffix[0].tolist() if policy=='full' else None,
                       prompt=text if policy=='full' else None,source=row['source'],source_sha256=row['source_sha256'],spans=row['spans']))
                append(path,record)
                del state,logits
            except torch.cuda.OutOfMemoryError as e:
                append(path,dict(base,status='oom',error=str(e)))
                state=teacher=raw=logits=z=None
                torch.cuda.empty_cache()
        del ref,ref_logits,importance
