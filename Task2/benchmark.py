import gc
import json
import time
from pathlib import Path
import torch
from tqdm import tqdm
from attention import dense,tiled,sdpa,operator,theoretical
from validation import output_grad,compare
from kv_cache import StoredCache,forward,sync


def write(path,row):
    with open(path,'a') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')


def measure(fn,warmup,reps,device):
    for _ in range(warmup):
        out=fn()
        del out
    sync()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    allocated_start=torch.cuda.memory_allocated() if device.startswith('cuda') else None
    times=[]
    for _ in range(reps):
        sync()
        start=time.perf_counter()
        out=fn()
        sync()
        times.append((time.perf_counter()-start)*1000)
        del out
    return dict(milliseconds=sum(times)/len(times),samples_ms=times,repetitions=reps,allocated_start_bytes=allocated_start,
                peak_increment_bytes=torch.cuda.max_memory_allocated()-allocated_start if device.startswith('cuda') else None,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if device.startswith('cuda') else None)


def backend(fn,device):
    activities=[torch.profiler.ProfilerActivity.CPU]
    if device.startswith('cuda'):
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as prof:
        with torch.no_grad():
            fn()
        sync()
    names=[e.key for e in prof.key_averages() if 'scaled_dot_product' in e.key and 'aten::' in e.key]
    return ','.join(names) or 'explicit operator (no SDPA)'


def clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def bench_a(cfg):
    a,device=cfg['attention'],cfg['device']
    path=Path('outputs/results/attention_bench.jsonl')
    path.unlink(missing_ok=True)
    for L in tqdm(a['lengths'],desc='Part A lengths'):
        torch.manual_seed(cfg['seed']+L)
        x0=[torch.randn(a['batch'],a['heads'],L,a['head_dim'],device=device) for _ in range(3)]
        upstream=torch.randn_like(x0[0])
        ref=None
        if L<=a['reference_max_length']:
            try:
                ref=output_grad(dense,x0,upstream)
            except torch.cuda.OutOfMemoryError:
                clear()
        for dtype_name in a['dtypes']:
            dtype=getattr(torch,dtype_name)
            inputs=[x.to(dtype) for x in x0]
            # FP32 reference uses the exact rounded inputs of each dtype.
            if ref is not None and dtype!=torch.float32:
                try:
                    ref_dtype=output_grad(dense,[x.float() for x in inputs],upstream.to(dtype).float())
                except torch.cuda.OutOfMemoryError:
                    ref_dtype=None
                    clear()
            else:
                ref_dtype=ref
            for name,fn in tqdm([('dense',dense),('sdpa',sdpa),*[(f'tiled_{t}',lambda q,k,v,t=t:tiled(q,k,v,t)) for t in a['tiles']]],desc=dtype_name,leave=False):
                base=dict(length=L,dtype=dtype_name,operator=name)
                fidelity=None
                if ref_dtype is not None:
                    try:
                        fidelity=compare(fn,inputs,upstream,ref_dtype)
                    except (RuntimeError,NotImplementedError) as e:
                        fidelity={'error':str(e)}
                        clear()
                def fwd():
                    with torch.no_grad():
                        return fn(*inputs)
                for phase in ('forward','forward_backward'):
                    try:
                        # Extremely large tiled autograd graphs may exceed the available GPU memory;
                        # record the failure rather than silently dropping a condition.
                        test=fwd if phase=='forward' else lambda:output_grad(fn,inputs,upstream)
                        stats=measure(test,a['warmup'],a['repetitions'],device)
                        write(path,dict(base,phase=phase,status='ok',backend=backend(fwd,device) if name=='sdpa' else 'explicit',
                                        fidelity=fidelity,**stats))
                    except (RuntimeError,NotImplementedError) as e:
                        write(path,dict(base,phase=phase,status='oom' if 'out of memory' in str(e).lower() else 'unsupported',error=str(e),fidelity=fidelity))
                    finally:
                        clear()
            del inputs,ref_dtype
        del x0,upstream,ref
        clear()


def bench_b(cfg):
    a,m,c,device=cfg['attention'],cfg['model'],cfg['training'],cfg['device']
    path=Path('outputs/results/mqar_resources.jsonl')
    path.unlink(missing_ok=True)
    for L in tqdm(c['inference_lengths'],desc='MQAR inference lengths'):
        torch.manual_seed(cfg['seed']+L)
        q,k,v=[torch.randn(a['batch'],m['heads'],L,m['width']//m['heads'],device=device) for _ in range(3)]
        for name in ('dense','window','dilated','linear','intervention'):
            row=theoretical(name,L,m['heads'],m['width']//m['heads'],m['window'],m['dilation'],m['layers'])
            row['batch']=a['batch']
            fn=operator('linear' if name=='intervention' else name,m)
            try:
                def call():
                    with torch.no_grad():
                        return fn(q,k,v)
                write(path,dict(row,status='ok',backend=backend(call,device),**measure(call,a['warmup'],a['repetitions'],device)))
            except (RuntimeError,NotImplementedError) as e:
                write(path,dict(row,status='oom' if 'out of memory' in str(e).lower() else 'unsupported',error=str(e)))
            clear()


@torch.inference_mode()
def bench_c(cfg,model,tokenizer):
    a,c,device=cfg['attention'],cfg['cache'],cfg['device']
    path=Path('outputs/results/cache_bench.jsonl')
    path.unlink(missing_ok=True)
    conf=model.config
    d=getattr(conf,'head_dim',conf.hidden_size//conf.num_attention_heads)
    for b in tqdm(c['benchmark_batches'],desc='KV packing batches'):
        for L in c['benchmark_lengths']:
            torch.manual_seed(cfg['seed']+L+b)
            try:
                layers=[tuple(torch.randn(b,conf.num_key_value_heads,L,d,device=device,dtype=torch.float16) for _ in range(2))
                        for _ in range(conf.num_hidden_layers)]
                scores=torch.rand(L,device=device)
                ids=torch.full((b,1),tokenizer.encode('1',add_special_tokens=False)[0],device=device,dtype=torch.long)
                for p in tqdm(('full','int4_token','int4_channel','hybrid'),desc=f'B={b} L={L}',leave=False):
                    base=dict(batch=b,length=L,policy=p)
                    try:
                        s=StoredCache(layers,p,scores,c['sinks'],c['recent'])
                        for phase,fn in [('encode',lambda:StoredCache(layers,p,scores,c['sinks'],c['recent'])),
                                         ('unpack',s.decode),('decode_step',lambda:forward(model,ids,s.decode(),L))]:
                            try:
                                stats=measure(fn,a['warmup'],a['repetitions'],device)
                                write(path,dict(base,phase=phase,packed_bytes=s.bytes,full_bytes=s.original_bytes,status='ok',**stats))
                            except (RuntimeError,NotImplementedError) as e:
                                write(path,dict(base,phase=phase,status='oom' if 'out of memory' in str(e).lower() else 'unsupported',error=str(e)))
                        del s
                    except (RuntimeError,NotImplementedError) as e:
                        write(path,dict(base,status='oom' if 'out of memory' in str(e).lower() else 'unsupported',error=str(e)))
                    clear()
                del layers
            except torch.cuda.OutOfMemoryError as e:
                write(path,dict(batch=b,length=L,status='oom',error=str(e)))
            clear()
