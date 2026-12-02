import json
import time
import gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from model import MQARModel
from data import MQARData
from intervention import curriculum,train_regime
from evaluation import mqar_eval


def append_json(path,row):
    with open(path,'a') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')


def runs():
    return [('dense',k,'mixed') for k in (4,8,16)]+[('dense',16,'near')]+[('window',k,'near') for k in (4,8,16)]+[('window',16,'mixed')]+[('linear',k,'mixed') for k in (4,8,16)]+[('dilated',k,'mixed') for k in (4,16)]+[('intervention',16,'curriculum')]


def lr_at(step,c):
    if step<=c['warmup']:
        return c['lr']*step/c['warmup']
    f=(step-c['warmup'])/(c['updates']-c['warmup'])
    return c['lr']*(1-f*(1-c['final_lr_fraction']))


def train_all(cfg,selection=None):
    c,device=cfg['training'],cfg['device']
    data=MQARData(cfg['data'])
    result=Path('outputs/results')
    (result/'mqar_data.json').write_text(json.dumps(data.validate(),indent=2))
    ckpt=Path('outputs/checkpoints/latest.pt')
    done_path=result/'mqar_completed.jsonl'
    done={json.loads(s)['run'] for s in done_path.read_text().splitlines()} if done_path.exists() else set()
    for architecture,k,regime in tqdm(runs(),desc='MQAR architectures'):
        if selection and architecture not in selection:
            continue
        plan=None
        if architecture=='intervention':
            rows=[json.loads(s) for s in (result/'mqar_dev.jsonl').read_text().splitlines()]
            plan=curriculum(rows,c['intervention_updates'])
            (result/'intervention_plan.json').write_text(json.dumps(plan,indent=2))
        for seed in c['seeds']:
            run=f'{architecture}_k{k}_{regime}_s{seed}'
            if run in done:
                continue
            model=opt=None
            try:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model=MQARModel(cfg['model'],'linear' if architecture=='intervention' else architecture).to(device)
                opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
                start=0
                if ckpt.exists():
                    saved=torch.load(ckpt,map_location='cpu',weights_only=True)
                    if saved['run']==run:
                        model.load_state_dict(saved['model'])
                        opt.load_state_dict(saved['optimizer'])
                        start=saved['update']
                    del saved
                params=sum(p.numel() for p in model.parameters())
                start_time=time.perf_counter()
                if device.startswith('cuda'):
                    torch.cuda.reset_peak_memory_stats()
                meta=dict(run=run,architecture=architecture,train_k=k,train_regime=regime,seed=seed,parameters=params)
                progress=tqdm(range(start+1,c['updates']+1),desc=run,initial=start,total=c['updates'],leave=False)
                for step in progress:
                    model.train()
                    r=train_regime(plan,step) if plan else regime
                    x,q,y,_,_=data.batch('train',k,r,(step-1)*c['batch'],c['batch'],device)
                    lr=lr_at(step,c)
                    for group in opt.param_groups:
                        group['lr']=lr
                    opt.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(model(x,q).flatten(0,1),(y-128).flatten())
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),c['clip'])
                    opt.step()
                    record=dict(meta,update=step,loss=loss.item(),lr=lr,grad_norm=float(norm),regime=r,elapsed_s=time.perf_counter()-start_time)
                    append_json('outputs/logs/mqar_training.jsonl',record)
                    progress.set_postfix(loss=f'{loss.item():.3f}')
                    if step in c['eval_updates'] or step==c['updates']:
                        mqar_eval(model,data,cfg,meta,step,'dev',ks=[k])
                        torch.save(dict(run=run,update=step,model=model.state_dict(),optimizer=opt.state_dict()),ckpt)
                # Final test evaluations are saved before replacing the sole checkpoint.
                mqar_eval(model,data,cfg,meta,c['updates'],'test',ks=[4,8,16])
                append_json(done_path,dict(meta,seconds=time.perf_counter()-start_time,peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None))
                del model,opt
            except torch.cuda.OutOfMemoryError as error:
                append_json('outputs/results/mqar_failed.jsonl',dict(run=run,architecture=architecture,train_k=k,train_regime=regime,seed=seed,status='oom',error=str(error)))
                model=opt=None
                gc.collect()
                torch.cuda.empty_cache()
