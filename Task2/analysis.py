import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm


RES=Path('outputs/results')
FIG=Path('outputs/figures')


def rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def latest(data,keys):
    return list({tuple(r.get(k) for k in keys):r for r in data}.values())


def group(data,keys):
    result=defaultdict(list)
    for r in data:
        result[tuple(r.get(k) for k in keys)].append(r)
    return result


def mean(data,key):
    x=[r[key] for r in data if r.get(key) is not None]
    return float(np.mean(x)) if x else None


def summarize(data,keys,metrics):
    return [dict(zip(keys,k),n=len(v),**{m:mean(v,m) for m in metrics}) for k,v in group(data,keys).items()]


def save(name,data):
    if not data:
        return
    (RES/f'{name}.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    fields=list(dict.fromkeys(k for r in data for k in r))
    with (RES/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def finish(name):
    plt.tight_layout()
    plt.savefig(FIG/f'{name}.png',dpi=180,bbox_inches='tight')
    plt.close()


def curves(data,x,y,series,name,log_y=False):
    if not data:
        return
    plt.figure(figsize=(9,5))
    for k,v in group(data,series).items():
        g=group(v,[x])
        xs=sorted(g)
        ys=[mean(g[a],y) for a in xs]
        if any(v is None for v in ys):
            continue
        plt.plot([a[0] for a in xs],ys,'o-',label=' / '.join(map(str,k)),markersize=3)
    plt.xlabel(x)
    plt.ylabel(y)
    if log_y:
        plt.yscale('log')
    plt.legend(fontsize=6,ncol=2)
    plt.grid(alpha=.25)
    finish(name)


def attention_analysis():
    data=rows(RES/'attention_bench.jsonl')
    ok=[r for r in data if r.get('status')=='ok']
    save('attention_conditions',[{k:v for k,v in r.items() if k not in ('fidelity','samples_ms')} for r in data])
    errors=[]
    for r in data:
        if r['phase']!='forward' or not r.get('fidelity') or 'output' not in r['fidelity']:
            continue
        f=r['fidelity']
        errors.append(dict(length=r['length'],dtype=r['dtype'],operator=r['operator'],**{f'output_{k}':v for k,v in f['output'].items()},
                      **{f'{n}_{k}':v for n,g in f['gradients'].items() for k,v in g.items()}))
    save('attention_errors',errors)
    for dtype in ('float16','float32'):
        for phase in ('forward','forward_backward'):
            subset=[r for r in ok if r['dtype']==dtype and r['phase']==phase]
            for metric in ('milliseconds','peak_allocated_bytes','peak_reserved_bytes'):
                curves(subset,'length',metric,['operator'],f'A_{dtype}_{phase}_{metric}',True)
    curves(errors,'length','output_rmse',['dtype','operator'],'A_output_error',True)


def mqar_analysis():
    train=latest(rows('outputs/logs/mqar_training.jsonl'),['run','update'])
    dev=latest(rows(RES/'mqar_dev.jsonl'),['run','update','test_k','regime','mask'])
    test=latest(rows(RES/'mqar_test.jsonl'),['run','test_k','regime','mask'])
    if train:
        for arch,v in group(train,['architecture']).items():
            plt.figure(figsize=(10,5))
            for run,rr in group(v,['run']).items():
                rr=sorted(rr,key=lambda x:x['update'])
                x=np.array([r['update'] for r in rr]); y=np.array([r['loss'] for r in rr])
                block=50
                xx=[x[i:i+block].mean() for i in range(0,len(x),block)]
                yy=[y[i:i+block].mean() for i in range(0,len(y),block)]
                plt.plot(xx,yy,label=run[0],lw=1)
            plt.xlabel('Optimizer update');plt.ylabel('Training cross entropy (50-update mean)');plt.legend(fontsize=6,ncol=2)
            finish(f'B_training_{arch[0]}')
    for arch,v in group(dev,['architecture']).items():
        curves(v,'update','accuracy',['train_k','train_regime','seed','regime'],f'B_dev_{arch[0]}')
    keys=['architecture','train_k','train_regime','test_k','regime','mask']
    stats=[]
    for k,v in group(test,keys).items():
        a=[r['accuracy'] for r in v]
        stats.append(dict(zip(keys,k),accuracy=float(np.mean(a)),seed_std=float(np.std(a,ddof=1)) if len(a)>1 else 0.,
                          seeds=len(a),queries=sum(r['n'] for r in v),loss=mean(v,'loss'),chance_present=mean(v,'chance_present'),chance_label=1/64))
    save('mqar_accuracy',stats)
    distance=[]
    for r in test:
        for b in r['distance']:
            distance.append({k:r[k] for k in keys+['seed','run']}|b)
    bins=[(0,32),(32,64),(64,128),(128,256)]
    out=[]
    for k,v in group(distance,keys+['lo','hi']).items():
        acc=[r['accuracy'] for r in v if r['accuracy'] is not None]
        out.append(dict(zip(keys+['lo','hi'],k),accuracy=float(np.mean(acc)) if acc else None,
                        seed_std=float(np.std(acc,ddof=1)) if len(acc)>1 else (0. if acc else None),queries=sum(r['n'] for r in v)))
    save('mqar_distance',out)
    for k,v in group(out,['architecture','train_k','train_regime','mask']).items():
        table=np.full((9,4),np.nan)
        for i,(load,reg) in enumerate((a,b) for a in (4,8,16) for b in ('near','far','mixed')):
            for j,(lo,hi) in enumerate(bins):
                cell=[r['accuracy'] for r in v if r['test_k']==load and r['regime']==reg and r['lo']==lo]
                if cell and cell[0] is not None: table[i,j]=cell[0]
        plt.figure(figsize=(6,5))
        plt.imshow(table,vmin=0,vmax=1,aspect='auto',cmap='viridis')
        plt.xticks(range(4),[f'{lo}–{hi}' for lo,hi in bins])
        plt.yticks(range(9),[f'K={k} {r}' for k in (4,8,16) for r in ('near','far','mixed')])
        plt.title(f'{k[0]} trained K={k[1]} {k[2]} ({k[3]})')
        plt.colorbar(label='Accuracy')
        for i in range(9):
            for j in range(4):
                if np.isfinite(table[i,j]): plt.text(j,i,f'{table[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if table[i,j]<.55 else 'black')
        finish('B_heatmap_'+'_'.join(map(str,k)))
    resource=rows(RES/'mqar_resources.jsonl')
    save('mqar_resources_table',[{k:v for k,v in r.items() if k!='samples_ms'} for r in resource])
    for y in ('milliseconds','peak_allocated_bytes','pairs_per_layer','state_bytes_per_layer'):
        curves([r for r in resource if r.get('status')=='ok' and r.get(y) is not None],'length',y,['architecture'],f'B_resources_{y}',True)
    save('mqar_training_cost',rows(RES/'mqar_completed.jsonl'))
    save('mqar_failed_runs',rows(RES/'mqar_failed.jsonl'))


def retrieval_analysis(cfg):
    bench=rows(RES/'cache_bench.jsonl')
    save('cache_benchmark_table',[{k:v for k,v in r.items() if k!='samples_ms'} for r in bench])
    for b,v in group([r for r in bench if r.get('status')=='ok'],['batch']).items():
        curves(v,'length','milliseconds',['policy','phase'],f'C_cache_bench_B{b[0]}',True)
    data=latest(rows(RES/'retrieval.jsonl'),['id','policy'])
    good=[r for r in data if r.get('status')=='ok']
    if not good:
        return
    ref={r['id']:r for r in good if r['policy']=='full'}
    metrics=['correct','nll','logit_kl','teacher_forced_kl','retained_evidence','fp16_evidence','explicit_selection_evidence','packed_bytes','packed_fraction',
             'k_rmse','v_rmse','live_cache_bytes','prefill_s','score_s','encode_s','question_s','decode_s','peak_allocated_bytes',
             'prefill_peak_allocated','encode_peak_allocated','peak_reserved_bytes']
    for r in good:
        r['ref_correct']=ref.get(r['id'],{}).get('correct')
        r['reference_correct_subset']=r['correct'] if r['ref_correct'] else None
    metrics+=['reference_correct_subset']
    summary=summarize(good,['policy'],metrics)
    save('retrieval_summary',summary)
    for keys in (['policy','context_length'],['policy','evidence_location'],['policy','distractors'],
                 ['policy','context_length','evidence_location','distractors']):
        save('retrieval_by_'+'_'.join(keys[1:]),summarize(good,keys,metrics))
    rng=np.random.default_rng(cfg['seed'])
    policies=sorted(set(r['policy'] for r in good))
    by=group(good,['policy'])
    pairs=[(p,'full') for p in policies if p!='full']+[('hybrid','question'),('hybrid','int4_channel'),('int4_channel','int4_token'),('question','sink_recent')]
    ci=[]
    for p,q in pairs:
        a={r['id']:r for r in by.get((p,),[])}
        b={r['id']:r for r in by.get((q,),[])}
        ids=sorted(a.keys()&b.keys())
        if not ids:
            continue
        d=np.array([int(a[i]['correct'])-int(b[i]['correct']) for i in ids])
        boot=d[rng.integers(0,len(d),(cfg['cache']['bootstrap_resamples'],len(d)))].mean(1)
        ci.append(dict(policy=p,comparator=q,paired_prompts=len(d),accuracy_difference=float(d.mean()),ci_low=float(np.quantile(boot,.025)),
                       ci_high=float(np.quantile(boot,.975)),resamples=len(boot),complete=len(d)==180))
    save('retrieval_paired_bootstrap',ci)
    save('retrieval_failed',[r for r in data if r.get('status')!='ok'])
    plt.figure(figsize=(8,4))
    plt.bar([r['policy'] for r in summary],[r['correct'] for r in summary])
    plt.xticks(rotation=25,ha='right');plt.ylabel('Exact-match retrieval');plt.ylim(0,1)
    finish('C_retrieval_accuracy')
    plt.figure(figsize=(8,5))
    for r in summary:
        plt.scatter(r['packed_fraction'],r['correct'],label=r['policy'])
    plt.xlabel('Packed fraction of full FP16 context bytes');plt.ylabel('Accuracy');plt.legend(fontsize=8)
    finish('C_quality_storage')
    predictions=latest(rows('outputs/predictions/retrieval.jsonl'),['id','policy'])
    masks=latest(rows('outputs/cache_stats/retrieval.jsonl'),['id','policy'])
    # Fixed lexicographically first ID per factorial cell, not selected by outcomes.
    cells=group(list(ref.values()),['context_length','evidence_location','distractors'])
    chosen={min(r['id'] for r in cell) for cell in cells.values()}
    (RES/'aligned_generations.json').write_text(json.dumps([dict(**p,cache=next((m for m in masks if m['id']==p['id'] and m['policy']==p['policy']),None))
                                                             for p in predictions if p['id'] in chosen],indent=2))


def analyze(cfg):
    for fn in tqdm([attention_analysis,mqar_analysis,lambda:retrieval_analysis(cfg)],desc='Analyzing parts'):
        fn()
