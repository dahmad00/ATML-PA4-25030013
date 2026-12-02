import argparse
import json
import os
import platform
from pathlib import Path
import torch
import yaml
from data import inspect_data,MQARData


def save(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['data','validate','a','b','b-bench','c','c-bench','analysis','all'])
    parser.add_argument('--architectures',nargs='+',choices=['dense','window','linear','dilated','intervention'])
    parser.add_argument('--config',default='config.yaml')
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    for folder in ('checkpoints','results','predictions','cache_stats','logs','figures'):
        Path('outputs',folder).mkdir(parents=True,exist_ok=True)
    if args.part=='data':
        inspect_data(cfg['data'])
        return
    import transformers
    import huggingface_hub
    torch.manual_seed(cfg['seed'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    env=dict(python=platform.python_version(),pytorch=torch.__version__,transformers=transformers.__version__,
             huggingface_hub=huggingface_hub.__version__,cuda=torch.version.cuda,device=cfg['device'],gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
             config=cfg)
    save('outputs/logs/environment.json',env)
    from benchmark import bench_a,bench_b,bench_c
    from validation import validate_attention,validate_cache
    from training import train_all
    from evaluation import evaluate_cache
    from model import load_qwen
    from analysis import analyze
    part=args.part
    if part in ('a','validate','all'):
        save('outputs/results/attention_validation.json',validate_attention(cfg['device']))
    if part in ('a','all'):
        bench_a(cfg)
    if part in ('b','all'):
        train_all(cfg,args.architectures)
    if part in ('b-bench','all'):
        bench_b(cfg)
    if part in ('c','c-bench','validate','all'):
        previous=Path('outputs/logs/qwen.json')
        if previous.exists() and cfg['cache']['revision']=='main':
            old=json.loads(previous.read_text())
            if old['model']==cfg['cache']['model']:
                cfg['cache']['revision']=old['revision']
        model,tok,revision=load_qwen(cfg['cache'],cfg['device'])
        save('outputs/logs/qwen.json',dict(model=cfg['cache']['model'],revision=revision,
               tokenizer=tok.name_or_path,chat_template=tok.chat_template,attention_backend=model.config._attn_implementation,
               dtype=str(next(model.parameters()).dtype),config=model.config.to_dict()))
        save('outputs/results/cache_validation.json',validate_cache(model,tok,cfg['cache']))
        if part in ('c','all'):
            evaluate_cache(cfg,model,tok)
        if part in ('c-bench','all'):
            bench_c(cfg,model,tok)
        del model,tok
        torch.cuda.empty_cache()
    if part in ('analysis','all'):
        analyze(cfg)


if __name__=='__main__':
    main()
