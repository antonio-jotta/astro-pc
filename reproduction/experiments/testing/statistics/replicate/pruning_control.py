"""Refit the one-epoch MNIST full configuration with only pruning disabled."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import sys
import statistics
import torch

from confidence_readouts import stats, own_attack, eval_logits
from replay import HERE, REF
sys.path.insert(0,str(HERE.parent.parent/"training"))
from run_mnist import Config, MLP, dataset, evaluate, initialize_pc_train_state, pc_train_batch
sys.path.insert(0,str(HERE.parent))
from paired_analysis import paired_stats, write, holm

DATA = {}


def make_record(model, seed, name, clean_data):
    x,y=clean_data
    xx=own_attack(model,x,y,.05)
    s=stats(eval_logits(model,xx),y)
    return dict(seed=seed,model=name,
                **{k:float(v.double().mean()) for k,v in s.items()},
                p_top_when_wrong=float(s["p_top"][s["accuracy_pp"]==0].mean()),
                frozen_train_ce=evaluate(model,DATA["train"],"cpu")[0])


def one_seed(seed):
    torch.set_num_threads(1)
    cfg=Config(seed=seed,device="cpu",phago_enabled=False,num_workers=0,epochs=1)
    cfg.validate()
    torch.manual_seed(seed)
    model=MLP(784,cfg.get_hidden_dims(),10,cfg.activation_function)
    pc=cfg.make_method_cfg()
    state=initialize_pc_train_state(model,pc)
    generator=torch.Generator().manual_seed(100000+seed)
    x,y=DATA['train']
    with torch.no_grad():
        for b in torch.randperm(len(y),generator=generator).split(64):
            _,_,_,state=pc_train_batch(model,x[b],y[b],pc,state)
    values=[make_record(model,seed,"full_without_pruning",DATA["test"])]
    archive=torch.load(DATA["weights"]/f"Astro-PC-seed{seed}.pt",map_location="cpu",weights_only=True)
    if (archive["upstream_commit"],archive["seed"],archive["method"],archive["epochs"])!=(REF,seed,"Astro-PC",1):
        raise ValueError("Expected the matched full-data one-epoch Astro-PC weights")
    model.load_state_dict(archive["state_dict"])
    values.append(make_record(model,seed,"full_astro_pc",DATA["test"]))
    print(f"Completed pruning ablation, seed {seed}",flush=True)
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--mnist-gz",dest="data",required=True,type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    args.download=False
    args.per_class=0
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    DATA["train"],_=dataset(args,True)
    DATA["test"],_=dataset(args,False)
    DATA["weights"]=args.weights
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("fork")) as pool:
        records=[r for pair in pool.map(one_seed,range(5)) for r in pair]
    write(args.out/"seeds.csv",records)
    summary=[]
    for key in records[0]:
        if key in ("seed","model"):
            continue
        A=[r[key] for r in records if r["model"]=="full_astro_pc"]
        B=[r[key] for r in records if r["model"]=="full_without_pruning"]
        summary.append(dict(metric=key,full=statistics.mean(A),without_pruning=statistics.mean(B),
                            **paired_stats([a-b for a,b in zip(A,B)],None)))
    for r,h in zip(summary,holm([r["p_sign_flip"] for r in summary])):
        r["p_sign_flip_holm"]=h
    write(args.out/"contrasts.csv",summary)


if __name__=="__main__":
    main()
