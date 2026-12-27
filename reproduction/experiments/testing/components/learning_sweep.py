"""Inference-budget sweep. The independent calibration and analysis seeds are disjoint."""
import argparse
import csv
import gzip
import json
import platform
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from probe import (Config, Controller, History, VARIANTS, feedforward, local_drives, metrics,
                   np, prune, save_csv, softmax, task)

BUDGETS = (1, 2, 3, 5, 10, 50)
THRESHOLD = 0.30
SETTINGS = replace(Config(), widths=(2,16,16,2), input_noise=.3, train_size=256,
                   test_size=1024, batch_size=32, epochs=80)


def initialize(seed, cfg, initial_second_coordinate_scale):
    train, heldout, weights, order = task(seed, cfg)
    weights[0][1] *= initial_second_coordinate_scale
    rng = np.random.default_rng(np.random.SeedSequence([seed, 317]))
    biases = [rng.uniform(-.25,.25,w.shape[1]) for w in weights[:-1]]
    biases.append(np.zeros(weights[-1].shape[1]))
    return train, heldout, weights, biases, order


def ce_gradient(x, y, weights, biases):
    """Exact minibatch gradient at free feedforward weights before the update."""
    r = feedforward(x, weights, biases)
    error = softmax(r[-1])
    error[np.arange(len(y)), y] -= 1.
    error /= len(y)
    dw, db = [], []
    for l in reversed(range(len(weights))):
        dw.append(r[l].T @ error)
        db.append(error.sum(axis=0))
        if l:
            error = (error @ weights[l].T) * (1-r[l]**2)
    return list(reversed(dw)) + list(reversed(db))


def flatten_active(values, mask):
    n=len(mask)
    return np.concatenate([*(a[m] for a,m in zip(values[:n],mask)),
                           *(a.ravel() for a in values[n:])])


def run(job):
    seed, steps, variant, cfg, stage = job
    scale = 1.0 if stage=="calibration_unscaled" else 0.10
    train, test, w, b, order = initialize(seed, cfg, scale)
    n=len(w)
    mask=[np.ones_like(a,dtype=bool) for a in w]
    age=[np.zeros_like(a,dtype=int) for a in w]
    ctl=Controller(n,cfg)
    history=History(cfg.horizon if variant not in ("PC","NoMemory") else 0, cfg.rho)
    q_history=deque(maxlen=2)
    c=np.arange(1,4,dtype=float)**(-cfg.rho); c/=c.sum()
    total = cfg.train_size//cfg.batch_size * cfg.epochs
    first=None
    epoch_log, drift_log, tick_log = [], [], []
    prev_m=None
    x,y=train
    steps_done=0
    gain_sum=0.
    init_train_ce,init_train_acc=metrics(train,w,b)
    if init_train_ce <= THRESHOLD:
        first=0
    for ep,ids_epoch in enumerate(order,1):
        for i in range(0,len(ids_epoch),cfg.batch_size):
            ix=ids_epoch[i:i+cfg.batch_size]
            dw,db,m=local_drives(x[ix],y[ix],w,b,steps,cfg)
            h = history.push(dw+db)
            steps_done+=1
            if variant != "PC" and steps_done%cfg.controller_every_batches == 0:
                ctl.update(m,variant)
                if variant=="Full":
                    tick_log.append(dict(seed=seed,steps=steps,update=steps_done,
                                         m1=m[0],m2=m[1],m3=m[2],
                                         tick_change_inf="" if prev_m is None else np.max(np.abs(m-prev_m))))
                    prev_m=m.copy()
            g=ctl.gain+ctl.leak
            gain_sum+=g.mean()
            removed=False
            if (variant not in ("PC","NoPrune") and steps_done>cfg.pruning_after_batches
                    and steps_done%cfg.pruning_every_batches==0):
                before=sum(np.count_nonzero(a) for a in mask)
                prune(h[:n],mask,age,ctl.excess+ctl.leak,cfg)
                removed=before!=sum(np.count_nonzero(a) for a in mask)
            if variant=="Full":
                if removed:
                    q_history.clear()
                else:
                    q=flatten_active(ce_gradient(x[ix],y[ix],w,b),mask)
                    q_norm=np.linalg.norm(q)
                    if len(q_history)==2 and q_norm>0:
                        D=sum(c[k]*np.linalg.norm(q-q_history[-k]) for k in (1,2))/q_norm
                        H=flatten_active(h,mask)
                        update=flatten_active([g[j%n]*v for j,v in enumerate(h)],mask)
                        err=np.linalg.norm(H+cfg.beta*q)/(cfg.beta*q_norm)
                        drift_log.append(dict(seed=seed,steps=steps,update=steps_done,relative_drift=D,
                                              relative_pc_error=err,descent_dot=float(q@update)))
                    q_history.append(q)
            for l in range(n):
                w[l]+=cfg.eta*g[l]*h[l]
                w[l]*=mask[l]
                b[l]+=cfg.eta*g[l]*h[n+l]
            if first is None:
                loss,_=metrics(train,w,b)
                if loss<=THRESHOLD:
                    first=steps_done
        train_ce,train_acc=metrics(train,w,b)
        epoch_log.append(dict(seed=seed,steps=steps,variant=variant,epoch=ep,updates=steps_done,
                              train_ce=train_ce,train_acc=train_acc))
    test_ce,test_acc=metrics(test,w,b)
    row=dict(seed=seed,steps=steps,variant=variant,updates=steps_done,threshold=THRESHOLD,
             reached=int(first is not None),first_update=first if first is not None else "",
             restricted_updates=first if first is not None else total,initial_train_ce=init_train_ce,
             train_ce=train_ce,train_acc=train_acc,test_ce=test_ce,test_acc=test_acc,
             mean_gain=gain_sum/steps_done,pruned=sum(np.count_nonzero(~a) for a in mask))
    if not np.isfinite([train_ce,test_ce]).all():
        raise FloatingPointError((seed,steps,variant))
    return row,epoch_log,drift_log,tick_log


def export(path, rows):
    with gzip.open(path,"wt",newline="") as f:
        out=csv.DictWriter(f,list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("calibration_unscaled","calibration","analysis"),default="analysis")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--out",type=Path,default=Path("sweep_results"))
    args=p.parse_args()
    cfg=replace(SETTINGS, epochs=160) if args.stage=="analysis" else SETTINGS
    args.out.mkdir(parents=True,exist_ok=True)
    is_cal=args.stage.startswith("calibration")
    seeds=(10000,10001,10002) if is_cal else range(12)
    steps=(1,50) if is_cal else BUDGETS
    models=("PC",) if is_cal else VARIANTS
    jobs=[(s,n,v,cfg,args.stage) for s in seeds for n in reversed(steps) for v in models]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run,jobs))
    results.sort(key=lambda x:(x[0]["seed"],x[0]["steps"],VARIANTS.index(x[0]["variant"])))
    save_csv(args.out/"seed_metrics.csv",[r[0] for r in results])
    for i,name in [(1,"epochs"),(2,"gradient_drift"),(3,"mismatch_ticks")]:
        rows=[v for r in results for v in r[i]]
        if rows: export(args.out/(name+".csv.gz"),rows)
    info=dict(stage=args.stage,config=asdict(cfg),seeds=list(seeds),budgets=steps,variants=models,
              initial_second_coordinate_scale=1.0 if args.stage=="calibration_unscaled" else .10,
              threshold=THRESHOLD,cap=cfg.epochs*cfg.train_size//cfg.batch_size,
              python=platform.python_version(),numpy=np.__version__)
    (args.out/"protocol.json").write_text(json.dumps(info,indent=2)+"\n")
    print(f"Saved {len(results)} runs to {args.out}")


if __name__=="__main__":
    main()
