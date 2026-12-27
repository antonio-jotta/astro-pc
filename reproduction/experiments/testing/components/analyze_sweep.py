"""Analyze matched trajectories and censoring without imputing a crossing beyond the horizon."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t

from analyze import holm
from learning_sweep import BUDGETS
from probe import VARIANTS, save_csv


def diffusion(values):
    a=np.asarray(values)
    return float(a.mean()),float(a.std(ddof=1))


def contrast(rows_a,rows_b,metric,budget,comparator):
    if set(rows_a)!=set(rows_b) or not rows_a: raise ValueError("Unpaired seeds")
    diff=np.array([float(rows_a[s][metric])-float(rows_b[s][metric]) for s in sorted(rows_a)])
    n=len(diff); pos=int(sum(diff>0)); neg=int(sum(diff<0)); ties=n-neg-pos
    half=t.ppf(.975,n-1)*diff.std(ddof=1)/np.sqrt(n)
    p=binomtest(pos,pos+neg).pvalue if (pos+neg)>0 else 1.
    return dict(metric=metric,budget=budget,comparator=comparator,n=n,mean_diff=diff.mean(),
                lower=diff.mean()-half,upper=diff.mean()+half,positive=pos,negative=neg,ties=ties,
                median_diff=np.median(diff),sign_p=p)


def analyze(directory):
    proto=json.loads((directory/"protocol.json").read_text())
    indexed=defaultdict(dict)
    with (directory/"seed_metrics.csv").open() as f:
        for row in csv.DictReader(f):
            s=int(row["seed"]); n=int(row["steps"]); v=row["variant"]
            if s in indexed[n,v]: raise ValueError("Duplicate run")
            if int(row["reached"])!=int(bool(row["first_update"])): raise ValueError("Censoring mismatch")
            if int(row["restricted_updates"])!=int(row["first_update"] or proto["cap"]): raise ValueError("Invalid restricted time")
            indexed[n,v][s]=row
    if set(indexed)!={(n,v) for n in BUDGETS for v in VARIANTS}: raise ValueError("Unexpected cells")
    groups=[]
    for n in BUDGETS:
        for v in VARIANTS:
            group=indexed[n,v]
            if set(group)!=set(proto["seeds"]): raise ValueError("Missing seed")
            r=dict(steps=n,variant=v,n=len(group),reached=sum(int(a["reached"]) for a in group.values()))
            for k in ("restricted_updates","train_ce","test_ce","train_acc","test_acc","mean_gain","pruned"):
                r[k+"_mean"],r[k+"_sd"]=diffusion([float(x[k]) for x in group.values()])
            groups.append(r)
    tests=[]
    for metric in ("restricted_updates","train_ce"):
        sub=[contrast(indexed[n,"Full"],indexed[n,v],metric,n,v)
             for n in BUDGETS for v in VARIANTS if v!="Full"]
        sub.append(contrast(indexed[1,"PC"],indexed[50,"PC"],metric,"1 vs 50","PC control"))
        holm(sub)
        tests+=sub
    save_csv(directory/"group_summary.csv",groups)
    save_csv(directory/"paired_contrasts.csv",tests)
    tot=defaultdict(lambda: defaultdict(list))
    for name in ("gradient_drift","mismatch_ticks"):
        with gzip.open(directory/(name+".csv.gz"),"rt") as f:
            for r in csv.DictReader(f):
                cell=tot[int(r["steps"]),int(r["seed"])]
                if name=="gradient_drift":
                    D=float(r["relative_drift"]); E=float(r["relative_pc_error"]); dot=float(r["descent_dot"])
                    cell["drift_general"].append(D<3/7)
                    cell["drift_active"].append(D<2/3)
                    cell["error_active"].append(E<2/3)
                    cell["descent"].append(dot<0)
                elif r["tick_change_inf"]:
                    cell["tick_change_inf"].append(float(r["tick_change_inf"]))
    diags=[]
    for (n,s), d in sorted(tot.items()):
        diags.append(dict(steps=n,seed=s,n_windows=len(d["descent"]),n_tick_changes=len(d["tick_change_inf"]),
                          **{k:np.mean(d[k]) for k in ("drift_general","drift_active","error_active","descent")},
                          tick_change_inf_mean=np.mean(d["tick_change_inf"]),
                          tick_change_inf_q95=np.quantile(d["tick_change_inf"],.95),
                          tick_change_inf_max=np.max(d["tick_change_inf"])))
    save_csv(directory/"gradient_seed_summary.csv",diags)
    return groups,tests,diags


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path,nargs="?",default=Path("sweep_results"))
    args=p.parse_args()
    groups,tests,diags=analyze(args.directory)
    for r in groups:
        if r["variant"] in ("PC","Full","Passive"):
            print(f"{r['steps']:>2} {r['variant']:7} reaches {r['reached']:2d}   "
                  f"updates {r['restricted_updates_mean']:7.1f} train CE {r['train_ce_mean']:.3f} "
                  f"test accuracy {r['test_acc_mean']:.3f}")
    for x in tests:
        if x["comparator"]=="PC control" or x["holm_p"]<.05: print(x)
