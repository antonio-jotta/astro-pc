"""Describe changes of the sampled dimensionless mismatch across controller ticks."""
import csv
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
from analysis import BUDGETS,SEEDS


def compare(root, budget, seed):
    file=root/budget/f'self_replay_{seed}'/'mismatch_ticks.csv'
    with file.open() as f: raw=list(csv.DictReader(f))
    values=np.array([[float(r[f'layer_{i}']) for i in range(5)] for r in raw])
    updates=np.array([int(r['update']) for r in raw])
    expected=np.arange(2,BUDGETS[budget][1]+1,2)
    if not np.array_equal(updates,expected) or not np.all((values>=0)&(values<=1)):
        raise ValueError(f'Invalid mismatch schedule in {file}')
    diff=np.abs(np.diff(values,axis=0))
    stats=[]
    for name,v in [('sup_norm',diff.max(axis=1))]+[(f'layer_{i}',diff[:,i]) for i in range(5)]:
        stats.append(dict(budget=budget,seed=seed,measurement=name,num_differences=len(v),
                          mean=v.mean(),median=np.median(v),max=v.max(),p95=np.quantile(v,.95)))
    return stats


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    root=p.parse_args().results
    rows=[r for budget in BUDGETS for seed in SEEDS for r in compare(root,budget,seed)]
    with (root/'analysis'/'mismatch_spread.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
