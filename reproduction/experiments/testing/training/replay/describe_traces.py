"""Summarize actual effective gain ranges and cross-run differences by layer."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analysis import BUDGETS, SEEDS

WIDTHS = (784,256,256,256,128,10)


def describe(root):
    rows=[]
    for budget in BUDGETS:
        for seed in SEEDS:
            live_file=root/budget/f'full_live_{seed}'/'schedule.npz'
            donor_file=root/budget/f'donor_live_{1000+seed}'/'schedule.npz'
            with np.load(live_file) as live, np.load(donor_file) as donor:
                a,b=live['gains'],donor['gains']
                assert a.shape==b.shape==(BUDGETS[budget][1],len(WIDTHS)-1)
                for layer in range(a.shape[1]):
                    first=live['removals']; second=donor['removals']
                    own=set(first[first[:,1]==layer,2]); other=set(second[second[:,1]==layer,2])
                    same=len(own.intersection(other))
                    rows.append(dict(budget=budget,seed=seed,donor=1000+seed,layer_zero_based=layer,
                       live_gain_mean=a[:,layer].mean(dtype=np.float64),live_gain_min=a[:,layer].min(),
                       live_gain_max=a[:,layer].max(),donor_gain_mean=b[:,layer].mean(dtype=np.float64),
                       mean_absolute_gain_difference=np.abs(a[:,layer]-b[:,layer]).mean(dtype=np.float64),
                       deleted_own=len(own),deleted_donor=len(other),common_coordinates=same,
                       synapses=WIDTHS[layer]*WIDTHS[layer+1]))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    args=p.parse_args()
    rows=describe(args.results)
    with (args.results/'analysis'/'observed_schedules.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
