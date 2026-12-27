"""Secondary fixed-radius readout of full-data replay classifiers."""
import csv
from argparse import ArgumentParser
from pathlib import Path
from analysis import paired_statistics, SEEDS


def analyze(root):
    values=[]
    for seed in SEEDS:
        arm_results={}
        for arm in ['self_replay','donor_replay','donor_gains_own_mask','mean_gain_own_mask','self_no_memory']:
            with (root/'full'/f'{arm}_{seed}'/'fgsm.csv').open() as f:
                row,=list(csv.DictReader(f))
            if not (int(row['seed'])==seed and int(row['n'])==10000 and int(row['updates'])==938 and float(row['epsilon'])==.05):
                raise ValueError('Unexpected FGSM endpoint')
            arm_results[arm]=row
        for arm,r in arm_results.items():
            if arm=='self_replay':continue
            for metric in ('ce','accuracy'):
                values.append(dict(seed=seed,arm=arm,metric=metric,
                        live=float(arm_results['self_replay'][metric]),comparator=float(r[metric]),
                        difference=float(arm_results['self_replay'][metric])-float(r[metric])))
    summaries=[]
    for arm in dict.fromkeys(v['arm'] for v in values):
        for metric in ('ce','accuracy'):
            vals=[v for v in values if v['arm']==arm and v['metric']==metric]
            summaries.append(dict(comparator=arm,metric=metric,live_mean=sum(v['live'] for v in vals)/5,
                       comparator_mean=sum(v['comparator'] for v in vals)/5,
                       **paired_statistics([v['difference'] for v in vals])))
    for name,table in [('fgsm_differences.csv',values),('fgsm_summary.csv',summaries)]:
        with (root/'analysis'/name).open('w',newline='') as f:
            w=csv.DictWriter(f,table[0]);w.writeheader();w.writerows(table)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('results',type=Path)
    analyze(p.parse_args().results)
