"""Summarize paired seed endpoints without treating examples or epochs as replicates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t


def write_csv(path, records):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(directory):
    protocol = json.loads((directory / 'protocol.json').read_text())
    seeds = protocol['seeds']
    with (directory / 'metrics.csv').open() as file:
        rows = list(csv.DictReader(file))
    data = {(r['model'], int(r['seed']), int(r['epoch']), r['split']):r for r in rows}
    wanted = {(model, seed, epoch, split) for model in ('Astro-PC','PC') for seed in seeds
              for epoch in range(protocol['epochs']+1) for split in ('train','test')}
    extra = f"fgsm_test_eps_{protocol['fgsm']:g}" if protocol.get('fgsm') is not None else None
    if extra:
        wanted.update((model,seed,protocol['epochs'],extra) for model in ('Astro-PC','PC') for seed in seeds)
    if data.keys() != wanted or len(rows) != len(wanted) or len(seeds) < 2:
        raise ValueError('Expected exactly one complete record of each condition for each of at least two seeds.')
    summary = []
    differences = []
    for epoch in range(protocol['epochs']+1):
        splits = ['train','test']
        if extra and epoch == protocol['epochs']:
            splits.append(extra)
        for split in splits:
            for metric in ('ce','accuracy'):
                astro, pc = ([float(data[model,seed,epoch,split][metric]) for seed in seeds]
                            for model in ('Astro-PC','PC'))
                diff = np.subtract(astro, pc)
                if not np.isfinite(diff).all():
                    raise ValueError('Nonfinite value')
                signs = int(np.count_nonzero(diff))
                half_window = t.ppf(.975, len(seeds)-1) * diff.std(ddof=1)/np.sqrt(len(seeds))
                mean_diff = diff.mean()
                summary.append(dict(epoch=epoch,split=split,metric=metric,n_seeds=len(seeds),
                    pc_mean=np.mean(pc),pc_sd=np.std(pc, ddof=1),
                    astro_mean=np.mean(astro),astro_sd=np.std(astro,ddof=1),
                    astro_minus_pc=mean_diff,paired_sd=diff.std(ddof=1),
                    paired_t_low=mean_diff-half_window, paired_t_high=mean_diff+half_window,
                    sign_p_two_sided=binomtest(int((diff>0).sum()), signs).pvalue if signs else '',
                    nonzero_pairs=signs))
                for seed, delta in zip(seeds,diff):
                    differences.append(dict(epoch=epoch,split=split,metric=metric,seed=seed,astro_minus_pc=delta))
    write_csv(directory/'summary.csv',summary)
    write_csv(directory/'paired_differences.csv',differences)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    summarize(p.parse_args().run)
