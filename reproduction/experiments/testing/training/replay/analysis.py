"""Analyze the two MNIST schedule-replay experiments using recipient seeds as pairs.

The primary contrast per budget is live minus externally yoked final training
cross-entropy, conditional on the fixed MNIST split. Independent, disjoint
recipient/donor pairs provide the replicates. A negative difference favors the
first arm for CE. Accuracy and accuracy differences are fractions in the CSVs.
"""
import argparse
import csv
import math
from pathlib import Path
import re
import statistics

from scipy.stats import binomtest, t


SEEDS = range(5)
# terminal epoch, updates, train size
BUDGETS = {'short': (3, 96, 2_000), 'full': (1, 938, 60_000)}
ARMS = ('full_live', 'self_replay', 'donor_replay', 'donor_gains_own_mask', 'self_no_memory','mean_gain_own_mask')
CONTRASTS = (
    ('joint_schedule', 'full_live', 'donor_replay'),
    ('gains_given_recipient_mask', 'full_live', 'donor_gains_own_mask'),
    ('mask_given_donor_gains', 'donor_gains_own_mask', 'donor_replay'),
    ('dynamic_minus_constant_gain_given_recipient_mask', 'full_live', 'mean_gain_own_mask'),
    ('memory_given_recipient_schedule', 'full_live', 'self_no_memory'),
)
REQUIRED = {'seed', 'arm', 'donor', 'epoch', 'split', 'n', 'updates',
            'ce', 'accuracy', 'weight_sha256', 'mask_sha256'}


def read_endpoint(root, budget, arm, seed):
    epoch, updates, train_size = BUDGETS[budget]
    path = root / budget / f'{arm}_{seed}' / 'metrics.csv'
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        if not REQUIRED.issubset(reader.fieldnames or ()):
            raise ValueError(f'{path} lacks fields {REQUIRED.difference(reader.fieldnames or ())}')
        records = list(reader)

    result = {}
    for row in records:
        if int(row['seed']) != seed or row['arm'] != arm:
            raise ValueError(f'{path} has wrong recipient seed or arm')
        if arm in ('donor_replay', 'donor_gains_own_mask') and int(row['donor']) != seed + 1000:
            raise ValueError(f'{path} has wrong external donor')
        if int(row['epoch']) != epoch:
            continue
        split = row['split']
        if split not in ('train', 'test') or split in result:
            raise ValueError(f'{path} has unexpected or duplicate final split {split}')
        if int(row['updates']) != updates or int(row['n']) != (train_size if split == 'train' else 10_000):
            raise ValueError(f'{path} has a mismatched endpoint budget')
        for key in ('ce', 'accuracy'):
            row[key] = float(row[key])
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f'{path} has invalid {key}')
        if row['accuracy'] > 1:
            raise ValueError(f'{path} accuracy must be a fraction')
        for key in ('weight_sha256', 'mask_sha256'):
            if not re.fullmatch('[0-9a-f]{64}', row[key]):
                raise ValueError(f'{path} has invalid {key}')
        result[split] = row
    if set(result) != {'train', 'test'}:
        raise ValueError(f'{path} missing final measurements')
    for key in ('weight_sha256', 'mask_sha256'):
        if result['train'][key] != result['test'][key]:
            raise ValueError(f'{path} splits were measured on different classifiers')
    return result


def paired_statistics(differences):
    n = len(differences)
    mean = statistics.mean(differences)
    sd = statistics.stdev(differences)
    width = float(t.ppf(.975, n-1)) * sd / math.sqrt(n)
    pos = sum(x > 0 for x in differences)
    neg = sum(x < 0 for x in differences)
    p = float(binomtest(pos, pos+neg).pvalue) if pos+neg else None
    return {'n_pairs': n, 'n_negative': neg, 'n_positive': pos, 'n_ties': n-pos-neg,
            'mean_difference': mean, 'sd_difference': sd,
            'ci95_low': mean-width, 'ci95_high': mean+width,
            'p_sign_two_sided': p}


def adjust_primary(rows):
    """Holm adjustment across the two prechosen budget-specific train CE tests."""
    primary = [r for r in rows if r['contrast'] == 'joint_schedule'
               and r['metric'] == 'ce' and r['split'] == 'train']
    if len(primary) != len(BUDGETS):
        raise ValueError('Both budget-specific primary tests are required')
    # An all-tied comparison supplies no sign test; retain its slot in the family.
    key = lambda r: 1.0 if r['p_sign_two_sided'] is None else r['p_sign_two_sided']
    lower = 0.
    for i, row in enumerate(sorted(primary, key=key)):
        lower = max(lower, min(1., (len(primary)-i)*key(row)))
        row['p_sign_holm_two_budgets'] = lower if row['p_sign_two_sided'] is not None else None


def verify_all_epochs(root, budget, seed):
    keys = ('epoch','updates','split','n','ce','accuracy','weight_sha256','mask_sha256')
    fields = []
    for arm in ('full_live','self_replay'):
        path = root/budget/f'{arm}_{seed}'/'metrics.csv'
        with path.open(newline='') as f:
            fields.append([[r[key] for key in keys] for r in csv.DictReader(f)])
    expected = 2*(BUDGETS[budget][0]+1)
    if fields[0] != fields[1] or len(fields[0]) != expected:
        raise ValueError(f'Self-replay differs at a checkpoint in {budget}, seed {seed}')
    return expected//2


def analyze(root):
    means, details, contrasts, checks = [], [], [], []
    for budget in BUDGETS:
        rec = {(arm, seed): read_endpoint(root, budget, arm, seed)
               for arm in ARMS for seed in SEEDS}
        for seed in SEEDS:
            donor = read_endpoint(root, budget, 'donor_live', seed+1000)
            live = rec['full_live', seed]
            own = rec['self_replay', seed]
            identical = all(live[s][k] == own[s][k] for s in ('train', 'test')
                            for k in ('ce','accuracy','weight_sha256','mask_sha256'))
            recipient_mask = live['train']['mask_sha256']
            own_mask_ok = all(rec[a, seed]['train']['mask_sha256'] == recipient_mask
                              for a in ('donor_gains_own_mask','self_no_memory','mean_gain_own_mask'))
            donor_mask_ok = rec['donor_replay', seed]['train']['mask_sha256'] == donor['train']['mask_sha256']
            if not (identical and own_mask_ok and donor_mask_ok):
                raise ValueError(f'Mask transfer or self-replay identity failed for {budget}, recipient {seed}')
            checks.append({'budget':budget,'recipient_seed':seed,'external_donor_seed':seed+1000,
                           'own_replay_final_weights_masks_metrics_exact':identical,
                           'identical_recorded_checkpoints':verify_all_epochs(root,budget,seed),
                           'recipient_masks_equal':own_mask_ok,'transferred_donor_mask_equal':donor_mask_ok,
                           'recipient_donor_final_masks_differ':recipient_mask != donor['train']['mask_sha256']})

        for split in ('train','test'):
            for metric in ('ce','accuracy'):
                for arm in ARMS:
                    vals = [rec[arm, s][split][metric] for s in SEEDS]
                    means.append({'budget':budget,'split':split,'metric':metric,'arm':arm,
                                  'n_seeds':len(vals),'mean':statistics.mean(vals),'sd':statistics.stdev(vals)})
                for name, a, b in CONTRASTS:
                    diffs = []
                    info = {'budget':budget,'split':split,'metric':metric,'contrast':name,'arm_a':a,'arm_b':b}
                    for seed in SEEDS:
                        va, vb = rec[a, seed][split][metric], rec[b, seed][split][metric]
                        d = va-vb
                        details.append({**info,'recipient_seed':seed,
                                        'external_donor_seed':seed+1000 if 'donor' in a+b else '',
                                        'value_a':va,'value_b':vb,'difference_a_minus_b':d})
                        diffs.append(d)
                    contrasts.append({**info,**paired_statistics(diffs),'p_sign_holm_two_budgets':None})
    adjust_primary(contrasts)
    return {'endpoint_arm_means.csv':means,'endpoint_paired_differences.csv':details,
            'endpoint_contrasts.csv':contrasts,'replay_identity.csv':checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Parent directory of short/ and full/')
    parser.add_argument('--out',type=Path,help='Default: RESULTS/analysis')
    args = parser.parse_args()
    tables = analyze(args.results)
    out = args.out or args.results/'analysis'
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out/name).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
