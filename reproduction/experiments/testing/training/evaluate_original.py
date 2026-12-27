"""Evaluate a trusted original Astro-PC checkpoint on the full MNIST train/test splits."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch
from run_mnist import dataset, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, default=Path(__file__).resolve().parent/'vendor',
                        help='Local source checkout (default: bundled pinned source)')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('run_dirs', nargs='+', type=Path)
    args = parser.parse_args()
    args.per_class = 0
    sys.path.insert(0, str(args.upstream.resolve()))
    from exp_fgsm import load_cfg_from_run
    from checkpointing import load_training_checkpoint
    from train import build_model

    torch.set_num_threads(1)
    train, _ = dataset(args, True)
    test, _ = dataset(args, False)
    records = []
    for run in args.run_dirs:
        config = json.loads((run / 'config.json').read_text())
        status = json.loads((run / 'status.json').read_text())
        if config['dataset'] != 'mnist' or config['method'] != 'pc' or status['status'] != 'completed':
            raise ValueError(f'{run}: expected a completed MNIST PC/Astro-PC run')
        cfg = load_cfg_from_run(run, device='cpu')
        model = build_model(cfg, torch.device('cpu'))
        ckpt = load_training_checkpoint(run, model=model, bp_optimizer=None, device=torch.device('cpu'))
        if ckpt is None or ckpt['epoch'] != status['last_completed_epoch']:
            raise ValueError(f'{run}: missing checkpoint or mismatch with recorded completion epoch')
        if cfg.phago_enabled and not ckpt.get('phago_state'):
            raise ValueError(f'{run}: pruning enabled but masks are absent')
        for split, data in [('train', train), ('test', test)]:
            ce, acc = evaluate(model, data, 'cpu')
            records.append(dict(run=run.name, seed=cfg.seed, epoch=ckpt['epoch'],
                                split=split, n=len(data[1]), frozen_ce=ce, accuracy=acc))
    with args.out.open('x', newline='') as output:
        writer = csv.DictWriter(output, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    main()
