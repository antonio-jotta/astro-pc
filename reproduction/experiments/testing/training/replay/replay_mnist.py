"""Record or replay one matched clean-MNIST gain/deletion schedule."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_mnist import (Config, MLP, attach_phagocytosis_from_cfg, dataset,
                       evaluate, evaluate_fgsm, initialize_pc_train_state, pc_train_batch)

from schedule_trace import ScheduleTrace

ARMS = ('full_live','donor_live','self_replay','donor_replay','donor_gains_own_mask','self_no_memory','mean_gain_own_mask')


def hash_arrays(arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(a.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_rows(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_schedule(path):
    with (path/'schedule.npz').open('rb') as f:
        loaded = np.load(f)
        gains, removals = loaded['gains'], loaded['removals']
    by_step = {}
    for step, layer, coordinate in removals:
        by_step.setdefault(int(step), {}).setdefault(int(layer), []).append(int(coordinate))
    return gains, by_step


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.budget == 'short':
        args.per_class, epochs = 200, 3
    else:
        args.per_class, epochs = 0, 1
    live = args.arm in ('full_live','donor_live')
    if args.arm == 'donor_live' and args.seed not in range(1000,1005):
        raise ValueError('Independent donors use seeds 1000 through 1004.')
    if args.arm != 'donor_live' and args.seed not in range(5):
        raise ValueError('Recipient seeds must be 0 through 4.')
    work = args.out / args.budget
    output = work / f'{args.arm}_{args.seed}'
    if args.ticks_only and args.arm != 'self_replay':
        raise ValueError('Tick-only reconstruction requires self_replay')
    if (output/'metrics.csv').exists() and not args.ticks_only:
        raise FileExistsError(f'Results already exist: {output}')
    output.mkdir(parents=True,exist_ok=True)
    train, _ = dataset(args,True)
    test, _ = dataset(args,False)
    cfg = Config(seed=args.seed,device='cpu',epochs=epochs,num_workers=0,
                 pc_frac_memory_len=0 if args.arm == 'self_no_memory' else 2)
    torch.manual_seed(args.seed)
    model = MLP(784, cfg.get_hidden_dims(), 10, cfg.activation_function)
    attach_phagocytosis_from_cfg(model, cfg)
    pc = cfg.make_method_cfg()
    state = initialize_pc_train_state(model, pc)
    generator = torch.Generator().manual_seed(args.seed+100000)
    rows, ticks = [], []
    donor = args.seed+1000 if args.arm.startswith('donor_') and not live else args.seed
    if live:
        trace = ScheduleTrace(model)
    else:
        from replay_core import replay_step
        own = work/f'full_live_{args.seed}'
        source = work/f'donor_live_{donor}' if donor != args.seed else own
        gains, donor_deaths = read_schedule(source)
        deaths = read_schedule(own)[1] if args.arm=='donor_gains_own_mask' else donor_deaths
        if args.arm == 'mean_gain_own_mask':
            # One retrospective scalar matched to the recipient's measured mean.
            gains = np.full_like(gains, gains.mean(dtype=np.float64))
        assert len(gains)==epochs*((len(train[1])+cfg.batch_size-1)//cfg.batch_size)
    step = 0
    for epoch in range(epochs+1):
        if epoch:
            model.train()
            for batch in torch.randperm(len(train[1]),generator=generator).split(cfg.batch_size):
                step += 1
                x, y = train[0][batch], train[1][batch]
                with torch.no_grad():
                    if live:
                        _,_,metrics,state = pc_train_batch(model,x,y,pc,state)
                        trace.append(model,metrics)
                    else:
                        collect_tick = args.arm == 'self_replay' and step*pc.infer_steps % pc.astro_controller.update_period_steps == 0
                        mismatch = [] if collect_tick else None
                        state = replay_step(model,x,y,pc,state,gains[step-1],deaths.get(step,{}),mismatch_out=mismatch)
                        if collect_tick:
                            ticks.append(dict(update=step,**{f'layer_{i}':v for i,v in enumerate(mismatch)}))
        weights = hash_arrays(t for layer in model.layers for t in [layer.weight,layer.bias])
        mask_hash = hash_arrays(m.alive_mask for m in model.phago.values())
        for split,data in [('train',train),('test',test)]:
            ce,acc=evaluate(model,data,'cpu')
            if not np.isfinite(ce): raise FloatingPointError('Nonfinite cross-entropy')
            rows.append(dict(seed=args.seed,arm=args.arm,donor=donor,epoch=epoch,split=split,
                             n=len(data[1]),updates=step,ce=ce,accuracy=acc,weight_sha256=weights,
                             mask_sha256=mask_hash))
        print(f'{args.budget} {args.arm} {args.seed} epoch {epoch}/{epochs}: {rows[-2]["ce"]:.8f}',flush=True)
    if live:
        trace.save(output/'schedule.npz')
    if ticks:
        if args.ticks_only:
            with (output/'metrics.csv').open() as f:
                previous = list(csv.DictReader(f))
            for old,new in zip(previous,rows,strict=True):
                if old['weight_sha256']!=new['weight_sha256'] or old['mask_sha256']!=new['mask_sha256']:
                    raise RuntimeError('Replay differs from recorded trajectory')
        write_rows(output/'mismatch_ticks.csv',ticks)
        if args.ticks_only:
            return
    if args.budget == 'full' and not live:
        ce, acc = evaluate_fgsm(model,test,'cpu',.05)
        write_rows(output/'fgsm.csv',[dict(seed=args.seed,arm=args.arm,donor=donor,epsilon=.05,
                                          n=len(test[1]),updates=step,ce=ce,accuracy=acc)])
    write_rows(output/'metrics.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ticks-only',action='store_true',help='Add missing tick logs to a completed self-replay, verifying all epoch hashes')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--download',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--budget',choices=['short','full'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    run(p.parse_args())
