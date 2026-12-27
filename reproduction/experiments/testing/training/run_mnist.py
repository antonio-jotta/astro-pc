"""Paired PC/Astro-PC training with frozen-checkpoint train and test evaluation."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F
from schedule_trace import ScheduleTrace

sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor'))
from astro_phagocytosis import attach_phagocytosis_from_cfg
from config import Config
from model import MLP
from pc import initialize_pc_train_state, pc_train_batch

REVISION = '2db791ef85a985e269cbfbf83d62fe3625ec1e48'
MD5 = {'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
       'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
       't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
       't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c'}
SUBSET_SEED = 20260711
FIELDS = ['seed', 'model', 'epoch', 'updates', 'split', 'n', 'ce', 'accuracy']


def read_idx(directory, name, download):
    path = directory / name
    if not path.exists() and download:
        directory.mkdir(parents=True, exist_ok=True)
        with urlopen('https://storage.googleapis.com/cvdf-datasets/mnist/' + name, timeout=90) as response:
            compressed = response.read()
        if hashlib.md5(compressed).hexdigest() != MD5[name]:
            raise ValueError(f'Download checksum mismatch: {name}')
        tmp = path.with_suffix(f'.tmp-{os.getpid()}')
        tmp.write_bytes(compressed)
        tmp.replace(path)
    compressed = path.read_bytes()
    if hashlib.md5(compressed).hexdigest() != MD5[name]:
        raise ValueError(f'Unexpected canonical data checksum: {name}')
    data = gzip.decompress(compressed)
    ndim = data[3]
    sizes = struct.unpack_from(f'>{ndim}I', data, 4)
    return np.frombuffer(data, np.uint8, offset=4 + ndim * 4).reshape(sizes)


def dataset(args, train):
    split = 'train' if train else 't10k'
    x = read_idx(args.data, split + '-images-idx3-ubyte.gz', args.download)
    y = read_idx(args.data, split + '-labels-idx1-ubyte.gz', args.download)
    if train and args.per_class:
        rng = np.random.default_rng(SUBSET_SEED)
        ix = np.concatenate([rng.choice(np.flatnonzero(y == k), args.per_class, replace=False) for k in range(10)])
    else:
        ix = np.arange(len(y))
    images = torch.tensor(x[ix], dtype=torch.float32).div_(255).sub_(0.1307).div_(0.3081)
    labels = torch.tensor(y[ix], dtype=torch.int64)
    return (images.flatten(1), labels), ix


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    x, y = data
    total_loss = 0.0
    correct = 0
    for inputs, labels in zip(x.split(256), y.split(256)):
        labels = labels.to(device)
        logits = model(inputs.to(device))
        # Accumulate per-example CE in float64 after ordinary float32 forward.
        total_loss += float(F.cross_entropy(logits, labels, reduction='none').double().sum())
        correct += int((logits.argmax(1) == labels).sum())
    return total_loss / len(y), correct / len(y)


def evaluate_fgsm(model, data, device, epsilon):
    """White-box, true-label, untargeted FGSM on normalized MNIST inputs."""
    model.eval()
    total_loss = 0.0
    correct = 0
    x, y = data
    for inputs, labels in zip(x.split(256), y.split(256)):
        inputs = inputs.to(device).detach().requires_grad_(True)
        labels = labels.to(device)
        gradient, = torch.autograd.grad(F.cross_entropy(model(inputs), labels), inputs)
        with torch.no_grad():
            adversarial = (inputs + epsilon / 0.3081 * gradient.sign()).clamp(
                -0.1307 / 0.3081, (1.0 - 0.1307) / 0.3081)
            logits = model(adversarial)
            total_loss += float(F.cross_entropy(logits, labels, reduction='none').double().sum())
            correct += int((logits.argmax(1) == labels).sum())
    return total_loss / len(y), correct / len(y)


def save_model(model, directory, name, seed, args):
    """Store just the masked feedforward classifier for frozen readouts."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{name}-seed{seed}.pt'
    params = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if model.phago:
        for i, phago in model.phago.items():
            params[f'layers.{i}.weight'] *= phago.alive_mask.detach().cpu()
    with path.open('xb') as file:
        torch.save(dict(state_dict=params, hidden_widths=[256,256,256,128],
                        activation='tanh', seed=seed, method=name,
                        epochs=args.epochs, upstream_commit=REVISION), file)


def run_seed(args, seed, train, test):
    rows = []
    for name in ('PC', 'Astro-PC'):
        active = name == 'Astro-PC'
        cfg = Config(seed=seed, device=args.device, epochs=args.epochs, num_workers=0,
                     pc_frac_memory_len=2 if active else 0, astro_controller_enabled=active,
                     astro_controller_leak_enabled=active, astro_controller_state_coupling_enabled=active,
                     phago_enabled=active)
        cfg.validate()
        device = torch.device(cfg.device)
        torch.manual_seed(seed)
        model = MLP(784, cfg.get_hidden_dims(), 10, cfg.activation_function).to(device)
        attach_phagocytosis_from_cfg(model, cfg)
        pc = cfg.make_method_cfg()
        state = initialize_pc_train_state(model, pc)
        generator = torch.Generator().manual_seed(seed + 100000)
        steps = 0
        trace = ScheduleTrace(model) if active else None
        for epoch in range(cfg.epochs + 1):
            if epoch:
                model.train()
                order = torch.randperm(len(train[1]), generator=generator)
                with torch.no_grad():
                    for batch in order.split(cfg.batch_size):
                        inputs = train[0][batch].to(device)
                        labels = train[1][batch].to(device)
                        _, _, metrics, state = pc_train_batch(model, inputs, labels, pc, state)
                        if trace is not None:
                            trace.append(model, metrics)
                        steps += 1
            for split, data in [('train', train), ('test', test)]:
                loss, accuracy = evaluate(model, data, device)
                if not np.isfinite(loss):
                    raise FloatingPointError(f'Divergence at {name}, seed {seed}, epoch {epoch}.')
                rows.append(dict(seed=seed, model=name, epoch=epoch, updates=steps, split=split,
                                 n=len(data[1]), ce=loss, accuracy=accuracy))
            print(f'seed {seed}, {name}, epoch {epoch}: train CE {rows[-2]["ce"]:.5f}', flush=True)
        if trace is not None:
            trace.save(args.out / f'astro-schedule-seed{seed}.npz')
        if args.checkpoints:
            save_model(model, args.checkpoints, name, seed, args)
        if args.fgsm is not None:
            loss, accuracy = evaluate_fgsm(model, test, device, args.fgsm)
            if not np.isfinite(loss):
                raise FloatingPointError(f'Nonfinite FGSM CE at {name}, seed {seed}')
            rows.append(dict(seed=seed, model=name, epoch=cfg.epochs, updates=steps,
                             split=f'fgsm_test_eps_{args.fgsm:g}', n=len(test[1]),
                             ce=loss, accuracy=accuracy))
    for split in ('train', 'test'):
        initial = [r for r in rows if r['epoch'] == 0 and r['split'] == split]
        assert initial[0]['ce'] == initial[1]['ce'] and initial[0]['accuracy'] == initial[1]['accuracy']
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Directory containing the four canonical .gz files')
    parser.add_argument('--out', type=Path, required=True, help='New directory for this run')
    parser.add_argument('--download', action='store_true', help='Download missing official IDX archives from the CVDF mirror')
    parser.add_argument('--per-class', type=int, default=200, help='Fixed training samples per class; 0 selects all 60,000')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--fgsm', type=float, help='Optional raw-pixel FGSM radius, evaluated on the final test split')
    parser.add_argument('--checkpoints', type=Path, help='Optional separate directory for final masked inference weights')
    args = parser.parse_args()
    if args.fgsm is not None and not 0 <= args.fgsm <= 1:
        parser.error('FGSM radius must be in [0, 1].')
    if args.epochs < 1 or args.per_class < 0 or args.threads < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Choose positive epochs/threads, a nonnegative per-class size, and distinct seeds.')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    train, ix = dataset(args, True)
    test, _ = dataset(args, False)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {'pc_source_commit': REVISION, 'torch': str(torch.__version__), 'numpy': np.__version__,
              'subset_seed': SUBSET_SEED, 'indices_sha256': hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest(),
              'inputs_md5': MD5, 'hidden_widths': [256, 256, 256, 128], 'inference_steps': 50,
              'batch_size': 64, **{k:v for k,v in vars(args).items() if k not in ('data','out','checkpoints')}}
    (args.out / 'protocol.json').write_text(json.dumps(config, indent=2) + '\n')
    with (args.out / 'metrics.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for seed in args.seeds:
            writer.writerows(run_seed(args, seed, train, test))
            f.flush()


if __name__ == '__main__':
    main()
