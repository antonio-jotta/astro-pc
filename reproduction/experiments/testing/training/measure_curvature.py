"""Frozen-minibatch CE curvature on a subspace of the active parameters."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from run_mnist import read_idx


def measure(path, images, labels, iterations):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['activation'] != 'tanh':
        raise ValueError('Only tanh checkpoint models are supported.')
    state = saved['state_dict']
    params, active = [], []
    for i in range(len(saved['hidden_widths']) + 1):
        w = state[f'layers.{i}.weight'].double().detach().requires_grad_()
        b = state[f'layers.{i}.bias'].double().detach().requires_grad_()
        params.extend((w, b))
        # Compact checkpoint exports retain effective weights only. Dropping
        # every zero is conservative even if an active weight is exactly zero.
        active.extend((w.detach() != 0, torch.ones_like(b, dtype=torch.bool)))
    h = images
    for j in range(0, len(params), 2):
        h = F.linear(h, params[j], params[j + 1])
        if j + 2 != len(params):
            h = torch.tanh(h)
    loss = F.cross_entropy(h, labels)
    grad = torch.autograd.grad(loss, params, create_graph=True)

    def norm(parts):
        return torch.sqrt(sum((v * v).sum() for v in parts))

    generator = torch.Generator().manual_seed(1729)
    v = [mask * torch.randn(p.shape, dtype=p.dtype, generator=generator)
         for mask, p in zip(active, params)]
    size = norm(v)
    v = [p / size for p in v]
    for step in range(iterations):
        hvp = torch.autograd.grad(grad, params, grad_outputs=v,
                                  retain_graph=(step + 1 < iterations))
        hvp = [mask * p for mask, p in zip(active, hvp)]
        rayleigh = sum((a * b).sum() for a, b in zip(v, hvp))
        size = norm(hvp)
        if size == 0:
            break
        if step + 1 < iterations:
            v = [p / size for p in hvp]
    residual = norm([p - rayleigh * a for p, a in zip(hvp, v)])
    return dict(method=saved['method'], seed=saved['seed'], epoch=saved['epochs'],
                train_batch_size=len(labels), iterations=step + 1,
                sampled_ce=loss.item(), rayleigh_quotient=rayleigh.item(),
                eigen_residual_norm=residual.item(), active_test_coordinates=sum(
                    x.sum().item() for x in active))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=30)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('at least one iteration is required')
    torch.set_num_threads(args.threads)
    names = sorted(args.checkpoints.glob('*.pt'))
    if not names:
        parser.error('missing checkpoint files')
    # Paired first 64 rows of canonical training file, with fixed normalization.
    x = read_idx(args.data, 'train-images-idx3-ubyte.gz', False)[:64]
    y = read_idx(args.data, 'train-labels-idx1-ubyte.gz', False)[:64]
    images = torch.from_numpy(np.array(x)).double().flatten(1).div_(255).sub_(0.1307).div_(0.3081)
    labels = torch.tensor(np.array(y), dtype=torch.long)
    rows = [measure(path, images, labels, args.iterations) for path in names]
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
