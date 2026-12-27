"""Run the independent noisy-XOR finite-inference experiment; see README.md."""
import argparse
import csv
import json
import os
import platform
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

# Small dense products are faster and more reproducible with a single BLAS thread.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


@dataclass(frozen=True)
class Config:
    widths: tuple = (8, 16, 16, 2)
    train_size: int = 512
    test_size: int = 512
    batch_size: int = 64
    epochs: int = 24
    input_noise: float = 0.35
    eta: float = 0.075
    beta: float = 3.0
    state_step: float = 0.025
    horizon: int = 2
    rho: float = 0.85
    relaxation: float = 0.25
    amplitude: float = 0.25
    coupling: float = 0.5
    passive_drive: float = 0.5
    controller_every_batches: int = 2
    baseline_events: int = 5
    pruning_after_batches: int = 30
    pruning_every_batches: int = 6
    pruning_patience: int = 2
    pruning_cap: float = 0.01
    eps: float = 1e-12


VARIANTS = ("PC", "Full", "NoMemory", "NoCoupling", "NoLeak", "NoPrune", "Passive")


def task(seed, cfg):
    data_rng, init_rng, order_rng = (np.random.default_rng(s)
                                     for s in np.random.SeedSequence(seed).spawn(3))

    def draw(n):
        signs = data_rng.choice([-1.0, 1.0], size=(n, 2))
        signal = signs + data_rng.normal(0, cfg.input_noise, size=signs.shape)
        distractors = data_rng.standard_normal((n, cfg.widths[0] - 2))
        return np.column_stack([signal, distractors]), (signs[:, 0] != signs[:, 1]).astype(int)

    train, test = draw(cfg.train_size), draw(cfg.test_size)
    weights = [init_rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b))
               for a, b in zip(cfg.widths[:-1], cfg.widths[1:])]
    order = [order_rng.permutation(cfg.train_size) for _ in range(cfg.epochs)]
    return train, test, weights, order


def feedforward(x, weights, biases):
    r = [x]
    for w, b in zip(weights[:-1], biases[:-1]):
        r.append(np.tanh(r[-1] @ w + b))
    r.append(r[-1] @ weights[-1] + biases[-1])
    return r


def softmax(z):
    ex = np.exp(z - z.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def factors(r, weights, biases):
    pred = [np.tanh(r[i] @ w + b) for i, (w, b)
            in enumerate(zip(weights[:-1], biases[:-1]))]
    pred.append(r[-2] @ weights[-1] + biases[-1])
    errors = [state - hat for state, hat in zip(r[1:], pred)]
    delta = [e * (1 - h*h) for e, h in zip(errors[:-1], pred[:-1])]
    return errors, [*delta, errors[-1]]


def local_drives(x, y, weights, biases, n_steps, cfg):
    r = feedforward(x, weights, biases)
    prob = softmax(r[-1])
    prob[np.arange(len(y)), y] -= 1.0
    r[-1] -= cfg.beta * prob
    for _ in range(n_steps):
        errors, delta = factors(r, weights, biases)
        for l in range(len(weights) - 1):
            r[l + 1] += cfg.state_step * (-errors[l] + delta[l + 1] @ weights[l + 1].T)
    errors, delta = factors(r, weights, biases)
    dw = [r[l].T @ d / len(y) for l, d in enumerate(delta)]
    db = [d.mean(axis=0) for d in delta]
    e = np.array([np.mean(err**2) for err in errors])
    a = np.array([np.mean(state**2) for state in r[1:]])
    return dw, db, e / (e + a + cfg.eps)


class History:
    def __init__(self, horizon, rho):
        self.coeff = np.arange(1, horizon + 2, dtype=float)**(-rho)
        self.items = deque(maxlen=horizon + 1)

    def push(self, drives):
        self.items.appendleft(drives)
        c = self.coeff[:len(self.items)]
        return [sum(w * a for w, a in zip(c / c.sum(), layer)) for layer in zip(*self.items)]


class Controller:
    def __init__(self, n_layers, cfg):
        self.cfg = cfg
        # Rows are receiving layers. Support is the immediately adjacent layers.
        ix = np.arange(n_layers)
        near = (np.abs(ix[:, None] - ix[None, :]) == 1).astype(float)
        self.neighbor = near / near.sum(axis=1, keepdims=True)
        self.state = np.zeros(n_layers)
        self.gain = np.ones(n_layers)
        self.baseline = np.full(n_layers, np.inf)
        self.excess = np.zeros(n_layers)
        self.leak = np.zeros(n_layers)
        self.events = 0

    def update(self, mismatch, variant):
        c = self.cfg
        self.events += 1
        drive = c.passive_drive if variant == "Passive" else mismatch
        coupling = 0.0 if variant == "NoCoupling" else c.coupling * (self.neighbor @ np.tanh(self.state))
        self.state = (1-c.relaxation) * self.state + c.relaxation * (drive + coupling)
        self.gain = 1.0 + c.amplitude * np.tanh(self.state)
        if self.events <= c.baseline_events:
            self.baseline = np.minimum(self.baseline, self.gain)
        if self.events >= c.baseline_events:
            self.excess = np.maximum(self.gain - self.baseline, 0.0)
            if variant != "NoLeak":
                self.leak = self.neighbor @ self.excess


def prune(history_weights, mask, age, permissive, cfg):
    # Ranking occurs only at scheduled events; patience means consecutive selections.
    for drive, alive, count, gate in zip(history_weights, mask, age, permissive):
        usefulness = np.abs(drive)
        avg = usefulness.mean()
        pressure = gate * np.maximum((avg - usefulness) / (avg + cfg.eps), 0)
        candidates = np.flatnonzero(alive & (pressure > 0))
        room = max(int(np.ceil(cfg.pruning_cap * alive.size)) - np.count_nonzero(~alive), 0)
        k = min(room, len(candidates))
        selected = np.zeros(alive.size, dtype=bool)
        if k:
            ix = np.argsort(-pressure.flat[candidates], kind="stable")[:k]
            selected[candidates[ix]] = True
        selected = selected.reshape(alive.shape)
        count[~selected] = 0
        count[selected] += 1
        alive[count >= cfg.pruning_patience] = False


def metrics(dataset, weights, biases):
    x, y = dataset
    z = feedforward(x, weights, biases)[-1]
    z -= z.max(axis=1, keepdims=True)
    loss = (np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y]).mean()
    return float(loss), float((z.argmax(axis=1) == y).mean())


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def simulate(args):
    seed, steps, variant, cfg = args
    train, test, weights, order = task(seed, cfg)
    initial = [w.copy() for w in weights]
    biases = [np.zeros(w.shape[1]) for w in weights]
    mask = [np.ones_like(w, dtype=bool) for w in weights]
    age = [np.zeros_like(w, dtype=int) for w in weights]
    history = History(0 if variant in ("PC", "NoMemory") else cfg.horizon, cfg.rho)
    ctl = Controller(len(weights), cfg)
    batches = 0
    raw_first_rms = filtered_ratio_num = filtered_ratio_den = gain_sum = leak_sum = 0.
    epochs = []
    x, y = train
    train0, _ = metrics(train, weights, biases)
    for ep, indices in enumerate(order, start=1):
        for start in range(0, len(indices), cfg.batch_size):
            ids = indices[start:start+cfg.batch_size]
            dw, db, mismatch = local_drives(x[ids], y[ids], weights, biases, steps, cfg)
            n = len(dw)
            h = history.push(dw + db)
            batches += 1
            if variant != "PC" and batches % cfg.controller_every_batches == 0:
                ctl.update(mismatch, variant)
            g = ctl.gain + ctl.leak
            if (variant not in ("PC", "NoPrune") and batches > cfg.pruning_after_batches
                    and batches % cfg.pruning_every_batches == 0):
                prune(h[:n], mask, age, ctl.excess + ctl.leak, cfg)
            for l in range(n):
                weights[l] += cfg.eta * g[l] * h[l]
                weights[l] *= mask[l]
                biases[l] += cfg.eta * g[l] * h[n + l]
            raw_first_rms += rms(dw[0])
            filtered_ratio_num += sum(np.sum(t*t) for t in h[:n])
            filtered_ratio_den += sum(np.sum(t*t) for t in dw)
            gain_sum += g.mean()
            leak_sum += ctl.leak.mean()
        train_ce, train_acc = metrics(train, weights, biases)
        test_ce, test_acc = metrics(test, weights, biases)
        epochs.append(dict(seed=seed, steps=steps, variant=variant, epoch=ep,
                           train_ce=train_ce, train_acc=train_acc, test_ce=test_ce, test_acc=test_acc))
    row = {key: value for key, value in epochs[-1].items() if key != "epoch"}
    row.update(initial_train_ce=train0, first_drive_rms=raw_first_rms/batches,
               first_weight_shift_rms=rms(weights[0] - initial[0]),
               filtered_to_raw_norm=np.sqrt(filtered_ratio_num/filtered_ratio_den),
               mean_gain=gain_sum/batches, mean_received_leak=leak_sum/batches,
               pruned_count=sum(np.count_nonzero(~m) for m in mask),
               **{f"pruned_layer_{i+1}": np.count_nonzero(~m) for i,m in enumerate(mask)})
    if not np.isfinite(list(value for value in row.values() if not isinstance(value, str))).all():
        raise FloatingPointError(f"Nonfinite result for {seed}, {steps}, {variant}")
    return row, epochs


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=12, help="number of matched seeds starting at 0")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 50])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    if min(args.seeds, args.workers, *args.steps) < 1 or len(set(args.steps)) != len(args.steps):
        p.error("seeds, workers and distinct step budgets must be positive")
    cfg = Config()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, n, v, cfg) for s in range(args.seeds) for n in args.steps for v in VARIANTS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        output = list(pool.map(simulate, jobs))
    rows = [row for row, _ in output]
    save_csv(args.out/"seed_metrics.csv", rows)
    save_csv(args.out/"epoch_metrics.csv", [row for _, epoch_rows in output for row in epoch_rows])
    info = dict(config=asdict(cfg), seeds=list(range(args.seeds)), inference_steps=args.steps,
                variants=VARIANTS, python=platform.python_version(), numpy=np.__version__)
    (args.out/"protocol.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Completed {len(rows)} runs; saved {args.out}")


if __name__ == "__main__":
    main()
