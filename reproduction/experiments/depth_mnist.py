"""One isolated clean static50 training process for a selected depth and seed."""

from __future__ import annotations

import argparse
from array import array
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

from astropc import divergence, mnist_depth as depth
from astropc.datasets import prepare_mnist
from . import records, run_campaign as queue, validation


def initial_hash(model) -> str:
    digest = sha256()
    for parameter in model.layers.parameters():
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class Replay:
    initial: str
    orders: list[str]
    rng: list
    prefix: Any


def replay(job: depth.Run, completed: int = 0) -> Replay:
    """Reproduce the d=4 RNG stream on CPU without reading data or training."""
    import torch
    from torch.utils.data import DataLoader
    from .testing.training.vendor.model import MLP

    if sys.byteorder != "little" or array("I").itemsize != 4:
        raise ValueError("static50 requires little-endian uint32 indices.")
    canonical = depth.Run(4, job.seed, job.model)
    train = DataLoader(range(depth.TRAIN_SIZE), batch_size=depth.BATCH_SIZE, shuffle=True)
    test = DataLoader(range(depth.TEST_SIZE), batch_size=depth.BATCH_SIZE, shuffle=False)
    digest = sha256()
    prefix = digest.copy()
    orders = []
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(job.seed)
        # The MLP also draws auxiliary heads, which are not part of initial_hash.
        initial = initial_hash(MLP(784, canonical.hidden, 10))
        states = [torch.get_rng_state()]
        for epoch in range(1, depth.EPOCHS + 1):
            iter(train)  # DataLoader draws a base seed even with num_workers=0.
            digest.update(array("I", train.batch_sampler.sampler))
            iter(test)
            orders.append(digest.hexdigest())
            states.append(torch.get_rng_state())
            if epoch == completed:
                prefix = digest.copy()
        depth.check_trajectory(canonical, initial, orders, complete=True)
        if job.depth != 4:
            torch.default_generator.manual_seed(job.seed)
            initial = initial_hash(MLP(784, job.hidden, 10))
    return Replay(initial, orders, states, prefix)


class ObservedOrder:
    """Hash the actual sampler, without advancing a second iterator."""

    def __init__(self, sampler, schedule: Replay, observed: list[str]):
        self.sampler = sampler
        self.digest = schedule.prefix.copy()
        self.expected = schedule.orders
        self.observed = observed

    def __iter__(self):
        indices = array("I", self.sampler)
        self.digest.update(indices)
        position = len(self.observed)
        if (len(indices) != depth.TRAIN_SIZE or position >= len(self.expected)
                or self.digest.hexdigest() != self.expected[position]):
            raise ValueError(f"Training order mismatch at epoch {position + 1}.")
        self.observed.append(self.digest.hexdigest())
        yield from indices

    def __len__(self):
        return len(self.sampler)


class Monitor:
    """Check scalars that the vendor loop has already read; diagnose only after a failure."""

    def __init__(self, observed: list[str]):
        self.observed = observed
        self.epoch = self.batch = 0
        self.model = self.store = None
        self.values: dict = {}

    def start(self, epoch: int, model, store: list[dict]) -> None:
        self.epoch, self.batch, self.model, self.store, self.values = epoch, 0, model, store, {}

    def check(self, phase: str, metrics: dict | None = None, **values) -> None:
        batch = self.batch if phase == "train_batch" else None
        if batch is None:
            self.values.update(values)
        try:
            divergence.check(phase, self.epoch, batch, **values)
        except divergence.Divergence as failure:
            if batch is None:
                failure.observed = divergence.encode(self.values)
            trace = [[row.get("step"), row.get("ce_before"), row.get("ce_after")]
                     for row in self.store if row.get("epoch") == self.epoch]
            failure.diagnostics = divergence.encode(dict(
                batch_metrics=metrics, epoch_trace=trace, nonfinite_tensors=divergence.nonfinite(self.model)))
            raise


def check_state(state: dict, job: depth.Run, epoch: int) -> None:
    pc = state["pc_state"]
    history = state["metrics_logging"]
    if (epoch != state["epoch"] or not 1 <= epoch <= depth.EPOCHS
            or len(history) != epoch or len(state["method_metrics"]) != epoch * depth.BATCHES
            or pc.total_neural_actions != epoch * depth.BATCHES * 50
            or len(pc.plasticity_state.layers) != job.depth + 1
            or (pc.astro_controller_state is not None) != (job.model == "full_astro_pc")
            or state["early_stop_state"] is None
            or state["stop_reason"] not in (None, "max_epochs_reached")
            or (state["training_finished"] and epoch != depth.EPOCHS)):
        raise ValueError(f"{job.key}: incompatible training state or budget")
    for i, row in enumerate(history, 1):
        records.require(row, epoch=i, seed=job.seed, dataset="mnist", method="pc",
                        failed=0, imputed_after_failure=0, failure_reason=None)


@contextmanager
def instrument(train, job: depth.Run, identity: dict, schedule: Replay, previous: dict | None):
    """Use the vendor training loop and RNG checkpoint; observe only its boundaries."""
    import torch
    from torch.utils.data import RandomSampler, SequentialSampler

    observed = previous["orders"].copy() if previous else []
    if observed != schedule.orders[:len(observed)]:
        raise ValueError("The checkpoint prefix differs from the canonical sample order.")
    monitor = Monitor(observed)
    make = train.make_data_loaders
    load, save = train.load_training_checkpoint, train.save_training_checkpoint
    epoch_step, mean_dw, test = train.train_one_epoch_pc, train.compute_epoch_mean_dw, train.evaluate

    def loaders(cfg, device):
        training, test = make(cfg, device)
        for loader, size, sampler in ((training, depth.TRAIN_SIZE, RandomSampler),
                                      (test, depth.TEST_SIZE, SequentialSampler)):
            if (len(loader.dataset) != size or loader.batch_size != depth.BATCH_SIZE or loader.drop_last
                    or not isinstance(loader.batch_sampler.sampler, sampler)
                    or (identity["engine"] == "optimized" and loader.cached.sampler is not loader.batch_sampler)):
                raise ValueError("Incompatible data loader for static MNIST.")
        if len(training) != depth.BATCHES:
            raise ValueError("Unexpected batch count.")
        batch = training.batch_sampler
        batch.sampler = ObservedOrder(batch.sampler, schedule, observed)
        return training, test

    def restore(run_dir, **kwargs):
        if initial_hash(kwargs["model"]) != schedule.initial:
            raise ValueError("Initialization differs from the reference MLP.")
        path = depth.checkpoint(Path(run_dir))
        if path.exists() != bool(previous):
            raise ValueError("Checkpoint changed during setup.")
        if not previous:
            # Only the model's initial draws depend on its depth. Subsequent
            # draws must continue from the canonical model, NOT a new seed.
            torch.set_rng_state(schedule.rng[0])
            return None
        records.require(previous, checkpoint_sha256=records.digest(path))
        state = load(run_dir, **kwargs)
        check_state(state, job, len(observed))
        records.require(state, training_finished=previous["finished"])
        rng = state["rng_state"]
        if (not {"torch_random_state", "python_random_state"} <= rng.keys()
                or (kwargs["device"].type == "cuda" and not rng.get("cuda_random_state_all"))
                or not torch.equal(torch.get_rng_state(), schedule.rng[len(observed)])
                or (job.model == "full_astro_pc" and set(state["phago_state"]) != set(range(job.depth + 1)))):
            raise ValueError("Missing or incompatible RNG state or pruning masks in checkpoint.")
        return state

    def epoch(**kwargs):
        number = kwargs["epoch"]
        if number != len(observed) + 1 or not torch.equal(torch.get_rng_state(), schedule.rng[number - 1]):
            raise ValueError("RNG state mismatch before training.")
        kwargs["diagnostics_csv_path"] = None  # keep all batch computations and compact metrics
        engine = import_module("engine")
        step = engine.pc_train_batch

        def guarded(**arguments):
            loss, correct, metrics, state = step(**arguments)
            monitor.batch += 1
            # Both losses are Python floats already read by the batch itself.
            values = dict(ce_before=loss)
            if "ce_after" in metrics:
                values["ce_after"] = metrics["ce_after"]
            monitor.check("train_batch", metrics, **values)
            return loss, correct, metrics, state

        monitor.start(number, kwargs["model"], kwargs["metrics_store"])
        engine.pc_train_batch = guarded
        try:
            loss, accuracy, state = epoch_step(**kwargs)
        finally:
            engine.pc_train_batch = step
        if len(observed) != number:
            raise ValueError("Epoch did not complete one pass over the sampler.")
        if identity["engine"] == "optimized" and not import_module("engine").pc_train_batch.checked:
            raise ValueError("Optimized worker did not check the reference batch.")
        monitor.check("train_epoch", train_loss=loss, train_acc=accuracy)
        return loss, accuracy, state

    def update(method_metrics, number):
        value = mean_dw(method_metrics, number)
        monitor.check("train_epoch", epoch_mean_dW_rms=value)
        return value

    def evaluate(model, loader, device):
        loss, accuracy = test(model, loader, device)
        monitor.check("evaluation", test_loss=loss, test_acc=accuracy)
        return loss, accuracy

    def persist(run_dir, **kwargs):
        number = len(observed)
        check_state(kwargs, job, number)
        if not torch.equal(torch.get_rng_state(), schedule.rng[number]):
            raise ValueError("RNG state mismatch after frozen evaluation.")
        folder = Path(run_dir)
        path = depth.checkpoint(folder)
        path.parent.mkdir(exist_ok=True)
        staged = save(folder / ".saving", **kwargs)
        staged.replace(path)
        proof = dict(**identity, epochs=number, updates=number * depth.BATCHES,
                     orders=observed, order_sha256=observed[-1], checkpoint_sha256=records.digest(path),
                     finished=kwargs["training_finished"])
        if proof["finished"]:
            proof["metrics_sha256"] = depth.fingerprint(depth.read_metrics(folder, job))
        depth.write_json(folder / "checkpoint.json", proof)
        return path

    train.make_data_loaders = loaders
    train.load_training_checkpoint, train.save_training_checkpoint = restore, persist
    train.train_one_epoch_pc, train.compute_epoch_mean_dw, train.evaluate = epoch, update, evaluate
    try:
        yield monitor
    finally:
        train.make_data_loaders = make
        train.load_training_checkpoint, train.save_training_checkpoint = load, save
        train.train_one_epoch_pc, train.compute_epoch_mean_dw, train.evaluate = epoch_step, mean_dw, test


def runtime(job: depth.Run, args: argparse.Namespace):
    from . import worker

    worker.verify_runtime()
    hardware = validation.fingerprint()
    optimized = not args.original and validation.receipt_for(hardware) is not None
    # Pinned checkpoints pickle flat module names. Bind the production batch
    # before the engine imports it, in this one-job child process only.
    sys.path[:0] = [str(worker.VENDOR), str(worker.TRAINING), str(worker.HERE)]
    pc = import_module("pc")
    if optimized:
        from .optimized_pc import TrainBatch

        setattr(pc, "pc_train_batch", TrainBatch(pc))
        setattr(import_module("data"), "DataLoader", worker.CachedLoader)
    train = import_module("train")
    if import_module("engine").pc_train_batch is not pc.pc_train_batch:
        raise RuntimeError("MNIST engine differs from the selected implementation.")
    stage = import_module("exp_static_corruptions")
    base = stage.Config(epochs=depth.EPOCHS, batch_size=depth.BATCH_SIZE,
                        hidden_dims=None if job.depth == 4 else job.hidden,
                        device=args.device or stage.Config.device,
                        num_workers=stage.Config.num_workers if args.workers is None else args.workers,
                        mnist_root=str(queue.ROOT / "data"))
    cfg = stage.make_variant_config(base, job.seed, job.model)
    cfg.validate()
    if cfg.model_dims() != (784, 10) or cfg.get_hidden_dims() != job.hidden:
        raise ValueError("Unexpected MNIST architecture.")
    return train, cfg, hardware, "optimized" if optimized else "original"


def record_divergence(folder: Path, job: depth.Run, info: dict, config: dict, observed: list[str],
                      failure: divergence.Divergence) -> dict:
    """Record the terminal failure, then the status. The last valid checkpoint is never rewritten."""
    last = failure.epoch - 1
    if len(observed) != failure.epoch:
        raise ValueError("Divergence outside the sampled epoch.")
    rows = depth.read_metrics(folder, job, last)
    status = depth.read_status(folder, job)
    records.require(status, status="failed", last_completed_epoch=last)
    kept = None
    if last:
        proof = depth.read_proof(folder, job, config)
        records.require(proof, **info, epochs=last, finished=False, orders=observed[:last])
        kept = dict(epochs=last, sha256=proof["checkpoint_sha256"])
    record = dict(**info, status=divergence.STATUS, model=job.model, seed=job.seed, depth=job.depth,
                  hidden=list(job.hidden), device=config["device"], epoch=failure.epoch, batch=failure.batch,
                  batches=depth.BATCHES, phase=failure.phase, metric=failure.metric, kind=failure.kind,
                  observed=failure.observed, last_valid_epoch=last, orders=list(observed),
                  metrics_sha256=depth.fingerprint(rows), checkpoint=kept, diagnostics=failure.diagnostics,
                  recorded_at=queue.now())
    depth.write_json(folder / divergence.RECORD, record)
    depth.write_json(folder / "status.json", dict(status, status=divergence.STATUS, updated_at=queue.now()))
    return depth.read_divergence(folder, job).proof


def run(job: depth.Run, args: argparse.Namespace) -> dict | None:
    """Return None for a complete result, or the validated record of a numerical divergence."""
    folder = job.folder(args.out)
    with depth.study_lock(args.out):
        selection = depth.inspect(args.out, (job,), args)
        if selection.errors:
            raise ValueError("; ".join(selection.errors))
        if job in selection.curves:
            return None
        if job in selection.diverged and not args.repeat_diverged:
            record = selection.diverged[job].proof
            print(f"{job.key}: terminal numerical divergence; not retrained without --repeat-diverged.", flush=True)
            return record
        previous = selection.resumes.get(job)
        prefix = previous["orders"] if previous else []
        train, cfg, hardware, engine = runtime(job, args)
        config = json.loads(json.dumps(asdict(cfg), default=str))
        schedule = replay(job, len(prefix))
        info = depth.identity(job, config, schedule.initial, hardware, engine, depth.trainer_digest())
        depth.check_identity(job, config, info)
        if previous:
            records.require(previous, **info)
        peers = {job: depth.Curve(config, dict(**info, orders=schedule.orders), [])}
        for other in depth.grid(depth.DEPTHS, (job.seed,), depth.MODELS):
            if other == job:
                continue
            other_folder = other.folder(args.out)
            if (other_folder / "result.json").is_file():
                peers[other] = depth.read_curve(other_folder, other)
            elif (other_folder / divergence.RECORD).is_file():
                peers[other] = depth.read_divergence(other_folder, other)
            elif depth.checkpoint(other_folder).exists():
                peers[other] = depth.Curve(records.read_record(other_folder / "config.json"),
                                           depth.read_checkpoint(other_folder, other), [])
        depth.check_pairs(peers)
        failure = None
        with instrument(train, job, info, schedule, previous) as monitor:
            prepare_mnist(Path(cfg.mnist_root) / "MNIST" / "raw")
            if job in selection.restarts:
                preserved = folder.with_name(f"{job.key}-interrupted-{uuid4().hex}")
                folder.rename(preserved)
                print(f"No checkpoint. Preserved {preserved} and restarting from scratch.")
            if job in selection.diverged:
                preserved = folder.with_name(f"{job.key}-diverged-{uuid4().hex}")
                folder.rename(preserved)
                print(f"Preserved the diverged run in {preserved}; repeating it from scratch.")
            print(f"{job.key}: {engine}, {cfg.device}, environment {info['environment']}", flush=True)
            try:
                train.main(cfg, run_name=job.key, save_run_plots=False, output_root=str(folder.parent))
            except divergence.Divergence as caught:
                failure = caught
        if failure is not None:
            record = record_divergence(folder, job, info, config, monitor.observed, failure)
            print(f"{job.key}: numerical divergence at epoch {record['epoch']}, {record['phase']}, "
                  f"{record['metric']} = {record['kind']}; last valid epoch {record['last_valid_epoch']}. "
                  f"Record: {folder / divergence.RECORD}", flush=True)
            return record
        proof = depth.read_checkpoint(folder, job)
        records.require(proof, **info, finished=True, epochs=depth.EPOCHS,
                        metrics_sha256=depth.fingerprint(depth.read_metrics(folder, job)))
        records.require(records.read_record(folder / "status.json"), status="completed",
                        last_completed_epoch=depth.EPOCHS, stop_reason="max_epochs_reached")
        depth.write_json(folder / "result.json", proof)
        depth.read_curve(folder, job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--depth", required=True, type=int, choices=depth.DEPTHS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--model", required=True, choices=depth.MODELS)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--repeat-diverged", action="store_true")
    parser.set_defaults(input=None, report=False)
    args = parser.parse_args()
    if args.seed < 0 or (args.workers is not None and args.workers < 0):
        parser.error("seed and worker count must be nonnegative")
    if run(depth.Run(args.depth, args.seed, args.model), args) is not None:
        sys.exit(divergence.EXIT_CODE)


if __name__ == "__main__":
    main()
