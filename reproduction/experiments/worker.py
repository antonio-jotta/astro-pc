"""Optimized MNIST worker: run a bundled 2db791e stage with the production PC batch.

    python worker.py SCRIPT [ARGS...]                 # requires a validation receipt for this environment
    python worker.py --unvalidated SCRIPT [ARGS...]   # validation and benchmarks only

The launchers select this worker only where `validation.resolve()` finds a passing receipt;
otherwise, or with --original, they run SCRIPT directly. The stage itself is unchanged.
"""

from __future__ import annotations

from contextlib import closing
import csv
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
TESTING = HERE / "testing"
TRAINING = TESTING / "training"
VENDOR = TRAINING / "vendor"
STAGES = (TRAINING / "run_mnist.py", HERE / "extend_context_512.py", VENDOR / "exp_static_corruptions.py",
          HERE / "switch_protocol.py", VENDOR / "exp_fgsm.py")


def verify_vendor() -> None:
    manifest = TESTING / "statistics" / "replicate" / "upstream_sha256.json"
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in VENDOR.glob("*.py")}
    if actual != expected:
        raise ValueError("Optimized MNIST requires the unmodified vendor 2db791e sources.")


def verify_runtime() -> None:
    verify_vendor()
    if torch.get_float32_matmul_precision() != "highest" or torch.get_default_dtype() != torch.float32:
        raise RuntimeError("Optimized MNIST requires float32 and highest matmul precision (no TF32).")


class _Indexed(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return index, *self.dataset[index]


class _Batches(Dataset):
    def __init__(self, images, labels, lookup=None):
        self.images = images
        self.labels = labels
        self.lookup = lookup

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, indices):
        index = torch.as_tensor(indices, dtype=torch.long)
        images = self.images.index_select(0, index)
        if self.lookup is not None:
            images = torch.from_numpy(self.lookup[images.numpy()]).unsqueeze(1)
        return images, self.labels.index_select(0, index)


class CachedLoader(DataLoader):
    """Cache only the pinned, deterministic, index-addressed MNIST transforms."""

    def __init__(self, dataset, **kwargs):
        from PIL import Image
        from torchvision.datasets import MNIST
        from torchvision.transforms import Normalize, ToTensor

        super().__init__(_Indexed(dataset), **kwargs)
        self.cached = None
        if type(dataset) is MNIST:
            if (dataset.target_transform is not None or
                    [type(t) for t in dataset.transform.transforms] != [ToTensor, Normalize]):
                raise ValueError("Expected the pinned pointwise MNIST transforms.")
            # Evaluate the actual transform on the entire input alphabet. No
            # float image is quantized: the IDX source is already uint8.
            ramp = torch.arange(784).to(torch.uint8).view(28, 28).numpy()
            lookup = dataset.transform(Image.fromarray(ramp)).flatten()[:256].numpy()
            self.cached = self._loader(_Batches(dataset.data, dataset.targets, lookup))

    def _loader(self, cache):
        # Retain DataLoader's per-iterator RNG draw AND the original batch sampler.
        return DataLoader(cache, sampler=self.batch_sampler, batch_size=None,
                          generator=self.generator, pin_memory=self.pin_memory)

    def __iter__(self):
        if self.cached is not None:
            return iter(self.cached)
        return self._fill(super().__iter__())

    def _fill(self, batches):
        count = 0
        size = len(self.dataset)
        cache = None
        for indices, x, y in batches:
            if cache is None:
                cache = _Batches(x.new_empty((size, *x.shape[1:])), y.new_empty((size,)))
            cache.images.numpy()[indices.numpy()] = x.numpy()
            cache.labels.numpy()[indices.numpy()] = y.numpy()
            count += len(indices)
            yield x, y
        if cache is None or count != size:
            raise ValueError("Expected one complete MNIST pass without dropping the last batch.")
        self.cached = self._loader(cache)


class Diagnostics:
    """Keep a single stream open, still flushing every completed batch."""

    def __init__(self, engine):
        self.engine = engine
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()

    def __call__(self, csv_path, *, epoch, step, batch_metrics):
        if csv_path is None:
            return
        if self.stream is None or self.stream.name != str(csv_path):
            self.close()
            path = Path(csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.stream = path.open("a", newline="", encoding="utf-8")
            self.writer = csv.writer(self.stream)
            if not self.stream.tell():
                self.writer.writerow(("epoch", "step", "source_key", "metric", "layer", "value"))
        for key, metric in self.engine.LAYER_DIAGNOSTIC_METRICS.items():
            values = batch_metrics.get(key)
            if isinstance(values, (list, tuple)):
                self.writer.writerows(
                    (int(epoch), int(step), key, metric, i, float(value))
                    for i, value in enumerate(values, 1) if self.engine._is_number_like(value)
                )
        self.stream.flush()


def main() -> None:
    argv = sys.argv[1:]
    unvalidated = argv[:1] == ["--unvalidated"]
    if unvalidated:
        argv = argv[1:]
    if not argv:
        raise SystemExit(__doc__)
    script = Path(argv[0]).resolve()
    if script not in STAGES:
        raise ValueError(f"Not a supported bundled MNIST stage: {script}")
    verify_runtime()
    # Preserve the flat pickle module names. Install before engine and the stages
    # bind `from pc import pc_train_batch`; the parent CLI never imports these.
    sys.path[:0] = [str(VENDOR), str(TRAINING), str(HERE)]
    resolution = import_module("validation").resolve()
    if resolution["implementation"] != "optimized" and not unvalidated:
        raise SystemExit(f"Optimized MNIST not certified here: {resolution['reason']}. "
                         "Validate this environment or run the original stage (--original).")
    receipt = resolution.get("fingerprint") if resolution["implementation"] == "optimized" else None

    sys.argv = argv
    pc = import_module("pc")
    optimized = import_module("optimized_pc")
    setattr(pc, "pc_train_batch", optimized.TrainBatch(pc))
    engine = import_module("engine")
    stage = import_module(script.stem)
    if script.name == "exp_static_corruptions.py":
        setattr(import_module("data"), "DataLoader", CachedLoader)
    elif script.name == "exp_fgsm.py":
        setattr(stage, "DataLoader", CachedLoader)
    print(f"Optimized MNIST | vendor 2db791e verified | {script.name} | float32 | "
          f"validation receipt {receipt or 'none (explicit validation run)'}", flush=True)
    with closing(Diagnostics(engine)) as diagnostics:
        setattr(engine, "_append_layer_diagnostics_csv", diagnostics)
        if script.name == "switch_protocol.py":
            if Path(sys.argv[1]).resolve() != VENDOR:
                raise ValueError("Optimized switching requires the bundled vendor.")
            stage.main(loader=CachedLoader)
        else:
            stage.main()


if __name__ == "__main__":
    main()
