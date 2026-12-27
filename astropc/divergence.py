"""Numerical divergence as the terminal outcome of one training run, not of the queue.

The checks only read Python numbers that the training loop has already copied
to the CPU. They never convert tensors, so they add no device synchronization.
`Divergence` is deliberately not a ValueError, RuntimeError or ArithmeticError:
software, CUDA, memory, file and provenance errors remain separate failures.
"""

from __future__ import annotations

import json
import math

EXIT_CODE = 3
RECORD = "divergence.json"
STATUS = "failed_divergence"
KINDS = ("nan", "+inf", "-inf")
PHASES = ("train_batch", "train_epoch", "evaluation")


def kind(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return "+inf" if value > 0 else "-inf"


def encode(value):
    """Valid JSON: non-finite numbers become their kind; tensors and objects only their type."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else kind(value)
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return f"<{type(value).__name__}>"


class Divergence(Exception):
    """First non-finite essential metric of one training run."""

    def __init__(self, phase: str, metric: str, value: float, epoch: int, batch: int | None, observed: dict):
        self.phase, self.metric, self.kind = phase, metric, kind(value)
        self.epoch, self.batch = epoch, batch
        self.observed = encode(observed)
        self.diagnostics: dict = {}
        where = f"epoch {epoch}" + (f", batch {batch}" if batch is not None else "")
        super().__init__(f"non-finite {metric} ({self.kind}) in {phase}, {where}")


def check(phase: str, epoch: int, batch: int | None = None, **values) -> None:
    """Raise Divergence at the first non-finite value, in argument order."""
    for metric, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            # A tensor here would need a device read; that is a programming error.
            raise TypeError(f"{metric}: expected a Python number already on the CPU, got {type(value).__name__}")
        if not math.isfinite(value):
            raise Divergence(phase, metric, value, epoch, batch, values)


def nonfinite(model) -> dict[str, dict[str, int]]:
    """After a failure only: count NaN and infinities in each floating tensor of the model."""
    import torch

    counts = {}
    with torch.no_grad():
        for name, tensor in (*model.named_parameters(), *model.named_buffers()):
            if not tensor.is_floating_point():
                continue
            values = tensor.detach()
            found = {"nan": int(torch.isnan(values).sum()), "+inf": int(torch.isposinf(values).sum()),
                     "-inf": int(torch.isneginf(values).sum())}
            if any(found.values()):
                counts[name] = dict(found, size=values.numel())
    return counts


def check_record(record: dict, *, epochs: int, batches: int) -> None:
    """Fields shared by every terminal divergence record."""
    json.dumps(record, allow_nan=False)  # a reader that accepts NaN or Infinity must not accept the record
    epoch, batch, phase = record.get("epoch"), record.get("batch"), record.get("phase")
    observed = record.get("observed")
    if (record.get("status") != STATUS or phase not in PHASES or record.get("kind") not in KINDS
            or type(epoch) is not int or not 1 <= epoch <= epochs
            or record.get("last_valid_epoch") != epoch - 1 or record.get("batches") != batches
            or (batch is None) != (phase != "train_batch")
            or (batch is not None and (type(batch) is not int or not 1 <= batch <= batches))
            or not isinstance(observed, dict) or observed.get(record.get("metric")) != record["kind"]):
        raise ValueError("Invalid numerical divergence record")


def describe(record: dict) -> str:
    batch = record["batch"]
    where = f"epoch {record['epoch']}" + (f", batch {batch} of {record['batches']}" if batch is not None else "")
    last = record["last_valid_epoch"]
    kept = f"checkpoint of epoch {last} kept" if last else "no valid epoch or checkpoint"
    return f"{where}, {record['phase']}, {record['metric']} = {record['kind']}; last valid epoch {last}; {kept}"
