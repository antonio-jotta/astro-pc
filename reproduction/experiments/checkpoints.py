"""Execution-only checks. Planning and archive inspection never unpickle checkpoints."""

from dataclasses import asdict
from importlib import import_module
import json
from pathlib import Path
import sys

if __package__:
    from . import records
    from .testing.statistics.replicate.replay import REF
else:
    import records
    from testing.statistics.replicate.replay import REF


def check_weights(folder: Path, models: tuple[str, ...], seeds=range(5)) -> None:
    import torch

    widths = [784, 256, 256, 256, 128, 10]
    for seed in seeds:
        for model in models:
            path = folder / f"{model}-seed{seed}.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            records.require(saved, seed=seed, method=model, activation="tanh", epochs=1,
                            upstream_commit=REF, hidden_widths=widths[1:-1])
            for i, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
                for name, shape in (("weight", (outputs, inputs)), ("bias", (outputs,))):
                    tensor = saved["state_dict"][f"layers.{i}.{name}"]
                    if (tensor.shape != shape or tensor.dtype != torch.float32
                            or not torch.isfinite(tensor).all()):
                        raise ValueError(f"Invalid {model} layer {i} {name}: {path}")


def check_static(run: Path, resume: bool) -> None:
    """Read trusted vendor state in its own interpreter, with the original flat module names."""
    import torch

    vendor = import_module("exp_static_corruptions")
    saved = records.read_record(run / "config.json")
    model, seed = run.name.rsplit("__seed", 1)
    base = vendor.Config(num_workers=saved["num_workers"])
    if not resume:
        base = vendor.Config(num_workers=saved["num_workers"], device=saved["device"])
    cfg = vendor.make_variant_config(base, int(seed), model)
    if saved != json.loads(json.dumps(asdict(cfg), default=str)):
        raise ValueError(f"Incompatible configuration: {run}")
    status = records.read_record(run / "status.json")
    epoch = status["last_completed_epoch"]
    checkpoint = torch.load(run / "checkpoints/checkpoint_last.pt", map_location="cpu", weights_only=False)
    records.require(checkpoint, epoch=epoch, training_finished=status["status"] == "completed")
    if not resume and (epoch != 50 or not checkpoint["training_finished"]):
        raise ValueError(f"Expected a finished epoch-50 checkpoint: {run}")
    history = checkpoint["metrics_logging"]
    if (len(history) != epoch or any(r["epoch"] != i or r["seed"] != cfg.seed
                                    or r["failed"] or r["imputed_after_failure"]
                                    for i, r in enumerate(history, 1))):
        raise ValueError(f"Invalid checkpoint history: {run}")
    network = vendor.build_model(cfg, torch.device("cpu"))
    network.load_state_dict(checkpoint["model_state_dict"])
    masks = checkpoint["phago_state"] or {}
    if set(masks) != set(network.phago or {}):
        raise ValueError(f"Missing or unexpected pruning state: {run}")
    for layer, state in masks.items():
        network.phago[layer].load_state_dict(state)
    pc = checkpoint["pc_state"]
    if (pc is None or pc.total_neural_actions != epoch * 938 * cfg.pc_infer_steps
            or (pc.astro_controller_state is not None) != cfg.astro_controller_enabled
            or len(pc.plasticity_state.kernel) != cfg.pc_frac_memory_len + 1):
        raise ValueError(f"Invalid PC state: {run}")
    if resume:
        rng = checkpoint["rng_state"]
        if (not rng.get("python_random_state") or not torch.is_tensor(rng.get("torch_random_state"))
                or cfg.device == "cuda" and len(rng.get("cuda_random_state_all", ())) != torch.cuda.device_count()):
            raise ValueError(f"Missing sampler RNG state: {run}")
        # The pinned shuffled loader uses the global CPU generator; the vendor restores it at epoch boundaries.
        import_module("checkpointing")._restore_rng_state(rng)


if __name__ == "__main__":
    sys.path.insert(0, str(records.TESTING / "training" / "vendor"))
    for directory in sys.argv[2:]:
        check_static(Path(directory), sys.argv[1] == "resume")
