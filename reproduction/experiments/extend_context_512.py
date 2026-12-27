"""Run the 512-image switching protocol, one CPU seed at a time."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import switch_protocol
else:
    import switch_protocol


def cached_contexts(src, root, protocol):
    """Match the same clean digits to all five corruptions within each split."""
    import torch

    sys.path.insert(0, str(src))
    from exp_context_switching import ContextMNIST

    cache, hashes = {}, {}
    for split in ("train", "test"):
        cache[split] = {}
        for i, context in enumerate(protocol["schedule"][:5]):
            ds = ContextMNIST(str(root), train=split == "train", context_id=i, num_contexts=5,
                              context_label=context, label_perm=torch.arange(10), corruption=context,
                              subset_size=protocol[split + "_subset"], subset_seed=protocol[split + "_selection_seed"])
            pairs = list(ds)
            cache[split][context] = (torch.stack([x for x, _ in pairs]), torch.tensor([y for _, y in pairs]))
            indices = torch.tensor(ds.base.indices, dtype=torch.int64).numpy().tobytes()
            digest = hashlib.sha256(indices).hexdigest()
            if hashes.setdefault(split, digest) != digest:
                raise RuntimeError("Different source indices across contexts")
    return cache, hashes


def train_seed(seed, variants, protocol, cache):
    """Use the verified model and PC update with a paired shuffle for all variants."""
    import torch
    from exp_context_switching import Config, make_cfg, variant_specs, build_context_model
    from pc import initialize_pc_train_state, pc_train_batch

    torch.set_num_threads(1)
    records = []
    base = Config(device="cpu", seed=seed, num_workers=0)
    initial = None
    for spec in variant_specs(base, list(variants)):
        cfg = make_cfg(base, **spec["overrides"])
        cfg.validate()
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(100000 + seed)
        model = build_context_model(cfg, torch.device("cpu"), context_dim=5)
        digest = hashlib.sha256()
        for name, parameter in model.named_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().numpy().tobytes())
        if initial is not None and digest.hexdigest() != initial:
            raise RuntimeError("Initial parameters differ within seed")
        initial = digest.hexdigest()
        pc = cfg.make_method_cfg(log_every=10000)
        state = initialize_pc_train_state(model, pc)
        for block, context in enumerate(protocol["schedule"], 1):
            x, y = cache["train"][context]
            model.train()
            for _ in range(protocol["epochs_per_block"]):
                for batch in torch.randperm(len(y), generator=order).split(protocol["batch_size"]):
                    with torch.no_grad():
                        _, _, _, state = pc_train_batch(model, x[batch], y[batch], pc, state)
            model.eval()
            with torch.inference_mode():
                for condition, (xx, yy) in cache["test"].items():
                    logits = torch.cat([model(b) for b in xx.split(256)])
                    loss = torch.nn.functional.cross_entropy(logits, yy).item()
                    if not math.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {seed}/{spec['name']}/{block}")
                    correct = (logits.argmax(1) == yy).sum().item()
                    records.append(dict(seed=seed, model_name=spec["name"], block_index=block,
                                        trained_context=context, eval_context=condition, test_acc=correct / len(yy),
                                        correct=correct, n_test=len(yy), test_loss=loss))
        print(f"Completed seed {seed}, {spec['name']}", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testing", type=Path, required=True, help="Paper's companion testing directory")
    parser.add_argument("--data", type=Path, required=True, help="Directory with the four MNIST .gz archives")
    parser.add_argument("--out", type=Path, required=True, help="Results directory for this protocol")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--variants", nargs="+", help="Subset of the three switching models")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Choose distinct nonnegative seeds.")

    testing = args.testing.resolve()
    panel_dir = testing / "statistics" / "replicate"
    vendor = testing / "training" / "vendor"
    for name, digest in json.loads((panel_dir / "upstream_sha256.json").read_text()).items():
        data = (vendor / name).read_bytes()
        if digest not in (hashlib.sha256(data).hexdigest(),
                          hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()):
            raise ValueError(f"{name} differs from the paper's reference code.")

    sys.path.insert(0, str(panel_dir))
    sys.path.insert(0, str(panel_dir.parent))
    import torch
    from replay import stage_data
    from import_upstream import context_endpoints, read_groups

    protocol = switch_protocol.small_protocol()
    protocol.update(torch=str(torch.__version__), device="cpu")
    variants = ('pc_K0', 'full_astro_pc', 'passive_astro_pc')
    if args.variants:
        if len(set(args.variants)) != len(args.variants) or not set(args.variants) <= set(variants):
            parser.error("Choose distinct models from " + ", ".join(variants))
        variants = tuple(args.variants)
        protocol["variants"] = args.variants
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            parser.error("The output directory belongs to another protocol or PyTorch version.")
    else:
        with manifest.open("x", encoding="utf-8") as file:
            json.dump(protocol, file, indent=2)

    def validate(path, seed):
        groups = read_groups(path)
        if set(groups) != {(seed, model) for model in variants}:
            raise ValueError(f"Incomplete or unexpected model/seed data in {path}")
        for rows in groups.values():
            context_endpoints(rows)  # checks the 15 x 5 grid, context order and accuracy bounds
            if any(int(r["n_test"]) != protocol["test_subset"] for r in rows):
                raise ValueError(f"Unexpected test-set size in {path}")

    torch.set_num_threads(1)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        stage_data(args.data, root / "MNIST" / "raw", False)
        cache, hashes = cached_contexts(vendor, root, protocol)
        if hashes != protocol["images_hashes"]:
            raise ValueError("Selected MNIST images differ from the original experiment.")
        # cached_contexts has loaded the same module train_seed imports.
        switch_protocol.install(sys.modules["exp_context_switching"])
        for seed in args.seeds:
            output = args.out / f"context_seed_{seed}.csv"
            if output.exists():
                validate(output, seed)
                print(f"Seed {seed} already complete.", flush=True)
                continue
            rows = train_seed(seed, variants, protocol, cache)
            partial = output.with_suffix(f".{os.getpid()}.tmp")
            with partial.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            validate(partial, seed)
            partial.replace(output)


if __name__ == "__main__":
    main()
