"""Reproduce the noisy-XOR diagnostic from the pinned Astro-PC study source."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--astro-repo", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch

    repo = args.astro_repo.resolve()
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        # torch 2.6 does not expose generator= on randn_like. Keep the upstream
        # sample shape, dtype, device and local generator unchanged.
        source = (repo / "data.py").read_text()
        original = "torch.randn_like(x, generator=g)"
        if source.count(original) != 1:
            raise ValueError("Use the Astro-PC code revision specified in the README.")
        Path(tmp, "data.py").write_text(source.replace(original,
            "torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=g)"))
        sys.path[:0] = [tmp, str(repo)]
        from config import Config
        from train import main as train
        cfg = replace(Config(), dataset="xor", seed=0, device="cpu", num_workers=0, epochs=50)
        train(cfg=cfg, run_name="xor_seed0", output_root=str(args.out),
              save_run_plots=False)


if __name__ == "__main__":
    main()
