"""Apply the switching protocols without modifying the frozen reference."""

from functools import wraps
from importlib import import_module
from pathlib import Path
import json
import subprocess
import sys
from types import SimpleNamespace


COUPLING = 0.5
TEST_NOISE_BASE = 1_000_000
TEST_NOISE_STRIDE = 10_000
TEST_NOISE_RULE = f"{TEST_NOISE_BASE} + {TEST_NOISE_STRIDE} * seed + position"


def gaussian_test_seed(seed, size):
    """First Gaussian test draw for a run. ContextMNIST adds the sample position."""
    if size > TEST_NOISE_STRIDE:
        raise ValueError("Gaussian test set exceeds the reserved seed range")
    return TEST_NOISE_BASE + TEST_NOISE_STRIDE * int(seed)


def independent_test_noise(make_loaders):
    """Adapt the frozen loaders without changing subset selection or training."""
    @wraps(make_loaders)
    def build(*, seed, **kwargs):
        result = make_loaders(seed=seed, **kwargs)
        _, test, info, _, _ = result
        if "gaussian_noise" in test:
            dataset = test["gaussian_noise"].dataset
            # CachedLoader wraps ContextMNIST in _Indexed until the first pass.
            if not hasattr(dataset, "noise_seed"):
                dataset = dataset.dataset
            if dataset.corruption != "gaussian_noise":
                raise ValueError("Unexpected Gaussian test dataset")
            dataset.noise_seed = gaussian_test_seed(seed, len(dataset))
            info["gaussian_noise"]["test_noise_seed"] = TEST_NOISE_RULE
        return result

    return build


def check_noise_rule(manifest):
    gaussian = manifest.get("context_info", {}).get("gaussian_noise", {})
    if gaussian.get("test_noise_seed") != TEST_NOISE_RULE:
        raise ValueError("Incompatible Gaussian test noise. Choose a new output directory.")


def check_noise_output(root):
    """Check before the reference overwrites the manifest or skips completed runs."""
    path = root / "context_manifest.json"
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "gaussian_noise" in manifest["contexts"]:
            check_noise_rule(manifest)
    elif any(p.name in {"config.json", "checkpoint_last.pt", "status.json"} for p in root.glob("*/*")):
        raise ValueError(f"Missing {path}. Choose a new output directory.")


def small_protocol():
    """Design of the 512-image panel, including the two fixed selections."""
    contexts = ["clean", "gaussian_noise", "motion_blur", "pixelation", "brightness"]
    return dict(upstream="2db791ef85a985e269cbfbf83d62fe3625ec1e48",
                schedule=contexts * 3, train_subset=512, test_subset=1000,
                train_selection_seed=941123, test_selection_seed=942123,
                images_hashes={
                    "train": "69503e740dc8f1d6e42002bfb7668d019d8b2fc3faea6cdfadd4962606ac6547",
                    "test": "4397af6fae0958caa9a57e59779119074e628e6ba8ab895f44ca200add695b8b",
                },
                epochs_per_block=2, context_scale=1, coupling=COUPLING,
                hidden=[256, 256, 256, 128], infer_steps=50, batch_size=64,
                updates_per_block=16, shuffle_seed="100000 + seed")


def install(stage):
    original = stage.variant_specs

    @wraps(original)
    def specs(base_cfg, *args, **kwargs):
        if base_cfg.astro_controller_state_coupling_strength != COUPLING:
            raise ValueError("Unexpected MNIST base coupling strength")
        variants = original(base_cfg, *args, **kwargs)
        for variant in variants:
            options = variant["overrides"]
            if options["astro_controller_state_coupling_enabled"]:
                options["astro_controller_state_coupling_strength"] = COUPLING
        return variants

    stage.variant_specs = specs
    stage.make_context_loaders = independent_test_noise(stage.make_context_loaders)


def replay(path):
    """Keep the upstream replay schedule, routing its switching child through this adapter."""
    sys.path.insert(0, str(path.parent))
    driver = import_module("replay")

    def launch(command, **kwargs):
        python, script, *args = command
        if Path(script).name == "exp_context_switching.py":
            command = [python, Path(__file__).resolve(), Path(script).parent, *args]
        return subprocess.run(command, **kwargs)

    driver.subprocess = SimpleNamespace(run=launch)
    driver.main()


def main(loader=None):
    if sys.argv[1] == "--replay":
        del sys.argv[1]
        return replay(Path(sys.argv.pop(1)).resolve())
    vendor = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(vendor))
    stage = import_module("exp_context_switching")
    install(stage)
    if loader is not None:
        stage.DataLoader = loader
    args = stage.parse_args()
    if not args.summary_only:
        check_noise_output(Path(args.out_dir))
        for path in Path(args.out_dir).glob("*/config.json"):
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved.get("astro_controller_state_coupling_enabled") and
                    saved.get("astro_controller_state_coupling_strength") != COUPLING):
                raise ValueError(f"Incompatible coupling in {path}. Choose a new output directory.")
    stage.main()


if __name__ == "__main__":
    main()
