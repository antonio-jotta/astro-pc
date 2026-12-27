"""Synthetic, fully enumerated task records for offline launcher and audit tests."""

import csv
from io import BytesIO, StringIO
import json
from zipfile import ZipFile

from reproduction.experiments import records, run_experiments as queue
from reproduction.experiments.switch_protocol import TEST_NOISE_RULE, small_protocol


def task(stage, seed, variant=None, *, models=None):
    raw = BytesIO()
    models = models or queue.models_for(stage, variant)
    base = dict(records.reference_config("full_astro_pc", "static50"), seed=seed, epochs=50)
    corruptions = dict(gaussian_std=.275, brightness_delta=.25, motion_kernel=11, pixel_size=5)

    def write(path, rows):
        if isinstance(rows, dict):
            z.writestr(path, json.dumps(rows))
        else:
            stream = StringIO()
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            z.writestr(path, stream.getvalue())

    with ZipFile(raw, "w") as z:
        if stage in ("clean2000", "clean60000"):
            short = stage == "clean2000"
            training = 2000 if short else 60000
            source = "results" if short else "results_full_fgsm"
            cfg = records.read_record(records.TESTING / "training" / source / "protocol.json")
            cfg.update(seeds=[seed], device="cpu", fgsm=None if short else .05)
            write("data/protocol.json", cfg)
            rows = []
            for model in ("PC", "Astro-PC"):
                for e in range(4 if short else 2):
                    splits = ["train", "test"] + (["fgsm_test_eps_0.05"] if e and not short else [])
                    for split in splits:
                        score = 2.25 - e * (.05 + (seed % 2) * (model == "PC") / 200)
                        rows.append(dict(seed=seed, model=model, epoch=e, updates=e * (32 if short else 938),
                                         split=split, ce=score, accuracy=.75, n=training if split == "train" else 10000))
            write("data/metrics.csv", rows)
        elif stage == "static50":
            write("data/manifest.json", dict(base_config=base, seeds=[seed], variants=models,
                  corruptions=queue.CONTEXTS, corruption_parameters=dict(corruptions, corruption_seed=12345)))
            write("data/corrupted_mnist_raw_results.csv", [
                dict(seed=seed, model_name=m, corruption=c, test_acc=.75, test_loss=.5)
                for m in models for c in queue.CONTEXTS])
            for m in models:
                name = f"{m}__seed{seed}"
                folder = "data/runs/" + name
                cfg = dict(records.reference_config(m, stage), seed=seed, epochs=50, num_workers=2, mnist_root="./data")
                write(folder + "/config.json", cfg)
                write(folder + "/status.json", dict(run_name=name, seed=seed, status="completed",
                                                    last_completed_epoch=50, elapsed_time_seconds=1))
                attributes = {k: v for k, v in cfg.items() if k.startswith(("astro_", "pc_frac", "phago_"))}
                write(folder + "/metrics.csv", [
                    dict(seed=seed, epoch=i, train_acc=.75, train_loss=.4, test_acc=.75, test_loss=.5,
                         epoch_mean_dW_rms=.001, dataset="mnist", method="pc", failed=0,
                         imputed_after_failure=0, **attributes) for i in range(1, 51)])
        elif stage == "fgsm50":
            write("data/fgsm_mnist_raw_results.csv", [
                dict(seed=seed, model_name=m, epsilon=e / 100, test_acc=.75, test_loss=.5)
                for m in models for e in range(6)])
        elif stage == "frozen50":
            write("frozen_epoch50.csv", [
                dict(seed=seed, run=f"{m}__seed{seed}", epoch=50, split=part, frozen_ce=.5,
                     accuracy=.75, n=n) for m in models for part, n in (("train", 60000), ("test", 10000))])
        else:
            small = stage == "switch512"
            if small:
                write("data/protocol.json", dict(small_protocol(), device="cpu"))
            else:
                write("data/context_manifest.json", dict(
                    base_config=base, selected_variants=models, context_dim=5, context_task="corruption",
                    context_info={"gaussian_noise": {"test_noise_seed": TEST_NOISE_RULE}},
                    contexts=queue.CONTEXTS, cycles=3, schedule=queue.CONTEXTS * 3, block_epochs=2,
                    batch_size=64, context_scale=1, train_subset=None, test_subset=None, seeds=[seed],
                    corruption_parameters=corruptions, variants=[
                        dict(name=m, overrides=records.reference_config(m, stage)) for m in models]))
            write(f"data/context_seed_{seed}.csv" if small else "data/context_eval_metrics.csv", [
                dict(seed=seed, model_name=m, block_index=b, trained_context=c, eval_context=k,
                     test_acc=.75, test_loss=.5, correct=750, n_test=1000, global_epoch=2*b)
                for m in models for b, c in enumerate(queue.CONTEXTS * 3, 1) for k in queue.CONTEXTS])
    return raw.getvalue()


def bundle(seeds=(5, 6), ablations=False):
    data = BytesIO()
    with ZipFile(data, "w") as z:
        for job in queue.plan(seeds, ablations):
            z.writestr(f"queue/{queue.key(*job)}.zip", task(*job))
    return ZipFile(data)
