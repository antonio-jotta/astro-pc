"""Cumulative MNIST ablations on the complete panel of paired seeds."""

from collections import defaultdict
from dataclasses import dataclass, field
import math
from statistics import fmean, stdev

from astropc.registry import SEVEN
from reproduction.experiments.testing.statistics.import_upstream import (
    CONTEXTS, EPSILONS, context_endpoints, fgsm_endpoints, static_endpoints,
)

PC, *INTERMEDIATE, ASTRO, PASSIVE = SEVEN
STAGES = {
    "static50": ("corrupted_mnist_raw_results.csv", static_endpoints),
    "fgsm50": ("fgsm_eval/fgsm_mnist_raw_results.csv", fgsm_endpoints),
    "switch60000": ("context_eval_metrics.csv", context_endpoints),
}
PANELS = (
    ("A", SEVEN[:-1], ("clean_accuracy_pp", "gaussian_noise_accuracy_pp", "motion_blur_accuracy_pp",
                       "brightness_accuracy_pp", "pixelation_accuracy_pp", "mean_corrupted_accuracy_pp")),
    ("B", SEVEN[:-1], tuple(f"fgsm_ce_{e:03}" for e in EPSILONS)),
    ("C", SEVEN, (*(f"final_{c}_accuracy_pp" for c in CONTEXTS),
                  "final_mean_accuracy_pp", "mean_final_forgetting_pp")),
)
Key = tuple[int, str, str]


@dataclass
class Observations:
    """Endpoints keyed by seed, model and metric."""

    values: dict[Key, float] = field(default_factory=dict)
    metrics: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def series(self, model: str, metric: str) -> list[float]:
        """Require complete pairs and use aligned values for the 25-seed analysis."""
        result = []
        for seed in range(25):
            key = seed, model, metric
            source = self.values
            if key not in source or not math.isfinite(source[key]):
                raise ValueError(f"Missing or invalid paired observation: {key}")
            result.append(source[key])
        return result

    def per_seed(self) -> list[dict]:
        return [dict(seed=s, model=m, metric=k, aligned_value=v)
                for (s, m, k), v in sorted(self.values.items())]

    def _summary(self, model: str, metric: str) -> dict:
        values = self.series(model, metric)
        return dict(model=model, metric=metric, n=len(values), mean=fmean(values), sample_sd=stdev(values))

    def table11(self) -> list[dict]:
        return [dict(panel=panel, **self._summary(model, metric))
                for panel, models, metrics in PANELS for model in models for metric in metrics]


def _ingest(obs: Observations, stage: str, rows: list[dict], seeds: range, models: tuple[str, ...]) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[int(row["seed"]), row["model_name"]].append(row)
    if set(groups) != {(seed, model) for seed in seeds for model in models}:
        raise ValueError(f"Incomplete or unexpected {stage} seed/model grid")
    for (seed, model), records in groups.items():
        values = STAGES[stage][1](records)
        if set(values) != set(obs.metrics.setdefault(stage, tuple(values))):
            raise ValueError(f"Inconsistent {stage} endpoints")
        for metric, value in values.items():
            key = seed, model, metric
            if key in obs.values or not math.isfinite(value):
                raise ValueError(f"Duplicate or invalid observation: {key}")
            obs.values[key] = value


def contrasts(obs: Observations, plan: list[dict[str, str]] | None = None) -> list[dict]:
    """One complete family of paired comparisons for seeds 0–24, Holm-adjusted by test."""
    import numpy as np
    from reproduction.paper import matched

    if plan is None:
        plan = [dict(metric=k, treatment=a, comparator=b)
                for k in matched.JOINT for a, b in zip(SEVEN[1:6], SEVEN[:5])]
    pairs = [(row["metric"], row["treatment"], row["comparator"]) for row in plan]
    if not pairs or len(set(pairs)) != len(pairs) or any(a == b for _, a, b in pairs):
        raise ValueError("Expected distinct paired comparisons")
    results = []
    for metric, treatment, comparator in pairs:
        a, b = (np.array(obs.series(m, metric)) for m in (treatment, comparator))
        grid = None if metric.startswith("fgsm_ce_") else 28000 if metric in obs.metrics["switch60000"] else 12000
        summary = matched.summarize(a, b, grid=grid)
        summary.pop("p_sign")
        summary["mean_treatment"] = summary.pop("mean_astro")
        summary["sd_treatment"] = summary.pop("sd_astro")
        results.append(dict(metric=metric, treatment=treatment, comparator=comparator,
                            n=len(a), **summary, p_t_holm="", p_flip_holm=""))
    for test in ("p_t", "p_flip"):
        matched.holm(results, test, test + "_holm")
    return results
