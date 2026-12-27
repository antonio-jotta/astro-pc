"""Paired MNIST estimates and exact sign-flip tests for the paper protocols."""

from collections import defaultdict
import math

import numpy as np
from scipy import stats

from reproduction.experiments.testing.statistics.import_upstream import (
    CONTEXTS, context_endpoints, static_endpoints, fgsm_endpoints,
)

PC, AST, PAS = "PC", "Astro-PC", "Passive"
MODELS = {"pc_K0": PC, "full_astro_pc": AST, "passive_astro_pc": PAS}
PAIR = (PC, AST)
TRIO = (*PAIR, PAS)
STAGES = ("clean2000", "clean60000", "static50", "frozen50", "fgsm50", "switch512", "switch60000")
SW = ["mean_entered_context_change_pp", "mean_other_context_drop_pp", "final_mean_accuracy_pp",
      "final_pixelation_accuracy_pp", "mean_final_forgetting_pp", "mean_off_context_event_forgetting_pp"]
STATIC = ["clean", "gaussian_noise", "motion_blur", "brightness", "pixelation", "mean_corrupted"]
CURVE_FIELDS = ("online_train_ce", "online_train_acc_pct", "test_ce", "test_acc_pct")


JOINT = ("clean_accuracy_pp", "mean_corrupted_accuracy_pp", "fgsm_ce_005",
         "final_mean_accuracy_pp", "final_worst_accuracy_pp", "mean_final_forgetting_pp")


def check(ok, *message):
    if not ok:
        raise ValueError(message)

def groups(records, seeds, models, field="model_name"):
    g = defaultdict(list)
    for r in records:
        g[int(r["seed"]), MODELS.get(r[field], r[field])].append(r)
    check(set(g) == {(s, m) for s in seeds for m in models}, "unexpected seed/model", g.keys())
    return g.items()

def clean(stage, records, seeds, put, values):
    small = stage == "clean2000"
    steps = [0, 32, 64, 96] if small else [0, 938]
    expected = {(u, part) for u in steps for part in ("train", "test")}
    if not small:
        expected.add((938, "fgsm_test_eps_0.05"))
    for (s, m), rr in groups(records, seeds, PAIR, "model"):
        check(len(rr) == len(expected) and {(int(r["updates"]), r["split"]) for r in rr} == expected, stage, s, m)
        losses = {}
        for r in rr:
            u, part = int(r["updates"]), r["split"]
            check(int(r["epoch"]) == steps.index(u) and int(r["n"]) ==
                  ((2000 if small else 60000) if part == "train" else 10000), r)
            if part == "train":
                losses[u] = float(r["ce"])
            if part.startswith("fgsm"):
                part = "fgsm"
            put(stage, f"{part}_ce_{u}", m, s, float(r["ce"]))
            put(stage, f"{part}_acc_{u}", m, s, 100*float(r["accuracy"]))
        if small:
            put(stage, "train_auc", m, s, sum(16*(losses[u]+losses[u+32]) for u in steps[:-1]))
    for part in ("train", "test"):
        for metric in ("ce", "acc"):
            for s in seeds:
                key = f"{part}_{metric}_0"
                check(values[stage,key,PC][s] == values[stage,key,AST][s], "initialization", stage, key, s)

def sums(vals):
    out = np.array([0], dtype=vals.dtype)
    for x in vals:
        out = np.concatenate((out,out+x))
    return out

def flip_p(d, grid=None):
    """Count sign assignments exactly by combining two lists of subset sums."""
    if grid:
        # Preserve ties when an endpoint averages 14 transitions, 56 events, etc.
        ints = np.rint(d*grid).astype(np.int64)
        check(np.max(np.abs(d*grid-ints)) < 1e-7, "unexpected accuracy resolution", grid)
    else:
        # CE differences are binary floats. Scale by their common power-of-two denominator.
        ratios = [float(x).as_integer_ratio() for x in d]
        den = max(b for a,b in ratios)
        iv = [a*(den//b) for a,b in ratios]
        ints = np.array(iv,dtype=object if sum(map(abs,iv))>=2**63 else np.int64)
    small = min(ints[ints>0].sum(), -ints[ints<0].sum())
    vals = np.abs(ints[ints!=0])
    if 2*small == vals.sum():
        return 1.
    a,b = np.array_split(vals, 2)
    count = np.searchsorted(np.sort(sums(b)), small-sums(a), side="right").sum()
    return float(2*count / (1<<len(vals)))

def summarize(a, b, alternative_tests=True, grid=None):
    n = len(a)
    d = a-b
    d[np.abs(d)<1e-12] = 0
    delta, sd = np.mean(d), np.std(d,ddof=1)
    margin = stats.t.ppf(.975,n-1)*sd/math.sqrt(n)
    result = dict(mean_astro=a.mean(),sd_astro=a.std(ddof=1),mean_comparator=b.mean(),sd_comparator=b.std(ddof=1),
                  delta=delta,sd_delta=sd,lo=delta-margin,hi=delta+margin)
    if alternative_tests:
        pos,neg = int(sum(d>0)),int(sum(d<0))
        result.update(positive=pos,negative=neg,ties=n-pos-neg,
                      p_t=2*stats.t.sf(abs(delta)*math.sqrt(n)/sd,n-1) if sd else float(delta==0),
                      p_flip=flip_p(d,grid), p_sign=stats.binomtest(pos,pos+neg).pvalue if pos+neg else 1.)
    return result

def family(stage, k):
    if stage.startswith("switch"):
        return stage+("_T9" if k in SW else "_other_final")
    if stage == "static50":
        return "T6_accuracy"
    if stage == "fgsm50":
        return "" if "_000" in k else "T7_ce" if "fgsm_ce" in k else "S1_accuracy"
    if k.startswith("fgsm"):
        return "FGSM_early"
    if k=="train_auc" or k in ("test_acc_96","test_acc_938"):
        return "campaign"
    if stage=="frozen50":
        return "T6_accuracy" if k=="test_acc" else k+"_final"
    if k.endswith(("_96","_938")):
        return k.rsplit("_",1)[0]+"_final"
    return ""

def holm(rows_in_family, src, dest):
    last, n = 0, len(rows_in_family)
    for i, r in enumerate(sorted(rows_in_family,key=lambda row:row[src])):
        last = min(1.,max(last,(n-i)*r[src]))
        r[dest] = last

def calculate(values, cohorts):
    """Compute paired tests and Holm families for each cohort."""
    results, families = {}, defaultdict(list)
    for stage,k,m in sorted(values):
        if m == AST or (stage,k,AST) not in values:
            continue
        for n,seeds in cohorts.items():
            if n < 2 or any(not set(seeds) <= values[stage,k,model].keys() for model in (AST,m)):
                continue
            a,b = [np.array([values[stage,k,model][s] for s in seeds]) for model in (AST,m)]
            fam = family(stage,k)
            grid = 28000 if stage.startswith("switch") else 12000 if "acc" in k else None
            r = dict(stage=stage,metric=k,comparator=m,n=n,family=fam,**summarize(a,b,grid=grid),
                     p_t_holm="",p_flip_holm="")
            results[stage,k,m,n] = r
            if fam and not (stage=="frozen50" and k=="test_acc"):
                families[n,fam].append(r)
    slots = {"campaign": 3, "train_acc_final": 3, "train_ce_final": 3, "test_ce_final": 3,
             "T6_accuracy": 6, "T7_ce": 5, "S1_accuracy": 5, "FGSM_early": 2}
    for (n,fam), group in families.items():
        # Missing tests retain their planned slots, as in Table 10.
        size = slots.get(fam, 12 if fam.endswith("_T9") else 10)
        for test in ("p_t","p_flip"):
            holm(group + [{test: 1.} for _ in range(size - len(group))],test,test+"_holm")
    for n in cohorts:
        if ("frozen50","test_acc",PC,n) not in results or ("static50","clean_accuracy_pp",PC,n) not in results:
            continue
        for field in ("p_t_holm", "p_flip_holm"):
            results["frozen50","test_acc",PC,n][field] = results["static50","clean_accuracy_pp",PC,n][field]
    return results


def table10(results):
    """Nine estimates. Three unestimated passive contrasts retain p = 1 in Holm."""
    rows = []
    for metric in JOINT:
        stage = ("fgsm50" if metric.startswith("fgsm") else "static50"
                 if metric.startswith(("clean", "mean_corr")) else "switch60000")
        for model in ((PC, PAS) if stage == "switch60000" else (PC,)):
            row = results.get((stage, metric, model, 25))
            if row is None:
                return []
            rows.append({k: v for k, v in row.items()
                         if k not in ("stage", "family", "p_sign", "p_t_holm", "p_flip_holm")})
    for key in ("p_t", "p_flip"):
        holm(rows + [{key: 1.0} for _ in range(3)], key, key + "_holm12")
    return rows
