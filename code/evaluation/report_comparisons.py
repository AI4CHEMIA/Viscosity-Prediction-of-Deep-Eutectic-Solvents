"""Reproduce the manuscript's matched GC comparison and temperature-overlap table.

This script can also be run directly on the saved per-record predictions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


FINAL = "CR-TS-MLP-B (final)"
GC = "GC (Yu et al. 2022)"
TEMP_FIT = "Temperature correlation (per mixture)"
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 20261123


def abs_relative_deviation(samples, model):
    return samples[f"RD%[{model}]"].abs()


def cluster_intervals(samples, difference):
    intervals = {}
    for label, column in (("mixture", "mixture"), ("pair", "pair"), ("source", "Ref")):
        groups = difference.groupby(samples[column], sort=True).agg(["sum", "size"])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        sampled = rng.integers(len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))
        totals = groups["sum"].to_numpy()[sampled].sum(axis=1)
        counts = groups["size"].to_numpy()[sampled].sum(axis=1)
        intervals[label] = {
            "clusters": len(groups),
            "ci95": np.quantile(totals / counts, [0.025, 0.975]).tolist(),
        }
    return intervals


def paired_gc(samples):
    final = abs_relative_deviation(samples, FINAL)
    gc = abs_relative_deviation(samples, GC)
    difference = final - gc
    intervals = cluster_intervals(samples, difference)
    return {
        "N": len(samples),
        "final_AARD": float(final.mean()),
        "GC_AARD": float(gc.mean()),
        "diff": float(difference.mean()),
        "ci95": intervals["mixture"]["ci95"],
        "frac_final_better": float((difference < 0).mean()),
        "final_max": float(final.max()),
        "GC_max": float(gc.max()),
        "final_over30": int((final > 30).sum()),
        "GC_over30": int((gc > 30).sum()),
        "final_over50": int((final > 50).sum()),
        "GC_over50": int((gc > 50).sum()),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "cluster_bootstrap": intervals,
    }


def temperature_breakdown(test, train):
    limits = train.groupby("mixture").T_K.agg(["min", "max"])
    joined = test.join(limits, on="mixture")
    known = joined["min"].notna()
    columns = ["mixture", "T_K"]
    available = pd.MultiIndex.from_frame(train[columns].drop_duplicates())
    repeated = pd.MultiIndex.from_frame(joined[columns]).isin(available)
    inside = joined.T_K.between(joined["min"], joined["max"])
    subsets = (
        ("known_mixture", known),
        ("temperature_repeated_in_training", repeated),
        ("new_temperature_inside_training_range", inside & ~repeated),
        ("temperature_outside_training_range", known & ~inside),
        ("mixture_absent_from_training", ~known),
    )
    rows = []
    for label, mask in subsets:
        selected = joined.loc[mask]
        rows.append({"subset": label, "N": len(selected),
                     **{model: abs_relative_deviation(selected, model).mean()
                        for model in (FINAL, TEMP_FIT, GC)}})
    matched = test.merge(train[columns + ["Ref"]], on=columns, suffixes=("_test", "_train"))
    other_source = matched.loc[matched.Ref_test.ne(matched.Ref_train), "rid"].nunique()
    return pd.DataFrame(rows), {
        "repeated_temperature": int(repeated.sum()),
        "with_another_source": int(other_source),
        "same_source_only": int(repeated.sum() - other_source),
    }


def report(predictions, output):
    train = predictions.loc[predictions.Set.eq("training")]
    test = predictions.loc[predictions.Set.eq("test")]
    retained = test.loc[~test.upstream_screen_excluded]
    excluded = test.loc[test.upstream_screen_excluded]
    subsets = [("test_complete_743", test), ("test_retained_737", retained),
               ("test_excluded_6", excluded), *test.groupby("novelty", sort=False)]
    rows = []
    for name, samples in subsets:
        row = {"subset": name, "N": len(samples)}
        for model, label in ((FINAL, "final"), (GC, "GC")):
            errors = abs_relative_deviation(samples, model)
            row[f"{label}_AARD"] = errors.mean()
            row[f"{label}_max"] = errors.max()
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "matched_gc_comparison.csv", index=False)
    temperatures, overlap = temperature_breakdown(test, train)
    temperatures.to_csv(output / "test_by_temperature_overlap.csv", index=False)
    correlation = abs_relative_deviation(test, TEMP_FIT)
    exploratory = correlation.fillna(abs_relative_deviation(test, GC))
    return {
        "paired_vs_GC": {name: paired_gc(samples) for name, samples in subsets[:2]},
        "test_repeated_temperature_matches": overlap,
        "per_mixture_fit_or_gc_diagnostic": {
            "N": len(test), "temperature_fit_N": int(correlation.notna().sum()),
            "AARD": float(exploratory.mean()), "MaxARD": float(exploratory.max()),
        },
    }


if __name__ == "__main__":
    test_results = Path(__file__).resolve().parents[2] / "Results" / "test"
    path = test_results / "summary.json"
    summary = json.loads(path.read_text())
    summary.update(report(pd.read_csv(test_results / "per_record_predictions.csv"), test_results))
    path.write_text(json.dumps(summary, indent=2) + "\n")
    for label, row in summary["paired_vs_GC"]["test_complete_743"]["cluster_bootstrap"].items():
        lo, hi = row["ci95"]
        print(f"{label}: {row['clusters']} clusters, 95% CI [{lo:.2f}, {hi:.2f}] percentage points")
