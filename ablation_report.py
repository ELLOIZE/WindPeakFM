"""Rebuild the post-hoc comparisons without selecting any checkpoint or alarm threshold."""

import json
from collections import defaultdict

import numpy as np
import torch

from ablation_eval import BASE, CONDITIONS, OUT
from evaluate import read_table, table
from report import KEYS, group
from wind import Data, peak, read

EXTRA = (
    "actual_peak",
    "actual_time",
    "tail_crps",
    "median_bias",
    "median_ae",
    "below_lo",
    "above_hi",
    "abs_distance",
    "half_pair_distance",
    "time_distance",
    "time_half_pair",
)
METRICS = KEYS + EXTRA
CONTRASTS = [(arm, "sde") for arm in CONDITIONS if arm != "sde"] + [
    ("am", "am_peak"),
    ("am", "am_time"),
    ("am", "fm_more"),
    ("guide_double", "guide"),
    ("guide_half", "guide"),
    ("am", "guide_double"),
]


def bootstrap(trials, reps):
    # One row per trial and arm, with each trial combining all seeds.
    names = sorted({(r["angle"], r["trial"]) for r in trials})
    assert len(names) == 12
    data = {(r["trial"], r["arm"]): r for r in trials}
    rng = np.random.default_rng(1024)
    groups = [np.flatnonzero([ang == a for ang, _ in names]) for a in ("60", "90")]
    assert all(len(g) == 6 for g in groups)
    sample = np.concatenate([rng.choice(g, (reps, len(g))) for g in groups], axis=1)
    result = []
    for arm, ref in CONTRASTS:
        for k in (
            "peak_crps",
            "time_crps",
            "wave_es",
            "brier",
            "tail_crps",
            "median_ae",
            "peak_coverage",
            "abs_distance",
            "half_pair_distance",
            "path_kl",
        ):
            diff = np.array([data[t, arm][k] - data[t, ref][k] for _, t in names])
            low, high = np.quantile(diff[sample].mean(1), [0.025, 0.975])
            result.append(
                dict(
                    arm=arm,
                    reference=ref,
                    metric=k,
                    delta=diff.mean(),
                    low=low,
                    high=high,
                    trials_lower=int((diff < 0).sum()),
                )
            )
    return result


def alarm_analysis(seeds):
    # For an event to be the first crossing, the timely maximum must exceed
    # every earlier probability. This is a necessary condition per record.
    rows = []
    for split in ("validation", "test"):
        for seed in seeds:
            for arm in ("sde", "am", "rl", "guide"):
                series = defaultdict(list)
                for row in read_table(BASE / str(seed) / f"{split}_{arm}_prob.csv"):
                    event = int(row["event_q"])
                    if event >= 0:
                        series[row["trial"]].append(
                            (event - int(row["origin_q"]), float(row["p_timely"]))
                        )
                for trial, pairs in series.items():
                    early = max(p for lead, p in pairs if lead > 6)
                    timely = max(p for lead, p in pairs if 2 <= lead <= 6)
                    rows.append(
                        dict(
                            split=split,
                            seed=seed,
                            trial=trial,
                            arm=arm,
                            early_max=early,
                            timely_max=timely,
                            separable=int(timely > early),
                        )
                    )
    table(OUT / "alarm_ranking.csv", rows)
    table(
        OUT / "alarm_by_trial.csv",
        group(rows, ["split", "arm", "trial"], ["early_max", "timely_max", "separable"]),
    )


def reference_scores(trials, cfg):
    """Exact CRPS of two fixed discrete distributions on the 100 time bins."""
    train = Data(read(), "train", torch.device("cpu"))
    timing = peak(train.y)[2].numpy()
    bins = np.arange(100)
    frequency = np.bincount(np.rint(timing * 50).astype(int), minlength=100)
    assert frequency.sum() == 2260
    probabilities = {"empirical": frequency / len(timing), "uniform": np.ones(100) / 100}
    table(
        OUT / "timing_reference.csv",
        [dict(bin=j, count=frequency[j], prob=probabilities["empirical"][j]) for j in bins],
    )
    lookup = {}
    for name, p in probabilities.items():
        # Integrate squared CDF error over intervals of width 0.02 seconds.
        cdf_error = p.cumsum()[None, :] - (bins[None, :] >= bins[:, None])
        lookup[name] = np.sum(cdf_error**2, axis=1) / 50
        distance = np.abs(bins[:, None] - bins[None, :]) / 50
        np.testing.assert_allclose(lookup[name], distance @ p - 0.5 * (p @ distance @ p))
    cases = read_table(OUT / str(cfg["seeds"][0]) / "test_sde.csv")
    by_trial = defaultdict(list)
    for r in cases:
        by_trial[r["trial"]].append(round(float(r["actual_time"]) * 50))
    names = sorted(by_trial)
    angles = {r["trial"]: r["angle"] for r in trials}
    rng = np.random.default_rng(1024)
    strata = [np.flatnonzero([angles[t] == a for t in names]) for a in ("60", "90")]
    idx = np.concatenate([rng.choice(g, (cfg["bootstrap"], len(g))) for g in strata], axis=1)
    averages = {k: np.array([v[by_trial[t]].mean() for t in names]) for k, v in lookup.items()}
    for arm in CONDITIONS:
        scores = {r["trial"]: r["time_crps"] for r in trials if r["arm"] == arm}
        averages[arm] = np.array([scores[t] for t in names])
    rows = []
    for method, values in averages.items():
        delta = values - averages["empirical"]
        low, high = np.quantile(delta[idx].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                arm=method,
                time_crps=values.mean(),
                vs_empirical=delta.mean(),
                low=low,
                high=high,
                trials_lower=int((delta < 0).sum()),
            )
        )
    table(OUT / "timing_baselines.csv", rows)


def analyse(split, cfg):
    rows = []
    for seed in cfg["seeds"]:
        expected = None
        for arm in CONDITIONS:
            values = read_table(OUT / str(seed) / f"{split}_{arm}.csv")
            keys = [(r["trial"], r["origin_q"], r["actual_peak"], r["actual_time"]) for r in values]
            assert len(keys) == len(set(keys)) == (1356 if split == "test" else 339)
            if expected is None:
                expected = keys
            assert keys == expected
            rows.extend(values)
    for key, fields in [
        ("summary", ["arm"]),
        ("by_seed", ["arm", "seed"]),
        ("by_angle", ["arm", "angle"]),
        ("by_trial", ["arm", "angle", "trial"]),
        ("by_seed_angle", ["arm", "seed", "angle"]),
    ]:
        result = group(rows, fields, METRICS)
        table(OUT / f"{split}_{key}.csv", result)
        if key == "by_trial" and split == "test":
            table(OUT / "paired_ci.csv", bootstrap(result, cfg["bootstrap"]))
            reference_scores(result, cfg)
    if split != "test":
        return
    # Two estimands: each observed window contributes equally to the decomposition.
    # For the paper's conditional extreme score, average within each trial first.
    conditionals = []
    for label, flag in [("regular", 0), ("extreme", 1)]:
        selected = [r for r in rows if float(r["observed"]) == flag]
        origins = {(r["trial"], r["origin_q"]) for r in selected}
        assert len(origins) == (119 if flag else 1237)
        by_trial = group(selected, ["arm", "trial"], METRICS)
        assert len(by_trial) == 12 * len(CONDITIONS)
        for weighting, series in [("window", selected), ("trial", by_trial)]:
            for r in group(series, ["arm"], METRICS):
                conditionals.append(
                    dict(subset=label, weighting=weighting, n_windows=len(origins), **r)
                )
    table(OUT / "conditional.csv", conditionals)
    index = {(r["arm"], r["subset"]): r for r in conditionals if r["weighting"] == "window"}
    parts = []
    for arm in CONDITIONS:
        for label in ["regular", "extreme"]:
            r = index[arm, label]
            ref = index["sde", label]
            delta = r["peak_crps"] - ref["peak_crps"]
            parts.append(
                dict(
                    arm=arm,
                    subset=label,
                    n_windows=r["n_windows"],
                    delta_pa=delta,
                    contribution_pa=delta * r["n_windows"] / 1356,
                )
            )
    table(OUT / "peak_contribution.csv", parts)


if __name__ == "__main__":
    config = json.loads((OUT / "design.json").read_text())["config"]
    assert (OUT / "eval_done.json").exists()
    for part in ("validation", "test"):
        analyse(part, config)
    alarm_analysis(config["seeds"])
    print("Saved paired contrasts, conditional scores, CRPS decomposition and alarm rankings.")
