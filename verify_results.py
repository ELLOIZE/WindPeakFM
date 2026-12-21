"""Audit the full three-seed experiment from saved records, using NumPy only."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "full"
ARMS = ("sde", "am", "rl", "guide", "am_peak")
METRICS = ("peak_crps", "time_crps", "wave_es")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fair_score(draws, actual):
    """Direct pairwise definition. Each trajectory is a row."""
    n = len(draws)
    i, j = np.triu_indices(n, 1)
    distance = np.linalg.norm(draws - actual, axis=-1).mean()
    spread = np.linalg.norm(draws[i] - draws[j], axis=-1).mean()
    return distance - 0.5 * spread


def case_scores(path):
    with np.load(path) as data:
        paths = data["paths"].astype(float)
        truth = data["truth"].astype(float)
        assert paths.shape == (64, 4, 100) and truth.shape == (4, 100)
        joint = np.concatenate([truth[None], paths], axis=0)
        suction = np.sort(-joint, axis=1)[:, -2]
        magnitude = suction.max(1, keepdims=True)
        timing = suction.argmax(1)[:, None] / 50
        scores = [fair_score(values[1:], values[0]) for values in (magnitude, timing)]
        scores.append(fair_score(paths.reshape(64, -1), truth.ravel()) / 20)
        return str(data["trial"]), int(data["origin"] * 4), truth, scores


def outcome(series, cutoff):
    start = int(series[0]["event_q"])
    for row in sorted(series, key=lambda x: int(x["origin_q"])):
        t = int(row["origin_q"])
        if start >= 0 and t >= start:
            break
        if float(row["p_timely"]) >= cutoff:
            if start < 0:
                return "false_alarm"
            if start - t < 2:
                return "late"
            return "early" if start - t > 6 else "timely"
    return "miss" if start >= 0 else "quiet"


def alarm_groups(seed, split, arm):
    series = {}
    for row in rows(RUN / str(seed) / f"{split}_{arm}_prob.csv"):
        series.setdefault(row["trial"], []).append(row)
    assert all(len(s) == 225 for s in series.values())
    return series


def main():
    design = read(RUN / "design.json")
    assert not design["smoke"] and design["config"] == read(ROOT / "config.json")
    cfg = design["config"]
    seeds = cfg["seeds"]
    assert seeds == [17, 29, 43] and cfg["samples"] == 64
    assert hashlib.sha256((ROOT / "data/wind.npz").read_bytes()).hexdigest() == design["sha256"]
    trials = read(ROOT / "data/manifest.json")["trials"]
    angles = {r["id"]: r["angle"] for r in trials if r["split"] == "test"}
    assert Counter(angles.values()) == {60: 6, 90: 6}
    assert len(set(t["id"] for t in trials)) == 49
    assert all(r["angle"] not in (60, 90) for r in trials if r["split"] != "test")
    expected = {(trial, k) for trial in angles for k in range(8, 233, 2)}
    forecasts, case_errors = {}, []
    truths = {}
    for seed in seeds:
        directory = RUN / str(seed)
        for stage, n in [("source", 1920), ("target", 1280)] + [(a, 800) for a in ARMS[1:]]:
            log = read(directory / f"{stage}.json")
            assert log["trace"][-1]["step"] == n
            if n == 800:
                assert log["paths"] == 19200
        for arm in ARMS:
            data = rows(directory / f"test_{arm}_800.csv")
            index = {(r["trial"], int(r["origin_q"])): r for r in data}
            assert len(data) == len(expected) and set(index) == expected
            for key, row in index.items():
                assert angles[key[0]] == int(row["angle"])
                assert int(row["seed"]) == seed and row["arm"] == arm
                forecasts[seed, arm, *key] = [float(row[k]) for k in METRICS]
            for j in range(12):
                trial, origin, y, actual = case_scores(directory / f"case_{arm}_{j}.npz")
                assert origin == 120
                np.testing.assert_array_equal(truths.setdefault(trial, y), y)
                saved = forecasts[seed, arm, trial, origin]
                case_errors.append(np.abs(np.array(saved) - actual))
                np.testing.assert_allclose(saved, actual, atol=5e-5, rtol=1e-5)
    assert set(truths) == set(angles)
    for name, fields in [
        ("summary", []),
        ("by_trial", ["trial", "seed"]),
        ("by_angle", ["angle"]),
        ("by_seed", ["seed"]),
    ]:
        for row in rows(RUN / (name + ".csv")):
            subset = []
            for (seed, arm, trial, origin), score in forecasts.items():
                attrs = {"trial": trial, "seed": str(seed), "angle": str(angles[trial])}
                if arm == row["arm"] and all(attrs[f] == row[f] for f in fields):
                    subset.append(score)
            np.testing.assert_allclose(
                np.mean(subset, axis=0), [float(row[m]) for m in METRICS], atol=1e-8
            )
    calibration = [s for seed in seeds for s in alarm_groups(seed, "validation", "sde").values()]
    assert len(calibration) == 9

    def rank(cut):
        counts = Counter(outcome(s, cut) for s in calibration)
        bad = counts["early"] + counts["late"] + counts["false_alarm"]
        good = counts["timely"]
        return good - bad - counts["miss"], -bad, good, cut

    candidates = [k / 64 for k in range(65)] + [1.01]
    cutoff = max(candidates, key=rank)
    assert cutoff == read(RUN / "frozen_policy.json")["cutoff"]
    with (RUN / "validation_cutoff_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        categories = ["timely", "early", "late", "miss", "false_alarm", "quiet"]
        writer.writerow(["cutoff", "total_utility", *categories, "selected"])
        for cut in candidates:
            counts = Counter(outcome(s, cut) for s in calibration)
            writer.writerow(
                [cut, rank(cut)[0], *[counts[k] for k in categories], int(cut == cutoff)]
            )
    with (RUN / "by_seed_angle.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "angle", "arm", *METRICS, *["delta_" + m for m in METRICS]])
        for seed in seeds:
            for angle in sorted(set(angles.values())):
                for arm in ARMS:
                    scores = [
                        forecasts[seed, arm, trial, k]
                        for trial, k in sorted(expected)
                        if angles[trial] == angle
                    ]
                    mean = np.mean(scores, axis=0)
                    if arm == "sde":
                        reference = mean
                    writer.writerow([seed, angle, arm, *mean, *(mean - reference)])
    decisions = {
        (int(r["seed"]), r["arm"], r["trial"]): r["outcome"] for r in rows(RUN / "alarms.csv")
    }
    assert len(decisions) == 144
    for seed in seeds:
        for arm in ARMS[:4]:
            groups = alarm_groups(seed, "test", arm)
            assert groups.keys() == angles.keys()
            for trial, series in groups.items():
                assert outcome(series, cutoff) == decisions[seed, arm, trial]
    result = dict(
        test_window_rows=len(forecasts),
        primary_paths=len(forecasts) * 64,
        recomputed_cases=len(case_errors),
        max_abs_score_error=dict(zip(METRICS, np.max(case_errors, axis=0).tolist())),
        alarm_decisions=len(decisions),
        validation_cutoff=cutoff,
    )
    print(json.dumps(result, indent=2))
    (RUN / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
