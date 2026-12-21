"""Audit both evaluation splits from the saved 64 draws per forecast, using NumPy only."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
A = ROOT / "runs" / "ablation"
B = ROOT / "runs" / "full"


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def col(rr, key):
    return np.array([float(r[key]) for r in rr])


def fair(samples, obs):
    # Independent pair-distance implementation via adjacent order-statistic gaps.
    n = samples.shape[1]
    k = np.arange(1, n)
    gaps = np.diff(np.sort(samples, axis=1), axis=1)
    dispersion = (gaps * (k * (n - k))).sum(1) / (n * (n - 1))
    return abs(samples - obs[:, None]).mean(1) - dispersion


def main():
    spec = json.loads((A / "design.json").read_text())["config"]
    cutoff = json.loads((B / "frozen_policy.json").read_text())["threshold_pa"]
    worst = {}
    count, replays = 0, 0
    for split, num in (("validation", 339), ("test", 1356)):
        summary = rows(A / f"{split}_summary.csv")
        assert len(summary) == 9
        reference = None
        for rec in summary:
            arm = rec["arm"]
            combined = []
            for s in spec["seeds"]:
                path = A / str(s)
                values = rows(path / f"{split}_{arm}.csv")
                keys = [
                    (r["trial"], r["origin_q"], r["actual_peak"], r["actual_time"]) for r in values
                ]
                if reference is None:
                    reference = keys
                assert keys == reference and len(keys) == len(set(keys)) == num
                orig = B / str(s) / f"{split}_{arm}_800.csv"
                if orig.exists():
                    orig_rows = rows(orig)
                    assert len(orig_rows) == num
                    for r, old in zip(values, orig_rows):
                        assert (r["trial"], r["origin_q"]) == (old["trial"], old["origin_q"])
                        for k in list(old)[6:]:
                            assert abs(float(r[k]) - float(old[k])) < 1e-4
                    replays += num
                count += num
                with np.load(path / f"{split}_{arm}_samples.npz") as z:
                    assert float(z["threshold"]) == cutoff
                    m, t = z["peak"].astype(float), z["bin"].astype(float) / 50
                assert m.shape == t.shape == (num, 64)
                obs = col(values, "actual_peak")
                when = col(values, "actual_time")
                p = (m > cutoff).mean(1)
                low, med, high = np.quantile(m, [0.1, 0.5, 0.9], axis=1)
                checks = dict(
                    peak_crps=fair(m, obs),
                    time_crps=fair(t, when),
                    tail_crps=fair(np.maximum(m - cutoff, 0), np.maximum(obs - cutoff, 0)),
                    brier=(p - (obs > cutoff)) ** 2,
                    p_exceed=p,
                    observed=obs > cutoff,
                    median_bias=med - obs,
                    below_lo=obs < low,
                    above_hi=obs > high,
                    peak_coverage=(obs >= low) & (obs <= high),
                )
                for k, measured in checks.items():
                    err = float(abs(col(values, k) - measured).max())
                    worst[k] = max(worst.get(k, 0.0), err)
                    assert err < (2e-6 if k == "time_crps" else 1e-4), (s, split, arm, k, err)
                combined.extend(values)
            for k in rec:
                if k != "arm":
                    np.testing.assert_allclose(col(combined, k).mean(), float(rec[k]), atol=1e-10)
    assert (count, replays) == (45765, 25425)
    all_scores = {r["arm"]: r for r in rows(A / "test_summary.csv")}
    conditional = {
        r["arm"]: r
        for r in rows(A / "conditional.csv")
        if (r["weighting"], r["subset"]) == ("trial", "extreme")
    }
    for dest, fname in ((all_scores, "summary"), (conditional, "extreme_only")):
        for orig in rows(B / f"{fname}.csv"):
            for k in orig:
                if k != "arm":
                    assert abs(float(orig[k]) - float(dest[orig["arm"]][k])) < 1e-4
    parts = rows(A / "peak_contribution.csv")
    for arm, rec in all_scores.items():
        change = sum(float(r["contribution_pa"]) for r in parts if r["arm"] == arm)
        assert abs(change - float(rec["peak_crps"]) + float(all_scores["sde"]["peak_crps"])) < 1e-8
    ref = {(r["arm"], r["reference"], r["metric"]): r for r in rows(B / "paired_ci.csv")}
    matched = 0
    for r in rows(A / "paired_ci.csv"):
        old = ref.get((r["arm"], r["reference"], r["metric"]))
        if old:
            assert all(abs(float(r[k]) - float(old[k])) < 1e-4 for k in ("delta", "low", "high"))
            matched += 1
    assert matched >= 20
    verification = dict(
        rows=count,
        draws=count * 64,
        original_rows=replays,
        original_contrasts=matched,
        max_abs_error=worst,
    )
    print(json.dumps(verification, indent=2))
    (A / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
