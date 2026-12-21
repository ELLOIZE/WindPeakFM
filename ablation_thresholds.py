"""Post-hoc robustness to five training quantiles, using all test origins each time."""

import json

import numpy as np
import torch

from ablation_eval import BASE, CONDITIONS, OUT
from evaluate import read_table, table
from verify_ablation import col, fair
from wind import Data, peak, read


def main():
    train = Data(read(), "train", torch.device("cpu"))
    levels = [0.8, 0.85, 0.90, 0.95, 0.975]
    thresholds = [float(peak(train.y)[1].quantile(level)) for level in levels]
    assert (
        abs(thresholds[2] - json.loads((BASE / "frozen_policy.json").read_text())["threshold_pa"])
        < 1e-3
    )
    cfg = json.loads((OUT / "design.json").read_text())["config"]
    per_arm = {}
    baseline = {r["arm"]: r for r in read_table(OUT / "test_summary.csv")}
    for arm in CONDITIONS:
        by_seed = []
        for seed in cfg["seeds"]:
            work = OUT / str(seed)
            rr = read_table(work / f"test_{arm}.csv")
            with np.load(work / f"test_{arm}_samples.npz") as z:
                m = z["peak"].astype(float)
            y = col(rr, "actual_peak")
            assert m.shape == (1356, 64)
            scores = []
            for u in thresholds:
                pred_prob = (m > u).mean(1)
                tail = fair(np.maximum(m - u, 0), np.maximum(y - u, 0))
                scores.append(
                    np.stack([y > u, pred_prob, (pred_prob - (y > u)) ** 2, tail], axis=1)
                )
            names = [(int(r["angle"]), r["trial"], int(r["origin_q"])) for r in rr]
            assert names == sorted(names) and len(set(names)) == 1356
            assert len({r["trial"] for r in rr}) == 12
            by_seed.append(np.stack(scores).reshape(len(levels), 12, 113, 4).mean(2))
        per_arm[arm] = np.mean(by_seed, axis=0)
        for j, key in enumerate(["observed", "p_exceed", "brier", "tail_crps"]):
            np.testing.assert_allclose(
                per_arm[arm][2, :, j].mean(), float(baseline[arm][key]), atol=1e-5
            )
    rng = np.random.default_rng(1024)
    idx = np.concatenate(
        [rng.choice(g, (cfg["bootstrap"], 6)) for g in [np.arange(6), np.arange(6, 12)]], axis=1
    )
    output = []
    for j, q in enumerate(levels):
        for arm in CONDITIONS:
            rec = dict(train_quantile=q, threshold_pa=thresholds[j], arm=arm)
            for k, key in enumerate(["observed", "p_exceed", "brier", "tail_crps"]):
                values = per_arm[arm][j, :, k]
                rec[key] = values.mean()
                if k >= 2:
                    delta = values - per_arm["sde"][j, :, k]
                    ci = np.quantile(delta[idx].mean(1), [0.025, 0.975])
                    rec[key + "_delta"], rec[key + "_low"], rec[key + "_high"] = (
                        delta.mean(),
                        ci[0],
                        ci[1],
                    )
            output.append(rec)
    table(OUT / "thresholds.csv", output)
    print("All 45 rows computed. The q90 results agree with the original threshold.")


if __name__ == "__main__":
    main()
