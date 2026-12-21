"""Rebuild all paper tables and figures from the saved evaluation files."""

import json
from collections import Counter, defaultdict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from learn import ARMS
from evaluate import table, read_table

KEYS = (
    "peak_crps",
    "time_crps",
    "wave_es",
    "joint_es",
    "brier",
    "p_exceed",
    "observed",
    "peak_coverage",
    "peak_width",
    "time_coverage",
    "time_width",
    "reward",
    "path_kl",
)
LABELS = ["SDE", "AM", "RL", "Guidance", "AM size only"]
TITLES = ["Peak CRPS (Pa)", "Time CRPS (s)", "Waveform ES (Pa)"]


def group(rows, fields, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in fields)].append(r)
    return [
        dict(
            **dict(zip(fields, key)),
            **{k: float(np.mean([float(r[k]) for r in vals])) for k in metrics},
        )
        for key, vals in groups.items()
    ]


def paired(rows, n):
    # Average over seeds within trials before stratified paired resampling.
    trial = group(rows, ["trial", "angle", "arm"], KEYS)
    names = sorted({(r["angle"], r["trial"]) for r in trial})
    m = {(r["arm"], r["trial"]): r for r in trial}
    rng = np.random.default_rng(1024)
    strata = [np.flatnonzero([a == ang for a, _ in names]) for ang in sorted({a for a, _ in names})]
    idx = np.concatenate([rng.choice(s, (n, len(s))) for s in strata], 1)
    result = []
    for arm, b in [(a, "sde") for a in ARMS[1:]] + [("am", "am_peak")]:
        for metric in KEYS:
            dif = np.array([m[arm, t][metric] - m[b, t][metric] for _, t in names])
            low, high = np.quantile(dif[idx].mean(1), [0.025, 0.975])
            result.append(
                dict(
                    arm=arm,
                    reference=b,
                    metric=metric,
                    delta=dif.mean(),
                    low=low,
                    high=high,
                    trials_lower=int((dif < 0).sum()),
                )
            )
    return result


def save_fig(fig, path, smoke):
    if smoke:
        fig.suptitle(
            "SMOKE TEST ONLY   /   incomplete training and partial windows", color="crimson"
        )
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plots(out, paired_rows, curves, smoke, seed):
    colors = ["#455673", "#007B78", "#B55225", "#7951AA", "#507E39"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, k, title in zip(axes, KEYS, TITLES):
        for j, arm in enumerate(ARMS[1:]):
            r = next(
                r
                for r in paired_rows
                if r["arm"] == arm and r["metric"] == k and r["reference"] == "sde"
            )
            ax.plot([r["low"], r["high"]], [j, j], color=colors[j + 1], lw=2)
            ax.scatter(r["delta"], j, color=colors[j + 1])
        ax.set_yticks(range(4), LABELS[1:])
        ax.axvline(0, ls="--", color="gray", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Change vs SDE (lower is better)")
        ax.invert_yaxis()
    save_fig(fig, out / "paired.png", smoke)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    avg = group(curves, ["arm", "step"], KEYS)
    for ax, k, title in zip(axes, KEYS, TITLES):
        for j, arm in enumerate(ARMS):
            r = [v for v in avg if v["arm"] == arm]
            if arm == "sde":
                ax.axhline(r[0][k], color=colors[j], label=LABELS[j], ls="--")
            else:
                ax.plot(
                    [int(t["step"]) for t in r],
                    [t[k] for t in r],
                    "o-",
                    color=colors[j],
                    label=LABELS[j],
                )
        ax.set_title(title)
        ax.set_xlabel("Updates")
    axes[0].legend(fontsize=8)
    save_fig(fig, out / "validation.png", smoke)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
    for j, (ax, arm) in enumerate(zip(axes.flat, ARMS)):
        with np.load(out / str(seed) / f"case_{arm}_0.npz") as z:
            pk = np.partition(-z["paths"], -2, axis=1)[:, -2, :]
            actual = np.partition(-z["truth"], -2, axis=0)[-2]
            lo, mid, hi = np.quantile(pk, [0.1, 0.5, 0.9], axis=0)
            t = np.arange(100) / 50
            ax.fill_between(t, lo, hi, color=colors[j], alpha=0.18, label="10-90%")
            ax.plot(t, mid, color=colors[j], label="Median")
            ax.plot(t, actual, color="#222222", lw=1, label="Observed")
            ax.set_title(f"{LABELS[j]} / {str(z['trial'])[-12:]} / {float(z['origin']):g}s")
            ax.set_xlabel("Time ahead (s)")
            ax.set_ylabel("Second suction (Pa)")
    axes[0, 0].legend(fontsize=8)
    save_fig(fig, out / "example.png", smoke)


def report(out):
    design = json.loads((out / "design.json").read_text())
    cfg = design["config"]
    seeds = cfg["seeds"]
    final = cfg["updates"]
    rows = []
    curves = []
    cases = []
    times = []
    evaltimes = []
    for seed in seeds:
        d = out / str(seed)
        if not (d / "test_done.json").exists():
            raise ValueError(f"Test not complete: {seed}")
        curves.extend(read_table(d / "learning_curves.csv"))
        cases.extend(read_table(d / "test_decisions.csv"))
        for arm in ("source", "target", *ARMS[1:]):
            times.append(
                dict(
                    seed=seed,
                    stage=arm,
                    seconds=json.loads((d / (arm + ".json")).read_text())["seconds"],
                )
            )
        for arm in ARMS:
            sub = read_table(d / f"test_{arm}_{final}.csv")
            assert len(sub) == 12 * (3 if design["smoke"] else 113)
            rows.extend(sub)
        for path in sorted(d.glob("*_*_*.json")):
            if path.stem.split("_")[-1].isdigit():
                v = json.loads(path.read_text())
                evaltimes.append(
                    {
                        k: v.get(k, "")
                        for k in (
                            "seed",
                            "split",
                            "arm",
                            "step",
                            "seconds",
                            "paths",
                            "ms_per_path",
                            "guide_std",
                            "mean_gradient",
                            "guide_correlation",
                        )
                    }
                )
    trial = group(rows, ["arm", "seed", "trial", "angle"], KEYS)
    assert len(trial) == len(ARMS) * len(seeds) * 12
    assert len(cases) == 4 * len(seeds) * 12
    avg = group(trial, ["arm"], KEYS)
    paired_rows = paired(trial, cfg["bootstrap"])
    for name, data in [
        ("summary", avg),
        ("by_seed", group(trial, ["arm", "seed"], KEYS)),
        ("by_angle", group(trial, ["arm", "angle"], KEYS)),
        ("by_trial", trial),
        ("paired_ci", paired_rows),
        ("validation", curves),
        ("alarms", cases),
        ("training_seconds", times),
        ("evaluation_seconds", evaltimes),
    ]:
        table(out / (name + ".csv"), data)
    high = [r for r in rows if float(r["observed"]) == 1]
    if high:
        table(
            out / "extreme_only.csv",
            group(group(high, ["arm", "seed", "trial"], KEYS), ["arm"], KEYS),
        )
    counts = []
    for s in seeds:
        for arm in ARMS[:-1]:
            vals = Counter(r["outcome"] for r in cases if r["arm"] == arm and int(r["seed"]) == s)
            counts.append(
                dict(
                    seed=s,
                    arm=arm,
                    events=12 - vals["false_alarm"] - vals["quiet"],
                    **{
                        k: vals[k]
                        for k in ("timely", "early", "late", "miss", "false_alarm", "quiet")
                    },
                )
            )
    table(out / "alarm_counts.csv", counts)
    plots(out, paired_rows, curves, design["smoke"], seeds[0])
    base = avg[0]
    assert base["arm"] == "sde"
    lines = [
        "# " + ("SMOKE TEST ONLY" if design["smoke"] else "TFCA test results"),
        "",
        "Mean across seeds and trials. Lower scores are better.",
        "",
        "| Method | Peak CRPS (Pa) | Time CRPS (s) | Wave ES (Pa) | Brier | Balanced candidate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in avg:
        ok = all(r[k] < base[k] for k in KEYS[:2]) and r["wave_es"] <= 1.01 * base["wave_es"]
        flag = "reference" if r is base else ("yes" if ok else "no")
        lines.append(
            "| "
            + r["arm"]
            + " | "
            + " | ".join(f"{r[k]:.5f}" for k in (*KEYS[:3], "brier"))
            + " | "
            + flag
            + " |"
        )
    lines += [
        "",
        "Candidate requires both CRPS values lower and at most 1% higher waveform ES.",
        "See paired_ci.csv for paired, angle-stratified trial bootstrap intervals.",
        "The 12 test trials were used in an earlier pilot. Alarm results are exploratory.",
        "",
        "![Paired differences](paired.png)",
        "![Validation](validation.png)",
        "![Example](example.png)",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines[:12]))
