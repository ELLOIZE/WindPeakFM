"""Audit the aggregate results and regenerate Tables 2–3 and Figures 1–2 without PyTorch."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
PRIMARY = {
    "sde": "Baseline SDE",
    "am": "Adjoint matching",
    "rl": "Policy gradient",
    "guide": "Guidance",
}
CONTROLS = {
    "am": "AM, both terms",
    "am_peak": "AM, magnitude only",
    "am_time": "AM, timing only",
    "fm_more": "Additional FM",
}
ARMS = set(PRIMARY) | set(CONTROLS) | {"guide_half", "guide_double"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(folder):
    summary = read(folder / "test_summary.csv")
    values = {r["arm"]: {k: float(v) for k, v in r.items() if k != "arm"} for r in summary}
    require(len(summary) == 9 and set(values) == ARMS, "Expected nine methods")
    rows = read(folder / "test_by_trial.csv")
    trials = sorted({(r["angle"], r["trial"]) for r in rows})
    data = {(r["arm"], r["angle"], r["trial"]): r for r in rows}
    strata = [np.flatnonzero([angle == a for angle, _ in trials]) for a in ("60", "90")]
    require(
        len(rows) == len(data) == 108 and len(trials) == 12 and all(len(g) == 6 for g in strata),
        "Expected one row per method and test record",
    )
    vectors = {}
    for arm, scores in values.items():
        for metric, avg in scores.items():
            x = np.array([float(data[arm, angle, trial][metric]) for angle, trial in trials])
            require(np.isfinite(x).all(), f"Nonfinite {arm} {metric}")
            np.testing.assert_allclose(
                x.mean(), avg, atol=1e-9, rtol=1e-9, err_msg=f"{arm} {metric}"
            )
            vectors[arm, metric] = x
        np.testing.assert_allclose(
            scores["peak_crps"], scores["abs_distance"] - scores["half_pair_distance"], atol=1e-5
        )

    # Use identical record indices across conditions, metrics and contrasts.
    rng = np.random.default_rng(1024)
    sample = np.concatenate([rng.choice(g, (10000, len(g))) for g in strata], axis=1)
    pairs = {}
    for row in read(folder / "paired_ci.csv"):
        arm, ref, metric = row["arm"], row["reference"], row["metric"]
        diff = vectors[arm, metric] - vectors[ref, metric]
        lo, hi = np.quantile(diff[sample].mean(axis=1), [0.025, 0.975])
        observed = [float(row[k]) for k in ("low", "delta", "high")]
        np.testing.assert_allclose(
            [lo, diff.mean(), hi],
            observed,
            atol=1e-9,
            rtol=1e-9,
            err_msg=f"{arm} vs {ref} on {metric}",
        )
        require(int(row["trials_lower"]) == (diff < 0).sum(), "Mismatched record counts")
        require((arm, ref, metric) not in pairs, "Duplicate contrast")
        pairs[arm, ref, metric] = np.array(observed)
    require(len(pairs) == 140, "Expected 140 paired intervals")

    thresholds = read(folder / "thresholds.csv")
    expected = {(arm, q) for arm in ARMS for q in (0.8, 0.85, 0.90, 0.95, 0.975)}
    require(
        len(thresholds) == 45
        and {(r["arm"], float(r["train_quantile"])) for r in thresholds} == expected,
        "Incomplete threshold sweep",
    )
    for r in thresholds:
        if float(r["train_quantile"]) == 0.9:
            for key in ("observed", "brier", "p_exceed", "tail_crps"):
                np.testing.assert_allclose(float(r[key]), values[r["arm"]][key], atol=1e-5)
    print("Verified 9 methods, 108 record-level rows, 140 paired intervals and the q90 scores.")
    return values, pairs


def tables(out, values):
    main = [
        ["Method", "Magnitude CRPS (Pa)", "Timing CRPS (ms)", "Waveform ES (Pa)", "Brier score"]
    ]
    for arm, name in PRIMARY.items():
        v = values[arm]
        main.append(
            [
                name,
                f"{v['peak_crps']:.3f}",
                f"{1000 * v['time_crps']:.2f}",
                f"{v['wave_es']:.3f}",
                f"{v['brier']:.5f}",
            ]
        )
    write(out / "table2.csv", main)
    base = values["sde"]
    controls = [
        [
            "Training condition",
            "Magnitude CRPS (Pa)",
            "Delta (Pa)",
            "Timing CRPS (ms)",
            "Delta (ms)",
            "ES (Pa)",
        ]
    ]
    for arm, name in CONTROLS.items():
        v = values[arm]
        controls.append(
            [
                name,
                f"{v['peak_crps']:.4f}",
                f"{v['peak_crps'] - base['peak_crps']:+.3f}",
                f"{1000 * v['time_crps']:.2f}",
                f"{1000 * (v['time_crps'] - base['time_crps']):+.2f}",
                f"{v['wave_es']:.4f}",
            ]
        )
    write(out / "table3.csv", controls)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.025, dpi=220)
    plt.close(fig)


def figures(out, values, pairs):
    def val(arm, key):
        return values[arm][key]

    NAVY, AM, RL, GUIDE, BASE = "#192F46", "#007467", "#3668A0", "#B34A1A", "#43566B"
    plt.rcParams.update(
        dict(
            [
                ("font.size", 8.2),
                ("pdf.fonttype", 42),
                ("font.family", "DejaVu Sans"),
                ("axes.spines.right", False),
                ("axes.spines.top", False),
                ("axes.labelcolor", NAVY),
                ("text.color", NAVY),
                ("axes.edgecolor", "#8092A0"),
                ("axes.linewidth", 0.55),
                ("axes.titlecolor", NAVY),
                ("xtick.color", BASE),
                ("ytick.color", BASE),
                ("xtick.major.size", 2),
                ("ytick.major.size", 2),
            ]
        )
    )

    from matplotlib.font_manager import FontProperties

    font = FontProperties(family="DejaVu Sans", weight="bold", size=8.7)
    regular = FontProperties(family="DejaVu Sans", size=8.6)
    rows = [
        ("am", "Adjoint matching", AM, "o"),
        ("rl", "Policy gradient", RL, "s"),
        ("guide", "Guidance", GUIDE, "D"),
    ]
    panels = [
        ("peak_crps", "Magnitude CRPS (Pa)", 1, [-0.4, -0.2, 0], (-0.565, 0.045)),
        ("time_crps", "Timing CRPS (ms)", 1000, [-2, -1, 0], (-2.18, 0.27)),
        ("wave_es", "Waveform ES (Pa)", 1, [-0.06, -0.03, 0], (-0.073, 0.007)),
    ]
    f, axes = plt.subplots(1, 3, figsize=(6.3, 1.23))
    for j, (ax, (metric, title, scale, ticks, xlim)) in enumerate(zip(axes, panels)):
        ax.set_title(title, fontproperties=font, pad=5)
        limits = np.concatenate([pairs[a, "sde", metric] for a, *_ in rows]) * scale
        if limits.min() < xlim[0] or limits.max() > xlim[1]:
            pad = 0.1 * max(np.ptp(limits), abs(limits).max())
            xlim = min(limits.min(), 0) - pad, max(limits.max(), 0) + pad
            ticks = np.linspace(*xlim, 4).round(3)
        ax.set_xlim(*xlim)
        ax.set_ylim(2.55, -0.55)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}".replace("-", "−")))
        ax.axvline(0, color=BASE, ls=(0, (3, 2)), lw=0.8, zorder=0)
        ax.spines["left"].set_visible(False)
        for i, (arm, label, color, m) in enumerate(rows):
            r = pairs[arm, "sde", metric]
            a, b, c = r * scale
            assert abs(b - (val(arm, metric) - val("sde", metric)) * scale) < 1e-8
            ax.plot([a, c], [i, i], lw=1.35, color=color)
            ax.vlines([a, c], i - 0.105, i + 0.105, lw=0.92, color=color)
            ax.plot(b, i, marker=m, ms=4.3, mfc=color, mec=color, mew=0.8, linestyle="none")
        ax.tick_params(axis="y", length=0, pad=4)
        ax.set_yticks(range(3), [r[1] if j == 0 else "" for r in rows], fontproperties=regular)
    f.subplots_adjust(left=0.182, right=0.988, top=0.79, bottom=0.24, wspace=0.195)
    save(f, out, "figure1")

    f, axes = plt.subplots(1, 2, figsize=(6.3, 1.92))
    configs = [
        ("peak_crps", "Magnitude CRPS (Pa)", (8.69, 9.426), [8.8, 9, 9.2, 9.4], 3),
        ("tail_crps", "Excess CRPS (Pa)", (0.922, 0.997), [0.93, 0.95, 0.97, 0.99], 4),
    ]
    for k, (ax, (metric, title, lim, ticks, precision)) in enumerate(zip(axes, configs)):
        ax.set_title(title, fontproperties=font, pad=4)
        ax.set_xlim(0.22, 2.8)
        series = np.array(
            [val(a, metric) for a in ["sde", "am", "guide_half", "guide", "guide_double"]]
        )
        if series.min() < lim[0] or series.max() > lim[1]:
            gap = max(0.25 * np.ptp(series), 1e-4)
            lim = series.min() - gap, series.max() + gap
            ticks = np.linspace(*lim, 4).round(precision)
        ax.set_ylim(*lim)
        ax.set_yticks(ticks)
        ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
        ax.set_xlabel("Guidance strength", fontproperties=regular, labelpad=2)
        for a, c, label, dash in [("sde", BASE, "SDE", (0, (4, 2))), ("am", AM, "AM", "solid")]:
            y = val(a, metric)
            ax.hlines(y, 0.22, 2.25, color=c, lw=1.18, ls=dash, zorder=2)
            ax.text(
                2.32, y, label, ha="left", va="center", fontsize=8.1, fontweight="bold", color=c
            )
        ys = [val(a, metric) for a in ["guide_half", "guide", "guide_double"]]
        ax.plot(
            [0.5, 1, 2],
            ys,
            color=GUIDE,
            lw=1.75,
            marker="o",
            ms=5.9,
            mec="white",
            mew=0.65,
            zorder=3,
        )
        for i, (x, y) in enumerate(zip([0.5, 1, 2], ys)):
            offset = [(0, -13), (7, 6), (3, 6)][i] if k == 0 else [(-1, 6), (1, 6), (0, 6)][i]
            ax.annotate(
                f"{y:.{precision}f}",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                color=GUIDE,
                ha="center",
                fontsize=8.0,
            )
    f.subplots_adjust(left=0.07, right=0.987, top=0.84, bottom=0.266, wspace=0.21)
    save(f, out, "figure2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "paper_output")
    args = parser.parse_args()
    values, pairs = audit(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    tables(args.output, values)
    figures(args.output, values, pairs)
    print(f"Tables 2 and 3 (CSV) and Figures 1 and 2 (PDF, PNG) saved in {args.output}")


if __name__ == "__main__":
    main()
