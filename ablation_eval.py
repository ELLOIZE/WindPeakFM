"""Paired replay and post-hoc controls on the original forecast windows."""

import copy
import hashlib
import json

import numpy as np
import torch

from ablation_train import BASE, OUT, setup
from evaluate import crps, read_table, scores, table
from learn import ARMS, contexts, load, method, stamp, write
from models import FM, sample
from report import KEYS
from wind import Data, peak

STRENGTHS = {"guide_half": 0.5, "guide": 1.0, "guide_double": 2.0}
CONDITIONS = (
    "sde",
    "am_peak",
    "am_time",
    "am",
    "fm_more",
    "rl",
    "guide_half",
    "guide",
    "guide_double",
)


def diagnostics(w, y, threshold):
    _, m, t = peak(w)
    _, actual, actual_time = peak(y)
    quant = m.quantile(m.new_tensor([0.1, 0.5, 0.9]), dim=1)
    return (
        m,
        t,
        dict(
            actual_peak=actual,
            actual_time=actual_time,
            tail_crps=crps((m - threshold).clamp_min(0), (actual - threshold).clamp_min(0)),
            median_bias=quant[1] - actual,
            median_ae=(quant[1] - actual).abs(),
            below_lo=(actual < quant[0]).float(),
            above_hi=(actual > quant[2]).float(),
            abs_distance=(m - actual[:, None]).abs().mean(1),
            time_distance=(t - actual_time[:, None]).abs().mean(1),
        ),
    )


@torch.no_grad()
def forecast(arm, cfg, split, seed, base, ctx, data):
    cfg = copy.copy(cfg)
    ref = head = base.head
    guide = None
    folder = (BASE if arm in ARMS or arm in STRENGTHS else OUT) / str(seed)
    if arm in STRENGTHS:
        cfg.strength = STRENGTHS[arm]
        guide = load(method("guide", ref, data.device), folder / "guide_800.pt", data.device)
    elif arm != "sde":
        head = load(method(arm, ref, data.device), folder / f"{arm}_800.pt", data.device)
    rng = torch.Generator(device=data.device).manual_seed(
        100000 * seed + (1000 if split == "test" else 0)
    )
    forecasts = []
    peaks, times = [], []
    ids = np.flatnonzero(data.origin % 2 == 0)
    start = stamp(data.device)
    for offset in range(0, len(ids), cfg.batch):
        ii = ids[offset : offset + cfg.batch]
        idx = torch.as_tensor(ii, device=data.device)
        anchor = data.anchor[idx]
        z, _, kl, _ = sample(
            ref, head, ctx[idx], anchor, cfg.samples, rng, cfg, guide, diagnose=True
        )
        w = data.decode(z, anchor[:, None])
        y = data.y[idx]
        stats = scores(data, w, y, cfg, kl)
        m, t, extra = diagnostics(w, y, data.threshold)
        stats.update(extra)
        peaks.append(m.cpu().numpy())
        times.append((t * 50).round().byte().cpu().numpy())
        stats["half_pair_distance"] = stats["abs_distance"] - stats["peak_crps"]
        stats["time_half_pair"] = stats["time_distance"] - stats["time_crps"]
        values = torch.stack(list(stats.values()), dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError((split, seed, arm))
        for j, row in zip(ii, values):
            trial = data.rows[data.trial[j]]
            forecasts.append(
                dict(
                    seed=seed,
                    arm=arm,
                    trial=trial["id"],
                    angle=trial["angle"],
                    origin_q=int(data.origin[j]),
                    **dict(zip(stats, row.tolist())),
                )
            )
    elapsed = stamp(data.device) - start
    error = None
    if arm in ARMS:
        original = read_table(folder / f"{split}_{arm}_800.csv")
        assert len(original) == len(forecasts)
        for a, b in zip(forecasts, original):
            assert (a["trial"], a["origin_q"]) == (b["trial"], int(b["origin_q"]))
        error = max(abs(a[m] - float(b[m])) for a, b in zip(forecasts, original) for m in KEYS)
        assert error < 1e-4, (error, split, seed, arm)
    table(OUT / str(seed) / f"{split}_{arm}.csv", forecasts)
    np.savez_compressed(
        OUT / str(seed) / f"{split}_{arm}_samples.npz",
        peak=np.concatenate(peaks),
        bin=np.concatenate(times),
        threshold=data.threshold,
    )
    print(split, seed, arm, round(elapsed, 2), "s; replay error", error, flush=True)
    return dict(
        split=split,
        seed=seed,
        arm=arm,
        seconds=elapsed,
        paths=len(ids) * cfg.samples,
        replay_error=error,
    )


def main():
    cfg, meta, device = setup()
    plan = json.loads((OUT / "design.json").read_text())
    assert sorted(STRENGTHS.values()) == plan["guidance_strengths"]
    if plan["source_hash"] != hashlib.sha256((BASE / "design.json").read_bytes()).hexdigest():
        raise RuntimeError("Reference design changed. Run the controls again in a fresh directory.")
    (OUT / "eval_done.json").unlink(missing_ok=True)
    train = Data(meta, "train", device)
    times = []
    for split in ["validation", "test"]:
        data = Data(meta, split, device, train)
        for seed in cfg.seeds:
            path = BASE / str(seed) / "target.pt"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == plan["base_models"][str(seed)]
            base = load(FM(train.edges), path, device)
            ctx = contexts(base, data)
            for arm in CONDITIONS:
                times.append(forecast(arm, cfg, split, seed, base, ctx, data))
    table(OUT / "runtime.csv", times)
    write(
        OUT / "eval_done.json",
        dict(
            paths=sum(t["paths"] for t in times),
            max_replay_error=max(t["replay_error"] or 0.0 for t in times),
        ),
    )


if __name__ == "__main__":
    main()
