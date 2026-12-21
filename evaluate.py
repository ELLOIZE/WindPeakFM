"""Paired evaluation. The common cutoff is calibrated before any test sampling."""

import csv
import numpy as np
import torch
from wind import peak
from models import sample
from learn import method, load, stamp, write


def table(path, rows):
    if not rows:
        raise ValueError(f"empty table {path}")
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def energy(x, y):
    n = x.size(1)
    truth = (x - y[:, None]).norm(dim=-1).mean(-1)
    pair = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").sum((1, 2))
    return truth - pair / (2 * n * (n - 1))


def crps(x, y):
    n = x.size(1)
    weights = (2 * torch.arange(n, device=x.device) + 1 - n) / (n * (n - 1))
    return (x - y[:, None]).abs().mean(1) - (weights * x.sort(1).values).sum(1)


def scores(data, w, y, cfg, kl):
    _, m, t = peak(w)
    _, om, ot = peak(y)
    p = (m > data.threshold).float().mean(1)
    o = (om > data.threshold).float()
    pair = lambda a, b: torch.stack((a / data.sm, b / data.st), -1)
    result = dict(
        peak_crps=crps(m, om),
        time_crps=crps(t, ot),
        wave_es=energy(w.flatten(2), y.flatten(1)) / 20,
        joint_es=energy(pair(m, t), pair(om, ot)),
        brier=(p - o).square(),
        p_exceed=p,
        observed=o,
        reward=data.reward(w, y[:, None], cfg).mean(1),
        path_kl=kl.mean(1),
    )
    for name, x, v in [("peak", m, om), ("time", t, ot)]:
        lo, hi = x.quantile(x.new_tensor([0.1, 0.9]), dim=1)
        result[name + "_coverage"] = ((lo <= v) & (hi >= v)).float()
        result[name + "_width"] = hi - lo
    return result


def blocks(q, parity):
    # A 0.25s block contains 13 or 12 samples on the global 50 Hz grid.
    return torch.stack(
        [
            q[..., (25 * j + 1 - parity) // 2 : (25 * (j + 1) + 1 - parity) // 2].amax(-1)
            for j in range(8)
        ],
        -1,
    )


def onset_prob(q, previous, threshold, parity):
    above = blocks(q, parity) > threshold
    pairs = torch.cat((previous[:, None, None].expand(-1, q.size(1), 1), above), -1)
    starts = pairs[..., :-1] & pairs[..., 1:]
    # First pair starts in block -1,0,...,6. Timely = starts 2,...,6.
    return (starts.any(-1) & (starts.long().argmax(-1) >= 3)).float().mean(-1)


def alarm_truth(data):
    q = peak(data.obs)[0]
    hit = (
        torch.stack(
            [
                q[:, (25 * k + 1) // 2 : (25 * (k + 1) + 1) // 2].amax(-1)
                for k in range(q.size(1) * 2 // 25)
            ],
            1,
        )
        > data.threshold
    )
    pairs = hit[:, :-1] & hit[:, 1:]
    first = torch.where(pairs.any(-1), pairs.long().argmax(-1), -1)
    prev = hit[data.idx, torch.as_tensor(data.origin - 1, device=data.device)]
    return first.cpu().tolist(), prev


def decisions(rows, cutoff):
    cases = {}
    for r in rows:
        key = (int(r["seed"]), r["trial"])
        start = int(r["event_q"])
        if key not in cases:
            cases[key] = dict(
                seed=key[0],
                trial=key[1],
                angle=int(r["angle"]),
                arm=r["arm"],
                cutoff=cutoff,
                event_s="" if start < 0 else start / 4,
                alarm_s="",
                lead_s="",
                outcome="quiet" if start < 0 else "miss",
            )
        c = cases[key]
        q = int(r["origin_q"])
        if c["alarm_s"] != "" or (start >= 0 and q >= start) or float(r["p_timely"]) < cutoff:
            continue
        c["alarm_s"] = q / 4
        if start < 0:
            c["outcome"] = "false_alarm"
        else:
            lead = (start - q) / 4
            c["lead_s"] = lead
            c["outcome"] = "early" if lead > 1.5 else ("late" if lead < 0.5 else "timely")
    return list(cases.values())


def calibrate(rows, n):
    def rank(cut):
        events = [r["outcome"] for r in decisions(rows, cut)]
        good = events.count("timely")
        bad = sum(events.count(k) for k in ("early", "late", "false_alarm"))
        return (good - bad - events.count("miss"), -bad, good, cut)

    return max([k / n for k in range(n + 1)] + [1.01], key=rank)


@torch.no_grad()
def evaluate(base, ctx, data, arm, step, split, seed, cfg, out):
    dev = data.device
    ref = base.head
    head = ref
    guide = None
    if arm != "sde":
        model = load(method(arm, ref, dev), out / f"{arm}_{step}.pt", dev)
        if arm == "guide":
            guide = model
        else:
            head = model
    final = step == cfg.updates
    prefix = f"{split}_{arm}_{step}"
    alarms = final and arm != "am_peak"
    if alarms:
        starts, previous = alarm_truth(data)
    forecasts, probs, diagnostics = [], [], []
    start = stamp(dev)
    count = 0
    for parity in range(2 if alarms else 1):
        ids = np.flatnonzero(data.origin % 2 == parity)
        rng = torch.Generator(device=dev).manual_seed(
            100000 * seed + (1000 if split == "test" else 0) + parity
        )
        for i in range(0, len(ids), cfg.batch):
            ii = ids[i : i + cfg.batch]
            idx = torch.as_tensor(ii, device=dev)
            a = data.anchor[idx]
            x, _, kl, diag = sample(
                ref, head, ctx[idx], a, cfg.samples, rng, cfg, guide, diagnose=True
            )
            w = data.decode(x, a[:, None])
            count += len(ii) * cfg.samples
            if parity == 0:
                y = data.y[idx]
                metrics = scores(data, w, y, cfg, kl)
                vals = torch.stack(list(metrics.values()), 1).cpu().numpy()
                if not np.isfinite(vals).all():
                    raise FloatingPointError(prefix)
                if diag:
                    realized = (data.reward(w, y[:, None], cfg) / cfg.beta).exp()
                    diagnostics.append(
                        torch.stack([diag["h"], realized, diag["grad"]]).flatten(1).cpu().numpy()
                    )
                # Predefined middle origin for every test trial. Never select by observed load.
                if split == "test":
                    for b, j in enumerate(ii):
                        if j % data.nwin == 2 * (data.nwin // 4):
                            np.savez_compressed(
                                out / f"case_{arm}_{data.trial[j]}.npz",
                                paths=w[b].cpu().numpy(),
                                truth=y[b].cpu().numpy(),
                                trial=data.rows[data.trial[j]]["id"],
                                origin=data.origin[j] / 4,
                            )
            if alarms:
                prob = onset_prob(peak(w)[0], previous[idx], data.threshold, parity).cpu().tolist()
            for b, j in enumerate(ii):
                trial = data.trial[j]
                row = data.rows[trial]
                key = dict(
                    seed=seed,
                    arm=arm,
                    step=step,
                    trial=row["id"],
                    angle=row["angle"],
                    origin_q=int(data.origin[j]),
                )
                if parity == 0:
                    forecasts.append(dict(**key, **dict(zip(metrics, vals[b].tolist()))))
                if alarms:
                    probs.append(dict(**key, event_q=starts[trial], p_timely=prob[b]))
    elapsed = stamp(dev) - start
    table(out / (prefix + ".csv"), forecasts)
    if probs:
        probs.sort(key=lambda r: (r["trial"], r["origin_q"]))
        table(out / f"{split}_{arm}_prob.csv", probs)
    info = dict(
        seed=seed,
        split=split,
        arm=arm,
        step=step,
        seconds=elapsed,
        paths=count,
        ms_per_path=1000 * elapsed / count,
    )
    if diagnostics:
        h, r, g = np.concatenate(diagnostics, 1).astype("float64")
        info.update(
            guide_std=float(h.std()),
            mean_gradient=float(g.mean()),
            guide_correlation=float(np.corrcoef(h, r)[0, 1]) if h.std() * r.std() > 0 else None,
        )
    write(out / (prefix + ".json"), info)
    avg = {k: float(np.mean([r[k] for r in forecasts])) for k in metrics}
    print(
        f"  {prefix}: M={avg['peak_crps']:.4f} T={avg['time_crps']:.4f} ES={avg['wave_es']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return avg
