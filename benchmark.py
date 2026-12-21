"""Timing probe on training data only. No checkpoints are reused in the full run."""

from argparse import ArgumentParser
from types import SimpleNamespace
import tempfile, json
from pathlib import Path
import torch
from wind import Data, ROOT, read
from learn import ARMS, fm_train, align, contexts, stamp, load, method, write
from evaluate import scores
from models import sample


def main():
    ap = ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int)
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(4)
    meta = read()
    cfg = SimpleNamespace(**json.loads((ROOT / "config.json").read_text()))
    if args.batch:
        cfg.batch = args.batch
    stages = {
        "source": cfg.source_steps,
        "target": cfg.target_steps,
        **{a: cfg.updates for a in ARMS[1:]},
    }
    checkpoints = (cfg.updates - 1) // cfg.validate_every + 1
    cfg.source_steps = cfg.target_steps = cfg.updates = 50
    src = Data(meta, "source", dev)
    train = Data(meta, "train", dev)
    seed = cfg.seeds[0]
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        base = fm_train(src, None, "source", seed, cfg, folder)
        base = fm_train(train, base, "target", seed, cfg, folder)
        c = contexts(base, train)
        for arm in ARMS[1:]:
            align(arm, base.head, c, train, cfg, seed, folder)
        for stage, n in stages.items():
            sec = json.loads((folder / f"{stage}.json").read_text())["seconds"]
            result["fit_" + stage] = sec * n / 50
        for arm in ARMS:
            ref = base.head
            head, guide = ref, None
            if arm != "sde":
                m = load(method(arm, ref, dev), folder / f"{arm}_50.pt", dev)
                if arm == "guide":
                    guide = m
                else:
                    head = m
            rng = torch.Generator(device=dev).manual_seed(17)
            size = cfg.batch
            for i in range(12):
                if i == 2:
                    start = stamp(dev)
                a = train.anchor[:size]
                x, _, kl, _ = sample(
                    ref, head, c[:size], a, cfg.samples, rng, cfg, guide, diagnose=True
                )
                pred = train.decode(x, a[:, None])
                metrics = scores(train, pred, train.y[:size], cfg, kl)
                torch.stack(list(metrics.values())).cpu()
            dt = (stamp(dev) - start) / (10 * size)
            windows = 15 * 113 + (15 * 112 if arm != "am_peak" else 0)
            if arm != "sde":
                windows += (checkpoints - 1) * 3 * 113
            result["eval_" + arm] = dt * windows
    seconds = sum(result.values()) * len(cfg.seeds)
    report = dict(
        device=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
        projected_seconds_per_seed=result,
        projected_minutes=seconds / 60,
        projected_with_25pct_buffer=seconds / 48,
        peak_allocated_mib=(
            torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None
        ),
    )
    (ROOT / "runs").mkdir(exist_ok=True)
    write(ROOT / "runs/benchmark.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
