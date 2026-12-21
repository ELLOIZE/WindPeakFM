"""Portable entry point for training, validation, frozen evaluation and reports."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, hashlib, json, platform, time
from types import SimpleNamespace
import numpy as np
import scipy, torch
from wind import ROOT, read, Data
from models import FM
from learn import ARMS, write, load, fm_train, align, contexts, stamp
from evaluate import evaluate, calibrate, read_table, table, decisions


def settings():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--smoke", action="store_true", help="Tiny end-to-end test only")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--validate-only", action="store_true", help="Stop before opening the test split"
    )
    parser.add_argument("--batch", type=int, help="Evaluation windows per batch")
    parser.add_argument("--name", help="New output directory name under runs")
    args = parser.parse_args()
    cfg = SimpleNamespace(**json.loads((ROOT / "config.json").read_text()))
    if args.smoke:
        cfg.seeds = [17]
        cfg.source_steps = cfg.target_steps = 4
        cfg.updates = 4
        cfg.validate_every = 2
        cfg.samples = 8
        cfg.bootstrap = 100
    if args.batch:
        cfg.batch = args.batch
    assert cfg.batch > 0 and cfg.samples > 1 and cfg.sde_steps >= 5 and cfg.draws > 1
    assert cfg.tau > 0 and cfg.beta > 0 and cfg.validate_every > 0
    assert len(set(cfg.seeds)) == len(cfg.seeds) > 0
    name = args.name or ("smoke" if args.smoke else "full")
    if not name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, digits, underscore or dash for --name")
    out = ROOT / "runs" / name
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    return args, cfg, out, torch.device(dev)


def main():
    args, cfg, out, dev = settings()
    if args.report_only:
        from report import report

        report(out)
        return
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the NVIDIA driver and CUDA PyTorch installation.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = stamp(dev)
    meta = read()
    hw = torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"
    print("Device:", hw, "Torch:", torch.__version__, "Mode:", out.name, flush=True)
    if args.smoke:
        print(
            "SMOKE TEST ONLY: few updates, partial evaluation windows; no scientific conclusions."
        )
    out.mkdir(exist_ok=True, parents=True)
    code = hashlib.sha256()
    for name in ("wind.py", "learn.py", "models.py", "evaluate.py", "run.py", "data/manifest.json"):
        code.update((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    design = dict(
        config=vars(cfg),
        smoke=args.smoke,
        sha256=meta["sha256"],
        code=code.hexdigest(),
        hardware=hw,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    path = out / "design.json"
    if path.exists() and json.loads(path.read_text()) != design:
        raise SystemExit("Run configuration or environment changed. Choose a new --name.")
    write(path, design)
    source = Data(meta, "source", dev)
    train = Data(meta, "train", dev)
    val = Data(meta, "validation", dev, train, args.smoke)
    print(f"Source {len(source)} Target {len(train)}. Load threshold {train.threshold:.4f} Pa")
    assert len(source) == 742 and len(train) == 2260 and abs(train.threshold - 114.2711) < 0.01
    checkpoints = sorted(
        set(range(cfg.validate_every, cfg.updates + 1, cfg.validate_every)) | {cfg.updates}
    )
    for seed in cfg.seeds:
        dst = out / str(seed)
        dst.mkdir(exist_ok=True)
        if (dst / "validation_done.json").exists():
            print("Already validated seed", seed)
            continue
        print("Training seed", seed, flush=True)
        base = None
        for data, stage in ((source, "source"), (train, "target")):
            if (dst / (stage + ".json")).exists():
                base = load(FM(data.edges), dst / (stage + ".pt"), dev)
            else:
                base = fm_train(data, base, stage, seed, cfg, dst)
        ctx = contexts(base, train)
        for arm in ARMS[1:]:
            if not (dst / (arm + ".json")).exists():
                align(arm, base.head, ctx, train, cfg, seed, dst)
        vctx = contexts(base, val)
        curves = []
        for arm in ARMS:
            for step in [cfg.updates] if arm == "sde" else checkpoints:
                m = evaluate(base, vctx, val, arm, step, "validation", seed, cfg, dst)
                curves.append(dict(seed=seed, arm=arm, step=step, **m))
        table(dst / "learning_curves.csv", curves)
        write(dst / "validation_done.json", dict(checkpoints=checkpoints))
    vp = sum([read_table(out / str(s) / "validation_sde_prob.csv") for s in cfg.seeds], [])
    cutoff = calibrate(vp, cfg.samples)
    policy = dict(
        cutoff=cutoff,
        threshold_pa=train.threshold,
        checkpoint=cfg.updates,
        calibration="validation_sde_only",
        never_alarm=cutoff > 1,
    )
    frozen = out / "frozen_policy.json"
    if frozen.exists() and json.loads(frozen.read_text()) != policy:
        raise RuntimeError("Inconsistent frozen policy. Start a new --name.")
    write(frozen, policy)
    print("Frozen cutoff", cutoff, flush=True)
    if args.validate_only:
        print("Stopped before test. Run again without --validate-only to continue.")
        return
    test = Data(meta, "test", dev, train, args.smoke)
    for seed in cfg.seeds:
        dst = out / str(seed)
        if (dst / "test_done.json").exists():
            print("Already evaluated seed", seed)
            continue
        print("Test seed", seed, flush=True)
        base = load(FM(train.edges), dst / "target.pt", dev)
        ctx = contexts(base, test)
        for arm in ARMS:
            evaluate(base, ctx, test, arm, cfg.updates, "test", seed, cfg, dst)
        for split in ("validation", "test"):
            rows = []
            for arm in ARMS[:-1]:
                rows += decisions(read_table(dst / f"{split}_{arm}_prob.csv"), cutoff)
            table(dst / f"{split}_decisions.csv", rows)
        write(dst / "test_done.json", policy)
    from report import report

    report(out)
    elapsed = stamp(dev) - start
    write(
        out / f"invocation_{time.time_ns()}.json",
        dict(
            seconds=elapsed,
            peak_cuda_allocated_mb=(
                torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None
            ),
        ),
    )
    print(f"Completed in {elapsed:.1f}s. Results: {out}", flush=True)


if __name__ == "__main__":
    main()
