"""CPU integration test using temporary synthetic records only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

import wind
from learn import ARMS, align, contexts, fm_train
from evaluate import evaluate


def main():
    print("Synthetic integration test only. Scores have no scientific meaning.")
    torch.set_num_threads(2)
    cfg = SimpleNamespace(**json.loads((wind.ROOT / "config.json").read_text()))
    cfg.source_steps = cfg.target_steps = cfg.updates = 2
    cfg.samples = 8
    device = torch.device("cpu")
    rng = np.random.default_rng(17)
    arrays, trials = {}, []
    for key in ("source_edges", "target_edges"):
        arrays[key] = rng.normal(size=(4, 4, 5)).astype("float32")
    for split in ("source", "train", "validation"):
        for i in range(2):
            key = f"{split}_{i}"
            trials.append(dict(id=key, split=split, angle=0))
            common = rng.normal(size=(1, 6000))
            arrays[key] = (30 * common + 10 * rng.normal(size=(4, 6000))).astype("float32")
    root = wind.ROOT
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "data").mkdir()
        np.savez(out / "data/wind.npz", **arrays)
        try:
            wind.ROOT = out
            meta = dict(trials=trials)
            src = wind.Data(meta, "source", device)
            train = wind.Data(meta, "train", device)
            val = wind.Data(meta, "validation", device, train, smoke=True)
        finally:
            wind.ROOT = root
        base = fm_train(src, None, "source", 17, cfg, out)
        base = fm_train(train, base, "target", 17, cfg, out)
        ctx, vc = contexts(base, train), contexts(base, val)
        for arm in ARMS:
            if arm != "sde":
                align(arm, base.head, ctx, train, cfg, 17, out)
            scores = evaluate(base, vc, val, arm, cfg.updates, "validation", 17, cfg, out)
            if not all(np.isfinite(v) for v in scores.values()):
                raise ValueError(f"Non-finite {arm} scores")
    print("PASS: synthetic data, training, sampling and scoring for", ", ".join(ARMS))


if __name__ == "__main__":
    main()
