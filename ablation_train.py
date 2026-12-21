"""Post-hoc matched-step controls. This script reads training observations only."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import json
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from learn import (
    align,
    contexts,
    load,
    method,
    optim,
    progress,
    save,
    stamp,
    update,
    write,
)
from models import FM
from wind import ROOT, Data, experiment_hash, peak, read

BASE = ROOT / "runs" / "full"
OUT = ROOT / "runs" / "ablation"


class TimeRewardData(Data):
    """Hold the original coefficient of the timing term at -0.5."""

    def reward(self, w, y, cfg, only_size=False):
        q = peak(w)[0]
        actual_time = peak(y)[2]
        errors = (self.times - actual_time[..., None]).abs()
        return -0.5 * ((q / cfg.tau).softmax(-1) * errors).sum(-1) / self.st


def setup():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not (BASE / "design.json").exists():
        raise FileNotFoundError(
            "Run python run.py first, or use python paper.py for saved results."
        )
    design = json.loads((BASE / "design.json").read_text())
    if design["smoke"] or not (BASE / "summary.csv").exists():
        raise ValueError("Complete the full reference run with python run.py first.")
    device = torch.device("cpu" if design["hardware"] == "cpu" else "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("These checkpoints came from a CUDA run. Replay them on CUDA.")
    cfg = SimpleNamespace(**design["config"])
    meta = read()
    assert not design["smoke"] and meta["sha256"] == design["sha256"]
    if (cfg.seeds, cfg.samples, cfg.updates, cfg.draws, cfg.strength) != (
        [17, 29, 43],
        64,
        800,
        4,
        1.0,
    ):
        raise ValueError("The ablation suite expects the paper settings in config.json.")
    if experiment_hash() != design["code"]:
        raise ValueError("Reference code changed. Use a clean run with this version.")
    return cfg, meta, device


def extra_fm(ref, ctx, data, cfg, seed, out):
    """Use AM's batch indices, number of draws, learning rate, AdamW and clipping."""
    head = method("fm_more", ref, data.device).train()
    opt, lr = optim(head, cfg.am_lr, cfg.updates)
    batches = torch.Generator(device=data.device).manual_seed(30000 + seed)
    rng = torch.Generator(device=data.device).manual_seed(20000 + seed)
    trace = []
    start = stamp(data.device)
    for i in range(1, cfg.updates + 1):
        ids = torch.randint(len(data), (cfg.groups,), generator=batches, device=data.device)
        x1 = data.z[ids, None].expand(-1, cfg.draws, -1)
        x0 = torch.randn(x1.shape, device=data.device, generator=rng)
        t = torch.rand((*x1.shape[:2], 1), device=data.device, generator=rng)
        prediction = head(torch.lerp(x0, x1, t), ctx[ids, None], t)
        loss = F.mse_loss(prediction, x1 - x0)
        norm = update(loss, head, opt, lr)
        progress(i, cfg.updates, "fm_more", loss, norm, trace)
        if i % cfg.validate_every == 0:
            save(out / f"fm_more_{i}.pt", head)
    write(
        out / "fm_more.json",
        dict(
            seconds=stamp(data.device) - start,
            trace=trace,
            interpolations=cfg.updates * cfg.groups * cfg.draws,
        ),
    )


def main():
    cfg, meta, device = setup()
    data = TimeRewardData(meta, "train", device)
    # Verify equality of both reward components and their terminal gradients.
    wave = data.y[:6].clone().requires_grad_()
    truth = data.y[6:12]
    combined = Data.reward(data, wave, truth, cfg)
    parts = Data.reward(data, wave, truth, cfg, True) + data.reward(wave, truth, cfg)
    torch.testing.assert_close(parts, combined)
    torch.testing.assert_close(
        torch.autograd.grad(parts.sum(), wave)[0], torch.autograd.grad(combined.sum(), wave)[0]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(
        config=vars(cfg),
        torch=str(torch.__version__),
        source_hash=hashlib.sha256((BASE / "design.json").read_bytes()).hexdigest(),
        script_hash=hashlib.sha256(
            (ROOT / "ablation_train.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        base_models={
            s: hashlib.sha256((BASE / str(s) / "target.pt").read_bytes()).hexdigest()
            for s in map(str, cfg.seeds)
        },
        post_hoc=True,
        guidance_strengths=[0.5, 1.0, 2.0],
        training_arms=["am_time", "fm_more"],
    )
    design = OUT / "design.json"
    if design.exists() and json.loads(design.read_text()) != plan:
        raise ValueError("Ablation design changed. Use a fresh output directory.")
    write(design, plan)
    for seed in cfg.seeds:
        dst = OUT / str(seed)
        dst.mkdir(exist_ok=True)
        base = load(FM(data.edges), BASE / str(seed) / "target.pt", device)
        ctx = contexts(base, data)
        print("seed", seed, "target model loaded", flush=True)
        if not (dst / "am_time.json").exists():
            align("am_time", base.head, ctx, data, cfg, seed, dst)
        if not (dst / "fm_more.json").exists():
            extra_fm(base.head, ctx, data, cfg, seed, dst)


if __name__ == "__main__":
    main()
