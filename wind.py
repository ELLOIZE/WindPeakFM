"""Causal features, split-local transforms and the common peak objective."""

from pathlib import Path
import hashlib
import json

from export_data import verify
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.fft import dct
import torch

ROOT = Path(__file__).resolve().parent
FILTER = butter(8, 18, fs=500, output="sos")


def experiment_hash():
    """Bind training and control runs to the same code and input specification."""
    digest = hashlib.sha256()
    files = (
        "wind.py", "learn.py", "models.py", "evaluate.py", "run.py",
        "export_data.py", "data/manifest.json", "data/arrays.json", "data/geometry.json",
    )
    for name in files:
        digest.update((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def read():
    meta = json.loads((ROOT / "data/manifest.json").read_text())
    path = ROOT / "data/wind.npz"
    # Keep the local file hash for run identity after checking each array.
    meta["sha256"] = verify(path, meta)
    ids = meta["trials"]
    assert len(set(r["id"] for r in ids)) == len(ids) == 49
    assert [
        sum(r["split"] == s for r in ids) for s in ("source", "train", "validation", "test")
    ] == [14, 20, 3, 12]
    assert all(
        r["angle"] in (60, 90) if r["split"] == "test" else r["angle"] not in (60, 90) for r in ids
    )
    return meta


def filtered(raw):
    return sosfilt(FILTER, raw, axis=-1)[..., ::10].astype("float32")


def peak(w):
    q = (-w).topk(2, dim=-2).values[..., 1, :]
    m, i = q.max(-1)
    return q, m, i.float() / 50


class Data:
    def __init__(self, meta, split, device, train=None, smoke=False):
        self.rows = [r for r in meta["trials"] if r["split"] == split]
        with np.load(ROOT / "data/wind.npz") as z:
            raw = np.stack([z[r["id"]] for r in self.rows])
            edges = z["source_edges" if split == "source" else "target_edges"]
        assert raw.shape[1] == 4 and np.isfinite(raw).all()
        raw -= np.median(raw[:, :, :500], axis=-1, keepdims=True)
        y = filtered(raw)
        self.device = device
        self.edges = torch.tensor(edges, dtype=torch.float32, device=device)
        tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
        self.obs = tensor(y)
        self.raw = tensor(raw)
        # Integer quarter-seconds. Forecast windows are even, extra alarm origins odd.
        starts = np.arange(8, (raw.shape[2] - 1000) // 125 + 1, 2 if train is None else 1)
        if smoke and train is not None:
            starts = starts[:6]
        self.nwin = len(starts)
        self.trial = np.repeat(np.arange(len(raw)), self.nwin)
        self.origin = np.tile(starts, len(raw))
        self.idx = torch.as_tensor(self.trial, device=device)
        self.stop = torch.as_tensor(self.origin * 125, device=device)
        j = self.trial[:, None, None]
        ch = np.arange(4)[None, :, None]
        stop = self.origin[:, None, None] * 125
        self.anchor = tensor(raw[j, ch, stop + np.arange(-125, 0)].mean(axis=2, keepdims=True))
        self.y = tensor(y[j, ch, (stop + 9) // 10 + np.arange(100)])
        if train is None:
            # Per-domain training statistics only.
            sample = raw[:, :, ::10]
            common = np.median(sample, axis=1, keepdims=True)
            self.scales = [
                max(1.0, float(np.quantile(abs(a), 0.95))) for a in (common, sample - common)
            ]
            self.basis = tensor(dct(np.eye(100), norm="ortho", axis=-1))
            coef = (self.y - self.anchor) @ self.basis
            self.mean = coef.mean(0)
            self.sd = coef.std(0, unbiased=False).clamp_min(0.35)
            self.z = ((coef - self.mean) / self.sd).flatten(1)
            _, m, t = peak(self.y)

            def iqr(x):
                return (x.quantile(0.75) - x.quantile(0.25)).item()

            self.sm, self.st, self.threshold = iqr(m), iqr(t), m.quantile(0.90).item()
            assert min(self.sm, self.st) > 0
            torch.testing.assert_close(
                self.decode(self.z[:20], self.anchor[:20]), self.y[:20], rtol=1e-4, atol=1e-3
            )
        else:
            for k in ("scales", "basis", "sd", "mean", "sm", "st", "threshold"):
                setattr(self, k, getattr(train, k))
        self.offset = torch.arange(-1000, 0, device=device)
        self.ch = torch.arange(4, device=device)
        self.times = torch.arange(100, device=device) / 50

    def __len__(self):
        return len(self.trial)

    def history(self, ids):
        v = self.raw[
            self.idx[ids, None, None],
            self.ch[None, :, None],
            self.stop[ids, None, None] + self.offset,
        ]
        a = v.sort(1).values
        common = (a[:, 1:2] + a[:, 2:3]) * 0.5
        return torch.stack(
            (common.expand_as(v) / self.scales[0], (v - common) / self.scales[1]), -1
        ).flatten(2)

    def decode(self, z, anchor):
        v = z.unflatten(-1, (4, 100)) * self.sd + self.mean
        return v @ self.basis.T + anchor

    def reward(self, w, y, cfg, only_size=False):
        q, m, _ = peak(w)
        _, obs, t = peak(y)
        a = (m - obs).abs() / self.sm
        if only_size:
            return -0.5 * a
        b = ((q / cfg.tau).softmax(-1) * (self.times - t[..., None]).abs()).sum(-1) / self.st
        return -0.5 * (a + b)

    def stats(self):
        return dict(
            windows=len(self),
            scales=self.scales,
            peak_iqr=self.sm,
            time_iqr=self.st,
            threshold_pa=self.threshold,
            mean=self.mean.tolist(),
            std=self.sd.tolist(),
        )
