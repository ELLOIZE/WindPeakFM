"""Inspect terminal gradients on frozen reference draws for all training windows.
No checkpoint updates and no use of validation/test truth in this diagnostic.
"""

import torch

from ablation_train import BASE, OUT, setup
from evaluate import table
from learn import contexts, load
from models import FM, sample
from wind import Data, peak


def describe(results, seed):
    out = dict(seed=seed, draws=len(results["time_norm"]))
    for name, vals in results.items():
        v = vals.float()
        for q in [0.1, 0.5, 0.9, 0.99]:
            out[name + f"_p{int(q * 100)}"] = torch.quantile(v, q).item()
        out[name + "_mean"] = v.mean().item()
    out["time_smaller_tenth"] = (results["ratio"] < 0.1).float().mean().item()
    out["time_larger_one"] = (results["ratio"] > 1).float().mean().item()
    out["single_bin_99"] = (results["max_weight"] >= 0.99).float().mean().item()
    return out


def main():
    cfg, meta, device = setup()
    data = Data(meta, "train", device)
    collected, summary = [], []
    for seed in cfg.seeds:
        model = load(FM(data.edges), BASE / str(seed) / "target.pt", device)
        ctx = contexts(model, data)
        rng = torch.Generator(device=device).manual_seed(900000 + seed)
        group = []
        for i in range(0, len(data), cfg.batch):
            sl = slice(i, i + cfg.batch)
            a = data.anchor[sl]
            x = sample(model.head, model.head, ctx[sl], a, cfg.draws, rng, cfg)[0].requires_grad_()
            w = data.decode(x, a[:, None])
            q, m, t = peak(w)
            y = data.y[sl, None]
            _, true_m, true_t = peak(y)
            weights = (q / cfg.tau).softmax(-1)
            costs = (data.times - true_t[..., None]).abs()
            size = 0.5 * (m - true_m).abs() / data.sm
            timing = 0.5 * (weights * costs).sum(-1) / data.st
            torch.testing.assert_close(size + timing, -data.reward(w, y, cfg))
            ga = torch.autograd.grad(size.sum(), x, retain_graph=True)[0]
            gb = torch.autograd.grad(timing.sum(), x)[0]
            with torch.no_grad():
                sa, sb = ga.norm(dim=-1), gb.norm(dim=-1)
                assert (sa > 0).all()
                group.append(
                    dict(
                        size_norm=sa,
                        time_norm=sb,
                        ratio=sb / sa,
                        max_weight=weights.amax(-1),
                        effective_bins=weights.square().sum(-1).reciprocal(),
                        time_loss_gap_s=((weights * costs).sum(-1) - (t - true_t).abs()).abs(),
                    )
                )
        result = {k: torch.cat([g[k] for g in group]).flatten().detach().cpu() for k in group[0]}
        assert all(torch.isfinite(v).all() for v in result.values())
        assert len(result["ratio"]) == 2260 * 4
        collected.append(result)
        summary.append(describe(result, seed))
    summary.append(describe({k: torch.cat([r[k] for r in collected]) for k in collected[0]}, "all"))
    table(OUT / "terminal_gradients.csv", summary)
    print("Diagnostics saved on", summary[-1]["draws"], "reference draws.")


if __name__ == "__main__":
    main()
