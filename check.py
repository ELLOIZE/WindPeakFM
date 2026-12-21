"""Quick invariants for a fresh machine, using training data only."""

import sys
import numpy as np
import torch
from types import SimpleNamespace
import json
from wind import ROOT, read, Data, filtered, peak
from models import FM, Predictor, sample, schedule
from evaluate import onset_prob, crps, energy, decisions
from learn import policy, adjoint


def test():
    torch.set_num_threads(4)
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    torch.manual_seed(1)
    meta = read()
    cfg = SimpleNamespace(**json.loads((ROOT / "config.json").read_text()))
    train = Data(meta, "train", dev)
    source = Data(meta, "source", dev)
    assert len(source) == 742 and len(train) == 2260 and abs(train.threshold - 114.2711) < 0.01
    assert train.raw.shape == (20, 4, 30000)
    raw = train.raw[0].cpu().numpy().copy()
    before = filtered(raw)
    raw[:, 1000:] += 300
    np.testing.assert_equal(filtered(raw)[:, :100], before[:, :100])
    ids = torch.arange(2, device=dev)
    v = train.history(ids)
    train.raw[0, :, 1000:] += 1000
    torch.testing.assert_close(train.history(ids[:1]), v[:1])
    assert v.shape == (2, 4, 2000)
    fm = FM(train.edges).to(dev)
    assert sum(p.numel() for p in fm.parameters()) == 189686
    ref = fm.head.eval().requires_grad_(False)
    head = FM(train.edges).to(dev).head
    head.load_state_dict(ref.state_dict())
    c = fm.encoder(v).detach()
    a = train.anchor[ids]
    rng = lambda: torch.Generator(device=dev).manual_seed(3)
    z, states, _, _ = sample(ref, ref, c, a, 4, rng(), cfg, train=True)
    cfg.strength = 0
    zz, _, kl, _ = sample(ref, head, c, a, 4, rng(), cfg, Predictor().to(dev), diagnose=True)
    torch.testing.assert_close(zz, z)
    assert kl.abs().max().item() < 1e-6
    s = schedule(cfg.sde_steps)
    r = train.reward(train.decode(z, a[:, None]), train.y[ids, None], cfg)
    loss, ratio = policy(ref, head, c, states, r, s, 1.0)
    assert abs(ratio.item()) < 1e-3
    loss.backward()
    assert 0 < torch.nn.utils.clip_grad_norm_(head.parameters(), 2, error_if_nonfinite=True)
    head.zero_grad()
    terminal = z.detach().requires_grad_()
    (grad,) = torch.autograd.grad(
        -train.reward(train.decode(terminal, a[:, None]), train.y[ids, None], cfg).sum(), terminal
    )
    loss = adjoint(ref, head, c, states, grad, s)
    loss.backward()
    assert 0 < torch.nn.utils.clip_grad_norm_(head.parameters(), 2, error_if_nonfinite=True)
    assert all(p.grad is None for p in ref.parameters())
    y = torch.zeros(1, 4, 100)
    y[0, :, 37] = torch.tensor([-90, -75, -20, -10])
    _, m, t = peak(y)
    assert m.item() == 75 and abs(t.item() - 0.74) < 1e-6
    x = torch.tensor([[0.0, 1.0, 3.0]])
    torch.testing.assert_close(crps(x, torch.tensor([1.0])), torch.tensor([0.0]))
    torch.testing.assert_close(energy(x[..., None], torch.tensor([[1.0]])), torch.tensor([0.0]))
    for parity in (0, 1):
        q = torch.zeros(1, 2, 100)
        q[0, 0, 25:50] = 1
        q[0, 1, :25] = 1
        assert onset_prob(q, torch.tensor([False]), 0.5, parity).item() == 0.5
    rows = [dict(seed=17, trial="a", angle=60, arm="sde", origin_q=8, event_q=10, p_timely=0.5)]
    assert decisions(rows, 0.5)[0]["outcome"] == "timely"
    assert decisions(rows, 0.6)[0]["outcome"] == "miss"
    print(
        "PASS: data / causality / transforms / sampler / AM / RL / guidance / metrics / alarms", dev
    )


if __name__ == "__main__":
    test()
