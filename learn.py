"""Training routines. No test data are passed to any optimizer."""

import copy, time, json
import torch
import torch.nn.functional as F
from models import FM, Predictor, sample, schedule

ARMS = ("sde", "am", "rl", "guide", "am_peak")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stamp(device):
    sync(device)
    return time.perf_counter()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def save(path, model):
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def load(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval().requires_grad_(False)


def optim(model, lr, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, foreach=False)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10)


def update(loss, model, opt, lr):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    opt.step()
    lr.step()
    return norm


def progress(i, n, stage, loss, norm, trace, extra=None):
    if i in (1, n) or i % 50 == 0:
        rec = dict(step=i, loss=loss.item(), grad_norm=norm.item())
        if extra is not None:
            rec.update(extra())
        trace.append(rec)
        if i in (1, n) or i % 200 == 0:
            print(f'  {stage} {i}/{n} loss={rec["loss"]:.5g}', flush=True)


def fm_train(data, base, stage, seed, cfg, out):
    start = stamp(data.device)
    torch.manual_seed(seed + (0 if base is None else 100))
    model = FM(data.edges).to(data.device)
    if base is not None:
        # Copy weights but preserve TFCA geometry.
        with torch.no_grad():
            for p, q in zip(model.parameters(), base.parameters()):
                p.copy_(q)
    n = getattr(cfg, stage + "_steps")
    opt, lr = optim(model, getattr(cfg, stage + "_lr"), n)
    trace = []
    for i in range(1, n + 1):
        ids = torch.randint(len(data), (cfg.fm_batch,), device=data.device)
        c = model.encoder(data.history(ids))
        y = data.z[ids]
        x = torch.randn_like(y)
        t = torch.rand(len(y), 1, device=y.device)
        loss = F.mse_loss(model.head(torch.lerp(x, y, t), c, t), y - x)
        norm = update(loss, model, opt, lr)
        progress(i, n, stage, loss, norm, trace)
    save(out / (stage + ".pt"), model)
    write(
        out / (stage + ".json"),
        dict(seconds=stamp(data.device) - start, trace=trace, stats=data.stats()),
    )
    return model.eval().requires_grad_(False)


@torch.no_grad()
def contexts(model, data):
    return torch.cat(
        [
            model.encoder(data.history(ids))
            for ids in torch.arange(len(data), device=data.device).split(64)
        ]
    )


def adjoint(ref, head, c, states, terminal, steps):
    # Vector-Jacobian products use only frozen reference transitions.
    # Compute all current-head predictions in one batch.
    ys = []
    times = []
    adj = terminal.detach()
    for k in range(len(steps) - 1, 0, -1):
        t, carry, rate, _ = steps[k]
        x = states[k].detach().requires_grad_(True)
        v = ref(x, c[:, None], t)
        (adj,) = torch.autograd.grad(carry * x + rate * v, x, adj)
        ys.append(v.detach() - ((1 - t) / t) * adj)
        times.append(t)
    t = terminal.new_tensor(times).view(-1, 1, 1, 1)
    pred = head(torch.stack(states[1:-1][::-1]), c[None, :, None], t)
    return ((pred - torch.stack(ys)).square() * (2 * t / (1 - t))).mean()


def policy(ref, head, c, states, reward, steps, beta):
    # Samples are detached. Difference of squared residuals in standardized
    # transition coordinates avoids subtracting two large log densities.
    x = torch.stack(states[1:-1])
    y = torch.stack(states[2:])
    t, carry, rate, sd = x.new_tensor(steps[1:]).T.reshape(4, -1, 1, 1, 1)
    ctx = c[None, :, None]
    v = head(x, ctx, t)
    v0 = ref(x, ctx, t)
    err = (y - carry * x - rate * v) / sd
    change = (rate / sd) * (v - v0)
    logp = -0.5 * err.square().sum((0, 3))
    logratio = ((err.detach() + 0.5 * change.detach()) * change.detach()).sum((0, 3))
    score = reward.detach() - beta * logratio
    n = score.size(1)
    advantage = (score - score.mean(1, keepdim=True)) * (n / (n - 1))
    return -(advantage * logp).mean(), logratio.mean()


def method(arm, ref, device):
    return Predictor().to(device) if arm == "guide" else copy.deepcopy(ref).requires_grad_(True)


def align(arm, ref, ctx, data, cfg, seed, out):
    dev = data.device
    torch.manual_seed(seed + 200)
    model = method(arm, ref, dev).train()
    steps = schedule(cfg.sde_steps)
    n = cfg.updates
    opt, lr = optim(model, getattr(cfg, arm.split("_")[0] + "_lr"), n)
    rng = torch.Generator(device=dev).manual_seed(20000 + seed)
    batches = torch.Generator(device=dev).manual_seed(30000 + seed)
    trace = []
    start = stamp(dev)
    for i in range(1, n + 1):
        ids = torch.randint(len(data), (cfg.groups,), generator=batches, device=dev)
        c, a, y = ctx[ids], data.anchor[ids], data.y[ids, None]
        x, states, _, _ = sample(
            ref, ref if arm == "guide" else model, c, a, cfg.draws, rng, cfg, train=True
        )
        if arm.startswith("am"):
            x.requires_grad_()
        reward = data.reward(data.decode(x, a[:, None]), y, cfg, arm == "am_peak")
        if arm.startswith("am"):
            (grad,) = torch.autograd.grad(-reward.sum() / cfg.beta, x)
            loss = adjoint(ref, model, c, states, grad, steps)
        elif arm == "rl":
            loss, ratio = policy(ref, model, c, states, reward, steps, cfg.beta)
        elif arm == "guide":
            # Four distinct interior times per path, one common terminal target.
            g, d = reward.shape
            k = torch.rand(g, d, len(steps) - 1, device=dev).topk(4, -1).indices
            z = torch.stack(states[1:-1], 2).gather(2, k[..., None].expand(-1, -1, -1, 400))
            logits = model(
                z, c[:, None, None], a[:, None, None], (k[..., None] + 1).float() / len(steps)
            )
            target = (reward / cfg.beta).exp()[..., None, None].expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, target)
        else:
            raise ValueError(arm)
        norm = update(loss, model, opt, lr)

        def extra():
            r = dict(reward=reward.detach().mean().item())
            if arm == "rl":
                r["log_ratio"] = ratio.item()
            return r

        progress(i, n, arm, loss, norm, trace, extra)
        if i % cfg.validate_every == 0 or i == n:
            save(out / f"{arm}_{i}.pt", model)
    write(
        out / (arm + ".json"),
        dict(seconds=stamp(dev) - start, trace=trace, paths=n * cfg.groups * cfg.draws),
    )
