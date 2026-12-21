"""Four-sensor adaptation of RoofWaveformEncoder and WaveFlow."""

import math
import torch
from torch import nn
import torch.nn.functional as F

PATCH, PATCHES, GROUPS, WIDTH = 10, 100, 4, 48
LAGS = (0, 1, 2, 4, 8)
TAPS = range(4)


class RoofWaveformEncoder(nn.Module):
    """Match short signed waveforms between tap pairs, with optional earlier source patches."""

    def __init__(self, edges, lags, *, input_components=1):
        super().__init__()
        width, channels = 12, 4
        self.width, self.channels = width, channels
        self.patch = nn.Linear(PATCH * input_components, width)
        self.local = nn.Conv1d(width, width, 3)
        self.query_key = nn.Linear(width, channels * 2)
        self.source_value = nn.Linear(width, width, bias=False)
        self.edge = nn.Sequential(nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, width + 1))
        self.lag_bias = nn.Parameter(torch.zeros(len(LAGS)))
        self.context = nn.Sequential(
            nn.Linear(GROUPS * (len(TAPS) + 1) * width * 2, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
        )
        source_patch = torch.arange(PATCHES)[None, :] - torch.tensor(lags)[:, None]
        self.register_buffer("patch_index", source_patch.clamp_min(0))
        self.register_buffer("patch_valid", (source_patch >= 0)[..., None])
        keep = torch.ones(len(lags), len(edges), len(edges), dtype=torch.bool)
        keep[1:] &= ~torch.eye(len(edges), dtype=torch.bool)
        self.register_buffer("keep", keep)
        self.register_buffer("geometry", edges)

    def blocks(self, x):
        # B x tap x lag x time x channel -> B x block x lag x tap x (time*channel)
        b, sensors, lags, _, channels = x.shape
        return x.reshape(b, sensors, lags, GROUPS, PATCHES // GROUPS, channels).permute(
            0, 3, 2, 1, 4, 5
        )

    def forward(self, signal):
        b, sensors, _ = signal.shape
        x = self.patch(signal.reshape(b * sensors, PATCHES, self.patch.in_features))
        local = self.local(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        tokens = F.silu(x + local).reshape(b, sensors, PATCHES, self.width)
        queries, keys = self.query_key(tokens).chunk(2, dim=-1)
        queries = F.normalize(self.blocks(queries[:, :, None]).flatten(-2), dim=-1, eps=1e-6)
        shifted = keys[:, :, self.patch_index] * self.patch_valid
        keys = F.normalize(self.blocks(shifted).flatten(-2), dim=-1, eps=1e-6)
        logits = 4 * (queries @ keys.transpose(-2, -1))
        encoded_edge = self.edge(self.geometry)
        logits = logits + encoded_edge[..., 0] + self.lag_bias[: self.keep.shape[0], None, None]
        logits = logits.masked_fill(~self.keep, -torch.inf).transpose(2, 3)
        weights = logits.flatten(-2).softmax(dim=-1).reshape_as(logits).transpose(2, 3)

        values = self.source_value(tokens)[:, :, self.patch_index] * self.patch_valid
        values = self.blocks(values).mean(dim=-2)
        pooled = (weights @ values).sum(dim=2)
        pooled = pooled + (weights.sum(dim=2)[..., None] * encoded_edge[..., 1:]).sum(dim=-2)
        own = self.blocks(tokens[:, :, None]).mean(dim=-2).squeeze(2)
        x = torch.cat((own, pooled), dim=-1)
        selected = torch.cat((x[:, :, : len(TAPS)], x.mean(dim=2, keepdim=True)), dim=2)
        return self.context(selected.flatten(1))


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(48, 160)
        self.state = nn.Linear(400, 160)
        self.time = nn.Linear(3, 160, bias=False)
        self.field = nn.Sequential(
            nn.LayerNorm(160), nn.SiLU(), nn.Linear(160, 160), nn.SiLU(), nn.Linear(160, 400)
        )

    def forward(self, z, c, t):
        if not torch.is_tensor(t):
            t = z.new_full((1, 1), t)
        clock = self.time(torch.cat([t, (math.pi * t).sin(), (math.pi * t).cos()], -1))
        return self.field(self.state(z) + self.condition(c) + clock)


class FM(nn.Module):
    def __init__(self, edges):
        super().__init__()
        self.encoder = RoofWaveformEncoder(edges.cpu(), LAGS, input_components=2)
        self.head = Velocity()


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(453, 160), nn.SiLU(), nn.Linear(160, 160), nn.SiLU(), nn.Linear(160, 1)
        )

    def forward(self, x, c, a, t):
        shape = x.shape[:-1]
        if not torch.is_tensor(t):
            t = x.new_full((*shape, 1), t)
        return self.net(
            torch.cat((x, c.expand(*shape, 48), a.squeeze(-1).expand(*shape, 4) / 100, t), -1)
        )


def schedule(n):
    # Integrating factor t for the memoryless SDE, exact integrated noise.
    result = []
    for k in range(n):
        t, u = k / n, (k + 1) / n
        d = u * u - t * t
        result.append((t, t / u, d / u, math.sqrt(d - 2 * (u**3 - t**3) / 3) / u))
    return result


@torch.no_grad()
def sample(ref, head, c, a, n, rng, cfg, guide=None, train=False, diagnose=False):
    c = c[:, None]
    a = a[:, None]
    x = torch.randn(len(c), n, 400, device=c.device, generator=rng)
    states = []
    kl = x.new_zeros(len(c), n)
    diag = {}
    for k, (t, carry, rate, sd) in enumerate(schedule(cfg.sde_steps)):
        if train:
            states.append(x)
        v = (head if k else ref)(x, c, t)
        if k and guide is not None:
            with torch.enable_grad():
                z = x.detach().requires_grad_(True)
                logits = guide(z, c, a, t)
                (grad,) = torch.autograd.grad(F.logsigmoid(logits).sum(), z)
            v = v + cfg.strength * ((1 - t) / t) * grad
            if k == cfg.sde_steps // 2:
                diag = dict(h=logits.detach().squeeze(-1).sigmoid(), grad=grad.norm(dim=-1))
        if diagnose and k and (guide is not None or ref is not head):
            delta = (v - ref(x, c, t)) * (rate / sd)
            kl += 0.5 * delta.square().sum(-1)
        x = carry * x + rate * v + sd * torch.randn(x.shape, device=x.device, generator=rng)
    if train:
        states.append(x)
    return x, states, kl, diag
