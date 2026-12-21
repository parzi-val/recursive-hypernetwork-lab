import math

import torch
from torch import nn


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


def flops(module):
    return sum(
        2 * m.in_features * m.out_features
        for m in module.modules()
        if isinstance(m, nn.Linear)
    )


class Solver(nn.Module):
    def __init__(self, model="recursive", width=16, depth=4, support=False):
        super().__init__()
        self.kind, self.d, self.depth = model, width, depth
        self.encoder = mlp(2, 32, 32) if support else None
        c = 32 if support else 8
        self.base = 12 * flops(self.encoder) if support else 0
        d = width
        self.size = d * (d + 1)
        self.adaptive = model == "recurrent"
        if model in ("static", "compute"):
            budget = (d + c + 1 + self.size) * 64 * (depth if model == "compute" else 1)
            h = round(math.sqrt(budget / 2) - (c + 2) / 4)
            self.net = nn.Sequential(
                nn.Linear(c + 1, h),
                nn.SiLU(),
                nn.Linear(h, h),
                nn.SiLU(),
                nn.Linear(h, h),
                nn.SiLU(),
                nn.Linear(h, 1),
            )
            self.base += flops(self.net)
            return
        self.seed = nn.Linear(c + 1, d)
        self.read = nn.Linear(d, 1)
        self.base += flops(self.seed)
        if self.adaptive:
            self.cell = mlp(
                d + c + 1, round(64 * (d + c + 1 + self.size) / (2 * d + c + 2)), d + 1
            )
            self.gen = 0
            self.run = flops(self.cell) + 2 * d
        else:
            assert model in ("recursive", "context", "oneshot")
            self.cell = mlp(c + 1 + (0 if model == "context" else d), 64, self.size)
            self.gen = flops(self.cell)
            self.run = 2 * d * d

    def inputs(self, x):
        if self.encoder is None:
            return x
        c = self.encoder(x[:, 1:].reshape(-1, 12, 2)).mean(1)
        return torch.cat((x[:, :1], c), 1)

    def generate(self, h, c, t):
        if self.kind == "context":
            h = h[:, :0]
        return self.cell(torch.cat((h, c, h.new_full((len(h), 1), t / self.depth)), 1))

    def forward(self, x, trace=None, skip=False):
        x = self.inputs(x)
        if hasattr(self, "net"):
            return self.net(x), x.new_ones(len(x), 1)
        h, c = self.seed(x).tanh(), x[:, 1:]
        if self.kind == "oneshot":
            z = torch.cat((h, c), 1).unsqueeze(1).expand(-1, self.depth, -1)
            steps = torch.arange(self.depth, device=x.device) / self.depth
            bank = self.cell(torch.cat((z, steps.expand(len(x), -1)[..., None]), 2))
        preds, probs = [], []
        survival = x.new_ones(len(x))
        for t in range(self.depth):
            out = bank[:, t] if self.kind == "oneshot" else self.generate(h, c, t)
            if self.adaptive:
                delta = out[:, :-1]
                q = (
                    out[:, -1].sigmoid()
                    if t + 1 < self.depth
                    else torch.ones_like(survival)
                )
                probs.append(survival * q)
                survival = survival * (1 - q)
            else:
                w = out[:, : -self.d].reshape(-1, self.d, self.d) / math.sqrt(self.d)
                if trace is not None:
                    trace.append((h, w))
                delta = torch.bmm(w, h.unsqueeze(2)).squeeze(2) + out[:, -self.d :]
            if not skip:
                h = h + delta.tanh() / math.sqrt(self.depth)
            if self.adaptive or t + 1 == self.depth:
                preds.append(self.read(h).squeeze(1))
        return torch.stack(preds, 1), (
            torch.stack(probs, 1) if probs else survival[:, None]
        )

    def costs(self, steps):
        if hasattr(self, "net"):
            return 0, self.base, 0
        return (
            self.gen * steps,
            self.base + self.run * steps + (0 if self.adaptive else 2 * self.d),
            0 if self.adaptive else self.size * steps,
        )
