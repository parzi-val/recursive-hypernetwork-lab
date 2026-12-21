import math

import torch

from models import Solver, flops, mlp


class Routed(Solver):
    def __init__(self, model, width, depth, support):
        super().__init__("recursive", width, depth, support)
        assert width in (16, 32)
        self.kind = model
        self.full = model == "dynamic"
        self.cell = mlp(
            self.cell[0].in_features, 64, self.size + (8 if self.full else 4)
        )
        self.gen = flops(self.cell)
        self.temperature = 0.25
        widths = torch.tensor([width // 4, width // 2, width])
        self.register_buffer("masks", (torch.arange(width) < widths[:, None]).float())
        self.reference = self.base + depth * (self.gen + 2 * width**2 + 2 * width)

    def unpack(self, out):
        w, b, a = out[:, : self.size + 4].split([self.d**2, self.d, 4], 1)
        return w.reshape(-1, self.d, self.d) / math.sqrt(self.d), b, a

    def gate_probabilities(self, logits, straight_through):
        soft = (logits / self.temperature).softmax(1)
        if straight_through:
            selected = torch.zeros_like(soft).scatter_(
                1, logits.argmax(1, keepdim=True), 1
            )
            return selected + (soft - soft.detach())
        return soft

    def forward(
        self,
        x,
        hard=False,
        route=None,
        *,
        hard_activation=None,
        hard_width=None,
        straight_through=False,
    ):
        hard_activation = hard if hard_activation is None else hard_activation
        hard_width = hard if hard_width is None else hard_width
        x = self.inputs(x)
        h, c = self.seed(x).tanh(), x[:, 1:]
        survival = h.new_ones(len(h))
        prev = survival * self.d
        preds, probs, actions, costs = [], [], [], []
        for t in range(self.depth):
            out = self.generate(h, c, t)
            w, b, a = self.unpack(out)
            z = torch.bmm(w, h[..., None]).squeeze(2) + b
            choices = torch.stack((z, z.tanh(), z.relu(), z.sin()), 1)
            if hard_activation:
                act = a.argmax(1) if route is None else route[:, t, 0]
                delta = choices.gather(
                    1, act[:, None, None].expand(-1, 1, self.d)
                ).squeeze(1)
            else:
                gates = self.gate_probabilities(a, straight_through)
                delta = (gates[..., None] * choices).sum(1)
            mask = torch.ones_like(h)
            q = torch.zeros_like(survival)
            if self.full:
                logits = out[:, -4:-1]
                if hard_width:
                    width = logits.argmax(1) if route is None else route[:, t, 1]
                    mask = self.masks[width]
                else:
                    mask = (
                        self.gate_probabilities(logits, straight_through) @ self.masks
                    )
                q = out[:, -1].sigmoid()
            if t == self.depth - 1:
                q = torch.ones_like(q)
            if hard_activation and (hard_width or not self.full):
                actions.append(
                    torch.stack((act, width if self.full else act * 0 + 2), 1)
                )
            # The masked state is the next controller and matrix input.
            h = mask * (h + delta / math.sqrt(self.depth))
            current = mask.sum(1)
            costs.append(survival * (self.gen + 2 * prev * current + 2 * self.d))
            prev = current
            preds.append(self.read(h).flatten())
            probs.append(q * survival)
            survival = survival * (1 - q)
        self.expected = self.base + sum(costs)
        if actions:
            self.actions = torch.stack(actions, 1)
        return torch.stack(preds, 1), torch.stack(probs, 1)

    def sliced(self, x, threshold):
        # Execute only the active rows and width pairs. The head stays dense.
        x = self.inputs(x)
        h = self.seed(x).tanh()
        ids = torch.arange(len(h), device=h.device)
        answer = h.new_empty(len(h))
        prev = ids * 0 + self.d
        for t in range(self.depth):
            out = self.generate(h, x[ids, 1:], t)
            w, b, a = self.unpack(out)
            widths = (
                self.masks.sum(1).long()[out[:, -4:-1].argmax(1)] if self.full else prev
            )
            act = a.argmax(1)
            nxt = torch.zeros_like(h)
            for i, j in torch.stack((prev, widths), 1).unique(dim=0).tolist():
                k = ((prev == i) & (widths == j)).nonzero().flatten()
                z = torch.bmm(w[k, :j, :i], h[k, :i, None]).squeeze(2) + b[k, :j]
                for code, fn in enumerate(
                    (lambda u: u, torch.tanh, torch.relu, torch.sin)
                ):
                    selected = act[k] == code
                    rows = k[selected]
                    nxt[rows, :j] = h[rows, :j] + fn(z[selected]) / math.sqrt(
                        self.depth
                    )
            pred = self.read(nxt).flatten()
            if t + 1 == self.depth:
                answer[ids] = pred
                break
            stop = out[:, -1].sigmoid() >= threshold if self.full else ids < 0
            answer[ids[stop]] = pred[stop]
            ids, h, prev = ids[~stop], nxt[~stop], widths[~stop]
            if not len(ids):
                break
        return answer
