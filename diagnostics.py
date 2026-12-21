import itertools

import torch


def probe(model, x, y):
    trace = []
    pred, _ = model(x, trace)
    weights = [w for h, w in trace]
    params = [model.seed.weight, model.cell[0].weight, model.cell[-1].weight]
    grads = torch.autograd.grad(
        (pred[:, 0] - y).square().mean(), weights + params, retain_graph=True
    )
    links = [
        torch.autograd.grad(b.square().sum(), a, retain_graph=True)[0]
        for a, b in itertools.pairwise(weights)
    ]
    h = trace[0][0]
    c = model.inputs(x)[:, 1:]
    shift = (model.generate(h + 0.1, c, 0) - model.generate(h, c, 0))[:, : -model.d]
    stats = {
        "gradient": [g.norm().item() for g in grads],
        "successor": [g.norm().item() for g in links],
        "shift": [shift.norm().item()],
        "inputs": [(w[0] - w[1]).norm().item() for w in weights],
        "steps": [(a - b).norm().item() for a, b in itertools.pairwise(weights)],
    }
    for values in stats.values():
        v = torch.tensor(values)
        assert torch.isfinite(v).all() and (v > 0).all(), stats
    return stats
