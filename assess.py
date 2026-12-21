import torch

from data import FAMILIES


@torch.no_grad()
def routing_metrics(m, val, test, path, choose, loss, penalty):
    x, y, f = test
    vp, vq = m(val[0], hard=True)
    fixed = m.actions.mode(0).values

    def objective(t):
        pred, depth = choose(vp, vq, t)
        return ((pred - val[1]).square() + penalty * depth / m.depth).mean().item()

    threshold = min((0.25, 0.5, 0.75, 0.9), key=objective)
    fixed_depth = choose(vp, vq, threshold)[1].mode().values
    soft = loss(*m(x), y).mean().item()
    expected = m.expected.mean().item()
    pred, p = m(x, hard=True)
    actions = m.actions
    answer, steps = choose(pred, p, threshold)
    sliced = m.sliced(x, threshold)
    torch.testing.assert_close(sliced, answer, atol=1e-4, rtol=1e-4)
    err = (answer - y).square()
    live = torch.arange(m.depth, device=x.device)[None, :] < steps[:, None]
    widths = m.masks.sum(1)[actions[:, :, 1]]
    prev = widths.roll(1, 1)
    prev[:, 0] = m.d
    run = m.base + ((2 * prev * widths + 2 * m.d) * live).sum(1).mean().item()
    depth = steps.float().mean().item()
    gen = m.gen * depth

    def intervention(route, d):
        output, _ = m(x, hard=True, route=route)
        return (output.gather(1, d[:, None] - 1).flatten() - y).square().mean().item()

    shuffle = torch.randperm(len(y), generator=torch.Generator().manual_seed(99)).to(
        y.device
    )
    dist = {}
    for i, name in enumerate(FAMILIES):
        mask = live & (f == i)[:, None]
        dist[name] = {
            "activation": actions[:, :, 0][mask].bincount(minlength=4).tolist(),
            "width": actions[:, :, 1][mask].bincount(minlength=3).tolist(),
            "depth": steps[f == i].bincount(minlength=m.depth + 1)[1:].tolist(),
        }
    torch.save(
        {
            "family": f.cpu(),
            "depth": steps.cpu(),
            "p": p.cpu(),
            "error": err.cpu(),
            "actions": actions.cpu(),
            "live": live.cpu(),
        },
        path / "trace.pt",
    )
    return {
        "mse": err.mean().item(),
        "soft": soft,
        "expected": expected,
        "constant": y.square().mean().item(),
        "threshold": threshold,
        "depth": depth,
        "generator": gen,
        "execution": run,
        "cost": gen + run,
        "generated": m.size * depth,
        "learned": sum(a.numel() for a in m.parameters()),
        "distribution": dist,
        "families": {
            name: err[f == i].mean().item() for i, name in enumerate(FAMILIES)
        },
        "shuffled": intervention(actions[shuffle], steps[shuffle]),
        "fixed": intervention(fixed.expand_as(actions), fixed_depth.expand_as(steps)),
        "sliced_error": (answer - sliced).abs().max().item(),
    }
