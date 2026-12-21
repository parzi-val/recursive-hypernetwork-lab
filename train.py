import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch

from assess import routing_metrics
from data import FAMILIES, dataset
from diagnostics import probe
from models import Solver
from routing import Routed


def loss(pred, p, y):
    return ((pred - y[:, None]).square() * p).sum(1)


def choose(pred, p, threshold):
    survival = 1 - p.cumsum(1) + p
    stop = p >= threshold * survival
    stop[:, -1] = True
    idx = stop.float().argmax(1)
    return pred.gather(1, idx[:, None]).flatten(), idx + 1


def latency(fn, x):
    def sync():
        if x.is_cuda:
            torch.cuda.synchronize()
        elif x.is_mps:
            torch.mps.synchronize()

    for _ in range(10):
        fn(x)
    sync()
    times = []
    for _ in range(40):
        start = perf_counter()
        fn(x)
        sync()
        times.append((perf_counter() - start) * 1e6)
    return sorted(times)[20]


@torch.no_grad()
def evaluate(model, val, test, path):
    x, y, f = test
    vp, vq = model(val[0])
    threshold = min(
        (0.25, 0.5, 0.75, 0.9),
        key=lambda t: (choose(vp, vq, t)[0] - val[1]).square().mean().item(),
    )
    pred, p = model(x)
    hard, steps = choose(pred, p, threshold)
    if not model.adaptive:
        steps[:] = model.depth if not hasattr(model, "net") else 0
    err = (hard - y).square()
    gen, run, count = model.costs(steps.float().mean().item())
    stats = {
        "mse": err.mean().item(),
        "soft": loss(pred, p, y).mean().item(),
        "constant": y.square().mean().item(),
        "threshold": threshold if model.adaptive else None,
        "depth": steps.float().mean().item(),
        "generator": gen,
        "execution": run,
        "cost": gen + run,
        "generated": count,
        "learned": sum(a.numel() for a in model.parameters()),
        "families": {
            name: err[f == i].mean().item() for i, name in enumerate(FAMILIES)
        },
    }
    if not hasattr(model, "net"):
        stats["skip_mse"] = (model(x, skip=True)[0][:, -1] - y).square().mean().item()
    torch.save(
        {"family": f.cpu(), "depth": steps.cpu(), "p": p.cpu(), "error": err.cpu()},
        path / "trace.pt",
    )
    return stats


def train(args, splits):
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 20000)
    path = (
        Path(args.output_dir)
        / f"{args.model}-{args.seed}-{args.steps}-{args.penalty}-{'support' if args.support else 'explicit'}"
    )
    if (args.width, args.depth) != (16, 4):
        path = path.with_name(f"{path.name}-{args.width}x{args.depth}")
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(vars(args), indent=2))
    (x, y, _), val, test = splits
    routed = args.model in ("dynamic", "activation")
    model = (Routed if routed else Solver)(
        args.model, args.width, args.depth, args.support
    ).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    start = perf_counter()
    best = float("inf")
    with open(path / "curve.csv", "w") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train", "validation", "cost"])
        for step in range(1, args.steps + 1):
            idx = torch.randint(len(x), (128,), generator=rng).to(x.device)
            if routed:
                model.temperature = 1.5 * (1 / 6) ** (step / args.steps)
            pred, p = model(x[idx])
            task = loss(pred, p, y[idx]).mean()
            cost = (
                model.expected.mean() / model.reference
                if routed
                else task.new_zeros(())
            )
            opt.zero_grad(set_to_none=True)
            (task + args.penalty * cost).backward()
            opt.step()
            if step % 100 == 0 or step == args.steps:
                with torch.no_grad():
                    if routed:
                        temperature = model.temperature
                        model.temperature = 0.25
                    score = loss(*model(val[0]), val[1]).mean().item()
                    if routed:
                        score += (
                            args.penalty
                            * model.expected.mean().item()
                            / model.reference
                        )
                        model.temperature = temperature
                if not torch.isfinite(torch.tensor([score, task.item()])).all():
                    raise FloatingPointError((step, score))
                writer.writerow([step, task.item(), score, cost.item()])
                file.flush()
                if score < best:
                    best, epoch = score, step
                    torch.save(model.state_dict(), path / "best.pt")
    elapsed = perf_counter() - start
    model.load_state_dict(
        torch.load(path / "best.pt", map_location=args.device, weights_only=True)
    )
    model.eval()
    stats = (
        routing_metrics(model, val, test, path, choose, loss, args.penalty)
        if routed
        else evaluate(model, val, test, path)
    )
    if args.model == "recursive":
        stats["probe"] = probe(model, x[:128], y[:128])
    with torch.inference_mode():
        for n in (1, 128):
            stats[f"us{n}"] = latency(
                (lambda z: model.sliced(z, stats["threshold"])) if routed else model,
                test[0][:n],
            )
    stats.update(seconds=elapsed, best_step=epoch, validation=best)
    (path / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(path, stats["mse"], stats["constant"], elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key, default in {
        "model": "recursive",
        "seed": 0,
        "steps": 2000,
        "width": 16,
        "depth": 4,
        "device": "cpu",
        "output_dir": "results",
    }.items():
        parser.add_argument(
            "--" + key.replace("_", "-"), type=type(default), default=default
        )
    parser.add_argument("--lambda", dest="penalty", type=float, default=0.0)
    parser.add_argument("--support", action="store_true")
    args = parser.parse_args()
    if args.penalty and args.model != "dynamic":
        parser.error("Cost penalties require --model dynamic")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    splits = [
        tuple(t.to(args.device) for t in s) for s in dataset(args.seed, args.support)
    ]
    for kind in args.model.split(","):
        args.model = kind
        train(args, splits)
