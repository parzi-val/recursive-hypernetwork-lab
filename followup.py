"""Frozen follow-up batches documented in results/followup/protocol.md."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from data import FAMILIES, dataset
from models import Solver
from routing import Routed
from train import choose, latency, loss

RESULTS = Path("results")
OUTPUT = RESULTS / "followup"
ORIGINAL_SEEDS = range(5)
NEW_SEEDS = range(10, 15)
STEPS = 2000


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def checkpoint(model, seed):
    path = RESULTS / f"{model}-{seed}-2000-0.0-explicit"
    solver = (Routed if model == "dynamic" else Solver)(model, 16, 4, False)
    solver.load_state_dict(
        torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    )
    return solver.eval(), json.loads((path / "metrics.json").read_text())


def errors(squared_error, family):
    return {"all": squared_error.mean().item()} | {
        name: squared_error[family == i].mean().item()
        for i, name in enumerate(FAMILIES)
    }


def roll(model, inputs, cached=None, injection=None, live=True):
    """Replay each query's clean W and b after a controlled state change."""
    state = initial = model.seed(inputs).tanh()
    context = inputs[:, 1:]
    emitted, states = [], []
    for t in range(model.depth):
        states.append(state)
        if injection is not None and t == injection[0]:
            state = state + injection[1]
        if cached is not None and not live:
            params = cached[t]
        else:
            source = initial if model.kind == "oneshot" else state
            params = model.generate(source, context, t)
        weights = params[:, : -model.d].reshape(-1, model.d, model.d) / math.sqrt(
            model.d
        )
        delta = (
            torch.bmm(weights, state.unsqueeze(2)).squeeze(2) + params[:, -model.d :]
        )
        state = state + delta.tanh() / math.sqrt(model.depth)
        emitted.append(params)
    return model.read(state).flatten(), emitted, states


@torch.inference_mode()
def perturb(seed):
    x, y, family = dataset(seed)[-1]
    rows = []
    for kind in ("recursive", "oneshot"):
        model, historical = checkpoint(kind, seed)
        clean, cached, states = roll(model, x)
        torch.testing.assert_close(clean, model(x)[0][:, 0], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(clean, roll(model, x, cached, live=False)[0])
        clean_mse = errors((clean - y).square(), family)
        assert abs(clean_mse["all"] - historical["mse"]) < 1e-5
        rng = torch.Generator().manual_seed(76013 + seed)
        for step in (1, 2):
            state = states[step]
            direction = (
                torch.randint(0, 2, state.shape, generator=rng).to(state) * 2 - 1
            )
            rms = state.square().mean(1, keepdim=True).sqrt()
            for scale in (0.05, 0.15):
                for sign in (-1, 1):
                    injection = (step, sign * scale * rms * direction)
                    live = roll(model, x, cached, injection, live=True)[0]
                    replay = roll(model, x, cached, injection, live=False)[0]
                    if kind == "oneshot":
                        torch.testing.assert_close(live, replay)
                    rows.append(
                        {
                            "seed": seed,
                            "model": kind,
                            "step": step + 1,
                            "scale": scale,
                            "sign": sign,
                            "clean_mse": clean_mse,
                            "live_drift": errors((live - clean).square(), family),
                            "replay_drift": errors((replay - clean).square(), family),
                            "live_mse": errors((live - y).square(), family),
                            "replay_mse": errors((replay - y).square(), family),
                        }
                    )
    return rows


def permute_functions(family, seed):
    function_family = family.reshape(-1, 8)
    assert (function_family == function_family[:, :1]).all()
    rng = torch.Generator().manual_seed(seed)
    donor = torch.arange(len(function_family))
    for fam in range(len(FAMILIES)):
        blocks = (function_family[:, 0] == fam).nonzero().flatten()
        cycle = blocks[torch.randperm(len(blocks), generator=rng)]
        donor[cycle] = cycle.roll(1)
    return (donor[:, None] * 8 + torch.arange(8)).flatten()


@torch.inference_mode()
def decompose(seed):
    model, historical = checkpoint("dynamic", seed)
    x, y, family = dataset(seed)[-1]
    record = {"seed": seed, "threshold": historical["threshold"]}
    for hard_activation in (False, True):
        for hard_width in (False, True):
            pred, p = model(x, hard_activation=hard_activation, hard_width=hard_width)
            name = f"activation_{'hard' if hard_activation else 'soft'}_width_{'hard' if hard_width else 'soft'}"
            record[name] = errors((pred[:, -1] - y).square(), family)
            if not hard_activation and not hard_width:
                record["soft_expected"] = errors(loss(pred, p, y), family)
                assert abs(record["soft_expected"]["all"] - historical["soft"]) < 1e-5
    pred, p = model(x, hard=True)
    action = model.actions
    hard, depth = choose(pred, p, historical["threshold"])
    record["hard_selected"] = errors((hard - y).square(), family)
    assert abs(record["hard_selected"]["all"] - historical["mse"]) < 1e-5
    record["within_family_shuffle"] = []
    for shuffle_seed in (9201, 9202, 9203):
        donor = permute_functions(family, shuffle_seed)
        assert torch.equal(family, family[donor])
        assert donor.unique().numel() == x.shape[0]
        routed, _ = model(x, hard=True, route=action[donor])
        fixed_prediction = routed.gather(1, depth[donor, None] - 1).flatten()
        record["within_family_shuffle"].append(
            errors((fixed_prediction - y).square(), family)
        )
    return record


class QuerySeed(nn.Linear):
    def __init__(self, width, periodic):
        super().__init__(15, width)
        self.periodic = periodic
        self.register_buffer("frequencies", torch.tensor([1.0, 4.0, 7.0]))

    def forward(self, inputs):
        phase = inputs[:, :1] * self.frequencies if self.periodic else None
        features = (
            torch.cat((phase.sin(), phase.cos()), 1)
            if phase is not None
            else inputs.new_zeros(len(inputs), 6)
        )
        return super().forward(torch.cat((inputs, features), 1))


def fit(seed, condition, task, splits):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 20000)
    (x, y, _), (vx, vy, _), (tx, ty, tf) = splits
    model_name, variant = condition
    hard_train = variant == "straight_through"
    if task == "periodic":
        model = Solver(model_name, 16, 4, False)
        model.seed = QuerySeed(16, periodic=variant == "fourier")
        model.base += 2 * 6 * model.d
    else:
        model = Routed("dynamic", 16, 4, False)

    run = OUTPUT / task / f"{seed}-{model_name}-{variant}"
    run.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = float("inf")
    curve = []
    start = perf_counter()
    for step in range(1, STEPS + 1):
        batch = torch.randint(len(x), (128,), generator=rng)
        if task == "hardtrain":
            model.temperature = 1.5 * (1 / 6) ** (step / STEPS)
            pred, _ = model(x[batch], straight_through=hard_train)
        else:
            pred, _ = model(x[batch])
        mse = (pred[:, -1] - y[batch]).square().mean()
        opt.zero_grad(set_to_none=True)
        mse.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                vp = model(vx, hard=True)[0] if task == "hardtrain" else model(vx)[0]
                score = (vp[:, -1] - vy).square().mean().item()
            assert math.isfinite(score) and math.isfinite(mse.item())
            curve.append(
                {"step": step, "train_mse": mse.item(), "validation_mse": score}
            )
            if score < best:
                best, best_step = score, step
                torch.save(model.state_dict(), run / "best.pt")

    elapsed = perf_counter() - start
    model.load_state_dict(
        torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    with torch.inference_mode():
        if task == "periodic":
            predicted = model(tx)[0][:, 0]
            result = {"matrix_flops": sum(model.costs(4)[:2])}
        else:
            model.temperature = 0.25
            predicted = model(tx, hard=True)[0][:, -1]
            activation, width = model.actions.unbind(dim=2)
            # Validate sliced execution at forced full depth.
            torch.testing.assert_close(
                model.sliced(tx, 1.0), predicted, atol=1e-4, rtol=1e-4
            )
            soft = model(tx)[0][:, -1]
            channel_counts = model.masks.sum(1)[width]
            prev = torch.cat(
                (
                    torch.full_like(channel_counts[:, :1], model.d),
                    channel_counts[:, :-1],
                ),
                1,
            )
            result = {
                "soft_mse": errors((soft - ty).square(), tf),
                "matrix_flops": (
                    model.base
                    + (model.gen + 2 * prev * channel_counts + 2 * model.d)
                    .sum(1)
                    .mean()
                    .item()
                ),
                "width_counts": width.flatten().bincount(minlength=3).tolist(),
                "activation_counts": activation.flatten()
                .bincount(minlength=4)
                .tolist(),
            }
        result |= {
            "seed": seed,
            "model": model_name,
            "variant": variant,
            "test_mse": errors((predicted - ty).square(), tf),
            "learned_parameters": sum(p.numel() for p in model.parameters()),
            "best_step": best_step,
            "seconds": elapsed,
            "curve": curve,
        }
    save(run / "metrics.json", result)
    print(task, seed, model_name, variant, result["test_mse"]["all"], flush=True)
    return result


def fit_seed(task, seed):
    configure()
    splits = dataset(seed)
    if task == "periodic":
        arms = [
            (model, encoding)
            for model in ("recursive", "oneshot")
            for encoding in ("raw", "fourier")
        ]
    else:
        arms = [("dynamic", "soft"), ("dynamic", "straight_through")]
    if seed % 2:
        arms.reverse()
    return [fit(seed, arm, task, splits) for arm in arms]


@torch.inference_mode()
def benchmark(task, rows):
    # All training workers have exited before the serial timing.
    for row in rows:
        model_name, variant = row["model"], row["variant"]
        root = OUTPUT / task / f"{row['seed']}-{model_name}-{variant}"
        if task == "periodic":
            model = Solver(model_name, 16, 4, False)
            model.seed = QuerySeed(16, periodic=variant == "fourier")

            def predict(z, model=model):
                return model(z)[0][:, 0]
        else:
            model = Routed("dynamic", 16, 4, False)

            def predict(z, model=model):
                return model.sliced(z, 1.0)

        model.load_state_dict(
            torch.load(root / "best.pt", weights_only=True, map_location="cpu")
        )
        model.eval()
        x, y, _ = dataset(row["seed"])[-1]
        assert (
            abs((predict(x) - y).square().mean().item() - row["test_mse"]["all"]) < 1e-5
        )
        for batch in (1, 128):
            row[f"latency_us_{batch}"] = latency(predict, x[:batch])
        save(root / "metrics.json", row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "trial", choices=("perturb", "periodic", "decompose", "hardtrain")
    )
    trial = parser.parse_args().trial
    configure()
    if trial == "perturb":
        rows = [row for seed in ORIGINAL_SEEDS for row in perturb(seed)]
    elif trial == "decompose":
        rows = [decompose(seed) for seed in ORIGINAL_SEEDS]
    else:
        seeds = NEW_SEEDS if trial == "periodic" else ORIGINAL_SEEDS
        with ProcessPoolExecutor(max_workers=5) as pool:
            rows = [
                row
                for seed_rows in pool.map(fit_seed, [trial] * 5, seeds)
                for row in seed_rows
            ]
        benchmark(trial, rows)
    save(OUTPUT / f"{trial}.json", rows)


if __name__ == "__main__":
    main()
