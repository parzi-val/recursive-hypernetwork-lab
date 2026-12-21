"""Train and replay the frozen scalar controls in results/track1/protocol.md."""

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from data import dataset
from followup import (
    NEW_SEEDS,
    ORIGINAL_SEEDS,
    STEPS,
    QuerySeed,
    configure,
    errors,
    save,
)
from models import Solver
from routing import Routed
from train import latency

OUTPUT = Path("results/track1")
FOLLOWUP = Path("results/followup")
SUPPORT_KINDS = ("recursive", "oneshot", "recurrent")


class SupportQuerySeed(nn.Linear):
    def __init__(self, periodic):
        super().__init__(39, 16)
        self.periodic = periodic
        self.register_buffer("frequencies", torch.tensor([1.0, 4.0, 7.0]))

    def forward(self, inputs):
        if self.periodic:
            phase = inputs[:, :1] * self.frequencies
            features = torch.cat((phase.sin(), phase.cos()), dim=1)
        else:
            features = inputs.new_zeros(len(inputs), 6)
        return super().forward(torch.cat((inputs, features), dim=1))


def build(track, model, encoding):
    if track == "routes":
        return Routed("dynamic", 16, 4, False)
    support = track == "support"
    periodic = encoding == "fourier"
    solver = Solver(model, 16, 4, support)
    solver.seed = SupportQuerySeed(periodic) if support else QuerySeed(16, periodic)
    solver.base += 2 * 6 * solver.d
    return solver


def restore(model, path):
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def path_for(track, seed, name, encoding):
    return OUTPUT / track / f"{seed}-{name}-{encoding}"


def matrix_flops(model, route):
    if route is None:
        return sum(model.costs(4)[:2])
    widths = model.masks.sum(dim=1)[route[..., 1]]
    previous = torch.cat(
        (torch.full_like(widths[:, :1], model.d), widths[:, :-1]), dim=1
    )
    per_step = model.gen + 2 * previous * widths + 2 * model.d
    return model.base + per_step.sum(dim=1)


def preschedule(model, train_route):
    values, frequencies = train_route.unique(dim=0, return_counts=True)
    target = matrix_flops(model, train_route).mean().item()
    distance = (matrix_flops(model, values) - target).abs().tolist()
    # Torch sorts unique rows lexicographically.
    best = min(
        range(len(values)), key=lambda i: (distance[i], -frequencies[i].item(), i)
    )
    return values[best]


@torch.no_grad()
def route_plan(seed, splits):
    donor_path = FOLLOWUP / "hardtrain" / f"{seed}-dynamic-straight_through" / "best.pt"
    donor = restore(Routed("dynamic", 16, 4, False), donor_path)
    x, _, family = splits[0]
    # Extract a reference once from training examples. No held-out donor labels or routes.
    batches = []
    for block in x.split(2048):
        donor(block, hard=True)
        batches.append(donor.actions)
    train_route = torch.cat(batches)
    fixed = preschedule(donor, train_route)
    schedules = {"fixed": [], "family_bank": []}
    for split, (_, _, families) in enumerate(splits):
        schedules["fixed"].append(fixed.expand(len(families), -1, -1))
        assigned = torch.empty(len(families), donor.depth, 2, dtype=torch.long)
        rng = torch.Generator().manual_seed(800001 + seed + 100 * split)
        for fam in range(4):
            recipients = (families == fam).nonzero().flatten()
            donors = (family == fam).nonzero().flatten()
            donor_index = donors[
                torch.randperm(len(donors), generator=rng)[: len(recipients)]
            ]
            assert len(donor_index) == len(recipients)
            assert torch.all(family[donor_index] == families[recipients])
            if split == 0:
                torch.testing.assert_close(donors, donor_index.sort().values)
            assigned[recipients] = train_route[donor_index]
        schedules["family_bank"].append(assigned)
    return schedules, {
        "fixed_schedule": fixed.tolist(),
        "train_donor_flops": matrix_flops(donor, train_route).mean().item(),
        "donor_sha256": hashlib.sha256(donor_path.read_bytes()).hexdigest(),
    }


def predict(model, x, route=None):
    if route is None:
        return model(x)[0][:, -1]
    return model(x, hard=True, route=route)[0][:, -1]


@torch.inference_mode()
def sliced_fixed(model, x, route, schedule=None):
    """Use each prescribed activation and each active matrix slice."""
    h, context = model.seed(x).tanh(), x[:, 1:]
    previous = torch.full((len(x),), model.d, dtype=torch.long)
    funcs = (lambda z: z, torch.tanh, torch.relu, torch.sin)
    scale = math.sqrt(model.depth)
    width_codes = {0: model.d // 4, 1: model.d // 2, 2: model.d}
    for step in range(model.depth):
        params = model.generate(h, context, step)
        w, b, _ = model.unpack(params)
        if schedule is not None:
            activation, code = schedule[step]
            old_width = model.d if step == 0 else width_codes[schedule[step - 1][1]]
            width = width_codes[code]
            z = torch.bmm(w[:, :width, :old_width], h[:, :old_width, None]).squeeze(2)
            live = h[:, :width] + funcs[activation](z + b[:, :width]) / scale
            h = torch.nn.functional.pad(live, (0, model.d - width))
            continue
        activation = route[:, step, 0]
        widths = model.masks.sum(dim=1).long()[route[:, step, 1]]
        current = torch.zeros_like(h)
        for old_width, width in (
            torch.stack((previous, widths), dim=1).unique(dim=0).tolist()
        ):
            rows = ((previous == old_width) & (widths == width)).nonzero().flatten()
            z = torch.bmm(
                w[rows, :width, :old_width], h[rows, :old_width, None]
            ).squeeze(2)
            z = z + b[rows, :width]
            for code, activate in enumerate(funcs):
                select = activation[rows] == code
                active = rows[select]
                current[active, :width] = (
                    h[active, :width] + activate(z[select]) / scale
                )
        h, previous = current, widths
    return model.read(h).flatten()


def train(seed, track, model_name, encoding, splits, routes, donor):
    path = path_for(track, seed, model_name, encoding)
    final = path / "metrics.json"
    if final.exists():
        raise FileExistsError(
            f"Track 1 run exists at {path}. Move it before retraining."
        )
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed + 20000)
    model = build(track, model_name, encoding)
    (tx, ty, _), (vx, vy, _), (ex, ey, ef) = splits
    train_route, val_route, test_route = routes
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = float("inf")
    curve = []
    path.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    for step in range(1, STEPS + 1):
        rows = torch.randint(len(tx), (128,), generator=batches)
        route = train_route[rows] if train_route is not None else None
        mse = (predict(model, tx[rows], route) - ty[rows]).square().mean()
        opt.zero_grad(set_to_none=True)
        mse.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                score = (predict(model, vx, val_route) - vy).square().mean().item()
            if not math.isfinite(score) or not math.isfinite(mse.item()):
                raise FloatingPointError(f"Nonfinite loss for {path} at step {step}")
            curve.append(
                {"step": step, "batch_mse": mse.item(), "validation_mse": score}
            )
            if score < best:
                best = score
                best_step = step
                temp = path / "best.tmp"
                torch.save(model.state_dict(), temp)
                temp.replace(path / "best.pt")

    seconds = perf_counter() - start
    restore(model, path / "best.pt")
    with torch.no_grad():
        predicted = predict(model, ex, test_route)
        count = sum(p.numel() for p in model.parameters())
        inactive = 0
        if track == "routes":
            torch.testing.assert_close(model.actions, test_route)
            torch.testing.assert_close(
                sliced_fixed(
                    model,
                    ex,
                    test_route,
                    donor["fixed_schedule"] if model_name == "fixed" else None,
                ),
                predicted,
                atol=1e-4,
                rtol=1e-4,
            )
            inactive = 8 * (model.cell[-1].in_features + 1)
        if model_name == "recurrent":
            inactive = model.cell[-1].in_features + 1
        cost = matrix_flops(model, test_route)
        stats = {
            "track": track,
            "seed": seed,
            "model": model_name,
            "encoding": encoding,
            "best_step": best_step,
            "validation_mse": best,
            "test_mse": errors((predicted - ey).square(), ef),
            "parameters_stored": count,
            "parameters_terminal_loss_can_reach": count - inactive,
            "matrix_flops_per_query": float(torch.as_tensor(cost).float().mean()),
            "seconds": seconds,
            "curve": curve,
        }
        if test_route is not None:
            stats |= {
                "width_counts": test_route[..., 1]
                .flatten()
                .bincount(minlength=3)
                .tolist(),
                "activation_counts": test_route[..., 0]
                .flatten()
                .bincount(minlength=4)
                .tolist(),
                "schedule_reference": donor,
            }
    save(final, stats)
    print(track, seed, model_name, encoding, stats["test_mse"]["all"], flush=True)


def arms_for(seed):
    if seed in NEW_SEEDS:
        arms = [("explicit", "recurrent", "fourier")]
        arms.extend(
            ("support", kind, encoding)
            for kind in SUPPORT_KINDS
            for encoding in ("raw", "fourier")
        )
    else:
        arms = [("routes", name, "raw") for name in ("fixed", "family_bank")]
    return arms if seed % 2 == 0 else list(reversed(arms))


def fit_seed(seed):
    configure()
    seeds_splits = {False: dataset(seed)}
    if seed in NEW_SEEDS:
        seeds_splits[True] = dataset(seed, support=True)
        schedules, metadata = {}, None
    else:
        schedules, metadata = route_plan(seed, seeds_splits[False])
    for track, model, encoding in arms_for(seed):
        train(
            seed,
            track,
            model,
            encoding,
            seeds_splits[track == "support"],
            schedules.get(model, (None, None, None)),
            metadata,
        )


@torch.inference_mode()
def replay_row(
    model, x, y, family, saved_mse, route=None, schedule=None, dynamic=False
):
    def infer(x_batch, route_batch=None):
        if dynamic:
            return model.sliced(x_batch, 1.0)
        if route_batch is not None:
            return sliced_fixed(model, x_batch, route_batch, schedule)
        return predict(model, x_batch)

    prediction = infer(x, route)
    observed = errors((prediction - y).square(), family)
    assert all(abs(observed[k] - v) < 1e-5 for k, v in saved_mse.items())
    ms = {}
    for n in (1, 128):
        r_batch = route[:n] if route is not None else None
        ms[f"latency_us_{n}"] = latency(
            lambda inputs, r_batch=r_batch: infer(inputs, r_batch), x[:n]
        )
        ms[f"padded_latency_us_{n}"] = latency(
            lambda inputs, r_batch=r_batch: (
                model(inputs, hard=True)[0][:, -1]
                if dynamic
                else predict(model, inputs, r_batch)
            ),
            x[:n],
        )
    return ms


def read_stats(path):
    return json.loads((path / "metrics.json").read_text())


@torch.inference_mode()
def measure():
    rows = []
    for seed in (*ORIGINAL_SEEDS, *NEW_SEEDS):
        splits = dataset(seed)
        support = dataset(seed, support=True) if seed in NEW_SEEDS else None
        if seed in ORIGINAL_SEEDS:
            schedules, metadata = route_plan(seed, splits)
        else:
            schedules, metadata = {}, None
        for track, name, encoding in arms_for(seed):
            path = path_for(track, seed, name, encoding)
            saved = read_stats(path)
            model = restore(build(track, name, encoding), path / "best.pt")
            x, y, family = support[-1] if track == "support" else splits[-1]
            route = schedules[name][-1] if track == "routes" else None
            schedule = metadata["fixed_schedule"] if name == "fixed" else None
            rows.append(
                saved
                | replay_row(model, x, y, family, saved["test_mse"], route, schedule)
            )
        x, y, family = splits[-1]
        if seed in ORIGINAL_SEEDS:
            path = FOLLOWUP / "hardtrain" / f"{seed}-dynamic-straight_through"
            saved = read_stats(path)
            model = restore(Routed("dynamic", 16, 4, False), path / "best.pt")
            rows.append(
                {
                    "track": "routes",
                    "seed": seed,
                    "model": "dynamic",
                    "encoding": "raw",
                    "test_mse": saved["test_mse"],
                    "parameters_stored": saved["learned_parameters"],
                    "parameters_terminal_loss_can_reach": saved["learned_parameters"]
                    - 65,
                    "matrix_flops_per_query": saved["matrix_flops"],
                }
                | replay_row(model, x, y, family, saved["test_mse"], dynamic=True)
            )
        else:
            for name in ("recursive", "oneshot"):
                path = FOLLOWUP / "periodic" / f"{seed}-{name}-fourier"
                saved = read_stats(path)
                model = restore(build("explicit", name, "fourier"), path / "best.pt")
                rows.append(
                    {
                        "track": "explicit",
                        "seed": seed,
                        "model": name,
                        "encoding": "fourier",
                        "test_mse": saved["test_mse"],
                        "parameters_stored": saved["learned_parameters"],
                        "parameters_terminal_loss_can_reach": saved[
                            "learned_parameters"
                        ],
                        "matrix_flops_per_query": saved["matrix_flops"],
                    }
                    | replay_row(model, x, y, family, saved["test_mse"])
                )
    for row in rows:
        if row["track"] == "routes" and row["model"] != "dynamic":
            baseline = next(
                a
                for a in rows
                if a["track"] == "routes"
                and a["model"] == "dynamic"
                and a["seed"] == row["seed"]
            )
            ratio = row["matrix_flops_per_query"] / baseline["matrix_flops_per_query"]
            row["matrix_cost_ratio_to_dynamic"] = ratio
            row["matrix_cost_within_two_percent"] = abs(ratio - 1.0) <= 0.02
    save(OUTPUT / "measurements.json", rows)
    print(f"Verified {len(rows)} checkpoint replays and measured timing.", flush=True)


def verify():
    torch.manual_seed(19)
    for track, kind in (
        ("explicit", "recurrent"),
        ("support", "recurrent"),
        ("support", "oneshot"),
    ):
        raw = build(track, kind, "raw")
        fourier = build(track, kind, "fourier")
        inputs = dataset(19, support=track == "support")[0][0][:5]
        assert sum(p.numel() for p in raw.parameters()) == sum(
            p.numel() for p in fourier.parameters()
        )
        torch.testing.assert_close(raw.seed.frequencies, fourier.seed.frequencies)
        assert predict(raw, inputs).shape == predict(fourier, inputs).shape == (5,)
    routed = build("routes", "dynamic", "raw")
    x = torch.randn(12, 9)
    with torch.inference_mode():
        prescribed = torch.stack((torch.arange(4), torch.tensor([0, 2, 1, 2])), dim=1)
        global_route = prescribed.expand(len(x), -1, -1)
        route = torch.randint(0, 3, (len(x), 4, 2))
        for routes, schedule in ((global_route, prescribed.tolist()), (route, None)):
            padded = predict(routed, x, routes)
            torch.testing.assert_close(routed.actions, routes)
            torch.testing.assert_close(
                sliced_fixed(routed, x, routes, schedule), padded
            )
        scheduled, _ = route_plan(0, dataset(0))
        assert torch.equal(scheduled["fixed"][0][0], scheduled["fixed"][-1][-1])
        assert scheduled["family_bank"][-1].shape == (4096, 4, 2)
    print("Shape, cost pairing, route prescription and sliced execution guards passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "fit", "measure"))
    command = parser.parse_args().command
    configure()
    if command == "verify":
        verify()
    elif command == "fit":
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(fit_seed, (*NEW_SEEDS, *ORIGINAL_SEEDS)))
    else:
        measure()


if __name__ == "__main__":
    main()
