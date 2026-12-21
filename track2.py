"""Fixed Fourier-context comparison of dense and compressed weight generation."""

import argparse
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from data import FAMILIES, dataset
from followup import QuerySeed, configure, errors, save
from models import Solver, flops, mlp

RESULTS = Path("results/track2")
DENSE_RUNS = Path("results/followup/periodic")
SEEDS = tuple(range(10, 15))
STEPS = 2000
WIDTH = 16
DEPTH = 4
RANK = 4
BASES = 8
CASES = {
    "dense-feedback": ("dense", "recursive", 64),
    "dense-oneshot": ("dense", "oneshot", 64),
    "rank-feedback": ("rank", "recursive", 64),
    "rank-oneshot": ("rank", "oneshot", 64),
    "basis-feedback": ("basis", "recursive", 64),
    "basis-oneshot": ("basis", "oneshot", 64),
    "dense-rank-budget": ("dense", "recursive", 36),
    "dense-basis-budget": ("dense", "recursive", 17),
}
ORIGINAL = ("dense-feedback", "dense-oneshot")


class CompressedSolver(Solver):
    def __init__(self, kind, representation, hidden):
        super().__init__(kind, WIDTH, DEPTH)
        self.representation = representation
        if representation == "rank":
            self.size = 2 * WIDTH * RANK + WIDTH
            self.run = 4 * WIDTH * RANK
        elif representation == "basis":
            self.size = BASES + WIDTH
            self.run = 2 * BASES * WIDTH * (WIDTH + 1)
            self.basis = nn.Parameter(
                torch.randn(BASES, WIDTH, WIDTH) / math.sqrt(WIDTH)
            )
        else:
            raise ValueError(representation)
        self.cell = mlp(WIDTH + 9, hidden, self.size)
        self.gen = flops(self.cell)

    def apply_weights(self, emitted, state):
        if self.representation == "rank":
            left, right, bias = emitted.split((WIDTH * RANK, WIDTH * RANK, WIDTH), 1)
            inner = torch.bmm(right.reshape(-1, RANK, WIDTH), state.unsqueeze(-1))
            projected = torch.bmm(left.reshape(-1, WIDTH, RANK), inner).squeeze(-1)
            return projected * (4 / math.sqrt(RANK * WIDTH)) + bias
        mix, bias = emitted.split((BASES, WIDTH), 1)
        projected = F.linear(state, self.basis.flatten(0, 1)).reshape(-1, BASES, WIDTH)
        result = torch.bmm(mix.unsqueeze(1), projected).squeeze(1)
        return result / math.sqrt(BASES) + bias

    def forward(self, inputs):
        state = self.seed(inputs).tanh()
        context = inputs[:, 1:]
        if self.kind == "oneshot":
            seed_context = torch.cat((state, context), 1).unsqueeze(1)
            seed_context = seed_context.expand(-1, DEPTH, -1)
            step_ids = (
                torch.arange(DEPTH, device=inputs.device, dtype=inputs.dtype) / DEPTH
            )
            steps = step_ids.expand(len(inputs), -1).unsqueeze(-1)
            bank = self.cell(torch.cat((seed_context, steps), 2))
        for step in range(DEPTH):
            emitted = (
                bank[:, step]
                if self.kind == "oneshot"
                else self.generate(state, context, step)
            )
            state = state + self.apply_weights(emitted, state).tanh() / math.sqrt(DEPTH)
        return self.read(state), state.new_ones(len(state), 1)


def make_model(case):
    representation, kind, hidden = CASES[case]
    if representation == "dense":
        model = Solver(kind, WIDTH, DEPTH)
        if hidden != 64:
            model.cell = mlp(WIDTH + 9, hidden, model.size)
            model.gen = flops(model.cell)
    else:
        model = CompressedSolver(kind, representation, hidden)
    model.seed = QuerySeed(WIDTH, periodic=True)
    model.base += 2 * 6 * WIDTH
    return model


def predict(model, inputs):
    return model(inputs)[0][:, 0]


def run_path(seed, case):
    if case in ORIGINAL:
        return DENSE_RUNS / f"{seed}-{CASES[case][1]}-fourier"
    return RESULTS / "runs" / str(seed) / case


def verify():
    torch.manual_seed(415)
    for case in ("rank-feedback", "basis-feedback"):
        model = make_model(case).double()
        x = torch.randn(7, 9, dtype=torch.float64)
        state = model.seed(x).tanh()
        emitted = model.generate(state, x[:, 1:], 1)
        if case == "rank-feedback":
            left, right, bias = emitted.split((WIDTH * RANK, WIDTH * RANK, WIDTH), 1)
            dense = left.reshape(-1, WIDTH, RANK) @ right.reshape(-1, RANK, WIDTH)
            dense *= 4 / math.sqrt(RANK * WIDTH)
        else:
            mix, bias = emitted.split((BASES, WIDTH), 1)
            dense = torch.einsum("bk,kij->bij", mix, model.basis) / math.sqrt(BASES)
        actual = model.apply_weights(emitted, state)
        expected = (dense @ state.unsqueeze(2)).squeeze(2) + bias
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        targets = (
            (emitted, state, model.basis)
            if case == "basis-feedback"
            else (emitted, state)
        )
        grads = torch.autograd.grad(actual.square().mean(), targets)
        assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
        model.zero_grad()
        predict(model, x).square().mean().backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        )

    for compressed, dense in (
        ("rank-feedback", "dense-rank-budget"),
        ("basis-feedback", "dense-basis-budget"),
    ):
        compressed_flops = sum(make_model(compressed).costs(DEPTH)[:2])
        dense_flops = sum(make_model(dense).costs(DEPTH)[:2])
        assert abs(dense_flops / compressed_flops - 1) < 0.01
    print("Verified contractions, gradients and FLOP matching.", flush=True)


def fit_one(seed, case, splits):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 20000)
    model = make_model(case)
    path = run_path(seed, case)
    path.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    (x, y, _), (vx, vy, _), (tx, ty, family) = splits
    elapsed = perf_counter()
    best = float("inf")
    curve = []
    for step in range(1, STEPS + 1):
        indices = torch.randint(len(x), (128,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        error = (predict(model, x[indices]) - y[indices]).square().mean()
        error.backward()
        optimizer.step()
        if step % 100 == 0:
            with torch.no_grad():
                val = (predict(model, vx) - vy).square().mean().item()
            tr = error.item()
            if not math.isfinite(val) or not math.isfinite(tr):
                raise FloatingPointError(
                    f"nonfinite loss at update {step}, validation={val}, train={tr}"
                )
            curve.append({"step": step, "train_mse": tr, "validation_mse": val})
            if val < best:
                best, best_step = val, step
                torch.save(model.state_dict(), path / "best.pt")
            save(path / "training.json", curve)
    elapsed = perf_counter() - elapsed
    model.load_state_dict(
        torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    with torch.inference_mode():
        test_errors = errors((predict(model, tx) - ty).square(), family)
    row = {
        "seed": seed,
        "case": case,
        "best_step": best_step,
        "seconds": elapsed,
        "test_mse": test_errors,
    }
    save(path / "metrics.json", row)
    print(seed, case, f"{test_errors['all']:.6f}", f"{elapsed:.2f}s", flush=True)


def train_seed(seed):
    configure()
    splits = dataset(seed)
    cases = [case for case in CASES if case not in ORIGINAL]
    if seed % 2:
        cases.reverse()
    for case in cases:
        path = run_path(seed, case)
        if (path / "metrics.json").exists():
            continue
        try:
            fit_one(seed, case, splits)
        except (FloatingPointError, RuntimeError) as error:
            save(
                path / "failure.json",
                {"seed": seed, "case": case, "error": repr(error)},
            )
            print(seed, case, repr(error), flush=True)


@torch.inference_mode()
def peak_memory(model, x, case):
    trace = RESULTS / "memory" / f"{case}.raw.json.gz"
    trace.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        predict(model, x)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
        with_stack=True,
        record_shapes=True,
    ) as prof:
        result = predict(model, x)
    assert len(result) == len(x)
    prof.export_memory_timeline(str(trace), "cpu")
    with gzip.open(trace, "rt") as file:
        events = json.load(file)
    # PyTorch 2.15 raw timeline actions 1=preexisting, 2=create, 3=version, 4=destroy.
    assert all(event[1] in (1, 2, 3, 4) for event in events)
    running = peak = 0
    assert any(action == 2 for _, action, _, _ in events)
    for _, action, size, _ in events:
        if action in (2, 4):
            running += size
            peak = max(peak, running)
    assert peak > 0
    return {
        "peak_extra_tensor_bytes": peak,
        "preexisting_tracked_bytes": sum(
            size for _, action, size, _ in events if action == 1
        ),
        "trace": str(trace),
    }


@torch.inference_mode()
def benchmark(seed, case, split):
    path = run_path(seed, case)
    original_row = json.loads((path / "metrics.json").read_text())
    model = make_model(case)
    model.load_state_dict(
        torch.load(path / "best.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    x, y, family = split
    test_errors = errors((predict(model, x) - y).square(), family)
    for name, original_value in original_row["test_mse"].items():
        assert abs(test_errors[name] - original_value) < 1e-5, (seed, case, name)
    controller_flops, apply_flops, count = model.costs(DEPTH)
    learned = sum(parameter.numel() for parameter in model.parameters())
    row = {
        "seed": seed,
        "case": case,
        "test_mse": test_errors,
        "checkpoint": str(path / "best.pt"),
        "best_step": original_row["best_step"],
        "seconds": original_row["seconds"],
        "permanent": learned,
        "permanent_fp32_bytes": learned * 4,
        "temporary_per_step": model.size,
        "temporary_per_query": count,
        "generated_payload_bytes_b128": (
            count if model.kind == "oneshot" else model.size
        )
        * 128
        * 4,
        "controller_flops": controller_flops,
        "apply_flops_including_seed_and_readout": apply_flops,
        "total_matrix_flops": controller_flops + apply_flops,
        "latency_us": {},
        "samples_us": {},
    }
    for batch in (1, 128):
        xx = x[:batch]
        for _ in range(10):
            predict(model, xx)
        samples = []
        for _ in range(40):
            start = perf_counter()
            predict(model, xx)
            samples.append((perf_counter() - start) * 1e6)
        row["samples_us"][str(batch)] = samples
        row["latency_us"][str(batch)] = median(samples)
    return row


def summarize(rows):
    summarised = {}
    contrasts = {}
    for case in CASES:
        group = [row for row in rows if row["case"] == case]
        paired_fields = {
            "n": len(group),
            "mean_mse": {
                name: mean(row["test_mse"][name] for row in group)
                for name in ("all", *FAMILIES)
            },
            "sample_sd_mse": {
                name: stdev(row["test_mse"][name] for row in group)
                for name in ("all", *FAMILIES)
            },
            "mean_of_seed_median_latency_us": {
                batch: mean(row["latency_us"][batch] for row in group)
                for batch in ("1", "128")
            },
        }
        keys = (
            "permanent",
            "permanent_fp32_bytes",
            "temporary_per_step",
            "temporary_per_query",
            "generated_payload_bytes_b128",
            "controller_flops",
            "apply_flops_including_seed_and_readout",
            "total_matrix_flops",
        )
        summarised[case] = paired_fields | {key: group[0][key] for key in keys}
    indexed = {(row["seed"], row["case"]): row["test_mse"] for row in rows}
    comparisons = [
        (f"{form}-feedback", f"{form}-oneshot") for form in ("dense", "rank", "basis")
    ]
    comparisons += [
        (case, "dense-feedback") for case in ("rank-feedback", "basis-feedback")
    ]
    comparisons += [
        ("rank-feedback", "dense-rank-budget"),
        ("basis-feedback", "dense-basis-budget"),
    ]
    for challenger, baseline in comparisons:
        contrasts[f"{baseline} minus {challenger}"] = {}
        for name in ("all", *FAMILIES):
            values = [
                indexed[(seed, baseline)][name] - indexed[(seed, challenger)][name]
                for seed in SEEDS
            ]
            relative = mean(values) / mean(
                indexed[(seed, baseline)][name] for seed in SEEDS
            )
            contrasts[f"{baseline} minus {challenger}"][name] = {
                "per_seed": dict(zip(SEEDS, values)),
                "mean": mean(values),
                "sample_sd": stdev(values),
                "relative_improvement": relative,
                "wins": sum(value > 0 for value in values),
            }
    return {"groups": summarised, "contrasts": contrasts}


def measure():
    rows = []
    cases = list(CASES)
    for index, seed in enumerate(SEEDS):
        split = dataset(seed)[-1]
        for case in cases[index:] + cases[:index]:
            rows.append(benchmark(seed, case, split))
    memory = {}
    x = dataset(SEEDS[0])[-1][0][:128]
    for case in cases:
        model = make_model(case)
        path = run_path(SEEDS[0], case)
        model.load_state_dict(
            torch.load(path / "best.pt", weights_only=True, map_location="cpu")
        )
        model.eval()
        try:
            memory[case] = peak_memory(model, x, case)
        except (
            AssertionError,
            RuntimeError,
            ImportError,
            NotImplementedError,
        ) as error:
            memory[case] = {"error": repr(error)}
    save(RESULTS / "measurements.json", rows)
    save(RESULTS / "summary.json", summarize(rows) | {"memory": memory})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "fit", "measure"))
    args = parser.parse_args()
    configure()
    if args.command == "check":
        verify()
    elif args.command == "fit":
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(train_seed, SEEDS))
    else:
        measure()


if __name__ == "__main__":
    main()
