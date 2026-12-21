"""Frozen teacher-forced and autonomous evaluator for the register benchmark."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from track3_baselines import BASELINES
from track3_data import (
    PAYLOAD,
    REGISTER,
    counterfactuals,
    environment_inputs,
    generate,
    observe,
    oracle_step,
)

OUTPUT = Path("results/track3")
SEEDS = tuple(range(5))
UPDATES = 800
BATCH = 64
VALIDATION_OFFSET = 40001
EVAL_SPECS = {
    "iid4": (4, False, 41001),
    "held4": (4, True, 42001),
    "iid8": (8, False, 43001),
    "iid12": (12, False, 44001),
    "held12": (12, True, 45001),
}


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def rng(seed, offset):
    return torch.Generator().manual_seed(offset + seed)


def make_model(name):
    if name in BASELINES:
        return BASELINES[name]()
    from track3_inheritance import make_model as inheritance_model

    return inheritance_model(name)


def state_tensors(state):
    if state is None:
        return ()
    if isinstance(state, torch.Tensor):
        return (state,)
    return tuple(tensor for part in state for tensor in state_tensors(part))


def perturb_state(state, scale, generator):
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(perturb_state(part, scale, generator) for part in state)
    if scale == 0:
        return state
    noise = torch.randint(2, state.shape, generator=generator).to(state).mul(2).sub(1)
    rms = state.square().flatten(1).mean(1).sqrt()
    size = rms.reshape(-1, *([1] * (state.ndim - 1)))
    return state + scale * size * noise


def state_stats(state):
    tensors = state_tensors(state)
    if not tensors:
        return 0.0, True
    rms = max(v.square().mean().sqrt().item() for v in tensors)
    finite = all(torch.isfinite(v).all().item() for v in tensors)
    return (rms if math.isfinite(rms) else None), finite


def rollout(
    model, episodes, teacher_forced, scale=0.0, perturb_seed=0, diagnostics=False
):
    q, x = episodes.register[:, 0], episodes.payload[:, 0]
    q0, x0 = F.one_hot(q, REGISTER).float(), F.one_hot(x, PAYLOAD).float()
    state = model.initial(q0, x0)
    q_scores, x_scores, states = [], [], []
    perturb_rng = rng(perturb_seed, 52001) if scale else None
    for t in range(episodes.length):
        if teacher_forced:
            q, x = episodes.register[:, t], episodes.payload[:, t]
        if scale and t == episodes.length // 2:
            state = perturb_state(state, scale, perturb_rng)
        record = observe(episodes.table[:, t], q)
        q_score, x_score, state = model.step(
            *environment_inputs(q, x, record), state, t
        )
        q_scores.append(q_score)
        x_scores.append(x_score)
        if diagnostics:
            states.append(state_stats(state))
        if not teacher_forced:
            q, x = q_score.argmax(1), x_score.argmax(1)
    return torch.stack(q_scores, 1), torch.stack(x_scores, 1), states


def step_loss(q_scores, x_scores, episodes):
    return 0.5 * (
        F.cross_entropy(q_scores.flatten(0, 1), episodes.register[:, 1:].flatten())
        + F.cross_entropy(x_scores.flatten(0, 1), episodes.payload[:, 1:].flatten())
    )


def accuracy(q_pred, x_pred, episodes):
    q_correct = q_pred == episodes.register[:, 1:]
    x_correct = x_pred == episodes.payload[:, 1:]
    joint = q_correct & x_correct
    result = {
        "register": q_correct.float().mean().item(),
        "payload": x_correct.float().mean().item(),
        "joint": joint.float().mean().item(),
        "final": joint[:, -1].float().mean().item(),
        "trajectory": joint.all(1).float().mean().item(),
        "joint_by_step": joint.float().mean(0).tolist(),
    }
    has_held = episodes.held_step >= 0
    if has_held.any():
        result["held_edge_joint"] = (
            joint[has_held, episodes.held_step[has_held]].float().mean().item()
        )
    return result


def guard_accuracy(model):
    q0, q1, x, record = counterfactuals()
    state = model.initial(*environment_inputs(q0, x, record)[:2])
    correct = []
    for q in (q0, q1):
        scores_q, scores_x, _ = model.step(*environment_inputs(q, x, record), state, 0)
        target_q, target_x, _ = oracle_step(q, x, record)
        correct.append(
            (scores_q.argmax(1) == target_q) & (scores_x.argmax(1) == target_x)
        )
    return {
        "paired_accuracy": (correct[0] & correct[1]).float().mean().item(),
        "count": len(q0),
    }


@torch.inference_mode()
def evaluate(model, seed):
    result = {}
    for name, (length, held, offset) in EVAL_SPECS.items():
        episodes = generate(rng(seed, offset), 512, length, held)
        q_forced, x_forced, _ = rollout(model, episodes, teacher_forced=True)
        q_closed, x_closed, norms = rollout(
            model, episodes, teacher_forced=False, diagnostics=True
        )
        clean_q, clean_x = q_closed.argmax(2), x_closed.argmax(2)
        result[name] = {
            "teacher_forced": accuracy(q_forced.argmax(2), x_forced.argmax(2), episodes)
            | {"loss": step_loss(q_forced, x_forced, episodes).item()},
            "closed_loop": accuracy(clean_q, clean_x, episodes),
            "state_rms_by_step": [row[0] for row in norms],
            "state_finite": all(row[1] for row in norms),
            "perturbation": {},
        }
        # Predeclared stability comparison on the longest pair-free split.
        if name == "iid12":
            for scale in (0.0, 0.05, 0.15):
                q_scores, x_scores, norms = rollout(
                    model,
                    episodes,
                    teacher_forced=False,
                    scale=scale,
                    perturb_seed=seed,
                    diagnostics=True,
                )
                q, x = q_scores.argmax(2), x_scores.argmax(2)
                differs = (q != clean_q) | (x != clean_x)
                if scale == 0 or not max(row[0] or 0 for row in norms):
                    assert not differs.any(), "A placebo changed a decoded output"
                result[name]["perturbation"][str(scale)] = {
                    "final": accuracy(q, x, episodes)["final"],
                    "final_flip": differs[:, -1].float().mean().item(),
                    "rms_by_step": [row[0] for row in norms],
                    "finite": all(row[1] for row in norms),
                }
    return result, guard_accuracy(model)


def persist(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train_one(name, seed):
    configure()
    torch.manual_seed(seed)
    model = make_model(name)
    destination = OUTPUT / name / str(seed)
    destination.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    train_rng = rng(seed, 39001)
    validation = generate(rng(seed, VALIDATION_OFFSET), 512, 4)
    best = float("inf")
    curve = []
    start = perf_counter()
    for step in range(1, UPDATES + 1):
        episodes = generate(train_rng, BATCH, 4)
        q, x, _ = rollout(model, episodes, teacher_forced=True)
        loss = step_loss(q, x, episodes)
        if not torch.isfinite(loss):
            persist(
                destination / "failure.json",
                {"step": step, "status": "nonfinite training loss", "curve": curve},
            )
            raise FloatingPointError(f"{name} seed {seed} step {step}: nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                q_val, x_val, _ = rollout(model, validation, teacher_forced=True)
                val = step_loss(q_val, x_val, validation).item()
            curve.append({"step": step, "validation": val, "train_loss": loss.item()})
            if val < best:
                best, best_step = val, step
                torch.save(model.state_dict(), destination / "best.pt")
    seconds = perf_counter() - start
    model.load_state_dict(torch.load(destination / "best.pt", weights_only=True))
    model.eval()
    splits, guard = evaluate(model, seed)
    summary = {
        "model": name,
        "seed": seed,
        "seconds": seconds,
        "best_step": best_step,
        "validation": best,
        "curve": curve,
        "parameters": sum(p.numel() for p in model.parameters()),
        "matrix_flops_per_step": model.step_flops,
        "matrix_flops_initial": getattr(model, "initial_flops", 0),
        "temporary_parameters_per_step": model.temporary_parameters,
        "temporary_parameters_initial": getattr(
            model, "initial_temporary_parameters", 0
        ),
        "splits": splits,
        "guard_counterfactual": guard,
    }
    persist(destination / "metrics.json", summary)
    print(
        name,
        seed,
        f"validation={best:.5f}",
        f"iid4={splits['iid4']['closed_loop']['trajectory']:.5f}",
        f"held12={splits['held12']['closed_loop']['trajectory']:.5f}",
        flush=True,
    )
    return summary


@torch.inference_mode()
def time_one(name, seed):
    model = make_model(name)
    destination = OUTPUT / name / str(seed)
    model.load_state_dict(torch.load(destination / "best.pt", weights_only=True))
    model.eval()
    report = json.loads((destination / "metrics.json").read_text())
    latencies = {}
    for split in ("iid4", "iid12"):
        length, held, offset = EVAL_SPECS[split]
        episodes = generate(rng(seed, offset), 512, length, held)
        q, x, _ = rollout(model, episodes, teacher_forced=False)
        replay = accuracy(q.argmax(2), x.argmax(2), episodes)
        assert replay == report["splits"][split]["closed_loop"]
        for n in (1, 128):
            batch = episodes[:n]
            for _ in range(10):
                rollout(model, batch, teacher_forced=False)
            times = []
            for _ in range(30):
                start = perf_counter()
                rollout(model, batch, teacher_forced=False)
                times.append((perf_counter() - start) * 1e6)
            latencies[f"{split}_batch{n}_us"] = median(times)
    report["latency"] = latencies
    persist(destination / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="Comma-separated model names")
    group.add_argument("--all-baselines", action="store_true")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    configure()
    names = tuple(BASELINES) if args.all_baselines else tuple(args.model.split(","))
    seeds = tuple(args.seed) if args.seed is not None else SEEDS
    jobs = [(name, seed) for seed in seeds for name in names]
    if args.benchmark_only:
        for name, seed in jobs:
            time_one(name, seed)
    elif args.workers == 1:
        for name, seed in jobs:
            train_one(name, seed)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(train_one, *zip(*jobs)))


if __name__ == "__main__":
    main()
