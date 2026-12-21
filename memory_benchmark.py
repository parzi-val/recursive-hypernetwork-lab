"""Frozen hidden-mode benchmark with online reads and paired checkpoint replay."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NamedTuple

import torch
from torch.nn import functional as F

from memory_data import counterfactuals, generate, oracle_step
from memory_models import BASELINES, INHERITANCE, MODELS, CueInheritance
from track3_benchmark import (
    accuracy,
    configure,
    persist,
    perturb_state,
    rng,
    state_stats,
    step_loss,
)
from track3_data import PAYLOAD, REGISTER, environment_inputs, observe

OUTPUT = Path("results/memory")
SEEDS = tuple(range(20, 25))
UPDATES = 1600
BATCH = 64
EVAL_SPECS = {
    "iid4": (4, False, 91101),
    "held4": (4, True, 92101),
    "iid8": (8, False, 93101),
    "iid12": (12, False, 94101),
    "held12": (12, True, 95101),
    "iid24": (24, False, 96101),
    "held24": (24, True, 97101),
}


class Trajectory(NamedTuple):
    q: torch.Tensor
    x: torch.Tensor
    mode: torch.Tensor
    norms: list


def rollout(
    model,
    episodes,
    teacher_forced,
    *,
    scale=0.0,
    seed=0,
    component=None,
    freeze_architecture=False,
    diagnostics=False,
):
    q, x = episodes.register[:, 0], episodes.payload[:, 0]
    cue = F.one_hot(episodes.mode[:, 0], 2).float()
    state = model.initial(F.one_hot(q, REGISTER).float(), F.one_hot(x, PAYLOAD).float(), cue)
    disturbance = rng(seed, 99101)
    q_scores, x_scores, mode_scores, norms = [], [], [], []
    for step in range(episodes.length):
        if teacher_forced:
            q, x = episodes.register[:, step], episodes.payload[:, step]
        if scale and step == episodes.length // 2 and model.perturbable:
            if component is None:
                state = perturb_state(state, scale, disturbance)
            else:
                state = tuple(
                    perturb_state(part, scale, disturbance) if i == component else part
                    for i, part in enumerate(state)
                )
        record = observe(episodes.table[:, step], q)
        q_score, x_score, mode_score, next_state = model.step(
            *environment_inputs(q, x, record), state, step
        )
        state = (next_state[0], state[1]) if freeze_architecture else next_state
        q_scores.append(q_score)
        x_scores.append(x_score)
        mode_scores.append(mode_score)
        if diagnostics:
            norms.append(state_stats(state))
        if not teacher_forced:
            q, x = q_score.argmax(1), x_score.argmax(1)
    return Trajectory(
        torch.stack(q_scores, 1),
        torch.stack(x_scores, 1),
        torch.stack(mode_scores, 1),
        norms,
    )


def objective(pred, episodes):
    mode_loss = F.cross_entropy(pred.mode.flatten(0, 1), episodes.mode[:, :-1].flatten())
    return step_loss(pred.q, pred.x, episodes) + 0.5 * mode_loss


def predictions(pred):
    return pred.q.argmax(2), pred.x.argmax(2)


def score(pred, episodes):
    q, x = predictions(pred)
    mode_correct = pred.mode.argmax(2) == episodes.mode[:, :-1]
    correct_steps = (q == episodes.register[:, 1:]) & (x == episodes.payload[:, 1:])
    prefix_correct = F.pad(correct_steps[:, :-1].cumprod(1).bool(), (1, 0), value=True)
    return accuracy(q, x, episodes) | {
        "mode": mode_correct.float().mean().item(),
        "mode_correct_prefix": mode_correct[prefix_correct].float().mean().item(),
        "mode_by_step": mode_correct.float().mean(0).tolist(),
        "correct_prefix_count": prefix_correct.sum().item(),
    }


def joint_flip(a, b):
    qa, xa = predictions(a)
    qb, xb = predictions(b)
    return (qa != qb) | (xa != xb)


@torch.inference_mode()
def paired_probes(model, seed):
    left, right = counterfactuals()
    pair_scores = {}
    for name, teacher in (("teacher_forced", True), ("closed_loop", False)):
        wins, modes = [], []
        for episodes in (left, right):
            predicted = rollout(model, episodes, teacher)
            q, x = predictions(predicted)
            wins.append((q[:, -1] == episodes.register[:, -1]) & (x[:, -1] == episodes.payload[:, -1]))
            modes.append(predicted.mode[:, -1].argmax(1) == episodes.mode[:, -2])
        pair_scores[name] = {
            "joint_pair": (wins[0] & wins[1]).float().mean().item(),
            "joint_single": torch.stack(wins).float().mean().item(),
            "mode_pair": (modes[0] & modes[1]).float().mean().item(),
        }

    initial = generate(rng(seed, 101101), 512, 4)
    q, x = initial.register[:, 0], initial.payload[:, 0]
    record = observe(initial.table[:, 0], q)
    q_hot, x_hot, record_hot = environment_inputs(q, x, record)
    modes = [initial.mode[:, 0], 1 - initial.mode[:, 0]]
    correct, truth = [], []
    for mode in modes:
        state = model.initial(q_hot, x_hot, F.one_hot(mode, 2).float())
        qs, xs, _, _ = model.step(q_hot, x_hot, record_hot, state, 0)
        target_q, target_x, _, _ = oracle_step(q, x, record, mode)
        correct.append((qs.argmax(1) == target_q) & (xs.argmax(1) == target_x))
        truth.append((target_q, target_x))
    distinct = (truth[0][0] != truth[1][0]) | (truth[0][1] != truth[1][1])
    return {
        "evolved_mode": pair_scores,
        "evolved_count": len(left.register),
        "initial_cue_pair": (correct[0] & correct[1])[distinct].float().mean().item(),
        "initial_cue_count": distinct.sum().item(),
    }


def get_split(seed, name):
    length, held, offset = EVAL_SPECS[name]
    return generate(rng(seed, offset), 512, length, held)


def with_noise(model, episodes, clean, seed, **change):
    modified = rollout(model, episodes, False, diagnostics=True, seed=seed, **change)
    flip = joint_flip(clean, modified)
    return score(modified, episodes) | {
        "final_flip": flip[:, -1].float().mean().item(),
        "rms": [v[0] for v in modified.norms],
        "finite": all(v[1] for v in modified.norms),
    }


@torch.inference_mode()
def evaluate(model, seed):
    splits = {}
    for name in EVAL_SPECS:
        episodes = get_split(seed, name)
        forced = rollout(model, episodes, True)
        clean = rollout(model, episodes, False, diagnostics=True)
        splits[name] = {
            "teacher_forced": score(forced, episodes),
            "closed_loop": score(clean, episodes),
            "clean_rms": [v[0] for v in clean.norms],
            "clean_finite": all(v[1] for v in clean.norms),
        }
        if name == "iid24":
            noise = {
                str(scale): with_noise(model, episodes, clean, seed, scale=scale)
                for scale in (0.0, 0.05, 0.15)
            }
            assert noise["0.0"]["final_flip"] == 0
            splits[name]["perturbations"] = noise
        if name == "held12" and isinstance(model, CueInheritance):
            splits[name]["interventions"] = {
                "frozen_architecture": with_noise(model, episodes, clean, seed, freeze_architecture=True),
                "computation_noise": with_noise(model, episodes, clean, seed, scale=0.15, component=0),
                "architecture_noise": with_noise(model, episodes, clean, seed, scale=0.15, component=1),
            }
    return splits, paired_probes(model, seed)


def train_one(name, seed):
    configure()
    torch.manual_seed(seed)
    model = MODELS[name]()
    out = OUTPUT / name / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    validation = generate(rng(seed, 90101), 512, 4)
    train_rng = rng(seed, 89101)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    curve, best, best_step = [], float("inf"), None
    start = perf_counter()
    for step in range(1, UPDATES + 1):
        batch = generate(train_rng, BATCH, 4)
        model.train()
        loss = objective(rollout(model, batch, True), batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            model.eval()
            with torch.no_grad():
                val = objective(rollout(model, validation, True), validation).item()
            if not torch.isfinite(torch.tensor(val)):
                raise FloatingPointError(f"Nonfinite validation objective at step {step}")
            curve.append({"step": step, "train": loss.item(), "validation": val})
            if val < best:
                best, best_step = val, step
                torch.save(model.state_dict(), out / "pending.pt")
                (out / "pending.pt").replace(out / "best.pt")
            persist(out / "curve.json", curve)
    seconds = perf_counter() - start
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    splits, probes = evaluate(model, seed)
    persist(out / "metrics.json", {
        "model": name,
        "seed": seed,
        "best_step": best_step,
        "validation": best,
        "train_seconds": seconds,
        "learned_parameters": sum(p.numel() for p in model.parameters()),
        "generated_scalars_per_step": model.temporary_parameters,
        "matrix_flops_per_step": model.step_flops,
        "matrix_flops_initial": model.initial_flops,
        "splits": splits,
        "probes": probes,
    })
    failure = out / "failure.json"
    if failure.exists():
        failure.replace(out / "resolved_failure.json")
    print(name, seed, best, splits["held12"]["closed_loop"]["trajectory"], flush=True)


@torch.inference_mode()
def time_one(name, seed):
    out = OUTPUT / name / str(seed)
    model = MODELS[name]().eval()
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    original = json.loads((out / "metrics.json").read_text())
    replay, probes = evaluate(model, seed)
    assert replay == original["splits"] and probes == original["probes"], (name, seed)
    times = {}
    for split in ("iid4", "iid12"):
        episodes = get_split(seed, split)
        for size in (1, 128):
            batch = episodes[:size]
            for _ in range(10):
                rollout(model, batch, False)
            samples = []
            for _ in range(30):
                start = perf_counter()
                rollout(model, batch, False)
                samples.append((perf_counter() - start) * 1e6)
            times[f"{split}_batch{size}"] = {"median_us": median(samples), "samples_us": samples}
    persist(out / "timing.json", times)


def complete(name, seed):
    out = OUTPUT / name / str(seed)
    return all((out / p).is_file() for p in ("metrics.json", "best.pt", "curve.json"))


def require_complete(models):
    missing = [(name, seed) for seed in SEEDS for name in models if not complete(name, seed)]
    if missing:
        raise RuntimeError(f"Missing prerequisite fits: {missing}")


def fit(models):
    jobs = [(name, seed) for seed in SEEDS for name in models if not complete(name, seed)]
    failed = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        workers = {pool.submit(train_one, *job): job for job in jobs}
        for future in as_completed(workers):
            name, seed = workers[future]
            try:
                future.result()
            except Exception as error:
                failed.append((name, seed))
                persist(OUTPUT / name / str(seed) / "failure.json", {"error": repr(error)})
    if failed:
        raise RuntimeError(f"Fit failures preserved: {failed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("baselines", "inheritance", "replay"))
    args = parser.parse_args()
    configure()
    if args.phase == "baselines":
        fit(BASELINES)
    elif args.phase == "inheritance":
        require_complete(BASELINES)
        fit(INHERITANCE)
    else:
        require_complete(MODELS)
        for i, seed in enumerate(SEEDS):
            keys = list(MODELS)
            for name in keys[i:] + keys[:i]:
                time_one(name, seed)


if __name__ == "__main__":
    main()
