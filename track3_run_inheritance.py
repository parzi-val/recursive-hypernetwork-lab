"""Run Stage C and the architectural-state checkpoint interventions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch

from track3_baselines import BASELINES
from track3_benchmark import (
    EVAL_SPECS,
    OUTPUT,
    SEEDS,
    accuracy,
    configure,
    make_model,
    persist,
    perturb_state,
    rng,
    rollout,
    time_one,
    train_one,
)
from track3_data import generate

MODELS = ("stage_c_fixed", "stage_c")


def require_baselines():
    missing = [
        (name, seed)
        for name in BASELINES
        for seed in SEEDS
        if not all(
            (OUTPUT / name / str(seed) / artifact).is_file()
            for artifact in ("metrics.json", "best.pt")
        )
    ]
    if missing:
        raise RuntimeError(f"Complete the prerequisite baseline fits first: {missing}")


class Intervention:
    def __init__(self, model, mode, seed, midpoint):
        self.model = model
        self.mode = mode
        self.generator = rng(seed, 62001)
        self.midpoint = midpoint
        self.state_trace = []

    def initial(self, q, x):
        return self.model.initial(q, x)

    def step(self, q, x, record, state, t):
        h, g = state
        if t == self.midpoint and self.mode == "architecture_noise":
            g = perturb_state(g, 0.15, self.generator)
        if t == self.midpoint and self.mode == "computation_noise":
            h = perturb_state(h, 0.15, self.generator)
        q_score, x_score, (next_h, next_g) = self.model.step(q, x, record, (h, g), t)
        if self.mode == "frozen_architecture":
            next_g = g
        self.state_trace.append(
            {
                "computation_rms": next_h.square().mean().sqrt().item(),
                "architecture_rms": next_g.square().mean().sqrt().item(),
                "finite": bool(
                    torch.isfinite(next_h).all() and torch.isfinite(next_g).all()
                ),
            }
        )
        return q_score, x_score, (next_h, next_g)


@torch.inference_mode()
def diagnose(name, seed):
    path = OUTPUT / name / str(seed)
    model = make_model(name)
    model.load_state_dict(torch.load(path / "best.pt", weights_only=True))
    model.eval()
    length, held, offset = EVAL_SPECS["held12"]
    episodes = generate(rng(seed, offset), 512, length, held)
    q_logits, x_logits, _ = rollout(model, episodes, teacher_forced=False)
    clean_q, clean_x = q_logits.argmax(2), x_logits.argmax(2)
    historical = json.loads((path / "metrics.json").read_text())
    clean = accuracy(clean_q, clean_x, episodes)
    assert clean == historical["splits"]["held12"]["closed_loop"]
    results = {}
    for mode in ("frozen_architecture", "architecture_noise", "computation_noise"):
        candidate = Intervention(model, mode, seed, length // 2)
        q_logits, x_logits, _ = rollout(candidate, episodes, teacher_forced=False)
        q_pred, x_pred = q_logits.argmax(2), x_logits.argmax(2)
        flips = (clean_q != q_pred) | (clean_x != x_pred)
        results[mode] = {
            "accuracy": accuracy(q_pred, x_pred, episodes),
            "final_flip": flips[:, -1].float().mean().item(),
            "state": candidate.state_trace,
        }
    return {"model": name, "seed": seed, "clean": clean, "interventions": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("fit", "timing", "diagnose"))
    args = parser.parse_args()
    configure()
    require_baselines()
    jobs = [
        (name, seed)
        for seed in SEEDS
        for name in (MODELS if seed % 2 == 0 else MODELS[::-1])
    ]
    if args.phase == "fit":
        pending = [
            (name, seed)
            for name, seed in jobs
            if not (OUTPUT / name / str(seed) / "metrics.json").is_file()
        ]
        if pending:
            with ProcessPoolExecutor(max_workers=2) as pool:
                list(pool.map(train_one, *zip(*pending)))
    elif args.phase == "timing":
        for job in jobs:
            time_one(*job)
    else:
        persist(
            OUTPUT / "inheritance_interventions.json", [diagnose(*job) for job in jobs]
        )


if __name__ == "__main__":
    main()
