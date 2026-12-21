"""Replay the frozen histories with equal preceding operators in both branches."""

import torch

from memory_benchmark import OUTPUT, SEEDS, configure, persist, predictions, rollout
from memory_data import counterfactuals
from memory_models import MODELS


@torch.inference_mode()
def main():
    configure()
    left, right = counterfactuals()
    subset = left.operators[:, -2] == right.operators[:, -2]
    sides = left[subset], right[subset]
    assert len(sides[0].mode) == 360
    rows = []
    for name, factory in MODELS.items():
        for seed in SEEDS:
            model = factory().eval()
            model.load_state_dict(torch.load(OUTPUT / name / str(seed) / "best.pt", weights_only=True))
            record = {"model": name, "seed": seed, "pair_count": len(sides[0].mode)}
            for teacher in (True, False):
                both_correct, both_modes = [], []
                for episodes in sides:
                    pred = rollout(model, episodes, teacher)
                    q, x = predictions(pred)
                    correct = (q == episodes.register[:, 1:]) & (x == episodes.payload[:, 1:])
                    both_correct.append(correct[:, -1] if teacher else correct.all(1))
                    both_modes.append(pred.mode[:, -1].argmax(1) == episodes.mode[:, -2])
                key = "teacher_forced_probe" if teacher else "closed_loop_exact"
                record[key + "_joint_pair"] = (both_correct[0] & both_correct[1]).float().mean().item()
                if teacher:
                    record[key + "_mode_pair"] = (both_modes[0] & both_modes[1]).float().mean().item()
            rows.append(record)
    persist(OUTPUT / "matched_probe.json", rows)


if __name__ == "__main__":
    main()
