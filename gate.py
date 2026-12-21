"""Verify every required smoke run before scheduling architecture experiments."""

import json
import math
from pathlib import Path

for seed in range(3):
    for model in ("recursive", "static", "oneshot"):
        path = Path("results/smoke") / f"{model}-{seed}-200-0.0-explicit"
        stats = json.loads((path / "metrics.json").read_text())
        assert stats["mse"] < stats["constant"], path
        if model == "recursive":
            for key in ("gradient", "inputs", "steps", "shift", "successor"):
                values = stats["probe"][key]
                assert values and all(math.isfinite(x) and x > 0 for x in values), (
                    path,
                    key,
                )
print("Stage A smoke gate passed")
