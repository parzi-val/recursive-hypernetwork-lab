"""Summarize scalar controls and fingerprint the frozen record after serial replay."""

import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from followup import NEW_SEEDS, ORIGINAL_SEEDS, save

OUTPUT = Path("results/track1")
T95_DF4 = 2.776445105


def stats(values):
    return {"mean": mean(values), "sample_sd": stdev(values)}


def summarize(rows):
    groups = {}
    for row in rows:
        group = tuple(row[k] for k in ("track", "model", "encoding"))
        groups.setdefault(group, {})[row["seed"]] = row
    aggregates = {}
    paired = {}
    for group, seeds in sorted(groups.items()):
        assert len(seeds) == 5
        rows = list(seeds.values())
        key = "/".join(group)
        metrics = {}
        for metric in ("all", "sine", "affine", "cubic", "hinges"):
            metrics[f"mse_{metric}"] = stats([row["test_mse"][metric] for row in rows])
        for metric in (
            "parameters_stored",
            "parameters_terminal_loss_can_reach",
            "matrix_flops_per_query",
            "latency_us_1",
            "latency_us_128",
            "padded_latency_us_1",
            "padded_latency_us_128",
        ):
            metrics[metric] = stats([row[metric] for row in rows])
        aggregates[key] = metrics

    for left, right in combinations(sorted(groups), 2):
        if left[0] != right[0]:
            continue
        baseline, candidate = groups[left], groups[right]
        seeds = sorted(baseline.keys() & candidate.keys())
        assert len(seeds) == 5
        pair_name = "/".join(right) + " minus " + "/".join(left)
        per_metric = {}
        for metric in ("all", "sine"):
            values = [
                candidate[s]["test_mse"][metric] - baseline[s]["test_mse"][metric]
                for s in seeds
            ]
            packed = stats(values)
            half = T95_DF4 * packed["sample_sd"] / (len(values) ** 0.5)
            per_metric[metric] = packed | {
                "paired_t95": [packed["mean"] - half, packed["mean"] + half],
                "deltas_by_seed": dict(zip(seeds, values, strict=True)),
            }
        paired[pair_name] = per_metric

    return aggregates, paired


def record_files():
    files = {
        Path(name)
        for name in (
            "data.py",
            "models.py",
            "routing.py",
            "train.py",
            "assess.py",
            "evaluate.py",
            "diagnostics.py",
            "requirements.txt",
            "followup.py",
            "track1.py",
            "track1_summary.py",
            "REPORT.md",
            "FOLLOWUP.md",
        )
    }
    # Include the original scalar runs, follow-up runs, and the closed controls.
    # Other research tracks produce independent artifacts.
    for p in Path("results").rglob("*"):
        experiment = p.relative_to("results").parts[0]
        if (
            p.is_file()
            and experiment not in ("track2", "track3")
            and p.name != "freeze.json"
        ):
            files.add(p)
    return sorted(files)


def main():
    rows = json.loads((OUTPUT / "measurements.json").read_text())
    aggregates, paired = summarize(rows)
    save(
        OUTPUT / "summary.json",
        {
            "aggregates": aggregates,
            "paired": paired,
            "fits": sum("seconds" in r for r in rows),
            "training_process_seconds": sum(r.get("seconds", 0) for r in rows),
        },
    )
    save(
        OUTPUT / "freeze.json",
        {
            "status": "frozen after completion of Track 1",
            "comparison_seed_groups": {
                "explicit_and_support": list(NEW_SEEDS),
                "fixed_routes": list(ORIGINAL_SEEDS),
            },
            "sha256": {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in record_files()
            },
        },
    )


if __name__ == "__main__":
    main()
