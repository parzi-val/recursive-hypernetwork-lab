"""Aggregate saved runs using only the standard library, with optional CPU replay."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

COLORS = [
    "#176b74",
    "#cc562f",
    "#6266ae",
    "#a27819",
    "#bb467f",
    "#3273b9",
    "#608639",
    "#563459",
    "#008d86",
    "#996548",
    "#333333",
]


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def plot(path, title, series, scatter=False):
    points = [point for values in series.values() for point in values]
    lo, hi = min(x for x, y in points), max(x for x, y in points)
    top = max(y for x, y in points) * 1.05 or 1
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="460" font-family="sans-serif" font-size="14">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="25" y="30" font-size="18">{title}</text>',
    ]
    for i in range(6):
        svg.append(
            f'<path d="M75 {380 - 64 * i}h575" stroke="#dde3e8"/><text x="10" y="{385 - 64 * i}">{top * i / 5:.3f}</text>'
        )
        svg.append(
            f'<text x="{58 + 115 * i}" y="410">{lo + (hi - lo) * i / 5:.0f}</text>'
        )
    if scatter:
        frontier = []
        best = float("inf")
        for x, y in sorted(points):
            if y < best:
                frontier.append(
                    f"{75 + 575 * (x - lo) / max(hi - lo, 1)},{380 - 320 * y / top}"
                )
                best = y
        line = " ".join(frontier)
        svg.append(
            f'<polyline points="{line}" stroke="#4b5361" stroke-dasharray="5 4" fill="none"/>'
        )
        svg.append('<text x="680" y="430">Dashed = Pareto frontier</text>')
    for i, (name, pts) in enumerate(series.items()):
        color = COLORS[i % len(COLORS)]
        coords = [
            (75 + 575 * (x - lo) / max(hi - lo, 1), 380 - 320 * y / top) for x, y in pts
        ]
        svg.append(
            f'<text x="680" y="{65 + 30 * i}" fill="{color}">● {name}   {pts[-1][1]:.4f}</text>'
        )
        if not scatter:
            line = " ".join(f"{x},{y}" for x, y in coords)
            svg.append(
                f'<polyline points="{line}" stroke="{color}" stroke-width="2" fill="none"/>'
            )
        for x, y in coords:
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="{5 if scatter else 2}" fill="{color}"><title>{name}</title></circle>'
            )
    svg.append("</svg>")
    path.write_text("\n".join(svg))


def bars(path, rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="910" height="460" font-family="sans-serif" font-size="14">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for i, (key, labels) in enumerate(
        {
            "activation": "identity / tanh / ReLU / sine",
            "width": "4 / 8 / 16",
            "depth": "1 / 2 / 3 / 4",
        }.items()
    ):
        y = 24 + 150 * i
        svg.append(
            f'<text x="20" y="{y}">{key}    {labels}    (left to right, %)</text>'
        )
        for j, f in enumerate(("affine", "cubic", "sine", "hinges")):
            yy = y + 28 * (j + 1)
            svg.append(f'<text x="20" y="{yy}">{f}</text>')
            counts = list(map(sum, zip(*(r["distribution"][f][key] for r in rows))))
            x = 100
            for k, count in enumerate(counts):
                w = 520 * count / sum(counts)
                svg.append(
                    f'<rect x="{x}" y="{yy - 15}" width="{w}" height="18" fill="{COLORS[k]}"/>'
                )
                svg.append(
                    f'<text x="{640 + 65 * k}" y="{yy}" fill="{COLORS[k]}">{100 * count / sum(counts):.1f}</text>'
                )
                x += w
    path.write_text("\n".join(svg + ["</svg>"]))


def replay(path, cfg, row):
    import torch

    from data import dataset
    from models import Solver
    from routing import Routed
    from train import choose, latency

    torch.set_num_threads(1)
    routed = "distribution" in row
    m = (Routed if routed else Solver)(
        cfg["model"], cfg["width"], cfg["depth"], cfg["support"]
    )
    m.load_state_dict(
        torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    )
    m.eval()
    x, y, _ = dataset(cfg["seed"], cfg["support"])[-1]
    threshold = row["threshold"] or 0.5

    def predict(z):
        if routed:
            return m.sliced(z, threshold)
        pred, p = m(z)
        return choose(pred, p, threshold)[0] if m.adaptive else pred[:, 0]

    with torch.inference_mode():
        error = (predict(x) - y).square().mean().item()
        assert abs(error - row["mse"]) < 1e-5, (path, error, row["mse"])
        if cfg["model"] == "recursive":
            # Same trained weights, remove state feedback only at inference.
            m.kind = "oneshot"
            row["frozen_state_mse"] = (predict(x) - y).square().mean().item()
            m.kind = "recursive"
        for n in (1, 128):
            row[f"serial_us{n}"] = latency(predict, x[:n])
    (path / "metrics.json").write_text(json.dumps(row, indent=2))


def main(root, bench):
    groups = defaultdict(dict)
    raw, summary, paired = [], [], []
    for file in sorted(root.glob("*/metrics.json")):
        path = file.parent
        cfg = json.loads((path / "config.json").read_text())
        row = json.loads(file.read_text())
        if bench:
            replay(path, cfg, row)
        tag = (
            "support" if cfg["support"] else "explicit"
        ) + f"-{cfg['steps']}-{cfg['width']}x{cfg['depth']}"
        kind = cfg["model"] + (
            f" {cfg['penalty']:g}" if cfg["model"] == "dynamic" else ""
        )
        groups[tag].setdefault(kind, {})[cfg["seed"]] = (row, path)
        raw.append(
            dict(
                group=tag,
                model=kind,
                seed=cfg["seed"],
                **{k: v for k, v in row.items() if not isinstance(v, dict)},
                **row["families"],
            )
        )
    if not raw:
        raise SystemExit("No complete runs")
    for tag, models in groups.items():
        curves, points = {}, {}
        for kind, runs in models.items():
            rows, paths = zip(*runs.values())
            agg = {"group": tag, "model": kind, "n": len(rows)}
            for k, v in rows[0].items():
                if isinstance(v, (float, int)) and all(k in r for r in rows):
                    values = [r[k] for r in rows]
                    agg[k] = mean(values)
                    if len(rows) > 1:
                        agg[k + "_sd"] = stdev(values)
            summary.append(agg)
            points[kind] = [(agg["cost"], agg["mse"])]
            history = defaultdict(list)
            for path in paths:
                with open(path / "curve.csv") as f:
                    for row in csv.DictReader(f):
                        history[int(row["step"])].append(float(row["validation"]))
            curves[kind] = [(s, mean(v)) for s, v in sorted(history.items())]
            if "distribution" in rows[0]:
                bars(root / f"{tag}-{kind.replace(' ', '-')}.svg", rows)
            for ref in ("recursive", "oneshot", "static", "compute", "recurrent"):
                if ref == kind or ref not in models:
                    continue
                seeds = sorted(runs.keys() & models[ref].keys())
                if seeds:
                    diff = [runs[s][0]["mse"] - models[ref][s][0]["mse"] for s in seeds]
                    paired.append(
                        {
                            "group": tag,
                            "model": kind,
                            "reference": ref,
                            "mean": mean(diff),
                            "sd": stdev(diff) if len(diff) > 1 else None,
                            "seeds": seeds,
                            "differences": diff,
                        }
                    )
        plot(
            root / f"{tag}-learning.svg",
            "Validation objective by optimizer step",
            curves,
        )
        plot(
            root / f"{tag}-cost.svg",
            "Hard test MSE by estimated matrix FLOPs per query",
            points,
            True,
        )
        measured = {
            r["model"]: [(r["serial_us128"], r["mse"])]
            for r in summary
            if r["group"] == tag and "serial_us128" in r
        }
        if measured:
            plot(
                root / f"{tag}-latency.svg",
                "Hard test MSE by measured CPU latency (µs per batch of 128)",
                measured,
                True,
            )
        sweep = {k: v for k, v in points.items() if k.startswith("dynamic")}
        if len(sweep) > 1:
            plot(
                root / f"{tag}-sweep.svg",
                "Hard MSE by estimated matrix FLOPs, dynamic λ sweep",
                sweep,
                True,
            )
    for name, rows in [("runs", raw), ("summary", summary), ("paired", paired)]:
        write(root / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    main(args.results_dir, args.benchmark)
