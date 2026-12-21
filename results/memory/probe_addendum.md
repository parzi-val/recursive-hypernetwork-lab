# Exploratory probe check

An independent review identified a possible shortcut. If exactly one candidate in the current record forms an allowed transition from the last selected operator, training can reward selecting it without tracking the evolving mode. A true held-out transition can reverse that heuristic. This motivates a narrower diagnostic using the already-frozen counterfactual examples.

Filter the original 802 paired histories to those with equal immediately preceding operator IDs. A data-only check identified 360 pairs. The shared current record, register, payload, initial cue and previous operator cannot distinguish the correct probe actions. Under teacher forcing, score both output pairs and both decoded modes. In closed loop, score exact performance in both branches across all four steps. Exact success prevents divergent prefixes from silently changing the observation at the probe.

This analysis follows the main fitting results and is exploratory. It does not adjust checkpoints, outcomes, seeds or decision thresholds.

Command `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python memory_probe.py`. Save per-seed values to `matched_probe.json` in this directory.
