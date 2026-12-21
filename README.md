# Recursive Hypernetwork Lab

**A disciplined negative result on recursive weight generation, hard architectural routing, and architectural inheritance.**

This repository archives a complete, CPU-reproducible empirical investigation into *Recursive Architectural Hypernetworks* (RAH) — models that dynamically generate downstream weights, hard architectural routes, or their own successor update rules conditioned on task context and intermediate hidden states. Across seven pre-registered phases, paired multi-seed experiments, matched FLOP/parameter baselines, and surgical confound ablations, **no variant achieved a generalizable advantage over simpler recurrent, fixed-route, or standard multiplicative-gating controls**. Every apparent positive result vanished when subjected to matched baselines, support-context task inference, or scaling/bilinear controls. All frozen protocols, checkpoints, serial CPU timings, paired contrasts, and SHA-256 manifests are preserved intact for transparent inspection and future write-ups.

---

## Master Results Summary

All phases use deterministic single-threaded CPU PyTorch, five paired seeds per comparison, validation-selected checkpoints, and serial CPU batch-128 latency (`B128`, mean of per-seed medians after training exits).

| Phase | Study & Setting | Key Metric (5-Seed Mean ± SD) | Matched Control / Baseline | Latency (B128) | Verdict |
|---|---|---|---|---:|---|
| **Stage A** | Recursive weight generation — scalar regression, explicit & 12-pair support (seeds 0–4) | Explicit MSE: **.06772 ± .00430**<br>Support MSE: **.10477 ± .00431** | Explicit: One-shot `.07889` (−14.2%, 5/5, sine-only); Recurrent `.06469` (rec wins 3/5)<br>Support: One-shot `.10411` (`+.00066`) | 326 µs vs 275 µs (one-shot) / 163 µs (MLP) | **Negative / Limited** — beaten in mean by recurrence; vanishes on support pairs. ([Report](REPORT.md)) |
| **Stage B** | Hard dynamic width/activation/halt routing (seeds 0–4) | Soft-trained hard MSE: **.10122 ± .01726** (explicit), **.25815 ± .12740** (support)<br>Straight-through (R4, depth 4): **.04380 ± .02391** | Width hardening causes 95% of soft→hard gap (R3); ST beats soft control (`.16919`) and Stage A (`.06772`) on explicit only | 1,429 µs (soft) / 1,804 µs (ST) vs 326 µs (Stage A) | **Negative** — 5.5× slower; fails support context; fails Track 1 fixed-route guard. ([Report](REPORT.md), [Follow-up](FOLLOWUP.md)) |
| **Track 1** | Scalar closeout: Fourier recurrence control, support replication & retrained routes (seeds 0–4, 10–14) | Explicit Fourier sine: RecGen **.12567** vs Rec `.18851` (−33%, 4/5, CI spans 0)<br>Support Fourier sine: RecGen **.24220** vs One-shot `.24183`<br>ST routing: **.04380** | Support: fails replication (`+.00037`, 1/5)<br>Routes: beats family bank `.06252` (5/5) but wins only 3/5 vs fixed schedule `.06501` | Fixed route: 309 µs vs ST: 1,819 µs (5.9× faster) | **Negative / Frozen** — misses dual-control & support criteria; 719 files SHA-256 frozen. ([Report](results/track1/report.md)) |
| **Track 2** | Compressed weight generation — explicit Fourier context (seeds 10–14) | Rank-4 feedback: **.00438 ± .00151** (sine `.01212`)<br>Rank-4 one-shot: **.00462 ± .00070** (sine `.01348`)<br>8-basis feedback: **.05992 ± .01111** | Dense feedback: `.03497` (−87.5%)<br>Dense rank-budget: `.05560` (−92.1%)<br>Feedback vs one-shot gap tiny (`.00024`) | 235–276 µs vs 308 µs (dense) | **Apparent Anomaly** — huge explicit-only gain shared by one-shot; flagged for confound audit. ([Report](results/track2/report.md)) |
| **Track 2 Confound** | Surgical controls on rank-4 one-shot — explicit & support Fourier (seeds 10–14) | Explicit: `rank4_oneshot` **.00969**, `dense_scaled` **.02927**, `half_static_rank4` **.02533**, `swiglu_cond` **.02423**, `film_gated` **.05773**, `dense_oneshot` **.06090**<br>Support: `rank4_oneshot` **.10450** (sine `.24224`) | Explicit: 2× gain (`dense_scaled`) cuts MSE **51.9%** (5/5); residual explicit gain is bilinear `L(z)@R(z)`<br>Support: `dense_oneshot` `.10539` (`+0.9%` all, `−0.8%` sine, **0/5**); `swiglu_cond` `.10475` (`+0.2%` all, `−0.7%` sine, **0/5**) | Support: `swiglu_cond` 1,192 µs vs `rank4_oneshot` 1,291 µs | **Confound Explained (Falsified)** — half of explicit gap was 2× gain mismatch; entire advantage collapses to zero on support pairs. ([Report](results/track2_confound/report.md)) |
| **Track 3 (Stage C)** | Architectural inheritance on state-addressed register composition (seeds 0–4) | Held-pair len-12 closed-loop final: **12.34%**; exact trajectory: **0.04%** (1 / 2,560) | Fixed successor: **12.77%** final / **0.16%** exact (`−0.43 ± 4.14 pp`)<br>Wide recurrence: **20.94%** / **11.72%**<br>Known-guard experts: **100%** | Stage C: 1,752 µs vs Matched rec: 1,176 µs / Experts: 952 µs | **Negative** — generating the architectural successor loses to fixed successor and wide recurrence. ([Report](results/track3/inheritance.md)) |
| **Hidden Mode** | Register composition with hidden evolved mode bit (seeds 20–24, 802 counterfactual pairs) | Held-pair len-12 closed-loop exact: Stage C **0.16%** (4 / 2,560); TF mode: **99.99%** | Fixed successor: **0.86%** exact (22 / 2,560; paired `−0.70 ± 1.58 pp`)<br>Matched GRU: **0.00%**<br>Learned recurrent guard + fixed experts: **96.68%** (2,475 / 2,560) | Stage C: 2,082 µs vs Fixed: 2,004 µs / Guard+experts: 1,267 µs | **Negative** — both arms recover hidden mode, yet fixed experts + small recurrent guard dominate; generating successors hurts. ([Report](results/memory/report.md)) |

---

## How to Read This Archive

Follow the chronological chain from initial hypothesis to final falsification:

1. **Proposal**: [Original research proposal](recursive_architectural_hypernetwork.md) — initial RAH concept, formalization, and CPU benchmark design.
2. **Scalar Regression & Dynamic Routing (Stages A & B)**:
   - [Initial experiments report](REPORT.md) · [Follow-up R1–R4 report](FOLLOWUP.md) · [Follow-up protocol](results/followup/protocol.md)
   - [Summary CSV](results/summary.csv) · [Paired differences CSV](results/paired.csv) · [All runs CSV](results/runs.csv)
3. **Three-Track Synthesis & Scalar Freeze**:
   - [Cross-track summary](RESEARCH.md)
   - **Track 1 (Scalar closeout)**: [Report](results/track1/report.md) · [Protocol](results/track1/protocol.md) · [SHA-256 Freeze Manifest (719 files)](results/track1/freeze.json)
   - **Track 2 (Compressed generation)**: [Report](results/track2/report.md) · [Protocol](results/track2/protocol.md) · [Measurements](results/track2/measurements.json)
   - **Track 2 Confound Closeout (Final nail)**: [Report](results/track2_confound/report.md) · [Pre-registered protocol](results/track2_confound/protocol.md) · [Summary CSV](results/track2_confound/summary.csv) · [Paired CSV](results/track2_confound/paired.csv)
4. **Compositional Transfer & Stage C Architectural Inheritance**:
   - **Track 3 (Visible-guard register task)**: [Stage C report](results/track3/inheritance.md) · [Stage C protocol](results/track3/inheritance_protocol.md) · [Baseline report](results/track3/baselines.md) · [Baseline protocol](results/track3/baseline_protocol.md)
   - **Hidden-Mode Register Study**: [Report](results/memory/report.md) · [Protocol](results/memory/protocol.md) · [Equal-previous-operator probe addendum](results/memory/probe_addendum.md)

---

## Repository Layout

Canonical training and evaluation scripts remain at the repository root so that all archived command lines in `REPORT.md`, `FOLLOWUP.md`, `RESEARCH.md`, and `results/*/protocol.md` remain exact and all 719 SHA-256 hashes in [`results/track1/freeze.json`](results/track1/freeze.json) stay byte-for-byte intact.

- **Stage A / B & Follow-Up**: `data.py`, `models.py`, `routing.py`, `diagnostics.py`, `assess.py`, `train.py`, `evaluate.py`, `gate.py`, `followup.py`, `run_a.sh`, `run_b.sh`, `run_support.sh`
- **Track 1 & Track 2**: `track1.py`, `track1_summary.py`, `track2.py`, `track2_confound.py`
- **Track 3 (Stage C)**: `track3_data.py`, `track3_baselines.py`, `track3_benchmark.py`, `track3_inheritance.py`, `track3_run_inheritance.py`
- **Hidden-Mode Register Study**: `memory_data.py`, `memory_models.py`, `memory_benchmark.py`, `memory_probe.py`
- **Verification Suite (`tests/`)**: unit tests for data determinism, analytic vs numerical gradients, straight-through hard routing, Track 2 confound FLOP/contraction checks, Track 3 & Hidden-Mode oracles/counterfactuals, SHA-256 freeze verification, and Markdown link integrity.
- **Archived Artifacts (`results/`)**: frozen protocols, per-seed checkpoints (`best.pt`), curves, CSVs, SVG plots, profiler traces, and serial timing JSONs.

---

## Reproduce

All experiments run on CPU only (no GPU required). Because archived runs write into `results/`, run full reproductions in a separate checkout or pass a custom `--output-dir` to preserve the frozen archive.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. Verify unit tests, oracle checks, 719 SHA-256 freeze hashes, and all Markdown links:
VECLIB_MAXIMUM_THREADS=1 python -m pytest -q
```

> **Note on PyTorch versions:** The original archived runs (Stages A/B, Track 1–3, Hidden Mode) used local Python 3.12 + PyTorch 2.15 CPU (`requirements.txt`). The Track 2 confound closeout ran on Python 3.12 + PyTorch 2.6 CPU. All tests and scripts run cleanly across standard PyTorch 2.x CPU builds.

### Reproducing individual phases

```sh
# Isolated smoke test (does not touch archived results/)
python train.py --model recursive,oneshot --seed 0 --steps 200 --device cpu --output-dir trial
python evaluate.py --results-dir trial

# Full Stage A / B / Support suite (writes into results/ — run in a clean copy)
bash run_a.sh && python gate.py && bash run_b.sh && bash run_support.sh
VECLIB_MAXIMUM_THREADS=1 python evaluate.py --results-dir results --benchmark

# Track 2 Confound Ablation (60 CPU fits + serial timing)
VECLIB_MAXIMUM_THREADS=1 python track2_confound.py check
VECLIB_MAXIMUM_THREADS=1 python track2_confound.py fit --workers 4
VECLIB_MAXIMUM_THREADS=1 python track2_confound.py measure
```

Exact commands for Track 1, Track 2, Track 3, and the Hidden-Mode study are documented in each phase's frozen `protocol.md` linked above.

---

## Key Takeaways for Future Work

1. **Always test hypernetwork gains against gain-matched and multiplicative-gating controls.** In Track 2, a seemingly dramatic 87% MSE reduction from rank-4 weight generation dissolved under surgical ablation: 51.9% came from a silent 2× output-scaling difference (`0.50` vs `0.25`), and the remainder was an explicit-coefficient degree-2 bilinear product (`L(z)@R(z)`) that vanished completely (`+0.9%` all-family, `−0.8%` sine, 0/5 wins) once tasks had to be inferred from support examples. Standard `swiglu_cond` matched its accuracy on support pairs at lower latency with zero weight generation.
2. **Never report soft-gate performance as evidence for hard architectural routing.** In Stage B, soft-trained width gates looked competitive under soft evaluation (`.07586` explicit, `.10635` support) while failing severely under hard deployment (`.10122` explicit, `.25815` support; width hardening caused 95% of the gap). Straight-through hard training closed the explicit gap, but still ran 5.9× slower than a cost-matched retrained fixed schedule and failed to beat it consistently (3/5 seeds).
3. **Separate "can represent state" from "needs generated weights to act on state."** In both visible-guard and hidden-mode register benchmarks, Stage C learned to use its architectural latent (and recovered the hidden mode at 99.99% teacher-forced accuracy), yet generating the successor update rule consistently trailed a compute-matched fixed successor (`12.34%` vs `12.77%` in Track 3; `0.16%` vs `0.86%` exact trajectories in Hidden Mode). Meanwhile, a tiny learned recurrent guard routing over fixed permutation experts solved `96.68%` of held-pair length-12 trajectories at almost half the latency — pointing toward **decoupling compact stateful control from fixed/structured primitives** rather than generating dense or factored transition operators on the fly.
4. **Explicit-context synthetic benchmarks can overstate dynamic architectures.** Every positive signal in this project appeared when exact task coefficients were handed to the controller (`Stage A` sine, `Stage B` ST routing, `Track 2` rank-4). Adding a realistic inference bottleneck (12 support pairs) or compounding closed-loop rollout horizon immediately erased hypernetwork advantages.

---

## License

Released under the [MIT License](LICENSE).
