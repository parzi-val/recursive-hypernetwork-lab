# Recursive architectural generation · three-track study

At comparable cost, the tested Stage C model gained no advantage from generating its own architectural successor. The fixed successor matched its final accuracy, and ordinary recurrence produced more entirely correct trajectories. On scalar regression, rank-four weight generation produced the largest efficiency and accuracy gain, in both recursive and one-shot forms.

The study used the same assessment record and fixed protocols throughout. Three independent agents owned the tracks, and the coordinator implemented the inheritance model and completed the cross-track analysis. The protocols preceded evaluation. We completed 125 new fits on local CPU, without cloud execution. Results retain all five paired seeds in each comparison. [Prior research record](REPORT.md) · [Prior follow-up](FOLLOWUP.md)

## Track 1 · Scalar controls and freeze

- The explicit-context sine advantage survived a Fourier-matched ordinary recurrent baseline. Mean sine MSE was .12567 for recursive generation and .18851 for ordinary recurrence at similar parameters and matrix FLOPs. Four seeds favored recursion. The paired 95% interval spans zero.
- Support examples changed the result. Fourier recursive, one-shot and ordinary recurrent sine MSEs were .24220, .24183 and .24393, respectively. The recursive versus one-shot advantage failed to replicate.
- Dynamic straight-through routing scored .04380 versus .06501 for a retrained fixed schedule and .06252 for a retrained family-conditioned route bank. Dynamic won three of five pairs against the fixed schedule and five against the route bank. It missed the frozen dual-control directional requirement. Matrix costs matched within 0.043% per seed, while the fixed schedule ran about 5.9× faster on batch 128. The schedule came from a cost-matched route observed on training data. The family bank used train-only donor routes.
- The scalar benchmark is frozen. The manifest binds 719 files, including the original reports, code, existing checkpoints and new control artifacts. Their hashes verified after the control runs.

[Scalar closeout](results/track1/report.md) · [Protocol](results/track1/protocol.md) · [Freeze manifest](results/track1/freeze.json)

## Track 2 · Efficient generation

| Model | Overall MSE | Sine MSE | Learned parameters | Generated/query | Matrix FLOPs/query | Peak extra tensor memory, batch 128 | Batch 128, µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense feedback | .03497 | .12567 | 19,617 | 1,088 | 154,624 | 461 KiB | 308 |
| Rank-four feedback | .00438 | .01212 | 11,297 | 576 | 88,064 | 197 KiB | 276 |
| Rank-four one-shot | .00462 | .01348 | 11,297 | 576 | 88,064 | 486 KiB | 235 |
| Eight-basis feedback | .05992 | .22498 | 5,545 | 96 | 43,008 | 108 KiB | 277 |

Rank-four feedback beat the FLOP- and parameter-matched dense control on all five seeds. Rank-four one-shot also improved sharply, with nearly the same mean error as rank-four feedback. The feedback-only sine improvement in the rank-four comparison was .00135 absolute, or 10.05% relative, with four wins. It narrowly met the practical criterion and the paired interval spans zero. The basis feedback advantage over basis one-shot was 7.69%, below the 10% criterion. The basis representation lowered memory further, with worse MSE than full dense generation. The profiler measures tracked CPU tensor allocations above its preexisting baseline, with a single seed and batch 128. These are explicit-context outcomes.

[Efficiency report](results/track2/report.md) · [Protocol](results/track2/protocol.md) · [Measurements](results/track2/measurements.json)

## Track 3 · Architectural inheritance

The register benchmark verified the oracle, noncommuting order, held-out ordered pairs, guard counterfactuals and closed-loop addressing. All simpler models were fit before Stage C. Every learned model trained on four steps and was evaluated separately under teacher forcing and its own predicted reads at up to 12 steps.

| Model | Held-pair length-12 teacher-forced joint | Closed-loop final joint | Entire trajectory correct | Length-12 batch 128, µs |
|---|---:|---:|---:|---:|
| Known-guard expert bank | 100% | 100% | 100% | 952 |
| Matched recurrence | 64.92% | 8.36% | .98% | 1,176 |
| Wide recurrence | 81.98% | 20.94% | 11.72% | 1,754 |
| Fixed architectural successor | 43.10% | 12.77% | .16% | 1,701 |
| Generated architectural successor | 37.00% | 12.34% | .04% | 1,752 |

The architecture used separate computational and architectural latents. Gradients verified that the emitted successor rule affects later emitted computational weights. Freezing the architectural latent reduced Stage C’s final accuracy to 5.51%, and reduced the fixed successor’s to 4.65%. Both learned to use that state. The generated successor trailed its nearly compute-matched fixed counterpart by .43 ± 4.14 percentage points in paired final accuracy. It was less accurate under teacher forcing, ran slower, and had comparable sensitivity to state disturbances. Its terminal metric was higher than matched recurrence, but it fell short of the predefined effect size and had fewer correct trajectories.

A known-guard expert bank solved every tested episode at much lower cost. Its guard is a structural prior. With the full current observation, the true transition is already determined in one step. These outcomes constrain the case for architectural inheritance on this task and leave settings that require additional carried information open.

[Stage C results and stability checks](results/track3/inheritance.md) · [Baseline results and prospective benchmark](results/track3/baselines.md) · [Frozen Stage C protocol](results/track3/inheritance_protocol.md)

## Next discriminating experiment

Hide an episode mode that switches which operator the guard selects. Reveal the initial mode only as an episode cue, then update it deterministically as operators execute. Construct paired histories with the same current register, record and payload but opposite evolved modes. The correct next outputs must differ. This gives an oracle-verified case where the current observation alone is insufficient. Compare a learned recurrent guard with fixed experts, a generic matched recurrent model, a fixed architectural successor and generated architectural inheritance. Score mode recovery and exact closed-loop trajectories at held-out compositions and horizons. This benchmark is specified but unrun.

## Reproduce

Each track protocol contains the exact commands, seed groups, metrics and checkpoints. The scalar manifest is a record of the frozen run. For new scalar experiments, create separate output paths so the frozen artifacts remain reproducible. CPU latency captures this host and implementation. The resumed serial timings use the same inputs and device but a separate wall-clock session from training.

```sh
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m pytest -q
```
