# Architectural inheritance on state-addressed composition

Stage C did not clear the frozen criterion. It reached **12.34%** final joint accuracy on held-pair length 12, compared with **12.77%** for the matched fixed successor and **8.36%** for ordinary recurrence at similar matrix cost. Only **1 of 2,560** Stage C trajectories was entirely correct. The learned expert bank with the known parity guard was exact on every trajectory. [Frozen Stage C protocol](inheritance_protocol.md) · [Baseline design and results](baselines.md)

## Mechanical checks and comparison

The oracle reproduced every recorded step in both evaluation modes. The order check verified noncommuting operators. Tests confirmed all 12 training edges and all four reserved ordered edges in their designated splits, with exactly one held edge per held-pair episode. The guard check enumerated 256 paired counterfactuals with record, payload and initial latent fixed while flipping the address bit. Closed-loop prediction determined both the next address read and the next payload. All 40 simpler baseline fits completed before Stage C was evaluated. [Benchmark tests](../../tests/test_track3.py)

The computational latent has width 16 and the architectural latent width 8. A shared fixed decoder uses the architectural latent and current observation to emit a rank-two affine computational map and another rank-two affine map for updating the architectural latent. Both maps execute as two factor products. The near-equal-compute ablation generates the same computational map and learns a fixed MLP for the successor. Both have separate evolving latents. Factorized computation matched an explicitly materialized map. Later emitted computational parameters had finite, nonzero gradients to earlier emitted architectural successor parameters. End-to-end loss gradients reached the same path. Both latent states stayed bounded in a 32-step mechanical rollout. [Model](../../track3_inheritance.py) · [Inheritance tests](../../tests/test_track3_inheritance.py)

Self-referential fast weights are adjacent work. Irie et al. use a weight matrix to produce ingredients for its own delta-rule update. This study tests a latent representation that emits two factored transitions through a fixed decoder. [Irie et al., ICML 2022](https://proceedings.mlr.press/v162/irie22b.html)

## Accuracy

Means are across five paired seeds. Teacher-forced results are joint per-step accuracy with oracle address and payload at each step. Closed-loop final accuracy scores only the terminal prediction. Exact trajectory accuracy requires both outputs at every step. All training used length-four teacher-forced rollouts and checkpoint selection on length-four validation.

| Model | IID 4 teacher-forced joint | IID 4 closed-loop exact | Held pair 4 closed-loop exact | IID 8 closed-loop exact | IID 12 closed-loop exact | Held pair 12 teacher-forced joint | Held pair 12 closed-loop final | Held pair 12 closed-loop exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One-step MLP | 57.07% | 9.57% | 11.09% | 1.02% | .04% | 57.39% | 6.95% | .04% |
| Known-guard expert bank | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Small recurrence | 57.18% | 9.30% | 10.23% | 1.09% | .04% | 58.88% | 6.05% | .31% |
| Matched recurrence | 62.99% | 14.96% | 16.95% | 3.09% | 1.05% | 64.92% | 8.36% | .98% |
| Wide recurrence | 80.23% | 42.77% | 42.03% | 21.95% | 11.60% | 81.98% | 20.94% | 11.72% |
| Episode-frozen generator | 40.40% | 1.76% | 2.19% | 0% | 0% | 37.28% | 2.11% | 0% |
| Reveal-only generator | 65.16% | 17.46% | 17.27% | 3.55% | .51% | 64.79% | 13.79% | .66% |
| Stateful dense generator | 75.63% | 32.42% | 34.06% | 15.55% | 6.64% | 77.10% | 15.47% | 6.05% |
| **Fixed architectural successor** | **44.63%** | **4.61%** | **4.10%** | **.59%** | **.04%** | **43.10%** | **12.77%** | **.16%** |
| **Generated architectural successor** | **38.87%** | **3.20%** | **2.77%** | **.31%** | **.08%** | **37.00%** | **12.34%** | **.04%** |

Held-pair length-12 final accuracy for Stage C minus the fixed successor was −.43 ± 4.14 percentage points, with seed differences +5.27, +.20, −3.52, −5.27 and +1.17. The difference versus matched recurrence was +3.98 ± 2.96 points, which missed the +5-point threshold, and exact trajectory accuracy was lower. At IID length four Stage C also missed the frozen final-accuracy guard, with 17.62% versus 20.16% for the fixed successor and 22.15% for matched recurrence. It answered 5.31% of guard counterfactual pairs correctly, versus 6.09% for the fixed successor, 11.72% for matched recurrence and 100% for the expert bank. Errors appeared even with oracle inputs, then compounded when the model selected its own reads.

## Measured cost

CPU timings are means of seed medians in separate serial windows on the same host. They cover entire closed-loop rollouts with environment reads and decoding. FLOPs count multiply-accumulates only. Generated scalars exclude activations and indexed copies of learned expert weights.

| Model | Permanent parameters | Matrix FLOPs/step | Generated scalars/step | Length 4 batch 1 / 128, µs | Length 12 batch 1 / 128, µs |
|---|---:|---:|---:|---:|---:|
| One-step MLP | 2,640 | 5,120 | 0 | 137 / 276 | 383 / 830 |
| Known-guard expert bank | 1,088 | 512 | 0 | 168 / 332 | 462 / 952 |
| Small recurrence | 3,936 | 7,680 | 0 | 153 / 332 | 423 / 992 |
| Matched recurrence | 7,128 | 13,952 | 0 | 153 / 401 | 424 / 1,176 |
| Wide recurrence | 21,264 | 41,728 | 0 | 153 / 582 | 443 / 1,754 |
| Episode-frozen generator | 19,440 | 1,792 | 0 | 187 / 443 | 512 / 1,307 |
| Reveal-only generator | 18,928 | 37,632 | 272 | 209 / 533 | 599 / 1,611 |
| Stateful dense generator | 20,976 | 41,728 | 272 | 217 / 539 | 787 / 1,711 |
| Fixed architectural successor | 7,509 | 13,968 | 128 | 256 / 601 | 704 / 1,701 |
| Generated architectural successor | 7,480 | 14,016 | 248 | 280 / 623 | 785 / 1,752 |

Both inheritance arms add 768 matrix FLOPs at initialization. Episode-frozen generation adds 36,864 matrix FLOPs and 272 generated scalars once per rollout. The cost-matched recurrent control is 33% faster than Stage C on length-12 batch 128. Wide recurrence takes essentially equal time at that operating point and has nearly twice the exact trajectory accuracy of stateful dense generation and far higher exact trajectory accuracy than Stage C.

## Stability and perturbation

Both Stage C arms were finite across all held-out rollouts. The largest tracked clean latent RMS on IID length 12 was .852 for Stage C and .779 for fixed successor. The bounded update rules constrain possible state growth. They still permit prediction sensitivity.

| IID length 12 | Clean final accuracy | Final accuracy at 5% noise | Final accuracy at 15% noise | Final flips at 5% / 15% |
|---|---:|---:|---:|---:|
| Fixed successor | 11.68% | 11.88% | 12.19% | 3.16% / 9.06% |
| Generated successor | 11.17% | 11.17% | 11.29% | 3.32% / 8.83% |

The zero-noise placebo reproduced the same decoded predictions. Accuracy averages barely moved, even when predictions changed. At this baseline error rate, a noisy prediction can become correct about as often as a correct one becomes wrong.

On held-pair length 12, holding the architectural state at its initial value lowered Stage C final accuracy from 12.34% to 5.51%, with 83.79% of terminal outputs changed. It lowered fixed-successor accuracy from 12.77% to 4.65%, with 88.87% changed. Perturbing only the Stage C architectural state by 15% RMS changed 7.11% of terminal predictions, versus 4.22% when perturbing only the computational state. For the fixed successor the rates were 7.62% and 5.23%. These perturbations are normalized within each latent and diagnose sensitivity under this intervention. Both trained models use the architectural state. The matched training comparison gives no benefit to generating its transition. [Intervention data](inheritance_interventions.json)

A known-guard routed model has the correct one-step decomposition built in. Its ceiling result demonstrates that the task is locally solvable by a simpler architecture with that prior. The learned unstructured controls did not have the same prior. The weaker performance of Stage C against its fixed-successor ablation remains a direct comparison under matched information and similar cost.

All 50 Track 3 checkpoints completed. Serial replay reproduced stored closed-loop scores, and the targeted replay verified the held-pair scores before interventions. The workers hit a usage limit during write-up. Existing checkpoints and measurements were recovered, and the coordinator completed the remaining timings and diagnostics locally. [Stage C training log](inheritance_training.log) · [Frozen evaluator](../../track3_benchmark.py)
