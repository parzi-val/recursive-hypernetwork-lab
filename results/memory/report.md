# Hidden-mode register study

**Generating the architectural successor did not improve closed-loop transfer.** Stage C and the fixed successor both recovered the hidden mode on essentially every teacher-forced step. Stage C completed 4 of 2,560 held-pair length-12 trajectories, compared with 22 for the fixed successor. A recurrent guard with the exact routing rule and permutation experts completed 2,475. The added memory requirement distinguishes this benchmark from the earlier visible-guard test. [Frozen protocol](protocol.md) · [Prior study](../../RESEARCH.md)

## The task requires memory

The model sees the initial mode once. It must then track how selected operators change that bit. At each step, register parity XOR the current mode chooses one of two operators, which update the register and payload. Closed-loop evaluation reads the table at the model's predicted address. Teacher forcing supplies the oracle address and payload, while the latent state and later mode predictions stay model-generated. All models receive the same mode supervision during training.

The oracle reproduced short and long trajectories. Checks verified the 12 allowed training transitions and the four held-out ordered pairs. A probe contained 802 paired histories with identical initial cue, register and payload, and identical visible inputs at the final probe. Every pair had opposite evolved modes and different correct final payloads. A predictor using the current observation and a sticky initial cue cannot answer both. All tested implementations produced identical logits when the stored post-cue mode annotations were flipped during rollout. [Data](../../memory_data.py) · [Oracle and counterfactual tests](../../tests/test_memory_data.py) · [Model and rollout tests](../../tests/test_memory_models.py)

## Length and composition transfer

Means across five paired seeds, 20–24. Training used length four. The teacher-forced columns measure individual steps on held-pair length 12. Each closed-loop exact score requires the full address and payload sequence to be correct.

| Model | Held 12 teacher-forced mode | Held 12 teacher-forced joint | IID 4 exact | Held 4 exact | IID 8 exact | IID 12 exact | Held 12 exact | Held 24 exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sticky cue | 55.33% | 46.39% | 3.63% | 4.69% | 0.08% | 0% | 0% | 0% |
| Matched GRU | 98.43% | 56.53% | 9.65% | 8.01% | 0.63% | 0.12% | 0% | 0% |
| Learned guard, fixed experts | 99.53% | 99.61% | 100% | 100% | 99.26% | 95.98% | 96.68% | 84.96% |
| Fixed architectural successor | 100.00% | 57.42% | 13.59% | 12.77% | 2.58% | 0.55% | 0.86% | 0.04% |
| Generated architectural successor | 99.99% | 53.34% | 10.86% | 10.70% | 1.17% | 0.20% | 0.16% | 0% |

On the primary endpoint, generated minus fixed was **−0.70 ± 1.58 percentage points** (paired mean ± sample SD). The five differences were +0.20, 0, −0.20, −3.52 and 0 points. Generated minus GRU was **+0.16 ± 0.26 points**, with two wins and three ties. Both differences missed the +5-point and four-win thresholds. Generated inheritance also lost 2.73 points to the fixed successor on IID length four. Terminal accuracy on held-pair length 12 was 8.91% for the generated successor, 10.16% for the fixed successor and 2.70% for the GRU. Terminal accuracy can include recovery after an incorrect prefix.

The two inheritance models encoded mode even when a learned output transformation failed. At the oracle held edge, their teacher-forced joint accuracies were 46.88% and 50.39% for generated and fixed, respectively. Their autonomous joint accuracies at that timestep were 16.68% and 19.14%. Those are agreements on register and payload at the annotated step. Different operators can sometimes map the current values to the same outputs.

The structured model learned the mode transition from the initial cue and the operator it selected. It was given the XOR slot rule and exact permutation experts. Its result shows that a small recurrent guard suffices when the task decomposition is available. Among models that had to learn the output transformation, both inheritance arms and the GRU learned to represent the hidden bit, yet errors accumulated when they had to drive their own reads. The auxiliary mode supervision and fixed toy permutations are part of this result. [Per-seed results and checkpoints](.)

## Counterfactual probes

On all 802 pairs under teacher forcing, both inheritance arms recovered both modes on 100% of pairs. Both final outputs were correct on 17.08% for generated inheritance and 24.31% for the fixed successor, compared with 8.03% for the GRU, 0% for the sticky cue and 100% for the learned guard.

The independent audit identified a shortcut in the allowed-edge training split. If the last operator rules out one candidate from the current record, the other candidate is favored regardless of the mode. An exploratory replay filtered the existing probes to 360 pairs that also shared the immediately preceding operator. Both models still decoded both hidden modes correctly. Closed-loop exact paired accuracy below requires both complete trajectories to be correct, since a terminal-only comparison can otherwise include a different observed record caused by an earlier error.

| Model | Both modes, teacher-forced probe | Both outputs, teacher-forced probe | Both trajectories, closed loop |
|---|---:|---:|---:|
| Sticky cue | 0% | 0% | 0% |
| Matched GRU | 96.44% | 5.50% | 0.61% |
| Learned guard, fixed experts | 100% | 100% | 100% |
| Fixed architectural successor | 100% | 23.22% | 2.56% |
| Generated architectural successor | 100% | 15.44% | 1.94% |

[Exploratory protocol](probe_addendum.md) · [Per-seed probe outcomes](matched_probe.json)

## Stability and cost

All evaluated latent trajectories remained finite. On IID length 24, max observed clean RMS was .797 for generated inheritance and .800 for the fixed successor. Perturbing all carried components at the midpoint by 15% RMS changed 6.48% and 7.34% of terminal joint predictions, respectively. The corresponding rates were 14.30% for the ordinary GRU and 5.94% for the learned guard. That guard retained 83.24% exact trajectories after the 15% disturbance, versus 83.40% clean. The three generic recurrent models had zero clean exact trajectories on this split, so prediction flips are more informative than exact-accuracy change for them.

On held-pair length 12, freezing architectural state at initialization lowered Stage C terminal accuracy from 8.91% to 2.27%, and the fixed successor from 10.16% to 1.76%. Both mode decoders fell to 55.33% agreement with the oracle path. For Stage C, perturbing only the architectural state changed 5.98% of terminal predictions. Perturbing only the computational state changed 4.49%. For the fixed successor the rates were 7.11% and 4.96%. These replay effects demonstrate reliance on the learned architectural state. The retrained comparison gives no benefit to generating its successor rule.

| Model | Permanent parameters | Matrix FLOPs/step | Generated scalars/step | Length 4 batch 1 / 128, µs | Length 12 batch 1 / 128, µs |
|---|---:|---:|---:|---:|---:|
| Sticky cue | 7,038 | 13,728 | 0 | 171 / 439 | 491 / 1,235 |
| Matched GRU | 8,046 | 14,256 | 0 | 213 / 604 | 592 / 1,678 |
| Learned guard, fixed experts | 378 | 608 | 0 | 284 / 447 | 764 / 1,267 |
| Fixed architectural successor | 7,575 | 14,000 | 128 | 323 / 703 | 881 / 2,004 |
| Generated architectural successor | 7,546 | 14,048 | 248 | 346 / 718 | 988 / 2,082 |

Both inheritance arms cost 864 matrix FLOPs at initialization. Their shared tensors are initialized identically within each seed. The successor comparison changes the successor function class and optimization, including the generated arm's rank-two parameterization. The measured difference is for these implementations. The guard costs 32 matrix FLOPs at initialization. Its expert gathers and dispatch contribute to wall time and are outside the matrix estimates. Times are means of serial per-seed medians for entire trajectories.

## Execution record

The 15 baseline fits completed before the ten inheritance fits were evaluated. All 25 fits completed under the frozen plan, 93.5 summed process-seconds on the local CPU. All checkpoint replays reproduced the saved metrics before serial timing. All 20 tests passed. One agent implemented and tested the task generator, and an independent reviewer inspected the completed evaluator and motivated the exploratory equal-previous-operator check. [Baseline log](baselines.log) · [Inheritance log](inheritance.log) · [Evaluator](../../memory_benchmark.py)
