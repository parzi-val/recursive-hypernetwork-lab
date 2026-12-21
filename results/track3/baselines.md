# Track 3 simpler baselines

The learned expert bank with the known parity guard reached **100% exact closed-loop trajectories** on every seed and split, including length 12 with a held-out operator pair. Its four independently trained affine operators used 1,088 permanent parameters and 512 estimated matrix FLOPs per step. The oracle and this control demonstrate that the currently exposed address, payload and paired record suffice to solve the task one step at a time. The guard is a supplied inductive bias, so the unstructured comparisons separately measure learning from the common encoding without embedding the parity rule. [Frozen baseline protocol](baseline_protocol.md)

## Accuracy

Five paired seeds. Percentages are means. Teacher-forced joint accuracy is measured per step using oracle observations. Closed-loop exact trajectory accuracy requires the model to recover the entire sequence of register and payload pairs using its own address to read each record.

| Model | Teacher joint, length 4 IID | Closed exact, length 4 IID | Closed exact, held pair 4 | Closed exact, length 8 IID | Closed exact, length 12 IID | Closed exact, held pair 12 | Guard pair joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| One-step MLP | 57.07 | 9.57 | 11.09 | 1.02 | 0.04 | 0.04 | 3.28 |
| Known-guard, learned experts | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Small shared recurrence | 57.18 | 9.30 | 10.23 | 1.09 | 0.04 | 0.31 | 8.75 |
| Stage C compute-matched recurrence | 62.99 | 14.96 | 16.95 | 3.09 | 1.05 | 0.98 | 11.72 |
| Dense generation compute-matched recurrence | 80.23 | 42.77 | 42.03 | 21.95 | 11.60 | 11.72 | 40.39 |
| Episode-frozen hypernetwork | 40.40 | 1.76 | 2.19 | 0.00 | 0.00 | 0.00 | 3.67 |
| Reveal-only hypernetwork | 65.16 | 17.46 | 17.27 | 3.55 | 0.51 | 0.66 | 16.02 |
| Stateful dense hypernetwork | 75.63 | 32.42 | 34.06 | 15.55 | 6.64 | 6.05 | 20.39 |

The wide recurrence and stateful generator both cost 41,728 estimated matrix FLOPs per step and have similar permanent parameter counts (21,264 vs 20,976). Wide recurrence had 5.66 ± 6.13 percentage points higher exact length-12 held-pair accuracy (paired mean ± sample SD). Four seeds favored recurrence. The paired differences were −2.93, +4.49, +6.84, +5.66 and +14.26 points. At length four IID the corresponding mean difference was +10.35 ± 10.77 points. Per-step teacher-forced accuracy for both wide recurrence and dense generation remained high at length 12 (81.98 and 77.10% on held-pair cases) while exact closed-loop accuracy dropped. The compound cost of choosing wrong future observations is visible in that gap.

The guard check covers 256 address pairs with identical record and payload, using the same initial latent in both branches. It omits pairs where both candidate operators produce the same payload. The learned expert bank solved all pairs. The unstructured models often made a mistake on at least one branch. The check evaluates causal use of the explicit guard input under an inference intervention.

## Stability and cost

Mid-rollout perturbation of the carried state on length-12 pair-free sequences. Values below show final joint accuracy and the frequency of changed final predictions under 15% signed RMS noise, averaged across seeds. All runs kept finite state on these trajectories. The one-shot generator's state holds both its computational latent and the initial generated weights, so its disturbance also changes its cached weights. Stateless models have no hidden state to perturb.

| Model | Final accuracy, clean | Final accuracy, noisy | Changed joint predictions | Permanent parameters | Matrix FLOPs/step | Generated scalars/step |
|---|---:|---:|---:|---:|---:|---:|
| One-step MLP | 6.95% | 6.95% | 0.00% | 2,640 | 5,120 | 0 |
| Known-guard, learned experts | 100.00% | 100.00% | 0.00% | 1,088 | 512 | 0 |
| Small shared recurrence | 6.37% | 6.21% | 5.74% | 3,936 | 7,680 | 0 |
| Stage C compute-matched recurrence | 8.40% | 8.28% | 5.12% | 7,128 | 13,952 | 0 |
| Dense generation compute-matched recurrence | 19.88% | 19.88% | 1.21% | 21,264 | 41,728 | 0 |
| Episode-frozen hypernetwork | 2.34% | 2.27% | 93.32% | 19,440 | 1,792 | 0 |
| Reveal-only hypernetwork | 14.88% | 14.69% | 13.52% | 18,928 | 37,632 | 272 |
| Stateful dense hypernetwork | 16.41% | 16.21% | 3.32% | 20,976 | 41,728 | 272 |

Episode-frozen generation costs 36,864 matrix FLOPs and 272 generated scalars once per rollout. Counting cost only per step understates its short-trajectory cost. The expert bank selects already learned parameters, with selected matrices and biases materialized by indexing. The generated-scalar metric excludes these copies and the operation's dispatch. Timing includes dispatch, environment reads and categorical decoding. Raw metrics record the 5% and zero-noise controls, per-step RMS and finite-state checks.

All 40 frozen CPU fits completed. Oracle replay, operator-pair partition, the fixed-record counterfactual, and baseline-gradient tests passed. See each model and seed directory for its validation curve and checkpoint. [Runner and replay code](../../track3_benchmark.py)

## A benchmark that requires carried memory

For a prospective benchmark, add an episode mode bit supplied as a cue only before the first operator step. Use `slot = (register % 2) XOR mode`. After each operator, toggle the mode for a designated subset of operator IDs. The environment withholds the current mode and the cue after initialization. Match two episodes with identical initial register, payload and first record, but opposite cues. Choose the two record operators so their images of the payload differ. A predictor that uses only the current record, register and payload must produce the same prediction for both and can get at most one right. The oracle with one bit of carried memory gets both. To disambiguate persistent memory from retaining the initial cue, also pair later histories with the same initial cue and current observation and opposite evolved mode. Use rejection sampling or construct them by composing valid prefixes, then verify both traces against the oracle.

Compare a fitted recurrent guard with the same expert bank, a generic parameter- and compute-matched recurrence, a fixed-successor architectural state, and full inheritance. Fit on short trajectories and hold out unseen operator pairs and longer horizons separately. The one-bit oracle gives a ceiling and a check on identifiability. Any new evidence for inheritance would have to exceed the comparable recurrent-memory controls. This design has no measured result in the current study.
