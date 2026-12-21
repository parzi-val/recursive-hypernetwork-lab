# Track 2 Confound Ablation — Rank-4 One-Shot vs Surgical Controls

**PRE-REGISTERED VERDICT: CONFOUND EXPLAINED (HYPERNETWORK CLAIM FALSIFIED).** `rank4_oneshot` failed the pre-registered survival criterion. Observed drivers: explicit-context specificity (advantage does not survive 12-pair support-context Fourier inference).

[Frozen protocol](protocol.md) · [Implementation](../../track2_confound.py) · [Summary CSV](summary.csv) · [Paired CSV](paired.csv) · [Prior Track 2 report](../track2/report.md)

## 1. Explicit Fourier Context (Seeds 10–14)

| Arm | All-family MSE ± SD | Sine MSE ± SD | Affine | Cubic | Hinges | Params | Matrix FLOPs | Serial B1, µs | Serial B128, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_oneshot` | 0.06090 ± 0.00783 | 0.22835 ± 0.03155 | 0.00135 | 0.00765 | 0.00627 | 19,617 | 154,624 | 458.3 | 1086.5 |
| `dense_scaled` | 0.02927 ± 0.01349 | 0.09794 ± 0.04962 | 0.00192 | 0.00904 | 0.00818 | 19,617 | 154,624 | 455.3 | 1085.6 |
| **`rank4_oneshot`** | **0.00969 ± 0.00342** | 0.02976 ± 0.01186 | 0.00058 | 0.00453 | 0.00388 | 11,297 | 88,064 | 503.9 | 1030.8 |
| `half_static_rank4` | 0.02533 ± 0.00783 | 0.08682 ± 0.03021 | 0.00163 | 0.00652 | 0.00637 | 11,527 | 88,056 | 569.6 | 964.2 |
| `film_gated` | 0.05773 ± 0.00633 | 0.21233 ± 0.02243 | 0.00228 | 0.00875 | 0.00754 | 11,461 | 87,888 | 654.2 | 979.0 |
| `swiglu_cond` | 0.02423 ± 0.00712 | 0.08569 ± 0.02605 | 0.00107 | 0.00554 | 0.00460 | 11,577 | 88,160 | 504.6 | 992.1 |

### Paired Contrasts (`baseline − challenger`, positive favors challenger) — Explicit Context

| Contrast (Challenger vs Baseline) | Metric | Mean Diff ± SD | 95% Paired t-CI | Relative Δ | Wins | Clears ≥10% & ≥4/5 |
|---|---|---:|---:|---:|---:|:---:|
| `rank4_oneshot` vs `dense_oneshot` | all | +0.05122 ± 0.00697 | [+0.04256, +0.05987] | +84.1% | 5/5 | YES |
| `rank4_oneshot` vs `dense_oneshot` | sine | +0.19859 ± 0.02832 | [+0.16344, +0.23375] | +87.0% | 5/5 | YES |
| `rank4_oneshot` vs `dense_scaled` | all | +0.01958 ± 0.01389 | [+0.00234, +0.03683] | +66.9% | 5/5 | YES |
| `rank4_oneshot` vs `dense_scaled` | sine | +0.06817 ± 0.05155 | [+0.00416, +0.13218] | +69.6% | 5/5 | YES |
| `rank4_oneshot` vs `half_static_rank4` | all | +0.01565 ± 0.00837 | [+0.00525, +0.02605] | +61.8% | 5/5 | YES |
| `rank4_oneshot` vs `half_static_rank4` | sine | +0.05706 ± 0.03150 | [+0.01795, +0.09618] | +65.7% | 5/5 | YES |
| `rank4_oneshot` vs `film_gated` | all | +0.04804 ± 0.00840 | [+0.03761, +0.05847] | +83.2% | 5/5 | YES |
| `rank4_oneshot` vs `film_gated` | sine | +0.18257 ± 0.03006 | [+0.14525, +0.21989] | +86.0% | 5/5 | YES |
| `rank4_oneshot` vs `swiglu_cond` | all | +0.01454 ± 0.00739 | [+0.00536, +0.02372] | +60.0% | 5/5 | YES |
| `rank4_oneshot` vs `swiglu_cond` | sine | +0.05593 ± 0.02736 | [+0.02196, +0.08989] | +65.3% | 5/5 | YES |
| `dense_scaled` vs `dense_oneshot` | all | +0.03163 ± 0.01171 | [+0.01709, +0.04617] | +51.9% | 5/5 | YES |
| `dense_scaled` vs `dense_oneshot` | sine | +0.13042 ± 0.04303 | [+0.07699, +0.18385] | +57.1% | 5/5 | YES |
| `half_static_rank4` vs `dense_oneshot` | all | +0.03557 ± 0.01400 | [+0.01819, +0.05295] | +58.4% | 5/5 | YES |
| `half_static_rank4` vs `dense_oneshot` | sine | +0.14153 ± 0.05563 | [+0.07246, +0.21061] | +62.0% | 5/5 | YES |
| `film_gated` vs `dense_oneshot` | all | +0.00318 ± 0.01058 | [-0.00996, +0.01631] | +5.2% | 2/5 | NO |
| `film_gated` vs `dense_oneshot` | sine | +0.01602 ± 0.04084 | [-0.03469, +0.06673] | +7.0% | 2/5 | NO |
| `swiglu_cond` vs `dense_oneshot` | all | +0.03668 ± 0.00455 | [+0.03103, +0.04233] | +60.2% | 5/5 | YES |
| `swiglu_cond` vs `dense_oneshot` | sine | +0.14267 ± 0.02012 | [+0.11769, +0.16765] | +62.5% | 5/5 | YES |

## 2. Support Fourier Context — 12 Support Pairs (Seeds 10–14)

| Arm | All-family MSE ± SD | Sine MSE ± SD | Affine | Cubic | Hinges | Params | Matrix FLOPs | Serial B1, µs | Serial B128, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_oneshot` | 0.10539 ± 0.00931 | 0.24039 ± 0.02859 | 0.01976 | 0.11238 | 0.04904 | 22,689 | 193,792 | 600.4 | 1476.8 |
| `dense_scaled` | 0.10568 ± 0.00948 | 0.24240 ± 0.02803 | 0.02001 | 0.11074 | 0.04959 | 22,689 | 193,792 | 653.3 | 1520.4 |
| **`rank4_oneshot`** | **0.10450 ± 0.00944** | 0.24224 ± 0.02833 | 0.01822 | 0.10995 | 0.04757 | 14,369 | 127,232 | 641.2 | 1290.8 |
| `half_static_rank4` | 0.10534 ± 0.00957 | 0.24029 ± 0.02904 | 0.01916 | 0.11243 | 0.04947 | 14,625 | 127,488 | 613.5 | 1151.4 |
| `film_gated` | 0.10560 ± 0.00941 | 0.24133 ± 0.02894 | 0.01971 | 0.11260 | 0.04878 | 14,567 | 127,320 | 672.4 | 1251.5 |
| `swiglu_cond` | 0.10475 ± 0.00930 | 0.24064 ± 0.02847 | 0.01933 | 0.11002 | 0.04902 | 14,469 | 126,800 | 554.1 | 1192.4 |

### Paired Contrasts (`baseline − challenger`, positive favors challenger) — Support Context

| Contrast (Challenger vs Baseline) | Metric | Mean Diff ± SD | 95% Paired t-CI | Relative Δ | Wins | Clears ≥10% & ≥4/5 |
|---|---|---:|---:|---:|---:|:---:|
| `rank4_oneshot` vs `dense_oneshot` | all | +0.00090 ± 0.00115 | [-0.00053, +0.00232] | +0.9% | 4/5 | NO |
| `rank4_oneshot` vs `dense_oneshot` | sine | -0.00185 ± 0.00100 | [-0.00310, -0.00061] | -0.8% | 0/5 | NO |
| `rank4_oneshot` vs `dense_scaled` | all | +0.00119 ± 0.00163 | [-0.00084, +0.00321] | +1.1% | 3/5 | NO |
| `rank4_oneshot` vs `dense_scaled` | sine | +0.00015 ± 0.00148 | [-0.00168, +0.00198] | +0.1% | 2/5 | NO |
| `rank4_oneshot` vs `half_static_rank4` | all | +0.00084 ± 0.00146 | [-0.00097, +0.00265] | +0.8% | 4/5 | NO |
| `rank4_oneshot` vs `half_static_rank4` | sine | -0.00196 ± 0.00136 | [-0.00365, -0.00027] | -0.8% | 0/5 | NO |
| `rank4_oneshot` vs `film_gated` | all | +0.00111 ± 0.00096 | [-0.00009, +0.00230] | +1.0% | 5/5 | NO |
| `rank4_oneshot` vs `film_gated` | sine | -0.00092 ± 0.00157 | [-0.00287, +0.00103] | -0.4% | 2/5 | NO |
| `rank4_oneshot` vs `swiglu_cond` | all | +0.00026 ± 0.00107 | [-0.00107, +0.00159] | +0.2% | 3/5 | NO |
| `rank4_oneshot` vs `swiglu_cond` | sine | -0.00160 ± 0.00108 | [-0.00294, -0.00026] | -0.7% | 0/5 | NO |
| `dense_scaled` vs `dense_oneshot` | all | -0.00029 ± 0.00072 | [-0.00119, +0.00061] | -0.3% | 2/5 | NO |
| `dense_scaled` vs `dense_oneshot` | sine | -0.00200 ± 0.00077 | [-0.00296, -0.00105] | -0.8% | 0/5 | NO |
| `half_static_rank4` vs `dense_oneshot` | all | +0.00006 ± 0.00047 | [-0.00053, +0.00064] | +0.1% | 4/5 | NO |
| `half_static_rank4` vs `dense_oneshot` | sine | +0.00010 ± 0.00189 | [-0.00224, +0.00245] | +0.0% | 2/5 | NO |
| `film_gated` vs `dense_oneshot` | all | -0.00021 ± 0.00058 | [-0.00093, +0.00051] | -0.2% | 2/5 | NO |
| `film_gated` vs `dense_oneshot` | sine | -0.00094 ± 0.00081 | [-0.00194, +0.00007] | -0.4% | 1/5 | NO |
| `swiglu_cond` vs `dense_oneshot` | all | +0.00064 ± 0.00110 | [-0.00073, +0.00201] | +0.6% | 4/5 | NO |
| `swiglu_cond` vs `dense_oneshot` | sine | -0.00025 ± 0.00109 | [-0.00160, +0.00110] | -0.1% | 2/5 | NO |

## 3. Mechanistic Interpretation

- **Gain / init scaling confound (`dense_scaled` vs `dense_oneshot`)**: Matching `rank4_oneshot`'s `0.50` output multiplier (vs `0.25` in `dense_oneshot`) cut explicit all-family MSE by `51.9%` (`0.06090` -> `0.02927`, sine `0.22835` -> `0.09794`, 5/5 wins). Over half of the raw Track 2 dense-vs-rank-4 gap was a scaling mismatch.
- **Degree-2 bilinear controller product vs low-rank bottleneck (`half_static_rank4` and `swiglu_cond` vs `rank4_oneshot`)**: Making `left` a learned static parameter (`half_static_rank4`, linear in controller output, FLOP-matched within 0.01%) reverted explicit MSE to `0.02533` (sine `0.08682`), essentially tying FLOP-matched `swiglu_cond` (`0.02423`, sine `0.08569`, zero weight generation) and `dense_scaled` (`0.02927`). One-shot `film_gated` (`0.05773`) did not match `swiglu_cond`. Thus, on noiseless explicit coefficients, the residual gain of `rank4_oneshot` (`0.00969`, sine `0.02976`) comes specifically from combining the `0.50` output scale with a degree-2 bilinear product of two controller outputs (`L(z) @ R(z)`) acting on the Fourier state `h(x)` — not from the low-rank bottleneck.
- **Complete collapse under support-context Fourier inference**: Once coefficients must be inferred from 12 support pairs, every arm collapses to the same accuracy floor (`dense_oneshot` `0.10539`, `rank4_oneshot` `0.10450`, `half_static_rank4` `0.10534`, `film_gated` `0.10560`, `swiglu_cond` `0.10475`). `rank4_oneshot` improves only `+0.9%` over `dense_oneshot` (`+0.2%` over `swiglu_cond`) on all-family MSE, and is slightly worse on sine (`-0.8%` vs `dense_oneshot`, 0/5 wins; `-0.7%` vs `swiglu_cond`, 0/5 wins) while running slower than `swiglu_cond` (`1290.8 µs` vs `1192.4 µs` at B128).
- **Bottom line**: The Track 2 rank-4 anomaly is fully decomposed into (1) a 2× output-gain mismatch and (2) an explicit-coefficient bilinear interaction that disappears completely when tasks are specified by examples.

## 4. Execution Record

- Total fits completed: `60` (6 arms × 2 contexts × 5 paired seeds `10–14`), deterministic single-threaded CPU float32 PyTorch.
- All checkpoints reloaded and verified within `1e-5` of training-time held-out MSE across all four families and the aggregate prior to serial CPU timing.
- `serial_us1` and `serial_us128` report means of per-seed medians (10 warmups, 40 timed calls, arm order rotated by seed) collected serially after all training processes exited.
