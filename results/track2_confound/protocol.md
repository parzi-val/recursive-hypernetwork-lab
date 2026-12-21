# Track 2 confound ablation protocol (pre-registered)

This study isolates the cause of the Track 2 rank-four one-shot accuracy jump on the explicit-context Fourier scalar benchmark (`.00462` vs `.05210` overall MSE, `.01348` vs `.19141` sine MSE) and tests whether any genuine hypernetwork advantage survives both surgical architectural controls and support-context task inference.

## Hypotheses and arms

Every arm shares the exact Track 1 / Track 2 scalar benchmark setup: width `16`, fixed depth `4`, `tanh` residual updates scaled by `1/sqrt(4)`, linear readout `16 -> 1`, and periodic query features (`sin`/`cos` at frequencies `1, 4, 7`) in the seed encoder (`QuerySeed` for explicit context; `SupportQuerySeed` plus shared DeepSets `mlp(2, 32, 32)` encoder for 12-pair support context).

Six arms are evaluated on **both** explicit Fourier context (`support=False`) and support Fourier context (`support=True`) across paired seeds `10–14`:

1. `dense_oneshot` (reference baseline): Dense one-shot generator (`hidden=64`), emitted weight scale `1 / sqrt(16) = 0.25`. Matches FOLLOWUP R2 / Track 1 / Track 2.
2. `dense_scaled` (gain/init-scale control): Identical to `dense_oneshot` except emitted weight scale `4 / sqrt(4 * 16) = 0.50`, matching `rank4_oneshot`'s output multiplier. Tests whether the Track 2 jump is a gain/init scaling artifact.
3. `rank4_oneshot` (Track 2 anomaly): One-shot rank-4 generator (`hidden=64`), emitting `left [16x4]`, `right [4x16]`, and `bias [16]`, applied sequentially with scale `4 / sqrt(4 * 16) = 0.50`. Matches Track 2 `rank-oneshot` on explicit context and extends it identically to support context.
4. `half_static_rank4` (low-rank vs bilinear control): Learned per-step static `left [4x16x4]` multiplied by one-shot generated `right [4x16]` + `bias [16]` with scale `4 / sqrt(4 * 16) = 0.50`, controller width matched analytically to `rank4_oneshot` matrix FLOPs (`hidden=103` explicit, `96` support; within 0.2% FLOPs). Linear in controller output — separates the rank-4 bottleneck from the degree-2 bilinear product of two controller outputs.
5. `film_gated` (one-shot FiLM control, zero weight generation): Shared residual MLP (`16 -> 64 -> 16`) modulated by one-shot generated FiLM `(gamma_t, beta_t)` (`hidden=58` explicit, `59` support; within 0.2% FLOPs and 1.5% parameters of `rank4_oneshot`). Update: `W2(SiLU((1 + gamma_t) * W1(h) + beta_t))`.
6. `swiglu_cond` (multiplicative gating control, zero weight generation): Shared SwiGLU residual block (`W_out(SiLU(W_gate(u)) * W_val(u))`) over `u = [state, context, t/4]` (`m=166` explicit, `109` support; within 0.35% FLOPs and 2.5% parameters of `rank4_oneshot`).

## Pairing, training, and timing

- Seeds `10–14`, disjoint `4,096 / 512 / 512` function splits, 8 queries per function, identical minibatch stream (`seed + 20000`) and initialization seed per pair.
- `2,000` AdamW updates at `lr = 0.001`, batch size `128`, deterministic single-threaded CPU PyTorch, validation every `100` updates, best checkpoint minimizing all-family validation MSE.
- After all training workers exit, reload every checkpoint, verify test MSE within `1e-5`, and collect serial CPU inference timings (`serial_us1`, `serial_us128`: 10 warmups, median of 40 calls, rotating arm order across seeds).

## Pre-registered verdict rule

Consistent with Track 1 and Track 2, a practical advantage requires **at least 10% relative MSE reduction AND at least 4 of 5 paired seed wins**:

- **Hypernetwork claim survives** only if `rank4_oneshot` meets this criterion on all-family MSE against **every** surgical control (`dense_scaled`, `half_static_rank4`, `film_gated`, `swiglu_cond`) on explicit Fourier context **AND** beats `dense_oneshot`, `film_gated`, and `swiglu_cond` on support Fourier context.
- **Confound explained** otherwise, with diagnostic attribution:
  - `dense_scaled` matches `rank4_oneshot` -> gain/init scaling confound.
  - `half_static_rank4` matches `rank4_oneshot` -> low-rank bottleneck regularization.
  - `film_gated` or `swiglu_cond` matches/beats `rank4_oneshot` -> multiplicative/bilinear conditioning confound (ordinary gating without weight generation explains the gain).
  - Advantage disappears under support Fourier context -> explicit-context artifact.

## Commands

```sh
VECLIB_MAXIMUM_THREADS=1 python track2_confound.py check
VECLIB_MAXIMUM_THREADS=1 python track2_confound.py fit
VECLIB_MAXIMUM_THREADS=1 python track2_confound.py measure
```
