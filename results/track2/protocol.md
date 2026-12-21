# Track 2 protocol

This comparison tests whether the paired sine MSE benefit of intermediate-state feedback survives cheaper generated transformations. It also tests whether these cheaper representations produce an accuracy–latency improvement over dense Stage A and over dense generators with narrower controllers.

## Arms and hypotheses

The shared benchmark is the explicit-context Fourier arm of FOLLOWUP R2. Every model has state width 16, fixed depth four, tanh residual updates, the same scalar readout, and query sin/cos features at 1, 4 and 7 in the seed encoder. The controller receives the same eight task coefficients and labels, state and normalized step. For each compressed representation compare a feedback arm using the current state with an otherwise identical one-shot arm using the initial state. The one-shot model batches generation across all four steps.

- Dense, 64 controller hidden units, feedback and one-shot. Load the 10 original R2 Fourier checkpoints and replay their test scores and costs. The stored weights are unchanged.
- Rank four, 64 controller hidden units, feedback and one-shot. Emit factors A [16×4] and B [4×16] and a bias [16]. Apply B to the state and then apply A without constructing a 16×16 weight matrix. Multiply the product by fixed 4/sqrt(4×16) to reduce the initial amplitude difference from multiplying two generated factors.
- Eight learned basis matrices, 64 controller hidden units, feedback and one-shot. A bank of eight shared 16×16 matrices projects the state. Emit eight mixing coefficients and a 16-vector bias. Mix projected states with coefficients divided by sqrt(8). Initialize basis rows with independent normal entries of standard deviation 1/sqrt(16). The bank is included in permanent parameter counts.
- Dense feedback with 36 controller hidden units, matched to rank-four counted FLOPs at width 16. Dense feedback with 17 hidden units, matched to the learned basis. Both still generate a dense matrix and bias.

The resource-matched controls are chosen analytically before evaluation, by rounding the controller width to match the compressed arm's linear-layer and matrix–vector FLOPs. Hidden widths use no validation or test outcomes. The permanent parameter counts differ. Time-matched accuracy is assessed through measured inference Pareto comparisons. There is no exact elapsed-time retuning.

## Pairing and endpoints

Pair seeds 10–14 with R2 and use the original disjoint 4,096/512/512 function splits and eight queries per function. Reuse the original training seed and minibatch RNG per pair. Train the six new arms per seed for 2,000 AdamW updates at .001, batch 128, no early stopping. Choose the checkpoint minimizing all-family validation MSE measured every 100 updates. The test set is opened after checkpoint selection. Use deterministic float32 PyTorch, a single thread per process, at most two training processes, and fixed order reversed on odd seeds. Failed fits are logged and retained. Any technical correction and rerun will retain the original configuration and frozen metrics.

The primary accuracy contrast is per-seed one-shot minus feedback MSE on sine, aggregated as a mean and sample SD across the five seeds. Treat feedback as having a practically useful advantage within a representation if mean relative improvement is at least 10% and at least four seeds favor feedback. This rule describes these seeds. Report all-family and other family MSE, paired results against full dense feedback and the matched-FLOP dense controls, and all failures. Treat a compressed model as a useful efficiency point versus full dense feedback if its mean all-family MSE is within 10% relative, its batch-128 latency is at least 10% lower, and sine error remains within 10% relative. Exact threshold misses remain visible.

## Resource evaluation

Count all learned parameters and their fp32 bytes. Count temporary generated scalars per step and across one query, including generated bias. One-shot keeps all outputs for four steps available simultaneously. Feedback processes one step's generator output at a time under inference. Report logical generated output bytes at batch 128, excluding transformed weights, intermediates and allocator overhead. FLOP estimates count two FLOPs per multiply-accumulate through the seed encoder, readout, controller and application, including both rank projections or all eight basis projections plus their mixture. Report controller and execution FLOPs separately. Elementwise operations, scaling, dispatch and Fourier features are outside the matrix FLOP estimate.

Measure peak extra tracked CPU tensor bytes for one warmed batch-128 inference, by CPU profiler allocation timeline relative to its preexisting tracked bytes, on seed 10 of each model. Keep raw timelines. Skip unsupported profiler operations with the failure reason and keep the analytical payload counts, which answer a narrower memory question. Exclude RSS, allocator reserve and non-PyTorch workspace from the measured memory claim. Measure CPU wall latency at batch 1 and 128 after training exits, with the same input order, 10 warmups and 40 samples per case. Rotate model order by seed and archive samples, comparing model medians across seeds. Note overlapping external work or IPC contention. Restart full serial timing if another track is still training, subject to available local time.

## Commands and guards

1. `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track2.py check` verifies exact shape, numerical agreement with explicit dense reconstruction for both forms, finite gradients through generated values and basis, and dense FLOP matching within 1%.
2. `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track2.py fit` runs 30 fresh fits locally after the check, writing checkpoints and validation history under results/track2.
3. `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track2.py measure` replays all checkpoints, verifies prior dense and new fit MSE within 1e−5, profiles memory, benchmarks latency and writes raw and aggregate metrics.

Planned allowance is approximately three minutes for fit and one minute for profiling and timing, excluding contention and report writing. The protocol froze before inspecting new validation/test accuracy or collecting timings. No additional compression sweep is authorized by these comparison results.
