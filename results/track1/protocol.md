# Track 1 scalar control protocol

## Common design

Decide whether the scalar results justify a claim beyond the existing one-shot comparison and whether the discrete architecture itself adds value over a retrained prescribed route. Preserve the original records and freeze the scalar benchmark after these comparisons. Experiments use the same scalar data generator, held-out coefficient splits, target normalization, FP32, width 16, depth four, AdamW at .001, batch size 128, and 2,000 steps as the prior runs. Evaluate validation terminal MSE every 100 updates and keep the earliest minimum. Data and minibatch RNGs agree within a seed. Each repeat is a seed, with 4,096 train, 512 validation, and 512 test functions. Test metrics are computed after checkpoint selection. Report all-family and per-family MSE, means, sample SDs, and paired seed deltas. No selection on test and no extra seeds or tuning based on an observed effect.

Use CPU, deterministic Torch, one Torch thread and at most two training workers. Add one replay batch for serial latency with all workers stopped. Record 10 warmups and medians of 40 calls at batches 1 and 128, preserving historical first-query compatibility. Use the inherited matrix FLOP convention. Report parameters and FLOPs separately from timing, since elementwise functions and dispatch differ. Verify saved predictions on replay and separate an execution failure from a negative result.

## T1A · Fourier-matched ordinary recurrence

Run five parameter-matched shared recurrent controls with Fourier features at [1, 4, 7] on the seed input only. Compare with both incumbent R2 Fourier checkpoints on seeds 10–14 with the exact same queries, context and batch draws. Use `Solver("recurrent")` with its original cell dimensions. Train and score the final depth-four prediction so all models execute four residual updates. The halt output is unused. Recurrent matched capacity and FLOPs are within 2% of Fourier dense generation, and latency remains a measurement. The primary end point is paired sine MSE. Call a ≥10% relative decrease versus ordinary recurrence decision-relevant if its direction agrees across at least four seeds. Compare with one-shot and inspect all families for scope.

## T1B · Retrained fixed-route alternatives

Fit both controls afresh with R4’s fixed-four-step Stage B seed encoder, generator, parameter shapes, training budget, original splits and seeds 0–4. Train hard routes from step one. Use the original R4 straight-through checkpoints as donors and dynamic comparison. Access the donor only on each seed's training queries when prescribing routes.

- **Fixed schedule.** Collect full activation/width trajectories on training queries. From the observed complete routes choose the trajectory whose sliced matrix FLOPs are nearest the donor training mean. Break ties by frequency, then lexicographic order of activation/width sequence. Apply the same route to every query. Its only learned parameters after prescription are the ordinary Stage B weights. This is a strong equal-depth, near-equal-matrix-cost constant architecture control.
- **Family route bank.** Store donor route sequences grouped by training function family. Assign routes per family with an independent seeded permutation of train donor indices. Within a split this assignment depends on query position and explicit family only, independent of coefficient values and query coordinate. Train and validation/test use separate RNG streams. The train split matches family-conditioned route distributions exactly. Held-out splits sample without replacement from their train family banks. Schedule metadata remains fixed for each input across training and replay. This control can exploit the given family label and co-adapt to family-level route statistics. End-to-end generation still sees full context. The timing experiment supplies the predetermined schedule as an input and includes execution but excludes prior prescription and lookup from the bank.

Validate imposed route identity, exact training-bank route multiplicities, constant route identity across splits for the global arm, sliced/padded prediction agreement and held-out matrix cost within 2% of the donor as a comparison guard. R4 head weights for selecting activation, width, and halt are stored for dimensional matching, though the fixed controls ignore them. The primary end point is hard all-family MSE. A dynamic benefit of at least .0127 absolute MSE versus each matched-route control, in the same direction on at least four of five seeds, would be decision-relevant. The fixed controls use donor-trained routing as a prior. They are two matched alternatives, leaving separately optimized fixed architectures as a broader class.

## T1C · Fourier support-context replication

On seeds 10–14 train recursive, one-shot, and ordinary recurrent models in a 3 × 2 comparison crossing architecture with raw-padded or Fourier query features. Replace explicit task context with the existing 12 support pairs and train the same DeepSets encoder design in all arms. Append six zeros or six Fourier features to the seed encoder input only after assembling the query and encoded support set. Neither support representation supplies family tags or coefficients. Use the query's frequency features from T1A in all Fourier arms without tuning. The primary end point is paired sine MSE for Fourier recursive versus Fourier one-shot. Also compare ordinary recurrence and inspect aggregate MSE. A replication requires at least a 10% sine MSE decrease versus one-shot in the same direction on at least four seeds. The raw-padded arms isolate input representation within the support design, and the prior explicit arms anchor context shifts.

## Commands and record

From the repository root:

```sh
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track1.py verify
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track1.py fit
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track1.py measure
```

The fixed budget is 45 fits. Each fit writes its validation curve, seed, checkpoint and evaluation outcomes to this directory. The serial replay writes row-level checks and timing measurements. Model choices, split generator, prior checkpoint references and final results will be bound in a scalar freeze manifest. The protocol precedes any Track 1 executions.
