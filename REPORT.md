# Does recursive generation help?

[Follow-up experiments on periodic inputs, state perturbations and hard gates](FOLLOWUP.md)

**Only in a limited comparison.** With family and coefficients supplied, Stage A reduced test MSE by 14.2% against one-shot generation at identical estimated matrix cost. All five paired seeds improved. The gain came entirely from sinusoids. It disappeared with support examples, and an ordinary recurrent control had slightly lower mean error on explicit context. Hard architectural choices increased error and latency.

## Mechanical evidence

The initial three tests and all nine 200-step runs passed before enabling Stage B. Across seeds 0–2 the training-mean predictor scored 0.98782, static 0.17490, one-shot 0.13336 and recursive 0.12109. Repeating recursive seed 0 reproduced the training curve exactly. The final six tests include a float64 central-difference check of a first-step generated weight. All training used float32.

All four generated matrices, the seed encoder and both controller weight tensors received finite nonzero loss gradients. Across the five explicit-context Stage A checkpoints, the smallest generated-matrix gradient norm was 0.01352 on the diagnostic batch. Each successor matrix depended on the previous matrix through the state. Changing the state at fixed context changed emitted weights, as did changing the query on the same function. Feeding the initial state to the trained generator at every step raised mean test MSE from 0.06772 to 0.20910. Skipping all generated updates raised it to 0.91199. These interventions establish reliance on feedback in the trained model. A separately trained one-shot model is the fairer comparison for accuracy.

## Five paired seeds, 2,000 updates each

Entries show held-out normalized MSE ± sample SD. Both latency columns use explicit context and give the mean of per-seed median CPU microseconds for the entire batch. Parameter counts are permanent learned values. The static models separately approximate the parameter or matrix compute budget.

| Model | Explicit context | 12 support pairs | Parameters | Batch 1 | Batch 128 |
|---|---:|---:|---:|---:|---:|
| Static, parameter match | .08848 ± .00595 | .11119 ± .00324 | 19,286 | 21 | 104 |
| Static, compute match | .08405 ± .00494 | .10685 ± .00353 | 76,225 | 27 | 163 |
| Shared recurrent | .06469 ± .02063 | .11041 ± .00297 | 19,673 | 134 | 647 |
| Context-only generator | .08064 ± .00382 | .10529 ± .00475 | 18,497 | 110 | 331 |
| One-shot | .07889 ± .00272 | .10411 ± .00430 | 19,521 | 89 | 275 |
| **Stage A** | **.06772 ± .00430** | **.10477 ± .00431** | 19,521 | 106 | 326 |
| Activation only, hard | .07564 ± .01407 | .11955 ± .00363 | 19,781 | 495 | 970 |
| Stage B, hard, λ = 0 | .10122 ± .01726 | .25815 ± .12740 | 20,041 | 526 | 1,429 |

Stage A minus one-shot was −.01117 ± .00412 with labels and +.00066 ± .00133 with support pairs. Against the compute-matched MLP the explicit difference was −.01634 ± .00722. Against recurrence it was +.00303 ± .02186, with recurrence winning three seeds. Five seeds leave substantial uncertainty. The 10% exploratory error target was met against one-shot and the larger MLP by estimated FLOPs. Stage A took about 19% longer than one-shot at batch 128 and twice as long as the larger MLP. These results do not demonstrate a gain at equal wall time.

| Explicit family | Stage A | One-shot | Recurrent | Stage B, λ = 0 |
|---|---:|---:|---:|---:|
| Affine | .00292 | .00116 | .00349 | .01670 |
| Cubic | .01268 | .01190 | .01093 | .01496 |
| Sinusoidal | .24703 | .29788 | .23579 | .34245 |
| Hinges | .00825 | .00462 | .00854 | .03079 |

## Stage B failure analysis

Soft error is expected per-step squared error under the halt distribution with mixed gates. Hard error uses one route per query. Expected and hard costs below are estimated thousands of matrix FLOPs per query, including dense generation.

| λ | Soft MSE | Hard MSE ± SD | Mean depth | Expected cost | Hard cost |
|---:|---:|---:|---:|---:|---:|
| 0 | .07586 | .10122 ± .01726 | 3.9998 | 156.94 | 158.49 |
| .0001 | .07587 | .10129 ± .01736 | 3.9938 | 156.93 | 158.26 |
| .001 | .07586 | .10147 ± .01714 | 3.9933 | 156.82 | 158.23 |
| .01 | .07780 | .10851 ± .03010 | 3.9595 | 153.68 | 156.87 |

Depth nearly collapsed to the maximum. The largest penalty cut estimated hard cost by only 1.0% versus λ = 0 and increased MSE. Sliced and padded hard predictions agreed within 1.2e−7 across all runs. With support examples the full model went from .10635 soft to .25815 hard, reaching .47508 hard on seed 3. Even activation-only went from .06281 soft to .07564 hard with explicit context. Reporting only the soft result would reverse its comparison with Stage A.

Width did specialize by family. At λ = 0, full width was used on 72.2% of executed sinusoidal steps versus 98.3%, 100.0% and 97.9% for affine, cubic and hinges. Sinusoids had the lowest full-width fraction on all five seeds. The family label was available, and this association does not show autonomous discovery of task structure. Shuffling complete routes across test queries preserved aggregate routing cost and increased explicit hard MSE to .23439. Using validation-modal decisions and depth gave .24691. Routing mattered to this trained model, yet its original error still exceeded Stage A. With support pairs, fixing activation-only routes even improved MSE from .11955 to .11358.

[Learning curves](results/explicit-2000-16x4-learning.svg) · [Family decisions](results/explicit-2000-16x4-dynamic-0.svg) · [Cost sweep](results/explicit-2000-16x4-sweep.svg) · [Measured latency](results/explicit-2000-16x4-latency.svg) · [All summaries](results/summary.csv) · [Seed differences](results/paired.csv)

## Decision and failure log

- The workspace started empty. Network installation failed and cached PyTorch 2.16 aborted on import with an Xbyak error. Local Python 3.12.16 and PyTorch 2.15 worked on CPU. No Colab or external training data was needed. All 104 checkpoints replayed within 1e−5 MSE. The 95 longer training loops totaled 1,067 process-seconds of elapsed timings summed across overlapping jobs. Stage A explicit averaged 6.86 seconds per seed. Serial replay timings are preferable for inference comparisons.
- Each seed used 4,096 training, 512 validation and 512 test functions, balanced across families, eight queries each. Coefficients were drawn uniformly in [−1,1], with sine frequency mapped to [1,7]. Normalization used training queries only. Support runs replaced labels and coefficients with 12 distinct-from-query pairs and a jointly trained DeepSets encoder of identical design across models. Only λ = 0 was run for support context. This tests held-out functions within the sampling distribution.
- AdamW at .001, batch 128, one PyTorch thread, validation every 100 updates, seeds 0–4. Stage A used width 16, depth 4, tanh residuals and a 64-unit controller. One-shot applies the same generator in parallel at the initial state. Context-only omits 16 controller inputs. The recurrent control enlarges its shared hidden layer to match learned capacity. All receive the same task information through their input encoder.
- Stage B anneals soft routing temperature from 1.5 to .25. Checkpoints minimize validation expected loss plus normalized expected cost at .25. The cost reference is the full dense route. Hard halt thresholds .25, .5, .75 and .9 were selected on validation MSE with a normalized depth penalty for penalized runs. Depth approximates relative cost for this selection because generation dominates. The last step forces termination. The support failure and seed variability were retained without test-driven retuning.
- Matrix estimates count two FLOPs per multiply-accumulate, including encoders and readout. They exclude elementwise, indexing and dispatch overhead. Stage A and one-shot each emit 1,088 temporary weights and biases per query and use 152,064 generator plus 2,368 execution FLOPs. B still emits dense matrices plus gate logits, even for narrow steps. Sliced timing includes grouping and route selection. Recurrent timing includes padded evaluation through step four although its cost estimate uses selected depth. No speedup is inferred from masking.
- This is a fixed-controller experiment. Stage C, compositional OOD evaluation and novelty claims are outside these results.
