# Track 2 – Efficient weight generation

Rank-four generation gave the lowest error in this explicit Fourier-context comparison. Both feedback and one-shot rank-four models were substantially more accurate than their dense counterparts. The residual benefit of feedback was small in absolute terms. The learned-basis model used the least memory and counted FLOPs, with higher error than full dense generation. [Frozen protocol](protocol.md) · [Implementation](../../track2.py)

## Held-out accuracy

Paired seeds 10–14 share data splits, minibatches, the Fourier seed encoding and the validation checkpoint criterion. Standard deviations are across the five model fits per arm. The full dense models are the original R2 checkpoints. The two narrow dense controls match the compressed models’ counted FLOPs within 0.2% and learned parameter counts within 1.2%.

| Representation | Generator conditioning | Overall MSE ± SD | Sine MSE ± SD | Affine | Cubic | Hinges |
|---|---|---:|---:|---:|---:|---:|
| Full dense | Feedback | .03497 ± .00941 | .12567 ± .03699 | .00174 | .00670 | .00578 |
| Full dense | One-shot | .05210 ± .00938 | .19141 ± .03747 | .00158 | .00778 | .00763 |
| **Rank four** | **Feedback** | **.00438 ± .00151** | **.01212 ± .00461** | .00043 | .00240 | .00255 |
| Rank four | One-shot | .00462 ± .00070 | .01348 ± .00256 | .00039 | .00226 | .00237 |
| Basis of eight | Feedback | .05992 ± .01111 | .22498 ± .04580 | .00129 | .00651 | .00689 |
| Basis of eight | One-shot | .06493 ± .00617 | .24371 ± .02568 | .00148 | .00760 | .00695 |
| Dense, rank budget | Feedback | .05560 ± .00985 | .20599 ± .04446 | .00206 | .00701 | .00735 |
| Dense, basis budget | Feedback | .07413 ± .00532 | .28472 ± .02081 | .00124 | .00615 | .00442 |

Rank-four feedback cut mean overall MSE by 87.5% versus full dense feedback and 92.1% versus the matched narrow dense control. Both paired improvements held on all five seeds. It cut mean sine MSE by 90.4% and 94.1% respectively. Rank-four one-shot also had 86.8% lower overall error than full dense feedback, and its average was only .00024 above rank-four feedback. The largest gain was shared by both conditioning strategies. The rank treatment changes the generated parameterization, its scaling, and how the two trainable factors combine. These measurements do not identify which of those properties yields the accuracy change.

| Family of generator | Paired sine MSE advantage of feedback ± SD | Relative to one-shot | Seeds favoring feedback |
|---|---:|---:|---:|
| Full dense | .06573 ± .02998 | 34.34% | 5/5 |
| Rank four | .00135 ± .00327 | 10.05% | 4/5 |
| Basis of eight | .01873 ± .02064 | 7.69% | 4/5 |

The rank-four comparison narrowly met the predeclared criterion of a 10% relative advantage and four wins. Its five sine differences (one-shot minus feedback) were .00103, .00408, .00279, −.00415 and .00302. Approximate paired 95% interval −.00270 to .00541, using a Student t interval with four degrees of freedom. The corresponding basis differences were .01317, .04375, −.00586, .00664 and .03594. The basis missed the relative threshold. Basis feedback beat its compute-matched narrow dense control on all five paired sine results, while losing to full dense feedback on all five. [Per-seed measurements](measurements.json) · [Paired contrasts](summary.json)

## Inference costs

| Generator | Permanent values | Generated/step | Generated/query | Generated payload at batch 128, KiB | Generator + application FLOPs | Peak extra at batch 128, KiB | Batch 1, µs | Batch 128, µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense feedback | 19,617 | 272 | 1,088 | 136.0 | 152,064 + 2,560 | 461.0 | 106.2 | 307.6 |
| dense oneshot | 19,617 | 272 | 1,088 | 544.0 | 152,064 + 2,560 | 828.5 | 88.6 | 267.1 |
| rank feedback | 11,297 | 144 | 576 | 72.0 | 86,528 + 1,536 | 196.5 | 105.1 | 276.1 |
| rank oneshot | 11,297 | 144 | 576 | 288.0 | 86,528 + 1,536 | 486.0 | 89.8 | 234.6 |
| basis feedback | 5,545 | 24 | 96 | 12.0 | 25,088 + 17,920 | 108.0 | 105.4 | 277.4 |
| basis oneshot | 5,545 | 24 | 96 | 48.0 | 25,088 + 17,920 | 326.0 | 85.5 | 253.5 |
| dense rank budget | 11,273 | 272 | 1,088 | 136.0 | 85,536 + 2,560 | 447.0 | 102.3 | 285.8 |
| dense basis budget | 5,611 | 272 | 1,088 | 136.0 | 40,392 + 2,560 | 437.5 | 99.7 | 267.3 |

Controller/application FLOPs count two per multiply-accumulate, with the seed and readout charged to application. Permanent parameters include the learned basis matrices. A temporary parameter is an emitted weight, factor, basis coefficient or bias scalar. Payload bytes describe the logical generated values available at once at batch 128. Feedback consumes one step at a time and one-shot retains all four steps. Peak extra bytes are separately measured from the PyTorch CPU allocation timeline on seed 10, above tracked preexisting allocations. They include intermediates and output tensors and exclude RSS, workspace outside the profiler and allocator reserves.

The rank form applies the factors successively. It avoids reconstructing the dense generated matrix. The basis form evaluates eight fixed projections and then mixes their outputs. Rank and basis reduce counted FLOPs by 43% and 72%, respectively. Rank feedback reduced peak extra tensor bytes by 57% compared with dense feedback. Basis feedback reduced it by 77%. [Raw memory traces](memory)

Rank-four feedback took 276.1 µs per batch of 128 versus 307.6 µs for dense feedback, a 10.2% reduction, while also lowering all-family and sine error. It met the frozen efficiency criterion on this host. Rank-four one-shot took 234.6 µs with .00462 all-family MSE. It provides a faster point with nearly the same mean error and a larger peak tensor allocation. Basis feedback took 277.4 µs despite roughly half the matrix FLOPs of rank-four feedback. Its all-family and sine errors exceeded the full dense reference. These CPU medians followed the training windows; per-call samples and profiler timelines are available in the raw artifacts.

## Execution record

Thirty fresh fits completed and all 40 measured checkpoints reproduced held-out MSE within 1e−5 for all four families and the aggregate. Controller contractions agreed with explicit matrix reconstructions. Generated parameters and learned basis tensors passed finite gradient checks. The two CPU training workers used one PyTorch thread each and their fit times sum to 106 process-seconds. The first measurement pass overlapped with the other tracks’ training. Its timings are kept as diagnostic results. [Contended measurements](measurements-contended.json)

Tests used the known frequency range and explicit task context. The protocol contains no support-context compressed arms, hardware transfer measurements, basis/rank sweeps or interpolation to exact wall-clock budgets. Relative effects among these five training seeds are descriptive. The rank parameterization earned follow-up on the same architecture comparison under a fresh task distribution. The basis remains a smaller-memory point with an accuracy cost against the dense reference.
