# Scalar benchmark closeout

Recursive generation decreased Fourier sine MSE versus ordinary recurrence by 33% with explicit function context. Its advantage against one-shot disappeared when models inferred the task from support examples. Dynamic Stage B beat a retrained family-matched route bank on all five seeds and a retrained fixed schedule on three. The fixed schedule result leaves the advantage over fixed routing uncertain. These comparisons close the scalar benchmark. [Protocol](protocol.md) · [Prior scalar results](../../REPORT.md) · [Follow-up results](../../FOLLOWUP.md)

## Explicit Fourier features

Five paired seeds (10–14), with identical task context and Fourier features in the seed encoder. MSE entries are mean ± sample SD. FLOPs count two operations per matrix multiply-accumulate.

| Model | All-family MSE | Sine MSE | Stored parameters | Matrix FLOPs |
|---|---:|---:|---:|---:|
| One-shot | .05210 ± .00937 | .19141 ± .03747 | 19,617 | 154,624 |
| Ordinary recurrence | .05361 ± .01466 | .18851 ± .06032 | 19,769 | 152,816 |
| Recursive generation | .03497 ± .00941 | .12567 ± .03699 | 19,617 | 154,624 |

The sine paired difference, recursive generation minus ordinary recurrence, was −.06284 ± .05609 with a descriptive 95% paired t interval of [−.13249, .00681]. Recursion improved four seeds and the relative mean improvement crossed the predeclared 10% threshold. All-family MSE improved on all five seeds by .01864 ± .01424. The control used the existing shared recurrent cell and learned readout, with a fixed four-step training and inference objective. Its halt output is dormant. It stores 152 more parameters than recursive generation, with 454 of its stored values attributed to the dormant halt output row.

## Retrained routes

Both controls reinitialized and trained the original hard Stage B generator from scratch on the original seeds 0–4. The donor checkpoint’s **training** routes provided the schedule prior. The fixed schedule was a single complete route chosen for matrix-cost proximity. The family route bank independently assigned complete donor routes within family, with no use of the recipient coefficients or query coordinate for route assignment. The model generating weights still received full context and intermediate state.

| Routing policy | Hard MSE | Sine MSE | Stored parameters | Mean matrix FLOPs |
|---|---:|---:|---:|---:|
| Fixed schedule | .06501 ± .02489 | .24582 ± .10293 | 20,041 | 157,958 |
| Family route bank | .06252 ± .02808 | .22960 ± .11599 | 20,041 | 157,966 |
| Dynamic straight-through | .04380 ± .02391 | .16005 ± .09820 | 20,041 | 157,971 |

Dynamic minus family bank was −.01873 ± .01387 across five seeds (95% paired t interval [−.03595, −.00151]). Dynamic minus fixed schedule was −.02122 ± .03138 ([−.06018, .01775]), favoring fixed on seeds 0 and 3. Both mean reductions cleared .0127, but the fixed schedule comparison missed the required four-seed directional agreement. Each matched estimated cost on every seed within 0.043%, comfortably inside the 2% guard. Both prescribed-route arms retain 520 unused gate-output parameters for matching checkpoint dimensions. The dynamic fit leaves the 65 halt-output parameters dormant. The route bank controls for family-level route statistics, while the single schedule tests a retrained constant route at the same cost. The latter was selected by cost and route frequency. A validation architecture search could provide a stronger constant-route baseline.

## Support-context replication

The model receives twelve support pairs in place of the family label and coefficients. Six zero slots make the raw and Fourier seed encoder dimensions match. The DeepSets support encoder sees the same raw support pairs across arms and learns jointly. Results use seeds 10–14.

| Model | Query features | All-family MSE | Sine MSE |
|---|---|---:|---:|
| One-shot | Raw padded | .10540 ± .01010 | .24098 ± .03064 |
| One-shot | Fourier | .10556 ± .00959 | .24183 ± .03003 |
| Ordinary recurrence | Raw padded | .11022 ± .00941 | .24330 ± .02932 |
| Ordinary recurrence | Fourier | .10873 ± .00892 | .24393 ± .02750 |
| Recursive generation | Raw padded | .10487 ± .00937 | .24177 ± .02931 |
| Recursive generation | Fourier | .10516 ± .00953 | .24220 ± .02937 |

Fourier recursive generation minus Fourier one-shot sine MSE was +.00037 ± .00168, with only seed 10 favoring feedback. This missed both preregistered replication criteria. Fourier features changed mean sine error by less than .001 for every architecture in this support setting. Fourier recursion did lower aggregate MSE versus ordinary recurrence by .00357 ± .00088 across these seeds. The support-context controllers used between 22,663 and 22,689 stored parameters and between 191,696 and 193,792 matrix FLOPs. The large explicit-context sine effect therefore depends on the task information supplied here.

## Serial CPU latency

The table reports mean per-seed medians on the same host in a serial timing window. Batch-one timing uses the first held-out query, as in the original benchmarks. Stage B columns show actual sliced dispatch and the separately measured padded implementation. Fixed schedules include inference with the preassigned route and exclude route-bank lookup. The analytic matrix-cost estimates use the shared readout-per-step convention, even when sliced fixed-route evaluation needs only the last readout.

| Context or route test | Model | Batch 1, µs | Batch 128, µs | Padded batch 128, µs |
|---|---|---:|---:|---:|
| Explicit Fourier | One-shot | 89 | 270 | 272 |
| Explicit Fourier | Ordinary recurrence | 118 | 590 | 582 |
| Explicit Fourier | Recursive generation | 107 | 309 | 309 |
| Stage B routing | Dynamic straight-through | 535 | 1,819 | 519 |
| Stage B routing | Family route bank | 439 | 1,939 | 513 |
| Stage B routing | Fixed schedule | 126 | 309 | 516 |
| Support Fourier | One-shot | 108 | 432 | 427 |
| Support Fourier | Ordinary recurrence | 136 | 649 | 654 |
| Support Fourier | Recursive generation | 126 | 482 | 478 |

## Record and freeze

The 45 new fits took 243 summed process-seconds and ran locally with two concurrent workers. Stage B routes were checked for family-bank multiplicity, prescribed-route identity, and padded/sliced equivalence. The final replay verifies earlier checkpoints on their original held-out predictions too. Per-run directories preserve curves, held-out errors, checkpoints and control schedules. The comparisons supply one shared scalar reference for efficient-generation research. They leave architectural inheritance and generalization to unseen operator chains to the separate register task. The freeze binds the scalar sources, earlier experiments and closed control record with SHA-256 hashes.

[Training log](training.log) · [Raw replays and timings](measurements.json) · [Paired statistics](summary.json) · [Freeze manifest](freeze.json)
