# Recursive generation follow-up

Four experiments sharpened the result. Recursive generation retained its sine advantage after both models received periodic features. Live feedback increased sensitivity to small state perturbations. Hardening width explained most of Stage B’s original error gap, and training with hard gates brought Stage B below Stage A’s mean error on the original explicit-context benchmark. Stage B still took 5.5× as long at batch 128. [Original report](REPORT.md) · [Frozen protocol](results/followup/protocol.md)

## R1 · Live feedback amplified perturbations

At step 2 or 3, we perturbed each query’s hidden state by 5% or 15% of its RMS in a seeded sign direction and its negative. Both rollouts started from the same changed state. One resumed live generation and the other replayed the weights and biases cached from the clean trajectory. Zero-noise replay reproduced the clean prediction, and the one-shot placebo produced the same output with either treatment.

| Metric on sinusoids | Live feedback | Clean replay |
|---|---:|---:|
| Squared prediction drift | .003397 | .001743 |
| Ground-truth MSE | .25061 | .24880 |

Live drift was 1.77–2.14× replay drift across the five seeds. Ground-truth error also rose on all five, by .00181 on average. The direction held at both perturbation scales and in all four families. This weakens local error correction as an explanation for the sine gain at these steps and scales. Clean replay has access to the unperturbed trajectory’s weights. It is a reference for isolating the consequences of regeneration under perturbation. The experiment leaves open how feedback responds to structured errors during ordinary execution. [Raw perturbation and placebo results](results/followup/perturb.json)

## R2 · The sine advantage survived a periodic input representation

Both architectures received either the raw query with six zero slots or the raw query with sin/cos features at frequencies 1, 4 and 7. Only the seed encoder saw the extra slots. Each arm had 19,617 learned parameters and 154,624 estimated matrix FLOPs. The periodic arm also evaluates six trigonometric functions. Five new seeds (10–14) share splits and minibatches across all four arms.

| Model | Input | Sine MSE ± SD | All-family MSE ± SD | Batch 128, µs |
|---|---|---:|---:|---:|
| One-shot | Raw | .27961 ± .03801 | .07410 ± .00927 | 263 |
| Recursive | Raw | .24513 ± .06288 | .06483 ± .01441 | 302 |
| One-shot | Fourier | .19141 ± .03747 | .05210 ± .00938 | 267 |
| Recursive | Fourier | .12567 ± .03699 | .03497 ± .00941 | 307 |

The periodic encoding cut one-shot sine error by 32%. Recursive sine MSE was still **34% lower** than one-shot with the same encoding and won all five pairs. The paired sine gap (one-shot minus recursive) was .03449 ± .04982 on raw inputs and .06573 ± .02998 with Fourier inputs. The interaction was +.03125 ± .04913, so the amount by which Fourier features increased the gap remains uncertain. The original raw sine result reproduced on average, with recursion winning four of five seeds. Fourier one-shot also beat raw recursive, which shows how much the input representation matters in this benchmark. The test used explicit function context and the known frequency range. A Fourier-matched ordinary recurrent control and support-context replication remain open. [Raw paired results](results/followup/periodic.json)

## R3 · Width hardening accounted for most of the Stage B gap

We replayed the original five λ = 0 checkpoints with forced depth four and let each combination form its own recurrent trajectory.

| Activation | Width | Test MSE ± SD |
|---|---|---:|
| Soft | Soft | .07550 ± .00918 |
| Hard | Soft | .07694 ± .00967 |
| Soft | Hard | .09989 ± .01636 |
| Hard | Hard | .10123 ± .01726 |

Hardening width alone added .02439 MSE, about 95% of the joint .02573 increase. Hardening activation alone added .00144. The interaction averaged −.00010. The original soft expected-halt error was .07586. The original hard selected-depth error was .10122, so forcing full depth had negligible effect on the comparison.

Swapping whole eight-query function blocks within each family preserved route counts and total estimated matrix cost. It increased mean MSE from .10122 to .14119, with losses on all seeds. Seed 2 contributed .15338 of the .19982 summed increase. This supports route dependence beyond family membership for these checkpoints. Co-adaptation of generated weights and routes could produce the same result. A retrained fixed-route control would test for a benefit over fixed architecture. [Gate and route replay data](results/followup/decompose.json)

## R4 · Hard-forward training recovered Stage B accuracy

Both training arms used the same width and activation head, depth four, original explicit splits and initial parameters. Both selected checkpoints on hard validation MSE every 100 updates. The treatment used argmax gates in the forward pass and the gradient of the soft gates in the backward pass. It uses the principle of straight-through categorical gradients with deterministic argmax and no Gumbel sampling. [Jang et al., §2.2](https://arxiv.org/html/1611.01144#S2.SS2)

| Model | Hard test MSE ± SD | Matrix FLOPs/query | Batch 1, µs | Batch 128, µs |
|---|---:|---:|---:|---:|
| Stage A, original checkpoint | .06772 ± .00430 | 154,432 | 106 | 326 |
| Stage B depth four, soft training | .16919 ± .06247 | 158,464 | 533 | 1,298 |
| Stage B depth four, straight-through | .04380 ± .02391 | 157,971 | 529 | 1,804 |

Straight-through improved hard MSE over the paired soft arm by .12540 ± .07049, clearing the predeclared .0127 threshold on each seed. Soft replay of the straight-through model scored .05301. Its training mode matched deployment and reversed the soft/hard error ordering. It also improved mean MSE over the original adaptive Stage B result of .10122. The new soft control scored worse than that historical checkpoint under this fixed-depth objective. Stage A remained the stronger comparator for cost and beat straight-through on one of five seeds. The paired Stage A difference was −.02392 ± .02622 in favor of straight-through.

Hard inference used the existing sliced implementation. Full width accounted for 57% of straight-through steps and 91% in the soft-trained control. Dense generation and grouping overhead remain. More width variation coincided with slower batch latency in this replay. Timings include the Python implementation and differ across routing patterns. The experiment tested width and activation together. It cannot attribute the recovery to one training gate or show that dynamic routes outperform retrained fixed routes. The support-context failure also remains unresolved. [Training curves, gate counts and serial timings](results/followup/hardtrain.json)

## Experiment selection and research direction

| Independent role | Proposal and disposition |
|---|---|
| First principles | Run matched clean-parameter replay after a state perturbation. R1 tested it. A controller-input detach arm would test credit assignment and was deferred. In the focused critique, the agent flagged clean replay’s access to unperturbed parameters. The result is scoped to relative sensitivity under the intervention. |
| Adversarial scientist | Challenge the sine gain with frequency features. R2 paired both models at equal matrix cost on fresh seeds. The simple representation explanation weakened. |
| Experimental engineer | Decompose width, activation and halt, then train on a hard forward pass. R3 and R4 tested both ideas. A retrained family-conditioned route bank was deferred. |
| Interdisciplinary explorer | Use a state-addressed operator benchmark to test whether generated weights help when the next computation depends on the current register. The design follows below. |

Dynamic recurrent weight generation has a close precedent in HyperNetworks §3.2. Shared depth recurrence and adaptive halting also have precedent in Universal Transformers. The scalar experiment measures a narrower comparison among implementations and inputs. [Ha et al., §3.2](https://arxiv.org/pdf/1609.09106#page=4) · [Dehghani et al., §§2.2 and 3.4](https://arxiv.org/html/1807.03819)

For a test of compositional transfer, start with an eight-way address register, an eight-dimensional payload, and a table of records per step. The interpreter reveals only the record at the current address. Each record offers two primitive transformations. A guard on the register chooses one, updates the payload and register, and thereby changes the next read. Use four fixed coordinate permutations for an oracle check. Applying permutations (1 2) then (1 2 3) to basis vector e₁ yields e₃. Reversing them yields e₁. This gives a direct order sanity check. Construct paired cases that clamp the visible record and payload and vary a valid guard bit so that the correct next operation changes.

Keep each primitive represented in training, hold out a balanced set of ordered adjacent primitive pairs, and score longer sequences as a separate test. Compare full feedback generation, generation from the revealed record alone, a compute-matched shared recurrent update, and a hard-routed bank of fixed learned primitives. The latter two can use the current register through the same shared interface. Record exact next-register accuracy under teacher forcing and exact closed-loop trajectory accuracy. The former distinguishes a bad operator from errors compounded by a wrong address. Force identical data availability and score batch-one and batch-128 costs. If the routed expert bank matches full generation on held-out pairs, use it as the simpler explanation for state-dependent routing. This benchmark is a design from the agent work and has no measured result here.

## Reproduction and accounting

Four independent agents submitted first-pass proposals in fresh contexts, with one focused follow-up critique. They shared the repository. The four frozen batches completed locally, including 30 new fits, 166 process-seconds of training summed across parallel jobs, and serial inference replay. Seven tests passed, including agreement between straight-through and hard forward passes and nonzero gradients to both categorical gates. Serial replay verified the new checkpoints within 1e−5 MSE. No evaluator launches failed. The artifact log retains the original Stage A and B results. The work stopped after the planned four batches. [Protocol and commands](results/followup/protocol.md) · [Evaluator](followup.py)
