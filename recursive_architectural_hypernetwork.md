# Recursive Task-Conditioned Neural Architecture Generation

## Codex handoff --- research hypothesis and minimum viable experiment

Status: conceptual proposal only; no implementation, measurements, or literature novelty verification yet. This document specifies a CPU-friendly first experiment. Working name: Recursive Architectural Hypernetwork (RAH).

## 1. Original idea

Can early neural layers encode architectural information that, conditioned on the task and intermediate computation, rolls out downstream layers, neurons, connectivity and weights? Rather than selecting a pre-existing network, construct the network while running inference. The output of one layer determines what the next layer even is.

A neuron normally has multiple incoming weights; the proposed generator controls both the transformation and its structure. The permanent learned model is a constructor of problem solvers, not necessarily a fixed problem solver. Think autoregressive decoding over computational transformations rather than tokens, or a learned computational graph compiler. Generated layers may themselves emit the information necessary to construct successors.

## 2. Formalization

Let x be an input, c optional task context, h_t the current representation, and g_t a layer specification. A fixed seed encoder initializes h_0 and g_0. At each step:

-   Decode g_t into a transformation F_t with generated parameters W_t, b_t, width, activation and optional connectivity.
-   Execute F_t on h_t to obtain h\_(t+1).
-   Produce g\_(t+1) and a halt decision from the current computation.
-   Repeat until halt or a hard depth limit; decode the final representation into y.

A practical first implementation uses a shared controller G(h_t, c, t) to generate the next transformation. This is a restricted version of the original idea: the controller itself is fixed. A stronger version generates both the data transformation and the architectural-output head of each layer, with only a fixed interpreter shared across steps. Distinguish these variants in all reports.

The task loss and compute cost can be jointly optimized: L = L_task + lambda \* C. Architecture generation overhead must count toward C, not just the generated network's FLOPs.

## 3. Related work (conceptual, not a verified literature review)

Hypernetworks generate parameters; dynamic networks and MoE select computation; adaptive computation time learns depth; neural architecture search searches structures; meta-learning learns adaptation; developmental neural programs generate structures. None of these descriptions establishes novelty of their combination. Search these areas, including recurrent hypernetworks, dynamic weight generation, conditional computation, neural program induction and graph-generating hypernetworks, before making novelty claims.

## 4. Quick test: CPU-friendly synthetic regression

Use PyTorch, Python, deterministic seeds, float32, no external datasets. Start with scalar regression, x sampled uniformly from \[-1,1\], plus a context vector describing the function. Families: affine, polynomial, sinusoidal, and piecewise-linear (e.g. sums of hinges). Randomize coefficients within bounded ranges; normalize target scale using training statistics only. Give all models identical context and inputs. For the first smoke test use family one-hot plus padded coefficient vector; this makes the task identifiable, but does not demonstrate autonomous task inference. Follow up with context consisting of 8--16 support (x,y) examples encoded by a shared DeepSets encoder, with no family labels. Keep support and query points distinct.

Use disjoint coefficient draws for train/validation/test, and optionally a separate compositional OOD split. Do not claim OOD generalization from random held-out points of the same functions. Generate data once per seed and reuse it across models.

### Stage A --- prove that incremental generation works

-   Seed encoder: input and context to hidden dimension D=16 or 32.
-   Shared controller: small MLP (e.g. hidden width 64), emits W_t (D x D), b_t, activation logits and optional width logits. Condition on h_t and context; optionally normalized step index. Use residual updates and scaled initialization for stability.
-   Start with fixed depth T=3 or 4, fixed width, smooth activation (tanh or SiLU). Generate full weights initially: D=16 means only 256 weights per step. Use batched matrix multiplication; do not create nn.Parameter objects in forward or detach generated tensors.
-   Verify finite nonzero gradients through every generation step and that changing h_t while holding context fixed changes generated W_t. Compare generated weights across inputs and steps. This verifies mechanics, not superiority.
-   Train with AdamW, lr 1e-3, batch 128, roughly 2,000 steps initially, validation every 100 steps. Tune only on validation. Use 3 seeds for smoke tests, 5+ for claims. Set CPU thread count explicitly; optional CUDA/MPS. Record actual runtime rather than promising a duration.

### Stage B --- allow architecture to change

-   Width choices: 4, 8, 16 (or 8, 16, 32 for D=32). Keep a padded maximum-width representation for training. Apply prefix masks to generated output channels and subsequent input channels. Use straight-through Gumbel-softmax or soft mixture of nested masks; anneal temperature and evaluate hard decisions. Mask residual paths too, so inactive channels cannot leak information.
-   Activation choices: identity, tanh, ReLU, sine. Use soft mixtures or straight-through categorical gates; evaluate hard selections. Include an activation-only ablation.
-   Adaptive depth: maximum 4--6 steps; use a differentiable halting distribution p_t = q_t \* product\_(j\<t)(1-q_j), with forced halt at final step. Train expected per-step prediction loss plus expected cost, then evaluate hard halting using a validation-selected threshold. Report both soft and hard metrics. A weighted mixture of outputs is not equivalent to a single halted graph.
-   Cost regularization: start lambda=0, then sweep e.g. 1e-4, 1e-3, 1e-2 after normalizing cost by a fixed reference. Log task loss and cost separately. Padded masking alone does not save real FLOPs; implement sliced hard execution for evaluation before claiming speedups.

### Stage C --- stronger recursive architecture

Generate a layer with two output heads: data state and successor genome. The current genome parameterizes both heads, and the architectural head emits the next genome. Use a compact latent genome and a fixed decoder/interpreter to avoid requiring a head to emit more parameters than it contains. Compare against Stage B's fixed controller. Test whether replacing the generated architectural head with a shared fixed head changes performance. This is closer to the original proposal, but not necessary for the first smoke test.

## 5. Baselines and controls

1.  Static MLP conditioned on the same input/context; match learned parameter count approximately and separately compare compute budgets.
2.  Shared recurrent transformation with adaptive depth; no generated weights.
3.  One-shot hypernetwork: generate all layer parameters from the initial input/context, without seeing intermediate states. Match generated layer capacity and generator budget as closely as practical; report differences.
4.  Context-only incremental generator: remove h_t from the generator but retain context and step index. Isolate feedback from intermediate computation.
5.  Fixed-width/depth recursive weight generator (Stage A); isolates dynamic architecture from dynamic weights.
6.  Optional fixed random or shuffled architecture decisions with matched average cost; controls for routing variation alone.

Use identical data, optimization budgets, evaluation splits and comparable tuning effort. Report learned parameter counts, generated parameter counts, generator and execution FLOPs, and wall-clock latency. Do not count generated parameters as permanent learned parameters. No baseline should receive less task information than the proposed model.

## 6. What would count as evidence?

Mechanical success: gradients reach the seed and generator, generated weights vary with intermediate state, hard graph execution matches the intended masks and halting decisions, and the model learns above a constant predictor.

Architectural success: hard width/depth/activation decisions vary reproducibly across tasks or inputs; variation is not merely random or driven by step index. Log per-family architecture distributions, expected versus actual cost, and performance when decisions are shuffled or fixed. Do not assume that sinusoids must choose sine or that harder tasks must choose deeper networks.

Scientific success: at comparable parameter or compute budgets, incremental generation improves held-out error or achieves equivalent error with lower cost than the one-shot and static baselines. Report mean/std across seeds and paired differences; a single favorable seed is not sufficient. Plot error versus cost across lambda values. If only dynamic weights help, report that rather than attributing gains to architectural growth.

Suggested exploratory target (not a guaranteed outcome): \>=10% relative held-out MSE improvement at comparable measured compute, or \>=20% lower measured compute at comparable MSE. Report uncertainty and raw numbers even if targets are missed. Negative results are useful.

## 7. Engineering and scaling caveats

A 4096 x 4096 matrix has 16,777,216 weights; generating all of them may cost more than executing them. Potential approaches: low-rank factors W=A B, learned basis mixtures, implicit weight functions, compact procedural genomes, shared decoders. A low-rank factorization with rank r needs roughly 2Dr generated values rather than D\^2. These approaches constrain expressivity and may move computation into the decoder; measure the full cost.

Other risks: unstable recurrent generation, exploding activations, gate collapse, premature halting, soft/hard mismatch, variable-shape batching overhead, compilation overhead, and a controller that solves the task itself. Avoid a direct context-to-output bypass in the main experiment; use matched bypasses if needed for baselines. Inspect whether generated layers are causally necessary via ablations. A fixed interpreter still defines a computational envelope; this is not unrestricted self-modifying code or proof of unbounded architecture growth.

## 8. Codex execution checklist

Create a minimal repository with README.md, requirements.txt, data.py, models.py, train.py, evaluate.py, tests/, and results/. Prefer plain PyTorch; no heavy frameworks. Provide a CLI for model, seed, steps, width, depth, lambda, device and output directory. Save configs, metrics CSV/JSON, checkpoints, and architecture traces. Plot learning curves, per-family decisions, error/cost Pareto curves. Include unit tests for tensor shapes, gradients, masks, deterministic data splits, forced termination and hard execution. Benchmark with warmup and synchronized device timing where appropriate; report batch-1 and batched latency separately.

Suggested commands (implement these interfaces, not existing commands):

``` sh
python -m pytest -q
python train.py --model recursive --seed 0 --steps 200 --device cpu
python train.py --model static --seed 0 --steps 2000 --device cpu
python train.py --model recursive --seed 0 --steps 2000 --device cpu
python evaluate.py --results-dir results
```

First run Stage A and its static/one-shot controls. Fix mechanical issues before enabling discrete gates. Run Stage B only after the smoke test passes. Do not silently change the hypothesis to make results look good. Keep a decision log of deviations, failures, and compute limitations. Finish with a short report answering: did it learn, did intermediate state causally affect generated transformations, did architectures specialize, and did recursion provide measurable benefit?

## 9. Longer-term direction

If the toy experiment succeeds, move to vector-valued tasks and compositional operators, then task-conditioned transformer blocks with variable attention/MLP structure, generated low-rank weights, and adaptive depth. Explore caching genomes for repeated tasks and amortizing generation cost. Do not extrapolate toy regression gains to LLM-scale inference without direct evidence.
