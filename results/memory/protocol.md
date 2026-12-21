# Hidden-mode register experiment

This protocol precedes model fitting and evaluation. It follows the benchmark proposed in the three-track study. The decision is whether a generated architectural successor improves compositional and length transfer once current observations are insufficient. The strongest generic comparisons are a fixed successor and ordinary GRU at similar matrix cost. A learned guard with fixed experts tests whether knowing the task decomposition is sufficient. The initial cue and all observable data are identical across arms.

## Environment and validity checks

Use the four Track 3 permutations and eight register and payload values. From the current register q, read the two-operator record at table[t,q]. Choose slot (q mod 2) XOR mode. Apply the selected permutation to both register and payload, then toggle mode if the operator ID is 1 or 3. The model receives the starting mode once as a one-hot cue. At later steps it receives its current register, payload and one record. The evaluator retains oracle modes for targets and scoring. It never feeds the oracle mode at a later step, even during teacher forcing.

As in Track 3, exclude cyclic ordered edges (i,(i+1) mod 4) in training and insert exactly one on held-pair trajectories. Test pair-free lengths 4, 8, 12 and 24 and held-pair lengths 4, 12 and 24. Use an independent generator for each split and each seed. Check exact oracle rollouts, including closed-loop next reads. At the initial observation, flip only the cue and require the oracle to change its prediction when the two operations have different effects. At a later probe, use two valid histories with the same initial cue and same final observation, opposite evolved modes and different correct next outputs. Reserve this deterministic diagnostic from fitting. Score both sides of each pair. A predictor that retains only the original cue cannot get both later probe outputs right when its observations at the probe match.

## Arms and budget

- Sticky cue, shared one-step MLP with the initial cue retained and no writable memory. MLP width 156 chosen for matrix cost near Stage C.
- Generic GRU, 36 carried units. Seed from initial register, payload and cue, predict current mode from the pre-update state and use the updated state for register and payload.
- Learned recurrent guard, eight-unit GRU with access to the initial cue and its own selected operator. The parity/XOR routing rule and four exact permutations are specified. The recurrent update must learn the mode transitions. Train with straight-through hard route selection. During inference apply only the selected permutation.
- Fixed-successor inheritance, Stage C's 16-unit computational and eight-unit architectural latents with a fixed 53-wide successor MLP, initialized with access to the cue. Score mode from the pre-update architectural latent.
- Generated-successor inheritance, same latent widths, generated rank-two computational and successor maps, and same mode readout. Factorization and update rules follow the earlier Stage C implementation.

Use five paired seeds 20–24, 1,600 AdamW steps at .001, fresh batches of 64 length-four episodes. Optimize the mean of address and payload CE plus .5 times the CE of the current mode. The same oracle mode supervision applies to all arms at training time. This tests transfer under the prescribed auxiliary supervision. Use teacher-forced address and payload inputs during training, with model-carried hidden states and no teacher-forced operator or mode after the cue. Select the earliest minimum validation objective on 512 independent pair-free length-four episodes every 100 updates. Fit and check all simpler baselines before either inheritance arm is scored. Use 512 test episodes per split per seed. No test-dependent tuning or additional optimizer runs.

## Measurements and decision

Primary metric is exact closed-loop trajectory accuracy on held-pair length 12. A practical inheritance advantage requires at least +5 percentage points mean gain over both fixed successor and generic GRU, four or more paired wins against each, and no length-four IID exact-accuracy loss greater than one percentage point against either. Compare the structured expert control separately, including its prior knowledge. Report mean, sample SD and per-seed differences. Report terminal joint accuracy and held-edge accuracy separately. Teacher-forced accuracy, exact trajectories and recovered mode remain distinct. Closed-loop mode scores refer to the original oracle trajectory, with an additional score restricted to still-correct prefixes.

On pair-free length 24, perturb all carried tensors at the midpoint with paired 0%, 5% and 15% RMS signed noise, except the immutable cue of the sticky model. Record accuracy, final prediction flips, per-step RMS and finiteness. For both inheritance arms on held-pair length 12, freeze the architectural state at initialization, and separately perturb only the architectural or computational state with 15% mid-rollout RMS noise. These replay interventions assess reliance and sensitivity. Retraining the fixed successor is the comparison that tests whether the generated transition is useful.

Record permanent parameters, generated scalars, matrix FLOPs, and serial CPU latency for lengths 4 and 12 at batch 1 and 128. Latency includes online reads and decoding. Count structured expert application as indexed permutations, report its GRU/readout matrix compute and note uncounted indexing cost. Single-thread CPU, two training workers at most. Warm up 10 calls and use medians over 30. Verify checkpoint replay before timing.

## Commands

- `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_memory_data.py tests/test_memory_models.py`
- `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python memory_benchmark.py baselines`
- `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python memory_benchmark.py inheritance`
- `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python memory_benchmark.py replay`

Save data specifications, checkpoints, validation curves, per-seed scores, intervention outcomes and timing samples under results/memory. Preserve failure logs and interrupted work, rerunning only technical failures under the same protocol. Keep the original scalar and visible-guard artifacts untouched.
