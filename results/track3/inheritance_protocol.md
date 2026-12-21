# Track 3 Stage C protocol

This record freezes the Stage C comparison before its training or evaluation. The oracle checks and simpler baseline fits must pass first. The dataset, teacher-forced optimizer, evaluation splits, paired seeds 0–4, validation checkpoint selection, and general perturbation procedure follow the [baseline protocol](baseline_protocol.md). Training uses length 4 only. The scored longer lengths are 8 and 12. No test-dependent changes to the model or training.

## Architecture and controls

Every comparator sees the same current address, payload and revealed two-operator record. Stage C keeps separate 16-component computational and 8-component architectural states, initialized from the initial address and payload. At each step, a fixed decoder encodes the current architectural state, address and record into 24 features. This encoding emits two rank-2 affine maps and their biases. The first map transforms the computational state and observation. The second transforms the architectural state using the updated computational state and same observation. Both are applied through their factors, with tanh and residual interpolation at weight .75. Only the computational state supplies the prediction heads. The architectural state can affect the parameters of both subsequent transitions through its generated update. There is no learned absolute step index.

- `stage_c` generates both maps. Matrix cost 14,016 FLOPs per step and 768 at initialization, with 248 per-example temporary parameters per step.
- `stage_c_fixed` generates the same computational map and uses a fixed 53-wide MLP for the architectural successor with the same successor inputs. Matrix cost 13,968 FLOPs per step and 768 at initialization, with 128 temporary parameters per step.

The ordinary `recurrent_match` is the primary compute control at approximately 13,952 matrix FLOPs per step. `routed`, `static`, `recurrent_small`, `recurrent_wide`, `oneshot`, `reveal_only` and `stateful` test cheaper or different mechanisms. Compare permanent parameters, per-step and full-trajectory FLOPs, generated scalars and serial CPU latency. Show cheaper controls explicitly when there is no equal-latency setting.

## Decision and diagnostics

Primary outcome is paired final joint address/payload accuracy in length-12 closed loop with one held-out ordered operator pair. Also report all-steps joint accuracy, held-edge accuracy, pure length extrapolation, IID and held-pair length 4, and corresponding teacher-forced scores. A worthwhile result requires at least 5 percentage points mean final-joint gain over both the fixed-successor and matched recurrent controls, within 1 point of their mean length-4 IID accuracy, and improvement over the cheaper routed expert bank. Report paired values and SD, including comparator saturation.

The common evaluator uses 0%, 5%, 15% mid-trajectory Rademacher disturbances, per-tensor RMS scaling, fixed signs across scales, and records prediction flips, accuracy and finite/RMS summaries. A separate Stage C replay freezes the architectural latent at its episode-initial value, and separately perturbs only the computational or architectural latent with signed 15% RMS noise at step 6 (zero-based) of a length-12 rollout. Compare final predictions, accuracy and state RMS. These inference changes test reliance and sensitivity of the fitted model. The fixed-successor retraining tests the architecture choice.

Mechanical checks cover equivalence to materialized weights, end-to-end gradients to the emitted successor parameters, dependence of future generated computational parameters on the emitted successor map, and bounded latents over a 32-step smoke rollout.

## Execution

- Mechanical checks use `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_track3_inheritance.py`.
- Fit both Stage C arms via `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track3_run_inheritance.py fit`. The wrapper verifies all baseline runs completed before launching.
- Measure serial timing via `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track3_run_inheritance.py timing`.
- Replay the targeted checkpoint diagnostic via `VECLIB_MAXIMUM_THREADS=1 .venv/bin/python track3_run_inheritance.py diagnose`.

Both arms use the frozen baseline evaluator. Maximum two training workers, one PyTorch thread each. Preserve all fit outcomes including failures. The fit phase is one paired comparison. Timing and diagnostics reuse the same frozen episodes and checkpoints.
