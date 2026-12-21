# Recursive Hypernetwork Lab

CPU experiments on recursive weight generation, hard architectural routing, and architectural inheritance. Each study compares against simpler recurrent, one-shot, or fixed-route controls. The archive includes frozen protocols, paired-seed results and checkpoints.

Rank-four generation lowered scalar-regression error and CPU inference cost in the explicit-context benchmark. In the hidden-mode register task, models with generated and fixed successors both recovered the hidden mode, while the learned recurrent guard with fixed permutation experts completed far more trajectories.

## Studies

| Study | Report | Code |
|---|---|---|
| Scalar regression and dynamic routing | [Initial experiments](REPORT.md), [follow-up](FOLLOWUP.md) | [Training](train.py), [follow-up evaluator](followup.py) |
| Matched scalar controls and efficient generation | [Three-track study](RESEARCH.md), [scalar freeze](results/track1/freeze.json), [compression results](results/track2/report.md) | [Scalar controls](track1.py), [efficient generation](track2.py) |
| State-addressed composition and Stage C | [Architectural inheritance](results/track3/inheritance.md) | [Register benchmark](track3_benchmark.py), [inheritance model](track3_inheritance.py) |
| Composition with a hidden mode | [Hidden-mode study](results/memory/report.md), [frozen protocol](results/memory/protocol.md) | [Hidden-mode benchmark](memory_benchmark.py) |

[Original research proposal](recursive_architectural_hypernetwork.md) · [Initial run metrics](results/runs.csv) · [Paired differences](results/paired.csv)

## Reproduce

Use Python 3.12 and install the tested dependency versions in a virtual environment. The experiment host reused a local PyTorch installation because it had no package-network access. For the later studies, use the commands in each linked protocol. Several training commands write into the archived results directories, so reproduce them in a separate checkout to keep the archive intact.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
bash run_a.sh
python gate.py
bash run_b.sh
bash run_support.sh
export VECLIB_MAXIMUM_THREADS=1
python evaluate.py --results-dir results/smoke --benchmark
python evaluate.py --results-dir results --benchmark
```

The shell scripts parallelize seeds. The B and support scripts verify the three-seed smoke results first. Each training invocation creates its data once and reuses it for comma-separated models. Independent invocations reconstruct the same tensors from dedicated RNG streams. For an isolated run use a separate output directory to avoid replacing existing results.

```sh
python train.py --model recursive,oneshot --seed 0 --steps 200 --device cpu --output-dir trial
python train.py --model dynamic --seed 0 --width 16 --depth 4 --lambda 0.001 --support --output-dir trial
python evaluate.py --results-dir trial
```

Models include static (learned parameter match), compute (larger static MLP), recurrent (shared transformation with halting), context (context and step only in controller), oneshot (parallel generation from the initial state and step), recursive (Stage A), activation (only activation gates), and dynamic (full Stage B). Use width 16 or 32 for B. Only CPU was tested.

## Outputs

Each original scalar run directory holds config.json, best.pt, curve.csv, metrics.json and trace.pt. Curves give the last minibatch task MSE, validation objective and normalized training cost term (zero when disabled). The best checkpoint minimizes validation objective. Metrics report normalized test MSE. The probe gradient vector lists each generated W in order followed by seed, first controller and final controller weight norms of the loss gradient. The successor entries measure derivatives of the squared norm of the next W with respect to the previous W.

Load trace.pt with torch.load and weights_only=True. The p tensor holds stop masses, with a single mass for fixed models. Depth zero denotes a static MLP. For B, actions[...,0] indexes identity, tanh, ReLU and sine. The second index encodes quarter, half and full width. Filter with live before counting. Distributions in metrics.json use executed steps for activation and width, and examples for depth.

Evaluation aggregates immediate run directories into runs.csv, summary.csv, paired.csv and SVG charts. The optional benchmark reloads weights, verifies test MSE, records serial CPU timings and ablates state feedback at inference. The original us1 and us128 fields were collected alongside other jobs. Use serial_us1 and serial_us128 for comparison. Times are microseconds per entire batch, with 10 warmups and the upper median of 40 calls. Training seconds include validation and checkpoint writes.
