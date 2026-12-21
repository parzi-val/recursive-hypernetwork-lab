set -e
python gate.py
export VECLIB_MAXIMUM_THREADS=1
pids=()
for seed in 0 1 2 3 4; do
  (
  python train.py --model dynamic,activation --seed "$seed"
  for penalty in 0.0001 0.001 0.01; do
    python train.py --model dynamic --seed "$seed" --lambda "$penalty"
  done
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
