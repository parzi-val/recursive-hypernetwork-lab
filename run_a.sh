set -e
pids=()
for seed in 0 1 2; do
  python train.py --seed "$seed" --steps 200 --model recursive,static,oneshot --output-dir results/smoke &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
pids=()
for seed in 0 1 2 3 4; do
  python train.py --seed "$seed" --model recursive,static,oneshot,context,recurrent,compute &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
