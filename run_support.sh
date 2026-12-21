set -e
python gate.py
export VECLIB_MAXIMUM_THREADS=1
pids=()
for seed in 0 1 2 3 4; do
  python train.py --support --seed "$seed" --model recursive,oneshot,static,compute,context,recurrent,dynamic,activation &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
