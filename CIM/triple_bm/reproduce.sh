#!/usr/bin/env bash
# Offline only. Replays hardware logs if all 20 are already present.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover
python3 train_triples.py
python3 prepare.py
python3 evaluate.py --models A A_adam B_adam A_shuffle B_shuffle --workers "${WORKERS:-12}"
for r in 0 1 2 3 4; do
    python3 evaluate.py --chains 80 --sweeps 3200 --repeat "$r" --workers "${WORKERS:-12}"
done
python3 device.py prepare
python3 audit.py
shopt -s nullglob
raw=(outputs/v1/kaiwu500/*/raw.npz)
if (( ${#raw[@]} == 20 )); then
    python3 device_review.py
    python3 audit.py --device
    python3 plot_results.py
fi
