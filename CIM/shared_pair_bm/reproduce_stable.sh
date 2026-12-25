#!/usr/bin/env bash
# Offline experiments. Reuse matching checkpoints, never replace the original runs.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover -q
python3 stability.py screen
python3 stability.py train
python3 stability.py new
if [[ ! -f ../triple_bm/outputs/v1/inputs.npz ]]; then
    (cd ../triple_bm && python3 -c "from prepare import suite; suite()")
fi
if [[ ! -f outputs/v1/holdout.npz ]]; then python3 holdout.py --prepare; fi
if [[ ! -f outputs/v1/fresh.npz ]]; then python3 holdout.py --prepare --fresh; fi
python3 stability.py original
python3 stability.py shuffle
python3 verify.py stable-pool
for phase in screen exact independent compare distinct shuffle; do
    python3 stability_audit.py "$phase"
done
