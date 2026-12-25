#!/usr/bin/env bash
# Reproduce local Sudoku training, evaluations, and offline CIM export checks.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
workers="${WORKERS:-12}"
base=outputs/bit-bm-v1
if [[ ! -f outputs/confirm100.npz ]]; then
    python3 cases.py
fi
if [[ ! -f "$base/independent1000.npz" ]]; then
    python3 -c 'from cases import collect; from bit_sudoku_search import FRESH; collect(extra=FRESH)'
fi
for seed in 17 29 43; do
    python3 bit_bm.py sudoku --seed "$seed"
    python3 bit_bm.py sudoku --seed "$seed" --tag bin4-1000- --bias-limit 4
    for steps in 1000 3000; do
        for limit in 2 4; do
            python3 bit_bm.py sudoku --seed "$seed" --steps "$steps" \
                --coupling multilevel --bias-limit "$limit" --tag "ml$limit-$steps-"
        done
    done
done
if [[ ! -f "$base/sudoku-17/local-80x3200.json" ]]; then
    python3 bit_eval.py sudoku --chains 80 --sweeps 3200 --workers "$workers"
fi
python3 multilevel_eval.py --workers "$workers" --seeds 17 29 43 \
    --variants binary bin4-1000 ml2-1000 ml4-1000 ml2-3000 ml4-3000
python3 multilevel_eval.py --workers "$workers" --chains 80 --sweeps 3200
python3 multilevel_eval.py --workers "$workers" --fresh
python3 multilevel_eval.py --workers "$workers" --fresh --chains 80 --sweeps 3200 \
    --variants ml4-1000 binary
python3 multilevel_audit.py
python3 multilevel_plot.py
