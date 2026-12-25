#!/usr/bin/env bash
# Local only. Reuse the original 1,000-step two-parameter ablation, or recreate it.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
workers="${WORKERS:-12}"
if [[ ! -f outputs/confirm100.npz ]]; then python3 cases.py; fi
if [[ ! -f outputs/bit-bm-v1/independent1000.npz ]]; then
    python3 -c 'from cases import collect; from bit_sudoku_search import FRESH; collect(extra=FRESH)'
fi
python3 bit_bm.py sudoku --tag ml4-1000- --bias-limit 4 --coupling multilevel --seed 17
for seed in 17 29 43; do
    for steps in 400 1000 3000; do
        python3 bit_bm.py sudoku --coupling continuous --bias-limit 4 --steps "$steps" \
            --seed "$seed" --tag "float4-$steps-"
    done
done
for steps in 1000 400 3000; do
    python3 continuous_eval.py --steps "$steps" --seeds 17 29 43 --workers "$workers"
done
for set in confirm fresh; do
    dataset=()
    if [[ "$set" == fresh ]]; then dataset=(--fresh); fi
    for budget in "20 800" "80 3200"; do
        read -r chains sweeps <<<"$budget"
        args=("${dataset[@]}" --chains "$chains" --sweeps "$sweeps" --workers "$workers")
        python3 multilevel_eval.py --variants ml4-1000 "${args[@]}"
        for steps in 1000 400; do
            python3 continuous_eval.py --steps "$steps" "${args[@]}"
        done
    done
done
python3 continuous_audit.py
python3 continuous_device.py prepare
if [[ -s outputs/bit-bm-v1/continuous/float4-1000-sudoku-17/cim-pair/optimization/raw.npz ]]; then
    python3 continuous_device.py review
fi
