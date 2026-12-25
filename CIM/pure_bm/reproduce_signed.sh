#!/usr/bin/env bash
# No hardware calls. Existing checkpoints are reused only for matching configs.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest test_signed test_pure test_hardware -q
if [[ ! -s outputs/confirm100.npz ]]; then python3 cases.py; fi
for task in queens graph sudoku; do
    for seed in 17 29 43 71 97 113; do
        python3 signed_train.py "$task" calibrated --m 8 --lr .01 --steps 1200 --warmup 1000 --seed "$seed"
    done
    python3 signed_eval.py "$task-calibrated-17"
    python3 signed_isolate.py "$task"
done
python3 signed_eval.py graph-calibrated-17 --extended
python3 signed_eval.py sudoku-calibrated-17 --bound
python3 signed_compile.py
python3 signed_summary.py
if [[ "${1:-}" == --full ]]; then
    for task in queens queens_full graph sudoku; do
        for seed in 17 29 43; do
            for strategy in soft direct warm; do
                python3 signed_train.py "$task" "$strategy" --seed "$seed"
                python3 signed_train.py "$task" "$strategy" --seed "$seed" --m 8 --tag m8-
            done
            python3 signed_train.py "$task" soft --seed "$seed" --m 8 --lr .01 --tag low-
        done
    done
    for seed in 17 29 43 71 97 113; do
        python3 signed_train.py queens_full calibrated --m 8 --lr .01 --steps 1200 --warmup 1000 --seed "$seed"
    done
    for task in queens graph sudoku; do
        python3 signed_eval.py "low-$task-soft-17"
    done
    python3 signed_eval.py low-graph-soft-17 --extended
    python3 signed_eval.py low-sudoku-soft-17 --bound
fi
python3 signed_audit.py
