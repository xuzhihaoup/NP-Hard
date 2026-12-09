#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
MATRIX=$PROJECT_DIR/outputs/train-real-cim-9x9-p10-unary1-20261202a/inputs/step_0000_task_0001.npy
ROOT=$PROJECT_DIR/outputs/same-matrix-cold-n1000-diagnostic-20261202a

cd "$PROJECT_DIR"
export KPP_STATS_ENABLED=false
export PYTHONPATH=src:../cram4x4_cim/src

for repeat in 0 1 2 3 4 5 6 7 8 9 10; do
    output=$ROOT/r${repeat}
    if [[ -f "$output/result.json" ]]; then
        continue
    fi
    "$PYTHON_BIN" scripts/run_single_matrix_diagnostic.py \
        --confirm-remote \
        --matrix "$MATRIX" \
        --output "$output" \
        --task-name "cram9x9coldn1000_20261202a_r${repeat}_ee69db2cd379" \
        --sample-number 1000
done
