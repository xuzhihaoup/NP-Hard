#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
MATRIX=$PROJECT_DIR/outputs/train-real-cim-9x9-p10-unary1-20261202a/inputs/step_0000_task_0001.npy
ROOT=$PROJECT_DIR/outputs/same-matrix-cold-diagnostic-20261202a

cd "$PROJECT_DIR"
export KPP_STATS_ENABLED=false
export PYTHONPATH=src:../cram4x4_cim/src

jobs=(50:0 50:1 100:0 100:1 200:0 200:1)
for job in "${jobs[@]}"; do
    sample_number=${job%%:*}
    repeat=${job##*:}
    output=$ROOT/n${sample_number}_r${repeat}
    if [[ -f "$output/result.json" ]]; then
        continue
    fi
    "$PYTHON_BIN" scripts/run_single_matrix_diagnostic.py \
        --confirm-remote \
        --matrix "$MATRIX" \
        --output "$output" \
        --task-name "cram9x9cold_20261202a_n${sample_number}_r${repeat}_ee69db2cd379" \
        --sample-number "$sample_number"
done
