#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
OUTPUT_DIR=$PROJECT_DIR/outputs/train-real-cim-9x9-p10-unary1-20261202a
DATA_FILE=/home/aaa/EBM/NP/data/frm/split/train-s0.npz

cd "$PROJECT_DIR"
export KPP_STATS_ENABLED=false
export PYTHONPATH=src:../cram4x4_cim/src

if [[ -f "$OUTPUT_DIR/metrics.json" ]]; then
    exit 0
fi
resume_args=()
if [[ -f "$OUTPUT_DIR/checkpoints/latest.pt" ]]; then
    resume_args+=(--resume)
fi
"$PYTHON_BIN" scripts/run_real_cim_training.py \
        --confirm-remote \
        --data "$DATA_FILE" \
        --output "$OUTPUT_DIR" \
        --run-id cram9x9realp10u1_20261202a \
        --n-train 1000 \
        --subset-seed 1000 \
        --steps 20 \
        --steps-this-invocation 1 \
        --perturbations-per-step 4 \
        --sample-number 2000 \
        --onehot-penalty 10 \
        --unary-scale 1 \
        --pairwise-scale 0 \
        --learning-rate 0.1 \
        --l2 0.001 \
        --gradient-clip 5 \
        --parameter-clip 8 \
        --temperature 1 \
        --seed 20261203 \
        --minimum-onehot-valid-rate 0.90 \
        --minimum-block-onehot-valid-rate 0.80 \
        --minimum-pair-survival-rate 0 \
        --minimum-reference-survival-rate 0.80 \
        --minimum-negative-samples 6000 \
        --poll-seconds 5 \
        --timeout-seconds 1800 \
        --max-network-attempts 20 \
        "${resume_args[@]}"
