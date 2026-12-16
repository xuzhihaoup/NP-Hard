#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA=$PROJECT_DIR/data/nqueens_n8_all.npz
PLAN=$PROJECT_DIR/outputs/n8-dedup-p50-r2000-x60-1000-plan-v4-20261214
OUTPUT=$PROJECT_DIR/outputs/n8-dedup-p50-r2000-x60-1000-real-20261214
RUN_ID=nq8_dedup_p50r2000x60_20261214
MODE=${1:-help}

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

load_credentials() {
    set -a
    source "$ENV_FILE"
    set +a
    declare -gx LICENSE_USER_ID="$LICENSE_USER_ID"
    declare -gx LICENSE_SDK_CODE="$LICENSE_SDK_CODE"
    if [[ -n "${WANDB_API_KEY:-}" ]]; then
        declare -gx WANDB_API_KEY="$WANDB_API_KEY"
    fi
    export KPP_STATS_ENABLED=false
}

common=(
    --data "$DATA"
    --output "$OUTPUT"
    --run-id "$RUN_ID"
    --n 8
    --steps 60
    --steps-this-invocation 60
    --perturbations 50
    --sample-number 2000
    --candidate-policy deduplicated_all_returned
    --reference-spins 4
    --synchronization-penalty 1.984375
    --unary-scale 0.2
    --pairwise-scale 1.2
    --quantization-scale-ceiling 128
    --temperature 1
    --learning-rate 0.03
    --l2 0
    --gradient-clip 5
    --parameter-clip 4
    --seed 20261214
    --cim-max-spins 1000
    --maximum-remote-tasks 240
    --poll-seconds 3
    --timeout-seconds 1800
    --max-network-attempts 20
    --wandb-mode online
    --wandb-project CIM-NP
)

case "$MODE" in
    preflight)
        [[ -f "$DATA" ]] || {
            echo "Missing N=8 dataset: $DATA" >&2
            exit 1
        }
        "$PYTHON_BIN" scripts/run_real_cim_training.py \
            --preflight-only \
            --preflight-output "$PLAN" \
            "${common[@]}"
        ;;
    train-run)
        [[ -f "$PLAN/preflight.json" ]] || {
            echo "Missing reviewed preflight: $PLAN/preflight.json" >&2
            echo "Run '$0 preflight' first and review the 240-task plan." >&2
            exit 1
        }
        load_credentials
        while [[ ! -f "$OUTPUT/metrics.json" ]]; do
            resume_args=()
            if [[ -f "$OUTPUT/checkpoints/latest.pt" ]]; then
                resume_args+=(--resume)
            fi
            "$PYTHON_BIN" scripts/run_real_cim_training.py \
                --confirm-remote \
                --reviewed-preflight "$PLAN/preflight.json" \
                "${common[@]}" \
                "${resume_args[@]}"
        done
        ;;
    *)
        echo "Usage: $0 {preflight|train-run}" >&2
        exit 2
        ;;
esac
