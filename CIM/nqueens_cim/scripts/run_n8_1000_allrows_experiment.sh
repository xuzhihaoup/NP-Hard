#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA=$PROJECT_DIR/data/nqueens_n8_all.npz
PLAN=$PROJECT_DIR/outputs/n8-allrows-p15-r100-x20-1000-plan-20261210
OUTPUT=$PROJECT_DIR/outputs/n8-allrows-p15-r100-x20-1000-real-20261210
RUN_ID=nq8_allrows_p15r100x20_20261210
INFERENCE_PLAN=$PROJECT_DIR/outputs/n8-allrows-zero104-1000-plan-20261211
INFERENCE_OUTPUT=$PROJECT_DIR/outputs/n8-allrows-zero104-1000-real-20261211
INFERENCE_RUN_ID=nq8_allrows_zero104_20261211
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
    --steps 20
    --steps-this-invocation 20
    --perturbations 15
    --sample-number 100
    --candidate-policy all_returned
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
    --seed 20261210
    --cim-max-spins 1000
    --maximum-remote-tasks 40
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
    inference-preflight)
        [[ -f "$OUTPUT/model.pt" ]] || {
            echo "Missing completed all-returned model: $OUTPUT/model.pt" >&2
            exit 1
        }
        "$PYTHON_BIN" scripts/run_real_cim_inference.py \
            --checkpoint "$OUTPUT/model.pt" \
            --training-manifest "$OUTPUT/run_manifest.json" \
            --training-protocol all-returned15x20 \
            --output "$INFERENCE_OUTPUT" \
            --run-id "$INFERENCE_RUN_ID" \
            --replicas 104 \
            --sample-number 1000 \
            --seed 20261211 \
            --maximum-remote-tasks 8 \
            --preflight-only \
            --preflight-output "$INFERENCE_PLAN"
        ;;
    inference-run)
        [[ -f "$INFERENCE_PLAN/preflight.json" ]] || {
            echo "Missing reviewed inference preflight: $INFERENCE_PLAN/preflight.json" >&2
            exit 1
        }
        load_credentials
        resume_args=()
        if [[ -d "$INFERENCE_OUTPUT" ]]; then
            resume_args+=(--resume)
        fi
        "$PYTHON_BIN" scripts/run_real_cim_inference.py \
            --checkpoint "$OUTPUT/model.pt" \
            --training-manifest "$OUTPUT/run_manifest.json" \
            --training-protocol all-returned15x20 \
            --output "$INFERENCE_OUTPUT" \
            --run-id "$INFERENCE_RUN_ID" \
            --replicas 104 \
            --sample-number 1000 \
            --seed 20261211 \
            --maximum-remote-tasks 8 \
            --confirm-remote \
            --preflight-plan "$INFERENCE_PLAN/preflight.json" \
            "${resume_args[@]}"
        ;;
    *)
        echo "Usage: $0 {preflight|train-run|inference-preflight|inference-run}" >&2
        exit 2
        ;;
esac
