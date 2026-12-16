#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
TRAINING_OUTPUT=$PROJECT_DIR/outputs/n8-rawfreq-p50-r2000-x60-1000-real-20261214
PLAN=$PROJECT_DIR/outputs/n8-rawfreq-zero104-r2000-1000-plan-20261215
OUTPUT=$PROJECT_DIR/outputs/n8-rawfreq-zero104-r2000-1000-real-20261215
RUN_ID=nq8_rawfreq_zero104r2000_20261215
MODE=${1:-help}

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

load_credentials() {
    set -a
    source "$ENV_FILE"
    set +a
    declare -gx LICENSE_USER_ID="$LICENSE_USER_ID"
    declare -gx LICENSE_SDK_CODE="$LICENSE_SDK_CODE"
    export KPP_STATS_ENABLED=false
}

common=(
    --checkpoint "$TRAINING_OUTPUT/model.pt"
    --training-manifest "$TRAINING_OUTPUT/run_manifest.json"
    --training-protocol raw-frequency50x2000x60
    --output "$OUTPUT"
    --run-id "$RUN_ID"
    --replicas 104
    --sample-number 2000
    --seed 20261215
    --maximum-remote-tasks 8
)

case "$MODE" in
    preflight)
        [[ -f "$TRAINING_OUTPUT/model.pt" ]] || {
            echo "Missing completed raw-frequency model: $TRAINING_OUTPUT/model.pt" >&2
            exit 1
        }
        "$PYTHON_BIN" scripts/run_rawfreq60_cim_inference.py \
            "${common[@]}" \
            --preflight-only \
            --preflight-output "$PLAN"
        ;;
    inference-run)
        [[ -f "$PLAN/preflight.json" ]] || {
            echo "Missing reviewed inference preflight: $PLAN/preflight.json" >&2
            echo "Run '$0 preflight' first." >&2
            exit 1
        }
        load_credentials
        resume_args=()
        if [[ -d "$OUTPUT" ]]; then
            resume_args+=(--resume)
        fi
        "$PYTHON_BIN" scripts/run_rawfreq60_cim_inference.py \
            "${common[@]}" \
            --confirm-remote \
            --preflight-plan "$PLAN/preflight.json" \
            "${resume_args[@]}"
        ;;
    *)
        echo "Usage: $0 {preflight|inference-run}" >&2
        exit 2
        ;;
esac
