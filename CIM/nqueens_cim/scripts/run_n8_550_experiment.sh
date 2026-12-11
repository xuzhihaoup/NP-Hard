#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA_N4=$PROJECT_DIR/data/nqueens_n4_all.npz
DATA_N8=$PROJECT_DIR/data/nqueens_n8_all.npz
SMOKE_PLAN=$PROJECT_DIR/outputs/n8-smoke-plan-20261209
SMOKE_OUT=$PROJECT_DIR/outputs/n8-smoke-real-20261209
TRAIN_PLAN=$PROJECT_DIR/outputs/n8-map104x20-1000-plan-20261209
TRAIN_OUT=$PROJECT_DIR/outputs/n8-map104x20-1000-real-20261209
INFERENCE_PLAN=$PROJECT_DIR/outputs/n8-zero104-1000-plan-20261209
INFERENCE_OUT=$PROJECT_DIR/outputs/n8-zero104-1000-real-20261209
MODE=${1:-help}

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

prepare_data() {
    mkdir -p "$PROJECT_DIR/data"
    if [[ ! -f "$DATA_N4" ]]; then
        "$PYTHON_BIN" scripts/prepare_dataset.py --n 4 --output "$DATA_N4"
    fi
    if [[ ! -f "$DATA_N8" ]]; then
        "$PYTHON_BIN" scripts/prepare_dataset.py --n 8 --output "$DATA_N8"
    fi
}

common_n8=(
    --data "$DATA_N8"
    --n 8
    --sample-number 1000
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
    --seed 20261209
    --poll-seconds 3
    --timeout-seconds 1800
    --max-network-attempts 20
)

load_credentials() {
    set -a
    source "$ENV_FILE"
    set +a
    # The shared .env uses `declare -x`.  Inside a Bash function that creates
    # locals, so explicitly promote the two values to global exported vars.
    declare -gx LICENSE_USER_ID="$LICENSE_USER_ID"
    declare -gx LICENSE_SDK_CODE="$LICENSE_SDK_CODE"
    if [[ -n "${WANDB_API_KEY:-}" ]]; then
        # `declare -x` inside the sourced file is local to this function.  Keep
        # the secret exported for the Python child without ever printing it.
        declare -gx WANDB_API_KEY="$WANDB_API_KEY"
    fi
    export KPP_STATS_ENABLED=false
}

case "$MODE" in
    prepare)
        prepare_data
        ;;
    exact)
        prepare_data
        "$PYTHON_BIN" scripts/run_exact_n4_calibration.py \
            --output outputs/n4-exact-calibration-20261209 \
            --steps 40 \
            --learning-rate 0.08
        ;;
    smoke-preflight)
        prepare_data
        "$PYTHON_BIN" scripts/run_real_cim_training.py \
            --preflight-only \
            --preflight-output "$SMOKE_PLAN" \
            --output "$SMOKE_OUT" \
            --run-id nq8_smoke550_20261209 \
            --steps 1 \
            --perturbations 16 \
            --maximum-remote-tasks 2 \
            --steps-this-invocation 1 \
            "${common_n8[@]}"
        ;;
    smoke-run)
        prepare_data
        [[ -f "$SMOKE_PLAN/preflight.json" ]] || {
            echo "Missing reviewed smoke preflight: $SMOKE_PLAN/preflight.json" >&2
            exit 1
        }
        load_credentials
        resume_args=()
        if [[ -f "$SMOKE_OUT/checkpoints/latest.pt" ]]; then
            resume_args+=(--resume)
        fi
        "$PYTHON_BIN" scripts/run_real_cim_training.py \
            --confirm-remote \
            --reviewed-preflight "$SMOKE_PLAN/preflight.json" \
            --output "$SMOKE_OUT" \
            --run-id nq8_smoke550_20261209 \
            --steps 1 \
            --perturbations 16 \
            --maximum-remote-tasks 2 \
            --steps-this-invocation 1 \
            "${common_n8[@]}" \
            "${resume_args[@]}"
        ;;
    train-preflight)
        prepare_data
        "$PYTHON_BIN" scripts/run_real_cim_training.py \
            --preflight-only \
            --preflight-output "$TRAIN_PLAN" \
            --output "$TRAIN_OUT" \
            --run-id nq8_1000_map104x20_20261209 \
            --steps 20 \
            --perturbations 104 \
            --cim-max-spins 1000 \
            --maximum-remote-tasks 160 \
            --steps-this-invocation 20 \
            --wandb-mode online \
            --wandb-project CIM-NP \
            "${common_n8[@]}"
        ;;
    train-run)
        prepare_data
        [[ -f "$TRAIN_PLAN/preflight.json" ]] || {
            echo "Missing reviewed training preflight: $TRAIN_PLAN/preflight.json" >&2
            exit 1
        }
        load_credentials
        while [[ ! -f "$TRAIN_OUT/metrics.json" ]]; do
            resume_args=()
            if [[ -f "$TRAIN_OUT/checkpoints/latest.pt" ]]; then
                resume_args+=(--resume)
            fi
            "$PYTHON_BIN" scripts/run_real_cim_training.py \
                --confirm-remote \
                --reviewed-preflight "$TRAIN_PLAN/preflight.json" \
                --output "$TRAIN_OUT" \
                --run-id nq8_1000_map104x20_20261209 \
                --steps 20 \
                --perturbations 104 \
                --cim-max-spins 1000 \
                --maximum-remote-tasks 160 \
                --steps-this-invocation 20 \
                --wandb-mode online \
                --wandb-project CIM-NP \
                "${common_n8[@]}" \
                "${resume_args[@]}"
        done
        ;;
    inference-preflight)
        [[ -f "$TRAIN_OUT/model.pt" ]] || {
            echo "Missing completed training model: $TRAIN_OUT/model.pt" >&2
            exit 1
        }
        "$PYTHON_BIN" scripts/run_real_cim_inference.py \
            --checkpoint "$TRAIN_OUT/model.pt" \
            --training-manifest "$TRAIN_OUT/run_manifest.json" \
            --output "$INFERENCE_OUT" \
            --run-id nq8_zero104_20261209 \
            --replicas 104 \
            --sample-number 1000 \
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
        if [[ -d "$INFERENCE_OUT" ]]; then
            resume_args+=(--resume)
        fi
        "$PYTHON_BIN" scripts/run_real_cim_inference.py \
            --checkpoint "$TRAIN_OUT/model.pt" \
            --training-manifest "$TRAIN_OUT/run_manifest.json" \
            --output "$INFERENCE_OUT" \
            --run-id nq8_zero104_20261209 \
            --replicas 104 \
            --sample-number 1000 \
            --maximum-remote-tasks 8 \
            --confirm-remote \
            --preflight-plan "$INFERENCE_PLAN/preflight.json" \
            "${resume_args[@]}"
        ;;
    *)
        echo "Usage: $0 {prepare|exact|smoke-preflight|smoke-run|train-preflight|train-run|inference-preflight|inference-run}" >&2
        exit 2
        ;;
esac
