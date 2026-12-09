#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA_FILE=$PROJECT_DIR/data/overfit10_seed20261208.npz
TRAINING_DIR=$PROJECT_DIR/outputs/train-overfit10-map100x15-s48-r8-p105-n1000-r1-u1-g0-lr003-noaug-20261208b
CHECKPOINT=$TRAINING_DIR/model.pt
TRAINING_MANIFEST=$TRAINING_DIR/run_manifest.json
TRAINING_SUBSET=$TRAINING_DIR/positive_subset.npz
AUDIT_FILE=$TRAINING_DIR/overfit_diagnostics/final_model.json
PLAN_DIR=$PROJECT_DIR/outputs/infer-overfit10-map100x15-r30-n1000-plan-20261208b
RESULT_DIR=$PROJECT_DIR/outputs/infer-overfit10-map100x15-r30-n1000-20261208b
RUN_ID=infer9x9_map100x15_train10_r30_20261208b
MODE=${1:-audit}

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src

require_training_complete() {
    if [[ ! -f "$CHECKPOINT" || ! -f "$TRAINING_DIR/metrics.json" ]]; then
        echo "The 15-round training run is not complete: $TRAINING_DIR" >&2
        exit 1
    fi
}

run_audit() {
    require_training_complete
    mkdir -p "${AUDIT_FILE%/*}"
    if [[ ! -f "$AUDIT_FILE" ]]; then
        "$PYTHON_BIN" scripts/evaluate_overfit10_checkpoint.py \
            --checkpoint "$CHECKPOINT" \
            --data "$DATA_FILE" \
            --training-subset "$TRAINING_SUBSET" \
            --output "$AUDIT_FILE"
    fi
}

inference_args=(
    --checkpoint "$CHECKPOINT"
    --training-manifest "$TRAINING_MANIFEST"
    --training-subset "$TRAINING_SUBSET"
    --data "$DATA_FILE"
    --evaluation-scope training-positive-in-sample-diagnostic
    --count 10
    --minimum-clues 33
    --selection-seed 20261208
    --replicas 30
    --sample-number 1000
    --onehot-penalty 10.5
    --reference-spins 8
    --synchronization-penalty 5.291666666666667
    --quantization-scale 48
    --max-physical-spins 1000
    --seed 20261208
    --run-id "$RUN_ID"
    --poll-seconds 2
    --timeout-seconds 1800
    --max-network-attempts 20
)

if [[ "$MODE" == audit ]]; then
    run_audit
elif [[ "$MODE" == preflight ]]; then
    run_audit
    if [[ -e "$PLAN_DIR" ]]; then
        echo "Inference preflight directory already exists: $PLAN_DIR" >&2
        exit 1
    fi
    "$PYTHON_BIN" scripts/run_real_cim_inference.py \
        --dry-run \
        --output "$PLAN_DIR" \
        "${inference_args[@]}"
elif [[ "$MODE" == run ]]; then
    run_audit
    if [[ ! -f "$PLAN_DIR/inference_plan.json" ]]; then
        echo "Missing reviewed inference preflight: $PLAN_DIR/inference_plan.json" >&2
        exit 1
    fi
    set -a
    source "$ENV_FILE"
    set +a
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
    export KPP_STATS_ENABLED=false
    resume_args=()
    if [[ -f "$RESULT_DIR/progress.json" ]]; then
        resume_args+=(--resume)
    fi
    "$PYTHON_BIN" scripts/run_real_cim_inference.py \
        --confirm-remote \
        --preflight-plan "$PLAN_DIR/inference_plan.json" \
        --output "$RESULT_DIR" \
        "${inference_args[@]}" \
        "${resume_args[@]}"
else
    echo "Usage: $0 [audit|preflight|run]" >&2
    exit 2
fi
