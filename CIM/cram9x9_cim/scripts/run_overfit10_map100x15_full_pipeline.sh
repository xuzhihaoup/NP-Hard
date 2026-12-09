#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
TRAINING_DIR=$PROJECT_DIR/outputs/train-overfit10-map100x15-s48-r8-p105-n1000-r1-u1-g0-lr003-noaug-20261208b
INFERENCE_DIR=$PROJECT_DIR/outputs/infer-overfit10-map100x15-r30-n1000-20261208b
AUDIT_FILE=$TRAINING_DIR/complete_training_audit.json
CHECKPOINT_AUDIT=$TRAINING_DIR/overfit_diagnostics/final_model.json
INFERENCE_RESULTS=$INFERENCE_DIR/results.json
POSTHOC_AUDIT=$INFERENCE_DIR/posthoc_candidate_audit.json
REPORT_FILE=$PROJECT_DIR/REAL_CIM_9X9_MAP100X15_OVERFIT_REPORT.md
REPORT_JSON=$PROJECT_DIR/REAL_CIM_9X9_MAP100X15_OVERFIT_REPORT.json

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src

while [[ ! -f "$TRAINING_DIR/metrics.json" ]]; do
    shopt -s nullglob
    for rejection in "$TRAINING_DIR"/rejected_steps/step_*.json; do
        stem=${rejection##*/}
        stem=${stem%.json}
        authorization="$TRAINING_DIR/overflow_recovery/authorize_${stem}.json"
        if [[ ! -f "$authorization" ]]; then
            echo "Training terminated at an unauthorized quality-rejected step; inference was not started." >&2
            exit 1
        fi
    done
    shopt -u nullglob
    sleep 60
done

if [[ ! -f "$AUDIT_FILE" ]]; then
    "$PYTHON_BIN" scripts/finalize_complete_continuation.py \
        --run-dir "$TRAINING_DIR" \
        --audit-only \
        --audit-output "$AUDIT_FILE" \
        --expected-planned-steps 15 \
        --expected-tasks-per-step 100 \
        --expected-observed-remote-tasks 1500 \
        --expected-quantization-scale 48 \
        --expected-onehot-integer-level=-126 \
        --expected-candidate-policy blockwise_map
fi

scripts/run_overfit10_map100x15_inference.sh audit

if [[ ! -f "$PROJECT_DIR/outputs/infer-overfit10-map100x15-r30-n1000-plan-20261208b/inference_plan.json" ]]; then
    scripts/run_overfit10_map100x15_inference.sh preflight
fi

if [[ ! -f "$INFERENCE_RESULTS" ]]; then
    scripts/run_overfit10_map100x15_inference.sh run
fi

if [[ ! -f "$POSTHOC_AUDIT" ]]; then
    "$PYTHON_BIN" scripts/audit_inference_candidates.py \
        --results "$INFERENCE_RESULTS" \
        --output "$POSTHOC_AUDIT"
fi

if [[ ! -f "$REPORT_FILE" && ! -f "$REPORT_JSON" ]]; then
    "$PYTHON_BIN" scripts/build_map100x15_report.py \
        --training-dir "$TRAINING_DIR" \
        --checkpoint-audit "$CHECKPOINT_AUDIT" \
        --inference-results "$INFERENCE_RESULTS" \
        --output "$REPORT_FILE" \
        --summary-output "$REPORT_JSON" \
        --expected-rounds 15 \
        --expected-perturbations 100 \
        --expected-rows-per-task 1000
fi

echo "MAP100x15 training, inference, and final report completed."
