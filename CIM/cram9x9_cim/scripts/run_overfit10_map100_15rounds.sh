#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA_FILE=$PROJECT_DIR/data/overfit10_seed20261208.npz
OUTPUT_DIR=$PROJECT_DIR/outputs/train-overfit10-map100x15-s48-r8-p105-n1000-r1-u1-g0-lr003-noaug-20261208b
PREFLIGHT_DIR=$PROJECT_DIR/outputs/train-overfit10-map100x15-s48-r8-p105-n1000-r1-u1-g0-lr003-noaug-plan-20261208b
RUN_ID=cram9x9_overfit10_map100x15_20261208b
DIAGNOSTIC_DIR=$OUTPUT_DIR/overfit_diagnostics
MODE=${1:-preflight}

cd "$PROJECT_DIR"
export PYTHONPATH=src:../cram4x4_cim/src

common_args=(
    --data "$DATA_FILE"
    --output "$OUTPUT_DIR"
    --run-id "$RUN_ID"
    --n-train 10
    --subset-seed 20261208
    --steps 15
    --steps-this-invocation 1
    --candidate-policy blockwise_map
    --perturbations-per-step 100
    --hardware-repeats-per-perturbation 1
    --sample-number 1000
    --onehot-penalty 10.5
    --unary-scale 1
    --pairwise-scale 0
    --quantization-scale 48
    --reference-spins 8
    --synchronization-penalty 5.291666666666667
    --temperature 1
    --learning-rate 0.03
    --l2 0
    --nonpeer-l1 0
    --nonpeer-l1-mode elementwise
    --gradient-clip 5
    --parameter-clip 4
    --seed 20261208
    --no-digit-permutation-augmentation
    --minimum-onehot-valid-rate 0
    --minimum-block-onehot-valid-rate 0
    --minimum-pair-survival-rate 0
    --minimum-reference-survival-rate 0.7
    --minimum-reference-alignment-rate 0
    --minimum-block-reference-alignment-rate 0
    --minimum-negative-samples 100
    --minimum-valid-samples-per-perturbation-cluster 1
    --maximum-nonzero-to-zero-rate 1
    --minimum-cross-variable-edge-survival-rate 0
    --minimum-cross-variable-edge-survival-rate-warmup 0
    --quantization-warmup-steps 0
    --minimum-onehot-edge-survival-rate 1
    --minimum-reference-sync-survival-rate 1
    --poll-seconds 2
    --timeout-seconds 1800
    --max-network-attempts 20
)

if [[ "$MODE" == preflight ]]; then
    if [[ -e "$PREFLIGHT_DIR" ]]; then
        echo "Preflight directory already exists: $PREFLIGHT_DIR" >&2
        exit 1
    fi
    "$PYTHON_BIN" scripts/run_real_cim_training.py \
        --preflight-only \
        --preflight-output "$PREFLIGHT_DIR" \
        "${common_args[@]}"
elif [[ "$MODE" == run ]]; then
    if [[ ! -f "$PREFLIGHT_DIR/preflight.json" ]]; then
        echo "Missing reviewed preflight: $PREFLIGHT_DIR/preflight.json" >&2
        exit 1
    fi
    set -a
    source "$ENV_FILE"
    set +a
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
    export KPP_STATS_ENABLED=false

    while [[ ! -f "$OUTPUT_DIR/metrics.json" ]]; do
        resume_args=()
        if [[ -f "$OUTPUT_DIR/checkpoints/latest.pt" ]]; then
            resume_args+=(--resume)
        fi
        "$PYTHON_BIN" scripts/run_real_cim_training.py \
            --confirm-remote \
            "${common_args[@]}" \
            "${resume_args[@]}"

        mkdir -p "$DIAGNOSTIC_DIR"
        for checkpoint in "$OUTPUT_DIR"/checkpoints/step_*.pt; do
            [[ -e "$checkpoint" ]] || continue
            name=${checkpoint##*/}
            name=${name%.pt}
            diagnostic=$DIAGNOSTIC_DIR/$name.json
            if [[ ! -f "$diagnostic" ]]; then
                "$PYTHON_BIN" scripts/evaluate_overfit10_checkpoint.py \
                    --checkpoint "$checkpoint" \
                    --data "$DATA_FILE" \
                    --training-subset "$OUTPUT_DIR/positive_subset.npz" \
                    --output "$diagnostic"
            fi
        done
    done
else
    echo "Usage: $0 [preflight|run]" >&2
    exit 2
fi
