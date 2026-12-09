#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA_FILE=$PROJECT_DIR/data/overfit10_seed20261208.npz
PARENT_MODEL=$PROJECT_DIR/outputs/train-overfit10-s48-r8-p105-p4-n200-r3-u1-g0-lr003-noaug-20261208d/model.pt
OUTPUT_DIR=$PROJECT_DIR/outputs/train-overfit10-cont-s48-r8-p105-p4-n200-r3-u1-g0-lr01-noaug-20261208f
RUN_ID=cram9x9_overfit10_cont_lr01_20261208f
DIAGNOSTIC_DIR=$OUTPUT_DIR/overfit_diagnostics

cd "$PROJECT_DIR"
set -a
source "$ENV_FILE"
set +a
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export KPP_STATS_ENABLED=false
export PYTHONPATH=src:../cram4x4_cim/src

if [[ ! -f "$DATA_FILE" || ! -f "$PARENT_MODEL" ]]; then
    echo "Missing frozen overfit dataset or finalized parent model." >&2
    exit 1
fi

while [[ ! -f "$OUTPUT_DIR/metrics.json" ]]; do
    initialization_args=()
    if [[ -f "$OUTPUT_DIR/checkpoints/latest.pt" ]]; then
        initialization_args+=(--resume)
    else
        initialization_args+=(
            --warm-start-checkpoint "$PARENT_MODEL"
            --warm-start-nonpeer-threshold 0
            --warm-start-nonpeer-prox-type elementwise
        )
    fi

    "$PYTHON_BIN" scripts/run_real_cim_training.py \
        --confirm-remote \
        --data "$DATA_FILE" \
        --output "$OUTPUT_DIR" \
        --run-id "$RUN_ID" \
        --n-train 10 \
        --subset-seed 20261208 \
        --steps 2 \
        --steps-this-invocation 1 \
        --perturbations-per-step 4 \
        --hardware-repeats-per-perturbation 3 \
        --sample-number 200 \
        --onehot-penalty 10.5 \
        --unary-scale 1 \
        --pairwise-scale 0 \
        --quantization-scale 48 \
        --reference-spins 8 \
        --synchronization-penalty 5.291666666666667 \
        --temperature 1 \
        --learning-rate 0.1 \
        --l2 0 \
        --nonpeer-l1 0 \
        --nonpeer-l1-mode elementwise \
        --gradient-clip 5 \
        --parameter-clip 4 \
        --seed 20261209 \
        --no-digit-permutation-augmentation \
        --minimum-onehot-valid-rate 0.5 \
        --minimum-block-onehot-valid-rate 0.1 \
        --minimum-pair-survival-rate 0 \
        --minimum-reference-survival-rate 0.7 \
        --minimum-reference-alignment-rate 0.9 \
        --minimum-block-reference-alignment-rate 0.7 \
        --minimum-negative-samples 512 \
        --minimum-valid-samples-per-perturbation-cluster 20 \
        --maximum-nonzero-to-zero-rate 1 \
        --minimum-cross-variable-edge-survival-rate 0.6 \
        --minimum-cross-variable-edge-survival-rate-warmup 0 \
        --quantization-warmup-steps 1 \
        --minimum-onehot-edge-survival-rate 1 \
        --minimum-reference-sync-survival-rate 1 \
        --poll-seconds 2 \
        --timeout-seconds 1800 \
        --max-network-attempts 20 \
        "${initialization_args[@]}"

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

"$PYTHON_BIN" scripts/evaluate_overfit10_checkpoint.py \
    --checkpoint "$OUTPUT_DIR/model.pt" \
    --data "$DATA_FILE" \
    --training-subset "$OUTPUT_DIR/positive_subset.npz" \
    --output "$DIAGNOSTIC_DIR/final_model.json"

echo "Overfit-10 continuation and offline audits completed."
