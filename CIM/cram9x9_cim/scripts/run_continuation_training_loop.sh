#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/cram9x9_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA_FILE=/home/aaa/EBM/NP/data/frm/continuation/train-s012-unique.npz
PARENT_MODEL=$PROJECT_DIR/outputs/train-equalcluster-s48-r8-p8-n100-r3-20261203a/model.pt
OUTPUT_DIR=$PROJECT_DIR/outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a
RUN_ID=cram9x9_cont_s48_l1_lr001_20261203a

cd "$PROJECT_DIR"
set -a
source "$ENV_FILE"
set +a
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export KPP_STATS_ENABLED=false
export PYTHONPATH=src:../cram4x4_cim/src

while [[ ! -f "$OUTPUT_DIR/metrics.json" ]]; do
    resume_args=()
    if [[ -f "$OUTPUT_DIR/checkpoints/latest.pt" ]]; then
        resume_args+=(--resume)
    else
        resume_args+=(
            --warm-start-checkpoint "$PARENT_MODEL"
            --warm-start-nonpeer-threshold 1.5
            --warm-start-nonpeer-prox-type elementwise
        )
    fi

    if ! "$PYTHON_BIN" scripts/run_real_cim_training.py \
        --confirm-remote \
        --data "$DATA_FILE" \
        --output "$OUTPUT_DIR" \
        --run-id "$RUN_ID" \
        --n-train 2997 \
        --subset-seed 1000 \
        --steps 10 \
        --steps-this-invocation 1 \
        --perturbations-per-step 8 \
        --hardware-repeats-per-perturbation 3 \
        --sample-number 100 \
        --onehot-integer-level -96 \
        --unary-scale 0.2 \
        --pairwise-scale 0.9 \
        --quantization-scale 48 \
        --reference-spins 8 \
        --synchronization-penalty 5.291666666666667 \
        --temperature 1 \
        --learning-rate 0.01 \
        --l2 0.001 \
        --nonpeer-l1 2.0 \
        --nonpeer-l1-mode elementwise \
        --gradient-clip 5 \
        --parameter-clip 4 \
        --seed 20261205 \
        --minimum-onehot-valid-rate 0.5 \
        --minimum-block-onehot-valid-rate 0.1 \
        --minimum-pair-survival-rate 0.25 \
        --minimum-reference-survival-rate 0.7 \
        --minimum-reference-alignment-rate 0.9 \
        --minimum-block-reference-alignment-rate 0.7 \
        --minimum-negative-samples 1200 \
        --minimum-valid-samples-per-perturbation-cluster 30 \
        --maximum-nonzero-to-zero-rate 0.75 \
        --minimum-cross-variable-edge-survival-rate 0.6 \
        --minimum-onehot-edge-survival-rate 1 \
        --minimum-reference-sync-survival-rate 1 \
        --poll-seconds 2 \
        --timeout-seconds 1800 \
        --max-network-attempts 20 \
        "${resume_args[@]}"
    then
        if compgen -G "$OUTPUT_DIR/rejected_steps/*.json" >/dev/null; then
            echo "Training stopped by a pre-registered quality gate."
            exit 2
        fi
        echo "Training invocation failed before a terminal quality decision."
        exit 1
    fi
done

echo "Continuation training completed all configured steps."
