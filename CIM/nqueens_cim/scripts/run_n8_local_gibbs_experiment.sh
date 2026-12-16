#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
DATA=$PROJECT_DIR/data/nqueens_n8_all.npz
OUTPUT=$PROJECT_DIR/outputs/n8-gibbs-pcd15-r2000-x20-local-20261211
RUN_ID=nq8_gibbs_pcd15r2000x20_20261211
MODE=${1:-help}

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

load_wandb_credentials() {
    set -a
    source "$ENV_FILE"
    set +a
    if [[ -n "${WANDB_API_KEY:-}" ]]; then
        declare -gx WANDB_API_KEY="$WANDB_API_KEY"
    fi
}

common=(
    --data "$DATA"
    --output "$OUTPUT"
    --run-id "$RUN_ID"
    --n 8
    --steps 20
    --steps-this-invocation 20
    --chains 15
    --initial-burn-in-sweeps 1000
    --adaptation-sweeps 100
    --samples-per-chain 2000
    --thinning-sweeps 1
    --temperature 1
    --learning-rate 0.03
    --l2 0
    --gradient-clip 5
    --parameter-clip 4
    --seed 20261212
    --wandb-mode online
    --wandb-project CIM-NP
)

case "$MODE" in
    train-run)
        [[ -f "$DATA" ]] || {
            echo "Missing N=8 dataset: $DATA" >&2
            exit 1
        }
        if [[ -f "$OUTPUT/metrics.json" ]]; then
            echo "Local Gibbs training is already complete: $OUTPUT/metrics.json"
            exit 0
        fi
        load_wandb_credentials
        resume_args=()
        if [[ -f "$OUTPUT/checkpoints/latest.pt" ]]; then
            resume_args+=(--resume)
        fi
        "$PYTHON_BIN" scripts/run_local_gibbs_training.py \
            "${common[@]}" \
            "${resume_args[@]}"
        ;;
    *)
        echo "Usage: $0 train-run" >&2
        exit 2
        ;;
esac
