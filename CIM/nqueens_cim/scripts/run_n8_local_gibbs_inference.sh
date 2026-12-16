#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
TRAINING_OUTPUT=$PROJECT_DIR/outputs/n8-gibbs-pcd15-r2000-x20-local-20261211
CHECKPOINT=$TRAINING_OUTPUT/model.pt
MANIFEST=$TRAINING_OUTPUT/run_manifest.json
DISTRIBUTION_OUTPUT=$PROJECT_DIR/outputs/n8-gibbs-local-t1-c104-r2000-20261211
ANNEAL_OUTPUT=$PROJECT_DIR/outputs/n8-gibbs-local-anneal-c104-20261211
MODE=${1:-help}

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

[[ -f "$CHECKPOINT" ]] || {
    echo "Missing completed Gibbs checkpoint: $CHECKPOINT" >&2
    exit 1
}

case "$MODE" in
    distribution-run)
        "$PYTHON_BIN" scripts/run_local_gibbs_inference.py \
            --mode distribution \
            --checkpoint "$CHECKPOINT" \
            --training-manifest "$MANIFEST" \
            --output "$DISTRIBUTION_OUTPUT" \
            --chains 104 \
            --seed 20261213 \
            --temperature 1 \
            --burn-in-sweeps 5000 \
            --samples-per-chain 2000 \
            --thinning-sweeps 5
        ;;
    anneal-run)
        "$PYTHON_BIN" scripts/run_local_gibbs_inference.py \
            --mode anneal \
            --checkpoint "$CHECKPOINT" \
            --training-manifest "$MANIFEST" \
            --output "$ANNEAL_OUTPUT" \
            --chains 104 \
            --seed 20261214 \
            --sweeps-per-temperature 500 \
            --temperature-schedule 1.0 0.8 0.6 0.4 0.25 0.15 0.10 0.05
        ;;
    *)
        echo "Usage: $0 {distribution-run|anneal-run}" >&2
        exit 2
        ;;
esac
