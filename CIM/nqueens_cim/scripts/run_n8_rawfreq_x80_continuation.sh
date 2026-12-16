#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env
MODE=${1:-help}

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

case "$MODE" in
    preflight)
        "$PYTHON_BIN" scripts/continue_rawfreq_to_80.py preflight
        ;;
    train-run)
        set -a
        source "$ENV_FILE"
        set +a
        declare -gx LICENSE_USER_ID="$LICENSE_USER_ID"
        declare -gx LICENSE_SDK_CODE="$LICENSE_SDK_CODE"
        if [[ -n "${WANDB_API_KEY:-}" ]]; then
            declare -gx WANDB_API_KEY="$WANDB_API_KEY"
        fi
        export KPP_STATS_ENABLED=false
        "$PYTHON_BIN" scripts/continue_rawfreq_to_80.py train-run
        ;;
    *)
        echo "Usage: $0 {preflight|train-run}" >&2
        exit 2
        ;;
esac
