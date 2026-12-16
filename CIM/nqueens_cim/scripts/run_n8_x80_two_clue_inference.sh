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
        "$PYTHON_BIN" scripts/run_two_clue_cim_inference.py preflight
        ;;
    inference-run)
        set -a
        source "$ENV_FILE"
        set +a
        declare -gx LICENSE_USER_ID="$LICENSE_USER_ID"
        declare -gx LICENSE_SDK_CODE="$LICENSE_SDK_CODE"
        export KPP_STATS_ENABLED=false
        "$PYTHON_BIN" scripts/run_two_clue_cim_inference.py inference-run
        ;;
    *)
        echo "Usage: $0 {preflight|inference-run}" >&2
        exit 2
        ;;
esac
