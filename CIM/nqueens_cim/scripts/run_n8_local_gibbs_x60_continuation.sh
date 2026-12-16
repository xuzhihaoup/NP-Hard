#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/aaa/EBM/NP/CIM/nqueens_cim
PYTHON_BIN=/home/aaa/EBM/BM/.venv-kaiwu/bin/python
ENV_FILE=/home/aaa/EBM/BM/.env

cd "$PROJECT_DIR"
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

set -a
source "$ENV_FILE"
set +a
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    declare -gx WANDB_API_KEY="$WANDB_API_KEY"
fi

"$PYTHON_BIN" scripts/continue_local_gibbs_to_60.py
