#!/usr/bin/env bash
# Explicit submit uses one optimization task for the two historic instances together.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KPP_STATS_ENABLED=false
steps=1000
if [[ "${1:-}" == --steps ]]; then
    steps="${2:?specify 400 or 1000}"
    shift 2
fi
if [[ "$steps" != 400 && "$steps" != 1000 ]]; then
    echo "Expected --steps 400 or 1000" >&2
    exit 2
fi
python3 continuous_device.py prepare --steps "$steps"
if (( $# == 0 )); then exit 0; fi
if [[ $# != 1 || ( "$1" != --submit && "$1" != --fetch ) ]]; then
    echo "Usage: bash continuous_device.sh [--steps 400|1000] [--submit|--fetch]" >&2
    exit 2
fi
folder="outputs/bit-bm-v1/continuous/float4-${steps}-sudoku-17/cim-pair"
if [[ ! -s "$folder/optimization/raw.npz" ]]; then
    if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
        source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
        export LICENSE_USER_ID LICENSE_SDK_CODE
    fi
    unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
    sdk=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
    "$sdk" -u continuous_device.py "${1#--}" --steps "$steps" >> "$folder/optimization.log" 2>&1
fi
python3 continuous_device.py review --steps "$steps"
