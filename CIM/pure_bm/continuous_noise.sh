#!/usr/bin/env bash
# Manual remote actions only. Default is offline preparation.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KPP_STATS_ENABLED=false
root=outputs/bit-bm-v1/continuous/float4-400-sudoku-17/cim-noise-seed20261225
if [[ $# == 0 ]]; then exec python3 continuous_noise.py prepare; fi
if [[ $# != 1 || ( "$1" != --submit && "$1" != --fetch ) ]]; then exit 2; fi
if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
    source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
    export LICENSE_USER_ID LICENSE_SDK_CODE
fi
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
sdk=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
exec "$sdk" -u continuous_noise.py "${1#--}" >> "$root/device.log" 2>&1
