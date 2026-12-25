#!/usr/bin/env bash
# With no arguments, only compile and verify the two binary Sudoku instances.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KPP_STATS_ENABLED=false
if (( $# == 0 )); then
    exec python3 bit_device.py prepare
fi
if [[ $# != 1 || "$1" != --submit ]]; then
    echo "Usage: bash bit_device.sh [--submit]" >&2
    exit 2
fi
root=outputs/bit-bm-v1/long-sudoku-17/kaiwu-pair-v1
if [[ -s "$root/optimization/raw.npz" && -s "$root/sampling/raw.npz" ]]; then
    echo "Both results already saved."
    exit 0
fi
if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
    source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
    export LICENSE_USER_ID LICENSE_SDK_CODE
fi
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
sdk=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
pids=()
for mode in optimization sampling; do
    if [[ ! -s "$root/$mode/raw.npz" ]]; then
        "$sdk" -u bit_device.py submit --mode "$mode" >> "$root/$mode.log" 2>&1 &
        pids+=("$!")
    fi
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
