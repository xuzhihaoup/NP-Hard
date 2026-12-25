#!/usr/bin/env bash
# With no arguments only compile and check the five block-diagonal matrices.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KPP_STATS_ENABLED=false
root=outputs/bit-bm-v1/continuous/float4-400-sudoku-17/cim-ten-seed20261224
mode_args=()
if [[ "${1:-}" == --sampling-2000 ]]; then
    mode_args=(--sampling-2000)
    root="$root/sampling-2000"
    shift
fi
python3 continuous_ten.py prepare "${mode_args[@]}"
if (( $# == 0 )); then exit 0; fi
if [[ $# != 1 || ( "$1" != --submit && "$1" != --fetch ) ]]; then
    echo "Usage: bash continuous_ten.sh [--sampling-2000] [--submit|--fetch]" >&2
    exit 2
fi
if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
    source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
    export LICENSE_USER_ID LICENSE_SDK_CODE
fi
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
sdk=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
pids=()
for i in 1 2 3 4 5; do
    folder="$root/batch-0$i"
    if [[ -s "$folder/raw.npz" ]]; then continue; fi
    "$sdk" -u continuous_ten.py "${1#--}" --slot "$i" "${mode_args[@]}" >> "$folder/device.log" 2>&1 &
    pids+=("$!")
    sleep 2
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
