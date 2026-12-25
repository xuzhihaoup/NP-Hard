#!/usr/bin/env bash
# With no arguments, compile and verify offline only. A fresh --submit costs 20 tasks.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KPP_STATS_ENABLED=false
python3 device.py prepare
if (( $# == 0 )); then exit 0; fi
if [[ $# != 1 || ( "$1" != --submit && "$1" != --fetch ) ]]; then
    echo "Usage: bash device.sh [--submit|--fetch]" >&2
    exit 2
fi
if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
    source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
    export LICENSE_USER_ID LICENSE_SDK_CODE
fi
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
sdk=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
root=outputs/v1/kaiwu500
status=0
for start in 0 5; do
    pids=()
    for ((j=start; j<start+5; j++)); do
        for task in exact1 nae; do
            job=$(printf '%s_960_%02d' "$task" "$j")
            folder="$root/$job"
            if [[ -s "$folder/raw.npz" ]]; then continue; fi
            "$sdk" -u device.py "${1#--}" --job "$job" >> "$folder/device.log" 2>&1 &
            pids+=("$!")
            sleep 2
        done
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
done
exit "$status"
