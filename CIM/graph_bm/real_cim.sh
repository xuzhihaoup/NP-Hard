#!/usr/bin/env bash
# Offline preflight by default. A fresh --submit run uses five optimization tasks.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KPP_STATS_ENABLED=false
python3 real_cim.py prepare
if (( $# == 0 )); then exit 0; fi
if [[ $# != 1 || ( "$1" != --submit && "$1" != --fetch ) ]]; then
    echo "Usage: bash real_cim.sh [--submit|--fetch]" >&2
    exit 2
fi
if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
    source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
    export LICENSE_USER_ID LICENSE_SDK_CODE
fi
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
sdk=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
pids=()
for job in maxcut mis clique cover small; do
    folder="outputs/v1/kaiwu-band-v1/$job"
    if [[ -s "$folder/raw.npz" ]]; then continue; fi
    "$sdk" -u real_cim.py "${1#--}" --job "$job" >> "$folder/device.log" 2>&1 &
    pids+=("$!")
    sleep 2
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
