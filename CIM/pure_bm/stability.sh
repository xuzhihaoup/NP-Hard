#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KPP_STATS_ENABLED=false
if [[ " $* " == *" --submit "* ]]; then
    if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
        source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
        export LICENSE_USER_ID LICENSE_SDK_CODE
    fi
    unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
fi
exec "${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}" -u stability.py "$@"
