#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == run ]]; then
    export KPP_STATS_ENABLED=false
    if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
        source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
        export LICENSE_USER_ID LICENSE_SDK_CODE
    fi
    unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
    export UNIFIED_PYTHON=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
fi
exec bash run.sh hardware.py "$@"
