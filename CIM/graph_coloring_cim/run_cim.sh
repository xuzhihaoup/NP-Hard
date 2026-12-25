#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KPP_STATS_ENABLED=false
python_bin=${GRAPH_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
if [[ "${1:-}" == run || "${1:-}" == queue ]]; then
    if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
        source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
        export LICENSE_USER_ID LICENSE_SDK_CODE
    fi
    unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
fi
exec "$python_bin" real_cim.py "$@"
