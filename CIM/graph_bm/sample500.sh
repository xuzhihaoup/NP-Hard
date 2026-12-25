#!/usr/bin/env bash
# Default is offline; --submit may create up to 40 new Kaiwu sampling requests.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KPP_STATS_ENABLED=false
if (( $# == 0 )); then exec python3 sample500.py prepare; fi
if [[ $# != 1 || ( "$1" != --submit && "$1" != --fetch ) ]]; then
    echo "Usage: bash sample500.sh [--submit|--fetch]" >&2
    exit 2
fi
python3 sample500.py prepare
if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
    source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
    export LICENSE_USER_ID LICENSE_SDK_CODE
fi
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
sdk=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
exec "$sdk" -u sample500.py "${1#--}"
