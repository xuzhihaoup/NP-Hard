#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=${NQUEENS_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
if [[ ! -x "$python_bin" && -z "${NQUEENS_PYTHON:-}" ]]; then
    python_bin=python3
fi
exec "$python_bin" scripts/run_multisize_gibbs.py "$@"
