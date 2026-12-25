#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:../nqueens_cim/src:../graph_coloring_cim/src:../../src:../cram4x4_cim/src:../cram9x9_cim/src
exec "${UNIFIED_PYTHON:-python3}" "$@"
