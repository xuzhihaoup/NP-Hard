#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:../../src:../graph_coloring_cim/src:../cram4x4_cim/src:../cram9x9_cim/src:../nqueens_cim/src
exec "${SUDOKU_PYTHON:-python3}" "$@"
