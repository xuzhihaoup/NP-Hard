#!/usr/bin/env bash
# Purely local training, evaluation and compiler checks. No SDK submission.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover
python3 check_band.py
python3 train_graph.py
python3 evaluate_graph.py --workers "${WORKERS:-12}"
python3 evaluate_graph.py --modes integer --workers "${WORKERS:-12}" --chains 80 --sweeps 3200
python3 export_cim.py
python3 audit_graph.py
python3 plot_graph.py
