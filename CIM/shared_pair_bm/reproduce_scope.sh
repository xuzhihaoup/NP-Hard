#!/usr/bin/env bash
# All training and inference are local. No SDK calls.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover -q
python3 scope_audit.py train
if [[ ! -f ../triple_bm/outputs/v1/inputs.npz ]]; then
    (cd ../triple_bm && python3 -c "from prepare import suite; suite()")
fi
if [[ ! -f outputs/v1/holdout.npz ]]; then python3 holdout.py --prepare; fi
if [[ ! -f outputs/v1/fresh.npz ]]; then python3 holdout.py --prepare --fresh; fi
python3 -c 'from stability_audit import independent_inputs; independent_inputs()'
for phase in isolate boards transfer triples paired; do
    python3 scope_audit.py "$phase"
done
python3 scope_bounds.py
python3 certify_role.py
python3 verify.py role-pool
