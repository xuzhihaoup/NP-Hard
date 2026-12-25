#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
options=()
if [[ "${2:-}" == decay ]]; then
    options=(--steps 1200 --cosine)
fi
for task in queens color sudoku; do
    bash run.sh train.py --task "$task" --device "${DEVICE:-cpu}" --features evidence --seeds 17 29 43 "${options[@]}" --output "${1:-outputs/evidence}"
done
