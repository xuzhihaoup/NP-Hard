#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-outputs/replay}
device=${DEVICE:-cpu}
workers=${WORKERS:-6}
seeds=(17 29 43)
bash run.sh -m unittest -q
for task in queens color sudoku; do
    bash run.sh train.py --task "$task" --device "$device" --seeds "${seeds[@]}" --features full direction endpoints --output "$out/first"
    bash run.sh train.py --task "$task" --device "$device" --seeds "${seeds[@]}" --steps 1200 --cosine --output "$out/decay"
    bash run.sh probe.py "$task" --output "$out/probe"
done
DEVICE="$device" bash run_evidence.sh "$out/evidence"
DEVICE="$device" bash run_evidence.sh "$out/evidence_decay" decay
for phase in first decay probe evidence evidence_decay; do
    bash run.sh evaluate.py "$out/$phase" --workers "$workers"
done
for mode in init count ideal; do
    bash run.sh controls.py "$out/controls" "$mode"
done
for task in queens color sudoku; do
    bash run.sh choose.py "$task" --root "$out"
    bash run.sh fresh.py "$task" --root "$out"
done
bash run.sh audit.py "$out"
bash run.sh plot_results.py "$out"
