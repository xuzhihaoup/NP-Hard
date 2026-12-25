#!/usr/bin/env bash
# Full local protocol. Run in the foreground in a new directory. No hardware SDK calls.
set -euo pipefail
cd "$(dirname "$0")"
root=${1:-outputs/three-color-replay}
for task in standard typed; do
    for seed in 17 29 43; do
        run="$root/$task-$seed"
        bash run.sh train --task "$task" --seed "$seed" --output "$run"
        bash run.sh audit --task "$task" --run "$run"
        bash run.sh evaluate --task "$task" --run "$run"
        bash run.sh evaluate --task "$task" --run "$run" --sizes 250 --degrees 5 \
            --sweeps 400 --output "$run/long"
    done
done
bash run.sh verify --root "$root"
"${GRAPH_PYTHON:-python3}" plot.py "$root"
