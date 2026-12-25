#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${1:-outputs/replay}
bash run.sh official.py "$root/official.npz"
for mode in shared blind nonnegative; do
    for seed in 17 29 43; do
        run="$root/$mode-$seed"
        bash run.sh train.py --seed "$seed" --mode "$mode" --output "$run"
        bash run.sh evaluate.py "$run"
        if [[ "$mode" == nonnegative ]]; then
            bash run.sh compact.py "$run"
            bash run.sh focused.py "$run" --matched
            bash run.sh focused.py "$run"
            bash run.sh focused.py "$run" --budget 4194304
            bash run.sh focused.py "$run" --official "$root/official.npz" --matched
            bash run.sh focused.py "$run" --official "$root/official.npz" --budget 4194304
        fi
    done
done
bash run.sh verify.py "$root"
