#!/usr/bin/env bash
# Run sequentially to limit CPU use. No SDK, network or external logging.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m unittest test_pure -v
python3 cases.py
for seed in 17 29 43; do
    python3 train.py graph --seed "$seed"
    python3 evaluate.py graph --seed "$seed"
    python3 evaluate.py graph --seed "$seed" --solver anneal --chains 20 --moves 800
    python3 train.py smooth --seed "$seed" --steps 1000 --tag long-
    python3 evaluate.py smooth --tag long- --seed "$seed"
    python3 evaluate.py smooth --tag long- --seed "$seed" --solver beam
    python3 verify.py --seed "$seed"
    python3 verify.py --seed "$seed" --confirm
done
python3 evaluate.py count
python3 evaluate.py count --solver anneal --chains 20 --moves 800
python3 evaluate.py sudoku_oracle
python3 evaluate.py sudoku_oracle --solver beam
if [[ "${1:-}" == "--full" ]]; then
    for seed in 17 29 43; do
        python3 train.py graph --seed "$seed" --shuffle
        python3 train.py smooth --seed "$seed" --steps 1000 --tag long- --shuffle
        for kind in blind flat radix bounded relabel tensor smooth; do
            python3 train.py "$kind" --seed "$seed"
            python3 evaluate.py "$kind" --seed "$seed"
            python3 evaluate.py "$kind" --seed "$seed" --solver beam
        done
        for kind in blind flat radix; do
            python3 train.py "$kind" --seed "$seed" --tag slow- --lr 0.01 --steps 1000
            python3 evaluate.py "$kind" --seed "$seed" --tag slow- --sizes 9
        done
        python3 train.py tensor --seed "$seed" --steps 2000 --tag long-
        python3 evaluate.py tensor --seed "$seed" --tag long-
        python3 evaluate.py tensor --seed "$seed" --tag long- --solver beam
        for size in 1 10 100; do
            python3 train.py smooth --seed "$seed" --steps 1000 --tag long- --boards "$size"
        done
    done
    for row in 510 980 746 996 608 122 115 852 896 392; do
        python3 train.py smooth --seed 17 --steps 1000 --tag long- --row "$row"
    done
    python3 audit.py
    python3 isolate.py
fi
