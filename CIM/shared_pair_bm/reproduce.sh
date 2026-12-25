#!/usr/bin/env bash
# Local training and audits only. No cloud credentials or device calls.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest discover -q
for seed in 17 29 43; do
    if [[ ! -f ../triple_bm/outputs/v1/seed-$seed/positives.npz ]]; then
        (cd ../triple_bm && python3 train_triples.py --seeds "$seed")
    fi
    if [[ ! -f ../pure_bm/outputs/signed-v1/queens-calibrated-$seed/model.pt ]]; then
        (cd ../pure_bm && python3 signed_train.py queens calibrated --m 8 --lr .01 --steps 1200 --warmup 1000 --seed "$seed")
    fi
done
if [[ ! -f ../triple_bm/outputs/v1/inputs.npz ]]; then
    (cd ../triple_bm && python3 prepare.py)
fi
for variant in strict full table centered strict-pool centered-pool sparse-pool spin-pool spin-sparse-pool empirical-pool; do
    settings=(ordinary)
    if [[ $variant == strict || $variant == centered-pool || $variant == empirical-pool ]]; then
        settings+=(shuffle)
    fi
    for method in "${settings[@]}"; do
        opts=()
        if [[ $method == shuffle ]]; then opts+=(--shuffle); fi
        for seed in 17 29 43; do
            pids=()
            for task in queens exact1 nae; do
                python3 fit.py "$task" --seed "$seed" --variant "$variant" "${opts[@]}" &
                pids+=("$!")
            done
            for pid in "${pids[@]}"; do wait "$pid"; done
        done
    done
done
python3 experiment.py strict full table centered strict-pool centered-pool
python3 holdout.py --prepare strict centered-pool strict-shuffle centered-pool-shuffle sparse-pool spin-pool spin-sparse-pool
python3 holdout.py --prepare --fresh strict empirical-pool empirical-pool-shuffle
python3 holdout.py --fresh --large strict empirical-pool empirical-pool-shuffle
python3 diagnose.py
python3 verify.py
python3 summarize.py
