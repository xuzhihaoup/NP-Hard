#!/usr/bin/env bash
# Local experiment only. Use a new root to preserve earlier evidence.
set -euo pipefail
cd "$(dirname "$0")"
base=${1:-outputs/reproduce-relations}
workers=${WORKERS:-6}
seeds=(17 29 43)
out="$base/relations"
bash run.sh -m unittest -q
bash run.sh holdout.py "$out/holdout.npz"
bash run.sh holdout.py "$out/confirm.npz" --confirm
for task in color sudoku; do
    bash run.sh relation_train.py --task "$task" --seeds "${seeds[@]}" --output "$out" \
        --modes bm contrast ratio4 ratio16 normalized shuffle regularized warm balanced balanced_bm
    bash run.sh relation_train.py --task "$task" --seeds "${seeds[@]}" --output "$base/quarter" \
        --modes balanced balanced_bm --divisor 4
    bash run.sh isolation.py "$task" --root "$out"
done
bash run.sh relation_train.py --task queens --seeds "${seeds[@]}" --output "$base/regression" --modes balanced_bm
for task in color sudoku queens; do
    bash run.sh relation_train.py --task "$task" --seeds "${seeds[@]}" --output "$base/relative" \
        --modes balanced_bm --omit-position
done
for phase in relations quarter relative regression; do
    bash run.sh relation_eval.py "$base/$phase" --workers "$workers"
done
bash run.sh relation_eval.py "$out" --split heldout --pattern '*-warm-*' --workers "$workers"
bash run.sh exchange_eval.py "$out" --pattern '*-warm-*' --workers "$workers"
for split in heldout confirm; do
    bash run.sh relation_eval.py "$out" --split "$split" --pattern '*-balanced_bm-*' --workers "$workers"
done
bash run.sh exchange_eval.py "$out" --pattern '*-balanced_bm-*' --split dev heldout confirm --workers "$workers"
bash run.sh relation_check.py "$base"
bash run.sh relation_plot.py "$out"
