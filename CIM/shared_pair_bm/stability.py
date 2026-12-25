"""Reproduce the seed-29 optimization controls and the frozen stability experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch

from fit import fit, Schedule
from structures import OUT, SEEDS, TASKS, TRIPLES
from holdout import paired_trials  # sets up the triple_bm import path
from data import train_inputs

VARIANT = "stable-pool"
ROOT = OUT / VARIANT
OLD_RATE = OUT / "stability-old-rate"
NEW = (101, 102, 103)
NEW_QUEENS = tuple(range(101, 111))
CONTROLS = {
    "old": Schedule(),
    "clip01": Schedule(clip=0.1),
    "clip1": Schedule(clip=1.0),
    "clip001": Schedule(clip=0.01),
    "sweeps20": Schedule(sweeps=20),
    "chains256": Schedule(chains=256),
    **{f"lr{lr}": Schedule(lr=lr) for lr in (0.005, 0.003, 0.002, 0.001, 0.0005)},
}


def positives(seed):
    """Match the original training archive without fitting the triple_bm baseline."""
    path = TRIPLES / f"seed-{seed}" / "positives.npz"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for j, (_, graph, labels) in enumerate(train_inputs(seed)):
        arrays[f"h{j}"] = graph
        for task, y in labels.items():
            arrays[f"{task}_{j}"] = y
    np.savez_compressed(path, **arrays)


def run_one(case):
    task, seed, pcd = case
    suffix = "" if seed == pcd else f"-pcd-{pcd}"
    dest = ROOT / f"{task}-{seed}{suffix}"
    fit(task, seed, VARIANT, dest=dest, pcd_seed=pcd)
    if task == "queens":
        # The same observer at the old rate gives a two-factor comparison.
        fit(
            task,
            seed,
            VARIANT,
            dest=OLD_RATE / dest.name,
            pcd_seed=pcd,
            schedule=Schedule(),
        )


def control(key):
    fit(
        "queens",
        29,
        "empirical-pool",
        dest=OUT / "stability-screen" / key / "queens-29",
        schedule=CONTROLS[key],
    )


def shuffled(case):
    task, seed = case
    fit(task, seed, VARIANT, shuffle=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("screen", "train", "new", "original", "shuffle"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.phase == "original":
        for large in (False, True):
            paired_trials(VARIANT, args.workers, fresh=True, large=large)
        return
    if args.phase == "shuffle":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(positives, SEEDS))
            list(pool.map(shuffled, product(TASKS, SEEDS)))
        paired_trials(VARIANT + "-shuffle", args.workers, fresh=True)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        if args.phase == "screen":
            list(pool.map(control, CONTROLS))
            return
        new = args.phase == "new"
        seeds = NEW if new else SEEDS
        list(pool.map(positives, seeds))
        cases = [(t, s, s) for t in TASKS[1:] for s in seeds]
        pairs = [(s, s) for s in NEW_QUEENS] if new else product(SEEDS, repeat=2)
        cases.extend(("queens", i, j) for i, j in pairs)
        list(pool.map(run_one, cases))


if __name__ == "__main__":
    main()
