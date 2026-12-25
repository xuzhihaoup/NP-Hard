"""Controls. The ideal graph is an evaluation-only diagnostic, never routed to the learner."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch

from data import FAMILIES, positives
from evaluate import test_family
from evaluation import examples, target
from model import describe
from sampler import kernel


def keys(inst):
    # Canonicalize port order. Directed pairs already have identical forward/back descriptions.
    x, y = describe(inst, "full")
    for f, b in zip(x, y):
        yield min(f.tobytes(), b.tobytes())


def collect(family):
    seen = {}
    for _, inst, samples in positives(family):
        pos = samples.astype(float)
        active = (pos.T @ pos)[np.triu_indices(inst.width, 1)] > 0
        for key, hit in zip(keys(inst), active, strict=True):
            seen[key] = seen.get(key, False) or bool(hit)
    return seen


def count_gate(inst, seen):
    # No evidence at all -> gate remains in its initial off-state.
    return np.fromiter((not seen.get(key, True) for key in keys(inst)), np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("kind", choices=["init", "count", "ideal"])
    args = p.parse_args()
    torch.set_num_threads(1)
    kernel()
    args.output.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        seen = collect(family) if args.kind == "count" else None
        problems = list(examples(family))
        lookup = {}
        for ex in problems:
            if id(ex.inst) in lookup:
                continue
            if args.kind == "ideal":
                gate = target(ex).astype(np.uint8)
            elif args.kind == "count":
                gate = count_gate(ex.inst, seen)
            else:
                gate = np.zeros(ex.inst.width * (ex.inst.width - 1) // 2, np.uint8)
            lookup[id(ex.inst)] = gate
        for seed in (17, 29, 43):
            records = test_family(
                problems,
                lambda inst: lookup[id(inst)],
                float(np.log(2)),
                0.5,
                seed,
                20,
                100,
            )
            path = args.output / f"{family}-{args.kind}-{seed}.json"
            path.write_text(
                json.dumps(dict(records=records, control=args.kind, seed=seed))
            )
            print(path.name, sum(r["valid"] for r in records), len(records), flush=True)


if __name__ == "__main__":
    main()
