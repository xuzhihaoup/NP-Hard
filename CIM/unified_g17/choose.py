"""Use only one task's positive training set to choose its checkpoint, before fresh evaluation."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from data import FAMILIES, positives
from model import Gate, describe, load_counts, upper_to_matrix


@torch.no_grad()
def select(root, task):
    if task not in FAMILIES:
        raise ValueError("single task only")
    source = list(positives(task))
    measured = []
    for features, stages in [
        ("full", ("first", "decay")),
        ("evidence", ("evidence", "evidence_decay")),
    ]:
        counts = None
        if features == "evidence":
            counts = load_counts(
                root / "evidence" / f"{task}-evidence-17" / "counts.npz"
            )
        samples = [
            (
                *map(torch.from_numpy, describe(inst, features, counts)),
                pos.astype(np.float32),
            )
            for _, inst, pos in source
        ]
        model = Gate(counts)
        for stage in stages:
            for seed in (17, 29, 43):
                directory = root / stage / f"{task}-{features}-{seed}"
                for path in sorted(directory.glob("*.pt")):
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    cfg = saved["config"]
                    assert (
                        cfg["task"] == task
                        and cfg["seed"] == seed
                        and cfg["features"] == features
                    )
                    model.load_state_dict(saved["state"])
                    rate = []
                    density = []
                    for x, y, positive in samples:
                        gate = torch.cat(
                            [
                                model(u, v)
                                for u, v in zip(
                                    x.split(65536), y.split(65536), strict=True
                                )
                            ]
                        ).numpy()
                        matrix = upper_to_matrix(positive.shape[1], gate)
                        # With 0<rho<1 a bit should be active iff it has no active neighbors.
                        lower = (positive @ matrix == 0).astype(np.float32)
                        rate.append(float(np.mean(lower != positive)))
                        density.append(float(gate.mean()))
                    a, rho = map(float, model.scalars())
                    measured.append(
                        dict(
                            task=task,
                            path=str(path.relative_to(root)),
                            seed=seed,
                            step=saved["step"],
                            flips=float(np.mean(rate)),
                            density=float(np.mean(density)),
                            margin=a * min(rho, 1 - rho),
                        )
                    )
    measured.sort(
        key=lambda row: (row["flips"], row["density"], -row["margin"], row["path"])
    )
    selected = [next(row for row in measured if row["seed"] == s) for s in (17, 29, 43)]
    out = root / "selection"
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{task}.json").write_text(
        json.dumps(dict(best=measured[0], selected=selected, all=measured), indent=2)
    )
    print(task, [(x["path"], x["flips"], x["density"]) for x in selected], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=FAMILIES)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    args = p.parse_args()
    torch.set_num_threads(1)
    select(args.root, args.task)
