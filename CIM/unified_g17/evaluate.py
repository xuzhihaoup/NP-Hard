"""Untuned final checkpoints, evaluated after training. Never filter a board by the oracle."""

import argparse
import json
import multiprocessing
from pathlib import Path
import numpy as np
import torch

from data import FAMILIES
from model import Gate, predict, upper_to_matrix, load_counts
from sampler import kernel
from solve import logical_energy, solve
from evaluation import examples, target, grading


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Gate(
        load_counts(path.parent / "counts.npz")
        if ckpt["config"]["features"] == "evidence"
        else None
    )
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt["config"]


def test_family(examples_, mask_for, a, rho, trial, chains, sweeps):
    results = []
    last = None
    for idx, ex in enumerate(examples_):
        inst = ex.inst
        changed = last is not inst
        if changed:
            mask = mask_for(inst)
            matrix = upper_to_matrix(inst.width, mask)
            last = inst
        states, j, unit = solve(
            matrix, ex.fixed, a, rho, [20261222, trial, idx], chains, sweeps
        )
        if changed:
            actual = target(ex)
            fp = int((~actual & (mask == 1)).sum())
            fn = int((actual & (mask == 0)).sum())
        flags = grading(ex, states)
        y = states[j]
        s = y.reshape(
            -1, 1 if ex.family == "queens" else (3 if ex.family == "color" else 9)
        ).sum(1)
        energy = a * logical_energy(matrix, y, rho)
        witness_energy = a * logical_energy(matrix, ex.witness, rho)
        results.append(
            dict(
                name=ex.name,
                group=ex.group,
                case_seed=[20261222, trial, idx],
                active=int(y.sum()),
                missing=None if ex.family == "queens" else int((s == 0).sum()),
                multiple=None if ex.family == "queens" else int((s > 1).sum()),
                valid=bool(flags[j]),
                first=bool(flags[0]),
                any_valid=bool(flags.any()),
                selected=j,
                positions=np.flatnonzero(y).tolist(),
                A=a,
                rho=rho,
                unit=unit,
                spins=int((ex.fixed < 0).sum() + 4),
                fp=fp,
                fn=fn,
                edges=int(mask.sum()),
                truth=int(actual.sum()),
                energy=energy,
                witness=witness_energy,
                below_witness=bool(energy < witness_energy - 1e-6),
            )
        )
    return results


def evaluate_one(args):
    path, chains, sweeps = args
    out = path.parent / (path.stem + f"-eval-{chains}x{sweeps}.json")
    model, conf = load(path)
    a, rho = [float(z.detach()) for z in model.scalars()]
    if conf["task"] not in FAMILIES:
        raise ValueError("expected a single-task checkpoint")
    results = test_family(
        examples(conf["task"]),
        lambda inst: predict(model, inst, conf["features"]),
        a,
        rho,
        conf["seed"],
        chains,
        sweeps,
    )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(config=conf, chains=chains, sweeps=sweeps, records=results))
    )
    tmp.replace(out)
    print(path.parent.name, sum(r["valid"] for r in results), len(results), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pattern", default="*")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chains", type=int, default=20)
    p.add_argument("--sweeps", type=int, default=100)
    args = p.parse_args()
    paths = sorted(
        p
        for p in args.root.glob(args.pattern + "/final.pt")
        if p.parent.name.split("-")[0] in FAMILIES
    )
    if not paths or min(args.chains, args.sweeps, args.workers) < 1:
        p.error("invalid inputs")
    torch.set_num_threads(1)
    kernel()
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        pool.map(
            evaluate_one, [(f, args.chains, args.sweeps) for f in paths], chunksize=1
        )


if __name__ == "__main__":
    main()
