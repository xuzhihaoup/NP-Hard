"""Evaluate frozen relation networks in the unchanged full binary G17 solver."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import torch
from data import FAMILIES
from relations import load, predict
from evaluation import examples
from evaluate import test_family
from sampler import kernel


@torch.no_grad()
def one(job):
    path, kind, chains, sweeps = job
    model, cfg = load(path)
    a, rho = map(float, model.scalars())
    if kind == "dev":
        cases = examples(cfg["task"])
    else:
        from holdout import cases_for

        cases = cases_for(
            cfg["task"],
            path.parents[1] / ("confirm.npz" if kind == "confirm" else "holdout.npz"),
            kind == "confirm",
        )
    rows = test_family(
        cases, lambda inst: predict(model, inst), a, rho, cfg["seed"], chains, sweeps
    )
    target = path.parent / f"{path.stem}-{kind}-{chains}x{sweeps}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(config=cfg, chains=chains, sweeps=sweeps, records=rows))
    )
    tmp.replace(target)
    print(
        path.parent.name,
        path.stem,
        kind,
        "exact",
        sum(not (r["fp"] + r["fn"]) for r in rows),
        "solved",
        sum(r["valid"] for r in rows),
        len(rows),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chains", type=int, default=20)
    p.add_argument("--sweeps", type=int, default=100)
    p.add_argument("--split", choices=("dev", "heldout", "confirm"), default="dev")
    p.add_argument("--pattern", default="*")
    p.add_argument("--tags", nargs="+", default=["final", "warm"])
    args = p.parse_args()
    torch.set_num_threads(1)
    kernel()
    paths = [
        f
        for tag in args.tags
        for f in sorted(args.root.glob(f"{args.pattern}/{tag}.pt"))
        if f.parent.name.split("-")[0] in FAMILIES
    ]
    if not paths or min(args.workers, args.chains, args.sweeps) <= 0:
        p.error("check input path and budget")
    with mp.get_context("fork").Pool(args.workers) as pool:
        pool.map(
            one,
            [(path, args.split, args.chains, args.sweeps) for path in paths],
            chunksize=1,
        )
