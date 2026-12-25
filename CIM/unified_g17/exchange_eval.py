"""Check if a learned graph can be solved with multi-bit exchanges. No repairing Gibbs samples."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import torch
import exchange
from evaluation import examples, grading, target
from relations import load, predict
from model import upper_to_matrix
from solve import condition, integer_unit, compile_matrix, logical_energy


def run(job):
    path, kind, attempts, moves, kick = job
    m, cfg = load(path)
    a, rho = [t.detach().item() for t in m.scalars()]
    assert a > 0 and 0 < rho < 1
    if kind == "dev":
        cases = examples(cfg["task"])
    else:
        from holdout import cases_for

        cases = cases_for(
            cfg["task"],
            path.parents[1] / ("confirm.npz" if kind == "confirm" else "holdout.npz"),
            kind == "confirm",
        )
    rows = []
    last = None
    exchange.kernel()
    for i, ex in enumerate(cases):
        if ex.inst is not last:
            last = ex.inst
            predicted = predict(m, last)
            matrix = upper_to_matrix(last.width, predicted)
        seed = [20261222, cfg["seed"], i]
        tick = time.perf_counter()
        full, size, bound, stats = exchange.solve(
            matrix, ex.fixed, last.sites, seed, attempts, moves, kick
        )
        seconds = time.perf_counter() - tick
        # All rule and witness checks below happen after the result is frozen.
        actual = target(ex)
        valid = bool(grading(ex, full[None])[0])
        free, w, counts = condition(matrix, ex.fixed)
        unit = integer_unit(w, counts, a, rho)
        err = None
        if unit is not None:
            M = compile_matrix(w, counts, a, rho, unit)
            vals = np.stack(
                (full[free], ex.witness[free], np.zeros(len(free)), np.ones(len(free)))
            )
            spins = np.column_stack((vals * 2 - 1, np.ones((len(vals), 4))))
            scores = -((spins @ M) * spins).sum(1)
            eff = round(unit * rho / 2) * 2 / unit
            local = 8 * unit * (vals @ (counts - eff) + ((vals @ w) * vals).sum(1) / 2)
            err = float(np.max(np.abs(scores - scores[2] - local)))
            if err > 1e-7:
                raise ValueError("integer energy mismatch")
        rows.append(
            dict(
                name=ex.name,
                group=ex.group,
                seed=seed,
                valid=valid,
                equals_witness=np.array_equal(ex.witness, full),
                free_active=size,
                bound=bound,
                selected=np.flatnonzero(full).tolist(),
                energy=a * logical_energy(matrix, full, rho),
                attempted=int(stats[0]),
                moves=int(stats[1]),
                seconds=seconds,
                unit=unit,
                int_error=err,
                fp=int((predicted & ~actual).sum()),
                fn=int(((predicted == 0) & actual).sum()),
            )
        )
    out = path.parent / f"{path.stem}-{kind}-exchange.json"
    out.write_text(
        json.dumps(
            dict(
                config=cfg,
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                attempts=attempts,
                moves=moves,
                kick=kick,
                records=rows,
            )
        )
    )
    print(path.parent.name, kind, sum(r["valid"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pattern", default="*-warm-*")
    p.add_argument(
        "--split",
        choices=("dev", "heldout", "confirm"),
        nargs="+",
        default=["dev", "heldout"],
    )
    p.add_argument("--attempts", type=int, default=20)
    p.add_argument("--moves", type=int, default=100000)
    p.add_argument("--kick", type=float, default=0.03)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(1)
    exchange.kernel()
    jobs = [
        (path, split, args.attempts, args.moves, args.kick)
        for path in sorted(args.root.glob(args.pattern + "/final.pt"))
        for split in args.split
    ]
    if not jobs:
        p.error("no matching checkpoints")
    with mp.get_context("fork").Pool(args.workers) as pool:
        pool.map(run, jobs, chunksize=1)
