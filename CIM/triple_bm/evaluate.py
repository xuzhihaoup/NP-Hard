"""Local Gibbs on raw BM couplings. No label-based repair or restriction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import numpy as np
from energy import HERE, OUT, expand, features, read_model
from data import SIZES, TASKS, violations
from prepare import checkpoint

sys.path.insert(0, str(HERE.parent / "graph_bm"))
from inference import kernel, sample


def solve(n, t, theta, seed, chains, sweeps):
    b, w = expand(n, t, theta)
    # Same temperature rule for both problems as in graph_bm/inference.py.
    temp0 = float(np.max(np.abs(w))) or float(np.max(np.abs(b))) or 1.0
    high = max(temp0, 0.5 * np.sqrt((w * w).sum() / n))
    temp = np.geomspace(high, 0.04 * temp0, sweeps)
    x0 = np.random.default_rng(seed).integers(2, size=(chains, n), dtype=np.uint8)
    _, best, e = sample(b, w, x0, temp, seed)
    k = int(e.argmin())
    np.testing.assert_allclose(e, features(n, t, best) @ theta, atol=1e-7, rtol=1e-10)
    return best[k], float(e[k]), best


def evaluate(name, chains, sweeps, workers, train_seed=17, repeat=0):
    theta = {task: read_model(checkpoint(task, name, train_seed)) for task in TASKS}
    jobs = []
    with np.load(OUT / "inputs.npz") as ds:
        for key in ds.files:
            task, n, j = key.split("_")
            if int(n) not in SIZES or (repeat and int(n) != 960):
                continue
            jobs.append((key, task, int(n), int(j), ds[key]))

    def run(job):
        key, task, n, j, t = job
        seed = 728000 + 100 * n + j + 1000000 * repeat
        x, e, best = solve(n, t, theta[task], seed, chains, sweeps)
        # All external grading happens after lowest energy selection.
        bad = int(violations(t, x, task)[0])
        return dict(
            key=key,
            task=task,
            n=n,
            triples=len(t),
            family="paired" if j < 4 else "d3" if j < 7 else "d6",
            energy=e,
            violations=bad,
            valid=bad == 0,
            valid_chains=int((violations(t, best, task) == 0).sum()),
            selected=np.flatnonzero(x).tolist(),
        )

    kernel()
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(run, jobs))
    result = dict(
        model=name,
        train_seed=train_seed,
        chains=chains,
        sweeps=sweeps,
        repeat=repeat,
        cases=rows,
    )
    suffix = f"-r{repeat}" if repeat else ""
    dest = OUT / f"local-{name}-{train_seed}-{chains}x{sweeps}{suffix}.json"
    dest.write_text(json.dumps(result, separators=(",", ":")))
    for task in TASKS:
        print(
            dest.name,
            task,
            [
                sum(q["valid"] for q in rows if q["task"] == task and q["n"] == n)
                for n in ((960,) if repeat else SIZES)
            ],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["A"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chains", type=int, default=20)
    parser.add_argument("--sweeps", type=int, default=800)
    parser.add_argument(
        "--repeat", type=int, default=0, help="nonzero repeat only reruns n=960"
    )
    args = parser.parse_args()
    for m in args.models:
        evaluate(m, args.chains, args.sweeps, args.workers, repeat=args.repeat)
