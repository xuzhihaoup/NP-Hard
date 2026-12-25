"""Freeze one checkpoint per task. Score externally only after selecting a board by energy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from model import OUT, load_model, statistics
from instances import TASKS, SEEDS, test_graphs, grade
from inference import kernel, infer


def evaluate(modes, workers, chains, sweeps, seed):
    kernels = {
        mode: {t: load_model(OUT / f"seed-{seed}" / t / f"{mode}.json") for t in TASKS}
        for mode in modes
    }
    graphs = list(test_graphs())
    if "integer" in modes:
        for t in TASKS:
            for s in SEEDS:
                np.testing.assert_array_equal(
                    kernels["integer"][t],
                    load_model(OUT / f"seed-{s}" / t / "integer.json"),
                )
    np.savez_compressed(OUT / "heldout.npz", **{i: a for i, _, a, _ in graphs})
    kernel()

    def trial(job):
        mode, task, j = job
        name, kind, a, optima = graphs[j]
        theta = kernels[mode][task]
        x, energy = infer(a, theta, 610000 + j, chains, sweeps)
        np.testing.assert_allclose(energy, (statistics(a, x) @ theta)[0], atol=1e-7)
        valid, value = grade(a, x, task)
        target = None if optima is None else optima[task]
        if valid and target is not None:
            assert value >= target if task == "cover" else value <= target
        return dict(
            name=name,
            kind=kind,
            n=len(a),
            edges=int(a.sum() // 2),
            task=task,
            valid=valid,
            value=value,
            optimal_value=target,
            solved=None if target is None else bool(valid and target == value),
            energy=energy,
            selected=np.flatnonzero(x).tolist(),
        )

    with ThreadPoolExecutor(workers) as pool:
        for mode in modes:
            start = perf_counter()
            rows = []
            for n in (16, 48, 192, 480, 960):
                jobs = [
                    (mode, t, j)
                    for j, (_, _, a, _) in enumerate(graphs)
                    if len(a) == n
                    for t in TASKS
                ]
                batch = list(pool.map(trial, jobs))
                rows += batch
                print(
                    mode,
                    n,
                    [
                        sum(bool(r["solved"]) for r in batch if r["task"] == t)
                        for t in TASKS
                    ],
                    round(perf_counter() - start, 2),
                    flush=True,
                )
                info = dict(
                    mode=mode,
                    seed=seed,
                    chains=chains,
                    sweeps=sweeps,
                    complete=n == 960,
                    cases=rows,
                )
                (OUT / f"eval-{mode}-{seed}-{chains}x{sweeps}.json").write_text(
                    json.dumps(info, indent=1)
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--modes",
        choices=["integer", "continuous", "shuffle"],
        nargs="+",
        default=["integer", "continuous", "shuffle"],
    )
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--chains", type=int, default=20)
    cli.add_argument("--sweeps", type=int, default=800)
    cli.add_argument("--seed", type=int, default=17)
    evaluate(**vars(cli.parse_args()))
