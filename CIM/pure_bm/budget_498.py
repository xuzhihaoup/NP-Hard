"""Paired local Gibbs budget study. Reuse the 498-node graphs and the frozen BM tables."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

from train import OUT, examples, load, moments, planted
from graph_coloring_cim.graph import violations
from graph_coloring_cim.sampling import Sampler, energy, kernel

N = 498
MODELS = ("graph-17", "graph-29", "graph-43", "count-17")


def anneal(graph, k, seed, sweeps, chains):
    """No reference assignment or rule table is available for selection."""
    bias = np.zeros((graph.n, 3))
    x0 = np.random.default_rng(seed).integers(3, size=(chains, graph.n))
    temps = np.geomspace(1, 0.04, sweeps) * np.ptp(k)
    _, best, _ = Sampler(graph).run(bias, k, x0, temps, seed)
    scores = energy(graph, bias, k, best)
    return best, scores


def trial(job):
    name, k, task, degree, i, graph, sweeps, chains = job
    best, scores = anneal(graph, k, 10000 * N + 100 * degree + i, sweeps, max(chains))
    # Each solver operates on a prefix of independent chain restarts. Only
    # evaluate legality after the lowest-energy index for every prefix is fixed.
    picks = [int(scores[:n].argmin()) for n in chains]
    errors = np.array([violations(task, graph, x) for x in best])
    return [
        dict(
            model=name,
            task=task,
            degree=degree,
            id=i,
            sweeps=sweeps,
            chains=n,
            winner=j,
            energy=float(scores[j]),
            errors=int(errors[j]),
            valid_candidates=int((errors[:n] == 0).sum()),
            min_valid_energy=float(scores[:n][errors[:n] == 0].min(initial=np.inf))
            if (errors[:n] == 0).any()
            else None,
            solution=best[j].tolist(),
        )
        for n, j in zip(chains, picks, strict=True)
    ]


def summarize(rows):
    for family in (MODELS[:-1], MODELS[-1:]):
        for n, s in sorted(
            {(r["chains"], r["sweeps"]) for r in rows},
            key=lambda x: (x[0] * x[1], x[0]),
        ):
            subset = [
                r
                for r in rows
                if r["model"] in family and r["chains"] == n and r["sweeps"] == s
            ]
            by_degree = [
                sum(r["errors"] == 0 for r in subset if r["degree"] == d)
                for d in (3, 4, 5)
            ]
            hits = sum(r["valid_candidates"] > 0 for r in subset)
            print(
                f"{family[0].split('-')[0]} {n} x {s}: {sum(by_degree)}/{len(subset)}, "
                f"degrees {by_degree}, any legal chain-best {hits}",
                flush=True,
            )


@torch.no_grad()
def run(workers, sweeps, chains):
    torch.set_num_threads(1)
    kernel()
    g, x, d = examples("graph")
    tables = {
        name: load("graph", int(name.split("-")[1]))(3).numpy() for name in MODELS[:-1]
    }
    tables["count-17"] = 8.0 * (moments(g, x, d, 3).numpy() == 0)
    graphs = [
        (task, deg, i, planted(task, N, deg, [20261226, t, N, deg, i])[0])
        for t, task in enumerate(("standard", "typed"))
        for deg in (3, 4, 5)
        for i in range(5)
    ]
    historical = {}
    if 800 in sweeps and 20 in chains:
        for name in MODELS:
            path = OUT / name / "anneal-3-20-800.json"
            hist = json.loads(path.read_text())
            for item in hist["cases"]:
                if item["n"] == N:
                    historical[name, item["task"], item["degree"], item["id"]] = item[
                        "solution"
                    ]
    all_rows = []
    for s in sweeps:
        jobs = [
            (name, tables[name], *spec, s, chains) for spec in graphs for name in MODELS
        ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = [r for group in pool.map(trial, jobs) for r in group]
        for r in rows:
            if s == 800 and r["chains"] == 20:
                if (
                    historical[r["model"], r["task"], r["degree"], r["id"]]
                    != r["solution"]
                ):
                    raise AssertionError("baseline did not match saved solution")
        path = OUT / f"budget498-s{s}-c{'-'.join(map(str, chains))}.json"
        path.write_text(json.dumps(rows))
        all_rows.extend(rows)
        summarize(rows)
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sweeps", type=int, nargs="+", default=[800, 3200])
    parser.add_argument("--chains", type=int, nargs="+", default=[20, 80])
    args = parser.parse_args()
    if min([args.workers, *args.sweeps, *args.chains]) < 1:
        parser.error("positive workers, sweeps and chains required")
    run(args.workers, sorted(set(args.sweeps)), sorted(set(args.chains)))
