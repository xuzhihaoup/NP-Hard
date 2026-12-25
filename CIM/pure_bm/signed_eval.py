"""Held-out inference for the signed BM. Rank by the learned energy before judging."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
import multiprocessing as mp

import numpy as np
import torch
from signed_audit import Frozen, BASE
from train import CIM, Graph, planted, Sampler
from cases import puzzles, judge
from graph_coloring_cim.graph import violations
from graph_coloring_cim.sampling import kernel, energy
from nqueens_cim.multisize_inference import evaluate_case, puzzles as make_queens
from search import low_energy


@lru_cache(maxsize=6)
def qparams(path, n):
    model = Frozen(path)
    unary, matrix, _ = model.binary(n)
    return matrix / model.m, unary / model.m


def qsolve(job):
    path, n, i, case = job
    matrix, bias = qparams(path, n)
    r = evaluate_case(n, case, matrix, bias, 20, 100)
    return dict(size=n, index=i, count=len(case["clues"]), **r)


@lru_cache(maxsize=4)
def queen_cases(n):
    source = (
        CIM
        / "nqueens_cim"
        / "outputs"
        / "multi-G17"
        / "test"
        / f"n{n}"
        / "puzzles.json"
    )
    if source.is_file():
        return json.loads(source.read_text())["cases"]
    return make_queens(n, seed=20261217)


def queen_jobs(path, smoke):
    jobs = []
    for n in (12, 16, 20, 30):
        records = queen_cases(n)
        for i, case in enumerate(records):
            if not smoke or i in (0, 20, 120, 220, 320):
                jobs.append((path, n, i, case))
    return jobs


def anneal(g, b, k, seed, chains, sweeps):
    x0 = np.random.default_rng(seed).integers(len(b[0]), size=(chains, g.n))
    temps = np.geomspace(1, 0.04, sweeps)
    _, best, _ = Sampler(g).run(b, k, x0, temps, seed)
    scores = energy(g, b, k, best)
    win = int(scores.argmin())
    return best[win], float(scores[win])


def color_jobs(net, smoke, extended):
    b = net.bias(3) / net.m
    k = net.tables(3) / net.m
    for t, kind in enumerate(("standard", "typed")):
        for n in (498,) if extended else (50, 100, 250, 498):
            for degree in (3, 4, 5):
                for i in range(1 if smoke else 5):
                    g, _ = planted(kind, n, degree, [20261226, t, n, degree, i])
                    yield g, b, k, kind, degree, i, extended


def color_solve(job):
    g, b, k, kind, degree, i, extended = job
    chains, sweeps = (80, 3200) if extended else (20, 800)
    x, e = anneal(
        g,
        np.broadcast_to(b, (g.n, 3)),
        k,
        10000 * g.n + 100 * degree + i,
        chains,
        sweeps,
    )
    bad = violations(kind, g, x)
    return dict(
        size=g.n,
        index=i,
        degree=degree,
        task=kind,
        energy=e,
        errors=bad,
        valid=bad == 0,
        solution=x.tolist(),
    )


def sudoku_jobs(net, smoke):
    for d in (4, 9, 16):
        b = net.bias(d) / net.m
        p, v = net.sudoku(d)
        for index, (num, given, answer) in enumerate(puzzles(d, confirm=True)):
            if smoke and index >= 3:
                break
            yield d, int(num), given, answer, b, p, v


def sudoku_solve(job):
    d, num, given, answer, b, p, v = job
    # Only substitute given values. No peer graph or solution in the variable updates.
    u, w = np.triu_indices(len(given), 1)
    u, w = u[p > 0], w[p > 0]
    ids = np.flatnonzero(given < 0)
    local = np.full(len(given), -1)
    local[ids] = np.arange(len(ids))
    bias = np.broadcast_to(b, (len(ids), d)).copy()
    left, right = given[u] >= 0, given[w] >= 0
    m = left & ~right
    np.add.at(bias, local[w[m]], v[given[u[m]], :])
    m = right & ~left
    np.add.at(bias, local[u[m]], v[:, given[w[m]]].T)
    m = ~left & ~right
    g = Graph(
        len(ids), np.column_stack([local[u[m]], local[w[m]], np.zeros(m.sum(), int)])
    )
    x = given.copy()
    x[ids], _ = anneal(g, bias, v[None], 100000 * d + num, 20, 800)
    result = dict(
        size=d,
        index=num,
        valid=judge(x, given, d),
        matched=bool(np.array_equal(x, answer)),
        energy=float(b[x].sum() + v[x[u], x[w]].sum()),
        solution=x.tolist(),
    )
    return result


def sudoku_bound(job):
    d, num, given, answer, b, p, v = job
    if np.ptp(b):
        raise ValueError("edge-only bound requires a constant frozen unary table")
    x, e, visits = low_energy(p, v, given)
    return dict(
        size=d,
        index=num,
        valid=x is not None and judge(x, given, d),
        matched=bool(np.array_equal(x, answer)),
        visits=visits,
        energy=None if x is None else e + len(x) * float(b[0]),
        solution=x.tolist() if x is not None else None,
    )


def digest(net):
    # Compare actual, gauge-reduced energies, not just a success rate.
    key = sha256()
    group = "queens" if net.task.startswith("queens") else net.task
    key.update(group.encode())
    for n in {"queens": [12, 16, 20, 30], "graph": [3], "sudoku": [4, 9, 16]}[group]:
        if group == "queens":
            fields = net.binary(n)[:2]
        elif group == "graph":
            fields = net.bias(n), net.tables(n)
        else:
            p, v = net.sudoku(n)
            fields = net.bias(n), p * net.m, v * net.m
        for a in fields:
            key.update(np.ascontiguousarray(a / net.m).tobytes())
    return key.hexdigest()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--extended", action="store_true")
    cli.add_argument("--bound", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    net = Frozen(BASE / args.model)
    if (args.extended and net.task != "graph") or (args.bound and net.task != "sudoku"):
        cli.error("extended is for graph and bound is for sudoku")
    file = "extended" if args.extended else "bound" if args.bound else "anneal"
    if args.smoke:
        file += "-smoke"
    if net.task.startswith("queens"):
        jobs = queen_jobs(net.root, args.smoke)
        with mp.get_context("fork").Pool(args.workers) as pool:
            results = pool.map(qsolve, jobs, chunksize=8)
    else:
        kernel()
        if net.task == "graph":
            jobs = color_jobs(net, args.smoke, args.extended)
            fn = color_solve
        else:
            jobs = sudoku_jobs(net, args.smoke)
            fn = sudoku_bound if args.bound else sudoku_solve
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(fn, jobs))
    scores = {}
    for n in sorted(set(r["size"] for r in results)):
        subset = [r for r in results if r["size"] == n]
        scores[n] = [sum(r["valid"] for r in subset), len(subset)]
    print(args.model, file, scores, flush=True)
    record = dict(
        model=args.model,
        mode=file,
        normalized_energy_sha256=digest(net),
        scores=scores,
        cases=results,
    )
    (net.root / (file + ".json")).write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
