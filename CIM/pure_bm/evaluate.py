"""Frozen, unmodified local inference. No oracle input to the energy or search."""

import argparse
import json
import numpy as np
import torch

from train import Graph, OUT, KINDS, load, planted, examples, moments
from graph_coloring_cim.graph import violations, rules
from graph_coloring_cim.sampling import Sampler, energy
from cases import puzzles, judge, peers
from search import minimize, beam


def measurements(p, v, d):
    truth = peers(d)
    return dict(
        true_pairs=int(truth.sum()),
        missed=int(np.sum(truth & (p <= 0.5))),
        extra=int(np.sum(~truth & (p > 0.5))),
        min_peer=float(p[truth].min()),
        max_other=float(p[~truth].max()),
        symbol_errors=int(((v > 0.5) != np.eye(d, dtype=bool)).sum()),
        symbol_margin=float(v.diagonal().min() - v[~np.eye(d, dtype=bool)].max()),
    )


def sudoku(model, d, chains, moves, width):
    i, j = np.triu_indices(d * d, 1)
    graph = Graph(d * d, np.column_stack((i, j, np.zeros_like(i))))
    if model is None:
        # Independent rule-based comparator, never used for learning.
        p, v = peers(d).astype(float), np.eye(d)
    else:
        p, v = [t.numpy() for t in model.factors(d)]
    results = []
    for num, given, reference in puzzles(d):
        if not judge(reference, given, d):
            raise ValueError("invalid evaluation example")
        if width:
            x, cost = beam(8 * p, v, given, width)
        else:
            x, cost = minimize(
                graph, 8 * p, v[None], given, 100000 * d + int(num), chains, moves
            )
        ref_cost = float(8 * p @ v[reference[i], reference[j]])
        results.append(
            dict(
                id=int(num),
                valid=judge(x, given, d),
                matched=bool(np.array_equal(x, reference)),
                energy=cost,
                reference_energy=ref_cost,
                solution=x.tolist(),
            )
        )
    return measurements(p, v, d), results


def coloring(model, chains, moves, solver):
    rule = rules("typed")
    forbidden = rule[:, :, None] == np.arange(3)
    if model == "oracle":
        k = 8.0 * forbidden
    elif model == "count":
        g, x, d = examples("graph")
        k = 8.0 * (moments(g, x, d, 3).numpy() == 0)
    else:
        k = model(3).numpy()
    diag = dict(
        compatibility_errors=int(((k > 4) != forbidden).sum()), tables=k.tolist()
    )
    results = []
    for t, kind in enumerate(("standard", "typed")):
        for n in (50, 100, 250, 498):
            for degree in (3, 4, 5):
                for i in range(5):
                    graph, _ = planted(kind, n, degree, [20261226, t, n, degree, i])
                    rng_seed = 10000 * n + 100 * degree + i
                    if solver == "anneal":
                        bias = np.zeros((n, 3))
                        x0 = np.random.default_rng(rng_seed).integers(
                            3, size=(chains, n)
                        )
                        temps = np.geomspace(1, 0.04, moves) * np.ptp(k)
                        _, bests, _ = Sampler(graph).run(bias, k, x0, temps, rng_seed)
                        values = energy(graph, bias, k, bests)
                        x, cost = bests[values.argmin()], float(values.min())
                    else:
                        x, cost = minimize(
                            graph,
                            np.ones(len(graph.edges)),
                            k,
                            np.full(n, -1),
                            rng_seed,
                            chains,
                            moves,
                        )
                    conflicts = violations(kind, graph, x)
                    results.append(
                        dict(
                            task=kind,
                            n=n,
                            degree=degree,
                            id=i,
                            valid=conflicts == 0,
                            errors=conflicts,
                            energy=cost,
                            solution=x.tolist(),
                        )
                    )
    return diag, results


@torch.no_grad()
def evaluate(kind, seed, tag, chains, moves, sizes, solver, width):
    torch.set_num_threads(1)
    model = load(kind, seed, tag) if kind in KINDS else None
    graph = kind in ("graph", "count", "oracle")
    if graph:
        model = model if model is not None else kind
        sizes = [3]
    if kind == "blind":
        sizes = [9]
    if (solver == "anneal" and not graph) or (solver == "beam" and graph):
        raise ValueError("anneal is for graphs and beam is for dense factorized boards")
    for d in sizes:
        diagnostic, results = (
            coloring(model, chains, moves, solver)
            if graph
            else sudoku(model, d, chains, moves, width if solver == "beam" else None)
        )
        out = OUT / f"{tag}{kind}-{seed}"
        out.mkdir(exist_ok=True, parents=True)
        success = sum(r["valid"] for r in results)
        print(tag + kind, seed, d, success, len(results), flush=True)
        data = dict(
            kind=kind,
            seed=seed,
            d=d,
            solver=solver,
            chains=chains,
            moves=moves,
            diagnostic=diagnostic,
            successes=success,
            cases=results,
        )
        prefix = "eval" if solver == "focused" else solver
        if solver == "beam":
            data.pop("chains")
            data.pop("moves")
            data["width"] = width
        budget = str(width) if solver == "beam" else f"{chains}-{moves}"
        (out / f"{prefix}-{d}-{budget}.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=KINDS + ("count", "oracle", "sudoku_oracle"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tag", default="")
    parser.add_argument(
        "--solver", choices=("focused", "anneal", "beam"), default="focused"
    )
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--moves", type=int, default=20000)
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 9, 16])
    evaluate(**vars(parser.parse_args()))
