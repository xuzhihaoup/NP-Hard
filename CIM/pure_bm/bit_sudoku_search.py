"""Solve from frozen learned bit weights. No rule, answer or grouping passed into search."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np
import torch

from bit_bm import ROOT, load, sudoku_layout
from bit_eval import clues
from bit_search import RepulsiveSearch, exchange_kernel
from cases import CONFIRM, judge

FRESH = ROOT / "independent1000.npz"


def solve_one(root, puzzle, limit):
    """Solve a new puzzle using the checkpoint alone. No answer file required."""
    text = "".join(puzzle.split()).replace(".", "0")
    if len(text) != 81 or not set(text) <= set("0123456789"):
        raise ValueError("expected 81 digits with 0 or . for a blank")
    given = np.array(list(map(int, text))) - 1
    model = load(root)
    poly = model.build(sudoku_layout(9))
    search = RepulsiveSearch(poly)
    out = search.exact(clues(given, 9), max_nodes=limit)
    if out.state is None:
        print(f"No certified result: {out.status}, nodes={out.visited}")
        return False
    y = out.state.reshape(-1, 9)
    x = y.argmax(1)
    if not np.all(y.sum(1) == 1) or not judge(x, given, 9):
        raise ArithmeticError("the learned minimum fails Sudoku validation")
    print(f"{out.status}, nodes={out.visited}")
    for line in x.reshape(9, 9) + 1:
        print(" ".join(map(str, line)))
    return True


def evaluate(root, corpus, methods, workers, limit, attempts, moves):
    model = load(root)
    unit = float(torch.nn.functional.softplus(model.log_unit).detach())
    poly = model.build(sudoku_layout(9))
    search = RepulsiveSearch(poly)
    if "exchange" in methods:
        exchange_kernel()
    with np.load(corpus) as z:
        given = z["given"]
        indices = z["indices"]
    if len(set(map(tuple, given))) != len(indices):
        raise ValueError("expected distinct inputs")

    def trial(job):
        i, evidence = job
        result = {}
        for name in methods:
            start = perf_counter()
            if name == "exact":
                res = search.exact(evidence, max_nodes=limit)
            else:
                res = search.exchange(
                    evidence, seed=900000 + i, attempts=attempts, moves=moves
                )
            elapsed = perf_counter() - start
            values = None
            cost = None
            if res.state is not None:
                row = res.state
                cost = float(poly.score(row)[0] / unit)
                if not np.array_equal(row[evidence >= 0], evidence[evidence >= 0]):
                    raise ArithmeticError("evidence was not preserved")
                bits = row.reshape(-1, 9)
                values = np.where(bits.sum(1) == 1, bits.argmax(1), -1).tolist()
            result[name] = dict(
                status=res.status,
                visits=res.visited,
                seconds=elapsed,
                energy_units=cost,
                solution=values,
            )
        return result

    jobs = [(int(i), clues(g, 9)) for i, g in zip(indices, given, strict=True)]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(trial, jobs))
    # Load held-out answers only after every candidate is finalized.
    with np.load(corpus) as z:
        answers = z["answers"]
    for r, i, g, y in zip(results, indices, given, answers, strict=True):
        r["index"] = int(i)
        for key in methods:
            t = r[key]
            valid = t["solution"] is not None and judge(np.array(t["solution"]), g, 9)
            t.update(valid=bool(valid), matched=bool(np.array_equal(t["solution"], y)))
    summary = {}
    for key in methods:
        trials = [r[key] for r in results]
        summary[key] = dict(
            solved=sum(q["valid"] for q in trials),
            cases=len(trials),
            matched=sum(q["matched"] for q in trials),
            certified=sum(q["status"] == "optimal" for q in trials),
            median_visits=float(np.median([q["visits"] for q in trials])),
            max_visits=max(q["visits"] for q in trials),
        )
    record = dict(
        summary=summary,
        model=root.name,
        corpus=corpus.name,
        cliques=len(search.cliques),
        clique_incidence=search.degree,
        max_active=search.limit,
        lower_bound=search.lower_bound / unit,
        limit=limit,
        attempts=attempts,
        moves=moves,
        cases=results,
    )
    path = root / f"search-{corpus.stem}-{'-'.join(methods)}.json"
    path.write_text(json.dumps(record, indent=1))
    print(path, json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--tag", default="")
    cli.add_argument(
        "--methods",
        choices=("exchange", "exact"),
        nargs="+",
        default=["exchange", "exact"],
    )
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--limit", type=int, default=1_000_000)
    cli.add_argument("--attempts", type=int, default=20)
    cli.add_argument("--moves", type=int, default=100000)
    inputs = cli.add_mutually_exclusive_group()
    inputs.add_argument("--fresh", action="store_true")
    inputs.add_argument(
        "--puzzle", help="Solve a single 81-character input (0 or . for blanks)"
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    if min(args.limit, args.attempts, args.moves, args.workers) < 1:
        cli.error("budgets must be positive")
    if args.puzzle is not None:
        try:
            ok = solve_one(
                ROOT / f"{args.tag}sudoku-{args.seed}", args.puzzle, args.limit
            )
        except ValueError as exc:
            cli.error(str(exc))
        raise SystemExit(0 if ok else 1)
    if args.fresh and not FRESH.exists():
        from cases import collect

        collect(extra=FRESH)
    evaluate(
        ROOT / f"{args.tag}sudoku-{args.seed}",
        FRESH if args.fresh else CONFIRM,
        args.methods,
        args.workers,
        args.limit,
        args.attempts,
        args.moves,
    )
