"""Local BM training and checks with a single, fixed stopping time."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
import json

import numpy as np
import torch

from stability_audit import PANEL, SEARCH, unique_queens, exact_checks, shuffle_checks
from stability import positives, NEW, NEW_QUEENS
from fit import STEPS, ScopeGate, fit, load
from structures import OUT, SEEDS, TASKS, board, incidence
from experiment import expand, infer, is_valid_board, kernel, attack_pair_mask
from holdout import paired_trials

METHOD = "continuation-pool"
BASELINE = "continuous-pool"
EXTRA_QUEENS = tuple(range(201, 211))
EXTRA = EXTRA_QUEENS[:3]
CONFIRM = tuple(range(301, 321))


def train_case(case):
    variant, task, init, pcd, shuffle = case
    suffix = "" if init == pcd else f"-pcd-{pcd}"
    dest = OUT / (variant + ("-shuffle" if shuffle else "")) / f"{task}-{init}{suffix}"
    fit(task, init, variant, shuffle, dest=dest, pcd_seed=pcd)


def train(variant, workers, extra):
    triple_seeds = EXTRA if extra else SEEDS + NEW
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(positives, triple_seeds))
        cases = [(variant, t, s, s, False) for t in TASKS[1:] for s in triple_seeds]
        if not extra:
            cases.extend(
                (variant, "queens", i, j, False) for i, j in product(SEEDS, repeat=2)
            )
            cases.extend((variant, t, s, s, True) for t in TASKS for s in SEEDS)
        seeds = EXTRA_QUEENS + CONFIRM if extra else NEW_QUEENS
        cases.extend((variant, "queens", s, s, False) for s in seeds)
        list(pool.map(train_case, cases))


def endpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["step"] != STEPS
        or saved["threshold"] is not None
        or "mode_count" in saved
        or (path.parent / "selection.json").exists()
    ):
        raise ValueError(f"unexpected checkpoint selection or calibration in {path}")
    return load(path)


def difference(net, graph):
    # Same final weights, evaluated at the last training temperature and on
    # the export grid. Compare all normalized coefficients, not one sample.
    soft = expand(net, graph, False)
    hard = expand(net, graph, True)
    err = [float(np.max(np.abs(x - y))) for x, y in zip(soft, hard, strict=True)]
    return soft, hard, err


def board_audit(workers, method=METHOD, additional=()):
    q = board(30)
    attack = attack_pair_mask(30)
    kernel()
    panels = [
        ("cross", list(product(SEEDS, repeat=2)), "fresh", 4800000),
        ("replication", [(i, i) for i in NEW_QUEENS], PANEL, SEARCH),
        ("extra", [(i, i) for i in EXTRA_QUEENS], PANEL, SEARCH),
        ("confirm", [(i, i) for i in CONFIRM], PANEL, SEARCH),
    ]
    if additional:
        panels.append(("unseen", [(i, i) for i in additional], PANEL, SEARCH))
    if method == METHOD:
        panels.append(("baseline", [(29, 29)], "fresh", 4800000))
    for label, pairs, panel, base in panels:
        with np.load(OUT / f"{panel}.npz") as data:
            clues = [data[f"q30_{j}"].tolist() for j in range(10)]
        root = OUT / (BASELINE if label == "baseline" else method)
        results = []
        models = []
        for i, j in pairs:
            path = root / (f"queens-{i}" + (f"-pcd-{j}" if i != j else "")) / "model.pt"
            net = endpoint(path)
            soft, hard, err = difference(net, q)
            _, b, k = hard
            results.append(
                dict(
                    init=i,
                    pcd=j,
                    max_error=err,
                    **(
                        dict(raw_shift=(net.m * net.shift.tanh()).item())
                        if isinstance(net, ScopeGate)
                        else dict(coefficient=net.coefficient(True).item())
                    ),
                    b_range=[b.min(), b.max()],
                    training_b_range=[soft[1].min(), soft[1].max()],
                    wrong_pairs=int(np.count_nonzero(k != 8 * attack) // 2),
                )
            )
            models.append((soft, hard))

        def solve(job):
            idx, j = job
            raw, export = models[idx]
            seed = base + 3000 + j

            def test(poly):
                y, e = infer(poly, clues[j], seed)
                assert y[clues[j]].all()
                return dict(
                    valid=bool(is_valid_board(y, 30)),
                    energy=e,
                    selected=np.flatnonzero(y).tolist(),
                )

            # When arrays are identical this is the same deterministic call.
            equal = all(np.array_equal(a, b) for a, b in zip(raw, export, strict=True))
            train = test(raw)
            return dict(
                index=j,
                seed=seed,
                identical=equal,
                training=train,
                export=train if equal else test(export),
            )

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(solve, product(range(len(pairs)), range(10))))
        for idx, item in enumerate(results):
            item["cases"] = rows[10 * idx : 10 * idx + 10]
        print(
            label,
            {
                kind: [sum(row[kind]["valid"] for row in r["cases"]) for r in results]
                for kind in ("training", "export")
            },
            flush=True,
        )
        (OUT / method / f"queens-{label}.json").write_text(
            json.dumps(results, indent=1)
        )


def triple_audit():
    # The three input tokens are independent of the graph size. The pooled
    # table for any pair is a sum of these three constituent tables.
    tokens = incidence(3, np.array([[0, 1, 2]]), True).features
    rows = []
    for task, seed in product(TASKS[1:], SEEDS + NEW + EXTRA):
        net = endpoint(OUT / METHOD / f"{task}-{seed}" / "model.pt")
        with torch.no_grad():
            raw = net(2, tokens, False)
            exported = net(2, tokens, True)
            diff = max(
                (a - b).abs().max().item() for a, b in zip(raw, exported, strict=True)
            )
        rows.append(
            dict(
                task=task,
                seed=seed,
                max_token_error=diff,
                a=net.coefficient(True).item(),
                b=net.bias_codes(2, True).diff().item(),
                gates=net.gates(tokens, True)[:, 1, 1].tolist(),
            )
        )
    (OUT / METHOD / "triple-coefficients.json").write_text(json.dumps(rows, indent=1))
    exact_checks(OUT / METHOD, SEEDS + NEW + EXTRA)
    shuffle_checks(METHOD)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=(
            "train",
            "extra",
            "baseline",
            "paired",
            "boards",
            "triples",
            "distinct",
        ),
    )
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.phase in ("train", "extra"):
        train(METHOD, args.workers, args.phase == "extra")
    elif args.phase == "baseline":
        fit("queens", 29, BASELINE)
        fit("queens", 202, "annealed-pool")
    elif args.phase == "paired":
        for large in (False, True):
            paired_trials(METHOD, args.workers, fresh=True, large=large)
            paired_trials(
                METHOD,
                args.workers,
                panel=PANEL,
                seeds=NEW,
                base_seed=SEARCH,
                large=large,
            )
        paired_trials(METHOD + "-shuffle", args.workers, fresh=True)
    elif args.phase == "boards":
        board_audit(args.workers)
    elif args.phase == "triples":
        triple_audit()
    elif args.phase == "distinct":
        unique_queens(args.workers, root=OUT / METHOD)
