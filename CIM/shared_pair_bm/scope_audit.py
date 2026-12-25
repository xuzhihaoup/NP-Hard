"""Offline checks of normalized unary fields. No grading rule influences fitting."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product

import numpy as np
import torch

from last_step import (
    METHOD as PREVIOUS,
    EXTRA,
    train_case,
    train,
    board_audit,
    endpoint,
    difference,
)
from stability_audit import exact_checks, shuffle_checks, PANEL, SEARCH
from stability import NEW, positives
from fit import make_model, structure_input
from structures import board, incidence, OUT, SEEDS, TASKS
from experiment import expand, infer, kernel, is_valid_board, attack_pair_mask
from holdout import paired_trials, puzzles

VARIANT = "role-pool"
ROOT = OUT / VARIANT
HOLDOUT = tuple(range(501, 511))
NEW_Q = tuple(range(401, 411)) + HOLDOUT
NEW_T = NEW_Q[:3]
FAILED = "queens-17-pcd-29/model.pt"


def train_all(workers):
    train_case((PREVIOUS, "queens", 17, 29, False))
    train_case(("scope-pool", "queens", 17, 29, False))
    train(VARIANT, workers, False)
    train(VARIANT, workers, True)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(positives, NEW_T))
        jobs = [(VARIANT, t, i, i, False) for i in NEW_T for t in TASKS[1:]]
        jobs.extend((VARIANT, "queens", i, i, False) for i in NEW_Q)
        list(pool.map(train_case, jobs))


def score(poly, clues, seed, n):
    y, e = infer(poly, clues, seed)
    assert y[clues].all()
    return dict(
        valid=bool(is_valid_board(y, n)), energy=e, selected=np.flatnonzero(y).tolist()
    )


def isolate(workers):
    """Hold theta fixed to isolate the readout. Also measure a fresh fit."""
    old = endpoint(OUT / PREVIOUS / FAILED)
    same = make_model(VARIANT)
    same.load_state_dict(old.state_dict())
    new = endpoint(ROOT / FAILED)
    s = board(30)
    with np.load(OUT / "fresh.npz") as data:
        clues = [data[f"q30_{i}"].tolist() for i in range(10)]
    kernel()
    ref, _ = infer(expand(old, s, True), clues[0], 4803000)
    assert is_valid_board(ref, 30) and not ref[4]
    rows = []
    for label, net in (("old", old), ("fixed-weights", same), ("retrained", new)):
        c, b, k = expand(net, s, False)
        raw = (net.m * net.shift.tanh()).item()
        b0 = net.bias_codes(2, False).diff().item()
        if net is old:
            old_k = k
            # Keep the old smoothed coefficient itself and all pair terms.
            # Change only the dimensional factor, without further rounding.
            fields = [
                ("float", b),
                ("normalization-only", b0 + (b - b0) * 2 / (s.n - 1)),
            ]
        else:
            # Additional diagnostic before rounding the normalized field.
            pre = np.full(s.n, b0 + raw * 2 / (s.n - 1) * (k.sum(1).mean() / net.m))
            fields = [("before-rounding", pre), ("float", b)]
        for kind, field in fields:

            def solve(j):
                return score((c, field, k), clues[j], 4803000 + j, 30)

            with ThreadPoolExecutor(workers) as pool:
                outputs = list(pool.map(solve, range(10)))
            rows.append(
                dict(
                    model=label,
                    field=kind,
                    raw_shift=raw,
                    bias=[field.min(), field.max()],
                    delta=(field + k @ ref)[4],
                    pair_error=np.abs(k - old_k).max(),
                    hits=sum(t["valid"] for t in outputs),
                    cases=outputs,
                )
            )
            print(
                label,
                kind,
                rows[-1]["bias"],
                rows[-1]["delta"],
                rows[-1]["hits"],
                flush=True,
            )
    (ROOT / "isolation.json").write_text(json.dumps(rows, indent=1))


def transfer(workers):
    """Use only the original failing pair of training seeds for size transfer."""
    net = endpoint(ROOT / FAILED)
    kernel()
    scores = []
    for n in (6, 7, 8, 9, 12, 16, 20, 30, 32):
        s = board(n)
        raw, hard, err = difference(net, s)
        c, b, k = raw
        report = dict(
            n=n,
            max_error=err,
            degree=[k.sum(1).min() / 8, k.sum(1).max() / 8],
            b=[b.min(), b.max()],
            integer_b=[hard[1].min(), hard[1].max()],
            wrong_pairs=int(np.count_nonzero(hard[2] != 8 * attack_pair_mask(n)) // 2),
        )
        if n > 9:
            cases = puzzles(
                n, limit=25 if n == 30 else 5, empty_trials=1, seed=20261231
            )
            assert len(set(tuple(sorted(t["clues"])) for t in cases)) == len(cases)
            identical = all(
                np.array_equal(a, d) for a, d in zip(raw, hard, strict=True)
            )

            def solve(j):
                clues = cases[j]["clues"]
                seed = 6200000 + n * 1000 + j
                x = score(raw, clues, seed, n)
                return dict(
                    clues=clues,
                    seed=seed,
                    training=x,
                    export=x if identical else score(hard, clues, seed, n),
                )

            with ThreadPoolExecutor(workers) as pool:
                report["cases"] = list(pool.map(solve, range(len(cases))))
            print(
                n,
                report["b"],
                [
                    sum(r[k]["valid"] for r in report["cases"])
                    for k in ("training", "export")
                ],
                flush=True,
            )
        scores.append(report)
    (ROOT / "transfer.json").write_text(json.dumps(scores, indent=1))


def triples():
    seeds = SEEDS + NEW + EXTRA + NEW_T
    exact_checks(ROOT, seeds)
    shuffle_checks(VARIANT)
    rows = []
    # A single incidence row has only two kinds of endpoints. Include a
    # nonmember, because checking a 3-node complete row alone misses it.
    for n in (6, 9, 12, 15, 18, 960):
        s = incidence(n, np.array([[0, 1, 2]]), True)
        inp = structure_input(make_model(VARIANT), s)
        for task, seed in product(TASKS[1:], seeds):
            net = endpoint(ROOT / f"{task}-{seed}" / "model.pt")
            with torch.no_grad():
                b, k = net(2, inp, False)
                u, w = net(2, inp, True)
                diff = (
                    max((b - u).abs().max().item(), (k - w).abs().max().item())
                    / net.unit().item()
                )
                rows.append(
                    dict(
                        n=n,
                        task=task,
                        seed=seed,
                        max_error=diff,
                        gates=net.gates(s.features, True)[:, 1, 1].tolist(),
                        b=net.bias_codes(2, True).diff().item(),
                        row_fields=(
                            u[[0, 3]].diff(dim=1).flatten() / net.unit()
                        ).tolist(),
                    )
                )
    (ROOT / "triple-fields.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "phase", choices=("train", "boards", "isolate", "transfer", "triples", "paired")
    )
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.phase == "train":
        train_all(args.workers)
    elif args.phase == "boards":
        board_audit(args.workers, VARIANT, NEW_Q)
    elif args.phase == "isolate":
        isolate(args.workers)
    elif args.phase == "transfer":
        transfer(args.workers)
    elif args.phase == "triples":
        triples()
    elif args.phase == "paired":
        for large in (False, True):
            paired_trials(VARIANT, args.workers, large=large, fresh=True)
            paired_trials(
                VARIANT,
                args.workers,
                large=large,
                panel=PANEL,
                seeds=NEW,
                base_seed=SEARCH,
            )
        paired_trials(VARIANT + "-shuffle", args.workers, fresh=True)
