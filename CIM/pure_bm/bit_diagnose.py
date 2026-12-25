"""Paired training-length, neighborhood and solve checks for the learned binary model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import torch

from bit_bm import ROOT, Polynomial, load, sudoku_layout, kernel
from bit_search import RepulsiveSearch
from bit_sudoku_search import CONFIRM, FRESH
from bit_eval import clues, solve
from train import DATA


def effective(net):
    unit = float(torch.nn.functional.softplus(net.log_unit).detach())
    b, w = net()
    return unit, b.item() / unit, w.detach().numpy() / unit


def training_check():
    rows = []
    for seed in (17, 29, 43):
        start = ROOT / f"sudoku-{seed}"
        long = ROOT / f"long-sudoku-{seed}"
        a, b = [json.loads((p / "history.json").read_text()) for p in (start, long)]
        if a != b[: len(a)]:
            raise ValueError("restarted run did not reproduce the short trajectory")
        unit1, b1, w1 = effective(load(start))
        unit2, b2, w2 = effective(load(long))
        np.testing.assert_array_equal(w1, w2)
        np.testing.assert_equal(b1, b2)
        rows.append(
            dict(
                seed=seed,
                unit_short=unit1,
                unit_long=unit2,
                bias=b1,
                changed=int(np.sum(w1 != w2)),
                last_empty_short=a[-1]["empty"],
                last_empty_long=b[-1]["empty"],
            )
        )
    return rows


def grade(x, given):
    # Independent integer mask grading, separate from cases.judge.
    if (
        x.shape != (81,)
        or np.any((x < 0) | (x > 8))
        or np.any((given >= 0) & (x != given))
    ):
        return False
    grid = x.reshape(9, 9)
    groups = np.concatenate(
        [grid, grid.T, grid.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)]
    )
    return bool(np.all(np.bitwise_or.reduce(1 << groups, axis=1) == 511))


def replay(path, poly, unit, workers):
    with np.load(path) as z:
        indices, given = z["indices"], z["given"]

    def trial(job):
        index, board = job
        out = solve(poly, clues(board, 9), 9, unit, 900000 + int(index), 20, 800)
        return dict(
            index=int(index), valid=grade(np.array(out["solution"]), board), **out
        )

    kernel()
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(trial, zip(indices, given, strict=True)))


def inspect_failed(records, poly, unit, rows):
    result = []
    for r in records:
        given, answer = rows[r["index"]]
        x = np.array(r["solution"])
        if grade(x, given) != r["valid"]:
            raise ValueError("inconsistent original grade")
        if r["valid"]:
            continue
        if r["multi"]:
            raise ValueError("cannot reconstruct a multi-hot state from decoded values")
        bits = clues(x, 9).clip(0, 1).astype(np.int64)
        free = clues(given, 9) < 0
        np.testing.assert_allclose(poly.score(bits)[0] / unit, r["energy_units"])
        field = poly.b.copy()
        u, v = poly.pairs.T
        np.add.at(field, u, poly.costs * bits[v])
        np.add.at(field, v, poly.costs * bits[u])
        change = field * (1 - 2 * bits) / unit
        empty = np.repeat(x < 0, 9)
        result.append(
            dict(
                index=r["index"],
                diff=int((x != answer).sum()),
                missing=r["missing"],
                min_flip=float(change[free].min()),
                min_fill=float(change[empty].min()) if empty.any() else None,
            )
        )
    return result


def verify_search(root, path, seen):
    records = json.loads((root / f"search-{path.stem}-exchange-exact.json").read_text())
    with np.load(path) as z:
        indices, given, answers = z["indices"], z["given"], z["answers"]
    if seen.intersection(map(tuple, answers)):
        raise ValueError("solution overlap")
    seen.update(map(tuple, answers))
    rows = {int(i): (g, y) for i, g, y in zip(indices, given, answers, strict=True)}
    if len(rows) != len(indices) or len(set(map(tuple, given))) != len(rows):
        raise ValueError("duplicate puzzle")
    for rec, i in zip(records["cases"], indices, strict=True):
        if rec["index"] != i:
            raise ValueError("unexpected test index")
        g, y = rows[i]
        for key in ("exchange", "exact"):
            r = rec[key]
            valid = r["solution"] is not None and grade(np.array(r["solution"]), g)
            if valid != r["valid"] or valid != (r["status"] == "optimal"):
                raise ValueError("judge disagrees with ground state certificate")
            if valid:
                np.testing.assert_array_equal(r["solution"], y)
                np.testing.assert_allclose(r["energy_units"], records["lower_bound"])
    return rows, records["summary"]


def verify_permutation(poly, sets):
    # Anonymize bit positions identically in the weights and problem inputs.
    perm = np.random.default_rng(20261223).permutation(len(poly.b))
    inv = np.argsort(perm)
    scrambled = Polynomial(poly.b[perm], inv[poly.pairs], poly.costs, poly.constant)
    solver = RepulsiveSearch(scrambled)
    checked = 0
    for cases in sets:
        for given, target in cases.values():
            obs = clues(given, 9)
            result = solver.exact(obs[perm])
            if result.status != "optimal":
                raise ValueError("no certificate after bit permutation")
            bits = result.state[inv]
            np.testing.assert_array_equal(bits[obs >= 0], obs[obs >= 0])
            np.testing.assert_array_equal(bits.reshape(81, 9).sum(1), 1)
            np.testing.assert_array_equal(bits.reshape(81, 9).argmax(1), target)
            checked += 1
    return checked


def main(workers):
    torch.set_num_threads(1)
    root = ROOT / "sudoku-17"
    check = training_check()
    model = load(root)
    poly = model.build(sudoku_layout(9))
    unit = effective(model)[0]
    with np.load(DATA / "frm/split/train-s0.npz") as data:
        seen = set(map(tuple, data["solutions"].astype(int) - 1))
    ref, old_summary = verify_search(root, CONFIRM, seen)
    fresh, fresh_summary = verify_search(root, FRESH, seen)
    local = {}
    for budget in ("20x800", "80x3200"):
        short, long = [
            json.loads((ROOT / f"{tag}sudoku-17" / f"local-{budget}.json").read_text())[
                "cases"
            ]
            for tag in ("", "long-")
        ]
        if short != long:
            raise ValueError("not identical under longer training")
        local[budget] = inspect_failed(short, poly, unit, ref)
    baseline = replay(FRESH, poly, unit, workers)
    if any(
        not np.array_equal(r["solution"], fresh[r["index"]][1])
        for r in baseline
        if r["valid"]
    ):
        raise ValueError("Gibbs solution differs from reference")
    hits = sum(r["valid"] for r in baseline)
    print("New 1000 Gibbs 20x800", hits, "Search", fresh_summary)
    report = dict(
        training=check,
        permuted_verified=verify_permutation(poly, [ref, fresh]),
        local_failures=local,
        original_search=old_summary,
        new_search=fresh_summary,
        new_gibbs_hits=hits,
        new_gibbs=baseline,
    )
    (root / "diagnosis.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=12)
    main(cli.parse_args().workers)
