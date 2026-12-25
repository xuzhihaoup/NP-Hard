"""Independently recheck Sudoku constraints, datasets, checkpoints and stored solutions."""

import argparse
import json
from pathlib import Path
import numpy as np

from evaluate import HISTORICAL, cases, data_for
from train import PAIRS, DATA, load_solutions, moments, given_edges
from compact import compile_board, decode
from graph_coloring_cim.encoding import compile_int8
from cram_sudoku.data import is_valid_solution


def verify(root):
    from official import official_cases

    official = official_cases(root / "official.npz")
    previously_seen = {
        x.tobytes()
        for p in ("split/train-s0.npz", "dev10k/dev.npz")
        for x in load_solutions(DATA / p)
    }
    assert len(official) == 100 and not any(
        x.tobytes() in previously_seen for _, _, x in official
    )
    examples = {i: (q, a) for i, q, a in cases()}
    gold = given_edges()
    targets = set(map(tuple, gold))
    train = load_solutions(DATA / "split/train-s0.npz")
    pairs = PAIRS[moments(train, PAIRS, "blind") == 0]
    summary = {"zero_counts_exact": np.array_equal(pairs, gold), "runs": {}}
    for mode in ["shared", "blind", "nonnegative"]:
        for seed in [17, 29, 43]:
            path = root / f"{mode}-{seed}"
            trial, g, b, k, learned, table = data_for(path)
            edges = set(map(tuple, learned.edges[:, :2]))
            stats = dict(
                missed=len(targets - edges),
                added=len(edges - targets),
                table_errors=int((table[0] != np.eye(9)).sum()),
            )
            assert trial == seed
            raw = json.loads((path / "evaluation-100.json").read_text())["records"]
            batches = {
                tag: [r for r in raw if r["variant"] == tag] for tag in ["raw", "gate"]
            }
            if mode == "nonnegative":
                batches["binary"] = json.loads(
                    (path / "compact/results-100.json").read_text()
                )
                for tag in ("matched", "524288", "4194304"):
                    batches[tag] = json.loads(
                        (path / f"focused-{tag}.json").read_text()
                    )
            for tag, rows in batches.items():
                assert [r["index"] for r in rows] == list(examples)
                for r in rows:
                    question, answer = examples[r["index"]]
                    digits = r.get("digits", r.get("output"))
                    if digits is None:
                        assert tag == "binary" and not r["valid"]
                        continue
                    board = np.array(list(map(int, digits))) - 1
                    valid = bool(is_valid_solution(board, question))
                    assert valid == r["valid"] and r["correct"] == np.array_equal(
                        board, answer
                    )
                    graph, unary, weights = (
                        (g, b, k)
                        if tag == "raw"
                        else (learned, np.zeros((81, 9)), table)
                    )
                    u, v, t = graph.edges.T
                    e = (
                        weights[t, board[u], board[v]].sum()
                        + unary[np.arange(81), board].sum()
                    )
                    assert abs(e - r["energy"]) < 1e-7
                    if tag == "matched":
                        assert sum(r["moves"]) <= 20 * 800 * int((question < 0).sum())
                stats[tag] = dict(
                    history=sum(r["valid"] for r in rows[:5]),
                    development=sum(r["valid"] for r in rows[5:]),
                    exact=sum(r["correct"] for r in rows[5:]),
                )
            if mode == "nonnegative":
                for tag in ("matched", "4194304"):
                    new_rows = json.loads((path / f"official-{tag}.json").read_text())
                    for (i, question, answer), r in zip(
                        official, new_rows, strict=True
                    ):
                        board = np.array(list(map(int, r["digits"]))) - 1
                        assert (
                            i == r["index"]
                            and is_valid_solution(board, question) == r["valid"]
                        )
                        assert np.array_equal(board, answer) == r["correct"]
                        u, v, t = learned.edges.T
                        assert r["energy"] == table[t, board[u], board[v]].sum()
                        if tag == "matched":
                            assert sum(r["moves"]) <= 20 * 800 * int(
                                (question < 0).sum()
                            )
                    stats["official-" + tag] = dict(
                        valid=sum(r["valid"] for r in new_rows),
                        exact=sum(r["correct"] for r in new_rows),
                    )
                for i in HISTORICAL:
                    clue, answer = examples[i]
                    q, base, cell, digit = compile_board(
                        clue, learned.edges[:, :2], table[0]
                    )
                    enc, m, factor = compile_int8(q)
                    with np.load(path / "compact" / f"case-{i}.npz") as z:
                        assert np.array_equal(m, z["matrix"]) and factor == z["scale"]
                        assert np.array_equal(z["cell"], cell) and np.array_equal(
                            z["digit"], digit
                        )
                        assert np.array_equal(z["default"], base) and np.array_equal(
                            z["given"], clue
                        )
                    bits = (answer[cell] == digit).astype(int)
                    assert np.array_equal(decode(bits, base, cell, digit), answer)
                    spin = np.r_[bits * 2 - 1, np.ones(4)]
                    assert enc.offset - spin @ m @ spin / factor == 0
            summary["runs"][path.name] = stats
    (root / "verified.json").write_text(json.dumps(summary, indent=2))
    print(
        "checked",
        len(summary["runs"]),
        "runs;",
        len(examples),
        "puzzles; zero-count baseline",
        summary["zero_counts_exact"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
