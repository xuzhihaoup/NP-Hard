"""Offline controls and compilation checks. Never called by train.py."""
# ruff: noqa: E402

import json
import sys
import numpy as np
import torch

from train import CIM, OUT, examples, features, load, planted
from graph_coloring_cim.graph import rules
from cases import CONFIRM, TEST, peers
from verify import certificate

sys.path.insert(0, str(CIM))
for package in ("cram4x4_cim", "cram9x9_cim"):
    sys.path.insert(0, str(CIM / package / "src"))
from bm_cim_core import affine_qubo
from cram4x4_cim.encoding import QUBO, qubo_to_ising
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    quantize_zero_preserving,
)


def counts(size=1000, row=0):
    g, x, d = examples("blind")
    positive = set(map(tuple, x))
    for path in (TEST, CONFIRM):
        with np.load(path) as z:
            answers = set(map(tuple, z["answers"]))
            if answers & positive:
                raise ValueError("test solution overlap")
            positive.update(answers)
    i, j, _ = g.edges.T
    h, idx, _, _ = features("radix", 9)
    freq = np.zeros(len(h) * d, dtype=np.int64)
    # Group observed frequencies by the same four raw coordinate differences
    # and symbol distance. This comparator does not optimize BM parameters.
    for chunk in np.array_split(x[row : row + size], min(size, 20)):
        key = idx.numpy() * d + np.abs(chunk[:, i] - chunk[:, j])
        freq += np.bincount(key.ravel(), minlength=len(freq))
    high = (freq.reshape(-1, d) == 0)[idx.numpy()]
    diff = np.abs(np.arange(d)[:, None] - np.arange(d))
    bad = high[:, diff] != (peers(d)[:, None, None] & (diff == 0))
    # Count keys never in the input domain of training, not just zero-frequency keys.
    seen = set(map(tuple, h.numpy()))
    unseen = {}
    for d2 in (4, 16):
        axes, ids, _, _ = features("radix", d2)
        supported = np.array([tuple(row) in seen for row in axes.numpy()])[ids.numpy()]
        missing = np.abs(np.arange(d2)[:, None] - np.arange(d2)) >= d
        # Coordinatewise nearest available training distance. Extrapolation is
        # just endpoint extension, without a supplied compatibility relation.
        nearest = ((axes[:, None] - h[None]) ** 2).sum(2).argmin(1).numpy()
        diff2 = np.abs(np.arange(d2)[:, None] - np.arange(d2))
        predicted = (freq.reshape(-1, d) == 0)[nearest[ids.numpy()]][
            :, np.minimum(diff2, d - 1)
        ]
        errors = int((predicted != (peers(d2)[:, None, None] & (diff2 == 0))).sum())
        unseen[d2] = dict(
            total=len(ids) * d2 * d2,
            unknown=int(len(ids) * d2 * d2 - supported.sum() * (~missing).sum()),
            nearest_mismatches=errors,
        )
    return dict(
        positions=len(h), mismatch=int(bad.sum()), keys=len(freq), other_sizes=unseen
    )


def few_shot(size):
    baseline = counts(size)
    result = {}
    for d in (9, 16):
        target = peers(d)[:, None, None] & np.eye(d, dtype=bool)
        errors = (
            baseline["mismatch"]
            if d == 9
            else baseline["other_sizes"][16]["nearest_mismatches"]
        )
        gaps = []
        separation = []
        for seed in (17, 29, 43):
            tag = "long-" if size == 1000 else f"n{size}-long-"
            m = load("smooth", seed, tag)
            p, v = [t.numpy() for t in m.factors(d)]
            k = 8 * p[:, None, None] * v
            gaps.append(certificate(p, v, d)["gap"])
            separation.append(float(k[target].min() - k[~target].max()))
        result[d] = dict(count_errors=errors, table_gaps=separation, board_bounds=gaps)
    return result


def one_board():
    results = []
    for row in (
        np.random.default_rng(20261228)
        .choice(np.arange(1, 1000), 10, replace=False)
        .tolist()
    ):
        baseline = counts(1, row)
        model = load("smooth", 17, f"row{row}-long-")
        record = {
            "row": row,
            "count_errors_9": baseline["mismatch"],
            "count_errors_16": baseline["other_sizes"][16]["nearest_mismatches"],
        }
        for d in (9, 16):
            p, v = [t.numpy() for t in model.factors(d)]
            diag = certificate(p, v, d)
            record[f"bound_{d}"] = diag["gap"]
            k = 8 * p[:, None, None] * v
            target = peers(d)[:, None, None] & np.eye(d, dtype=bool)
            record[f"table_gap_{d}"] = float(k[target].min() - k[~target].max())
        results.append(record)
    return results


def compile_check(pairs, k, fixed, *, export=False):
    # Only the supplied instance and frozen K enter the matrix.
    n, d = len(fixed), k.shape[-1]
    u, v = pairs.T
    ua, va = fixed[u] >= 0, fixed[v] >= 0
    free = np.flatnonzero(fixed < 0)
    local = np.full(n, -1)
    local[free] = np.arange(len(free))
    b = np.zeros((len(free), d))
    m = ua & ~va
    np.add.at(b, local[v[m]], k[m, fixed[u[m]], :])
    m = ~ua & va
    np.add.at(b, local[u[m]], k[m, :, fixed[v[m]]])
    m = ua & va
    constant = k[m, fixed[u[m]], fixed[v[m]]].sum()
    m = ~ua & ~va
    o, linear, q = affine_qubo(
        torch.from_numpy(b), torch.from_numpy(local[pairs[m]]), torch.from_numpy(k[m])
    )
    qubo = QUBO(linear, q, o + constant)
    encoding = compile_multi_reference_encoding(
        qubo_to_ising(qubo), reference_spins=4, synchronization_penalty=2.0
    )
    integer = quantize_zero_preserving(encoding.matrix)
    rng = np.random.default_rng(13)
    x = np.broadcast_to(fixed, (32, n)).copy()
    x[:, free] = rng.integers(d, size=(len(x), len(free)))
    y = np.eye(d, dtype=np.int8)[x[:, free], 1:].reshape(len(x), -1)
    s = np.column_stack((2 * y - 1, np.ones((len(y), 4))))
    raw = k[np.arange(len(k)), x[:, u], x[:, v]].sum(1)
    err = max(
        float(abs(raw - a).max())
        for a in (qubo.energy(y), encoding.energy(s), encoding.energy(-s))
    )
    if err > 1e-7:
        raise ArithmeticError("matrix energy mismatch")
    stats = dict(
        free=len(free),
        spins=s.shape[1],
        max_difference=err,
        scale=integer.scale,
        nonzero_lost=integer.nonzero_to_zero,
        nonzeros=integer.nonzero_coefficients,
    )
    if export:
        return stats, integer.integer
    return stats


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    report = dict(counts=counts())
    report["few"] = {size: few_shot(size) for size in (1, 10, 100, 1000)}
    report["one_board"] = one_board()
    shuffled = []
    forbidden = rules("typed")[:, :, None] == np.arange(3)
    for seed in (17, 29, 43):
        graph_table = load("graph", seed, "shuffle-")(3).numpy()
        p, v = [t.numpy() for t in load("smooth", seed, "shuffle-long-").factors(9)]
        target = peers(9)[:, None, None] & np.eye(9, dtype=bool)
        k = 8 * p[:, None, None] * v
        shuffled.append(
            dict(
                seed=seed,
                graph_gap=float(
                    graph_table[forbidden].min() - graph_table[~forbidden].max()
                ),
                sudoku_gap=float(k[target].min() - k[~target].max()),
                board_bound=certificate(p, v, 9)["gap"],
            )
        )
    report["shuffled"] = shuffled
    graph, _ = planted("typed", 498, 5, [20261226, 1, 498, 5, 0])
    k = load("graph", 17)(3).numpy()
    report["graph"] = compile_check(
        graph.edges[:, :2], k[graph.edges[:, 2]], np.full(498, -1)
    )
    with np.load(CONFIRM) as z:
        given = z["given"][0]
    k = load("smooth", 17, "long-")(9).numpy()
    report["sudoku"] = compile_check(np.stack(np.triu_indices(81, 1), axis=1), k, given)
    print(json.dumps(report, indent=2))
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
