"""Exact export and independent evaluation of the binary BM. No SDK calls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import torch

from bit_bm import ROOT, load, occupancy, graph_layout, sudoku_layout, kernel
from train import planted
from cases import puzzles, judge, peers
from graph_coloring_cim.graph import rules, violations
from cram4x4_cim.encoding import QUBO, qubo_to_ising, compile_reference_matrix
from cram9x9_cim.encoding import maximum_zero_preserving_scale, quantize_zero_preserving


def clues(given, d):
    # The other candidates of a given cell are fixed to zero. No candidates of
    # any free cell are fixed, including candidates conflicting with a clue.
    out = np.full((len(given), d), -1, dtype=np.int8)
    fixed = given >= 0
    out[fixed] = np.eye(d, dtype=np.int8)[given[fixed]]
    return out.ravel()


def _integer_grid(poly, unit):
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("unit must be finite and positive")

    def codes(a):
        rounded = np.rint(a / unit)
        np.testing.assert_allclose(a / unit, rounded, rtol=0, atol=1e-10)
        return rounded

    b = codes(poly.b)
    c = float(codes(poly.constant))
    q = np.zeros((len(b), len(b)))
    i, j = poly.pairs.T
    np.add.at(q, (i, j), codes(poly.costs))
    q = q + q.T
    ising = qubo_to_ising(QUBO(b, q, c))
    m = compile_reference_matrix(ising)
    # All entries are multiples of 1/8. Use only an exact integral rescaling.
    den = 8 // int(np.gcd.reduce(np.abs((m * 8).astype(np.int64)).ravel(), initial=8))
    return b, c, q, ising.offset, m, den


def compile_exact(poly, unit):
    """For s=(2y-1,1) or its global negative, E(y)=unit*(offset-s'Ms/scale)."""
    b, c, q, offset, m, den = _integer_grid(poly, unit)
    scale = den * int(maximum_zero_preserving_scale(m) / den)
    if scale < 1:
        raise OverflowError("no exact int8 scale")
    integer = quantize_zero_preserving(m, scale=scale).integer
    np.testing.assert_array_equal(integer, scale * m)
    # Reverse the complete polynomial, not just its values on one-hot solutions.
    w = integer[:-1, :-1].astype(np.int64)
    np.testing.assert_array_equal(-8 * w, q * scale)
    np.testing.assert_array_equal(4 * (w.sum(1) - integer[:-1, -1]), b * scale)
    baseline = np.r_[-np.ones(len(b), int), 1]
    np.testing.assert_equal(offset * scale - baseline @ integer @ baseline, c * scale)
    return integer, scale, offset


def compile_aligned(poly, unit, max_refs=8):
    """Keep the exact single-reference representation if it fits, else split fields.

    Returns (int8-range matrix, scale, offset, number of reference spins).
    Decode only aligned references. Synchronization affects auxiliary states only.
    """
    if max_refs < 1:
        raise ValueError("need at least one reference")
    try:
        return (*compile_exact(poly, unit), 1)
    except OverflowError:
        if max_refs == 1:
            raise
    b, c, q, offset, m, scale = _integer_grid(poly, unit)
    full = np.rint(m * scale).astype(np.int64)
    np.testing.assert_array_equal(full, m * scale)
    w, field = full[:-1, :-1], full[:-1, -1]
    if w.min() < -128 or w.max() > 127:
        raise OverflowError("reference splitting cannot shrink pair coefficients")
    n = len(b)
    for refs in range(2, max_refs + 1):
        # 整数商和余数拆分参考列，轮换分配余数，逐行和严格等于原场。
        div, rem = np.divmod(field, refs)
        order = (np.arange(refs) - np.arange(n)[:, None]) % refs
        columns = div[:, None] + (order < rem[:, None])
        if columns.min() < -128 or columns.max() > 127:
            continue
        # D bounds the difference between any two fields on references for
        # any visible spin string. refs * sync > D makes mixed signs strictly
        # worse than one of the two aligned configurations at fixed data.
        diff = np.abs(columns[:, :, None] - columns[:, None, :]).sum(0).max()
        sync = int(diff) // refs + 1
        if sync > 127:
            continue
        matrix = np.block(
            [[w, columns], [columns.T, sync * (1 - np.eye(refs, dtype=int))]]
        )
        adjusted = offset + refs * (refs - 1) * sync / scale
        np.testing.assert_array_equal(-8 * w, q * scale)
        np.testing.assert_array_equal(4 * (w.sum(1) - columns.sum(1)), b * scale)
        baseline = np.r_[-np.ones(n, int), np.ones(refs, int)]
        np.testing.assert_equal(
            adjusted * scale - baseline @ matrix @ baseline, c * scale
        )
        return matrix.astype(np.int16), scale, adjusted, refs
    raise OverflowError("no certified exact int8 reference split fits this budget")


def export_check(poly, unit, reference, path, max_refs=1):
    matrix, scale, offset, refs = compile_aligned(poly, unit, max_refs)
    rand = np.random.default_rng(19).integers(2, size=(32, len(poly.b)))
    y = np.vstack((reference, np.zeros_like(reference), np.ones_like(reference), rand))
    s = np.column_stack((2 * y - 1, np.ones((len(y), refs), int)))
    encoded = unit * (offset - ((s @ matrix) * s).sum(1) / scale)
    np.testing.assert_allclose(encoded, poly.score(y), atol=1e-7, rtol=0)
    np.savez_compressed(
        path, matrix=matrix, unit=unit, scale=scale, offset=offset, refs=refs
    )
    return dict(
        spins=len(matrix),
        references=refs,
        scale=scale,
        offset=offset,
        minimum=int(matrix.min()),
        maximum=int(matrix.max()),
        rounding_error=0,
        within_1000=len(matrix) <= 1000,
        empty_energy=float(encoded[1] / unit),
        witness_energy=float(encoded[0] / unit),
    )


def solve(poly, evidence, d, unit, seed, chains, sweeps):
    reduced, free = poly.condition(evidence)
    rng = np.random.default_rng(seed)
    x0 = rng.integers(2, size=(chains, len(free)), dtype=np.uint8)
    _, best = reduced.sample(x0, 8 * unit * np.geomspace(1, 0.04, sweeps), seed)
    # Exact unit-grid scores avoid tie breaking by floating point summation.
    scores = reduced.score(best) / unit
    np.testing.assert_allclose(scores, np.rint(scores), atol=1e-8, rtol=0)
    pick = int(np.rint(scores).argmin())
    row = evidence.copy()
    row[free] = best[pick]
    np.testing.assert_allclose(
        poly.score(row)[0] / unit, scores[pick], rtol=0, atol=1e-8
    )
    blocks = row.reshape(-1, d)
    counts = blocks.sum(1)
    values = np.where(counts == 1, blocks.argmax(1), -1)
    return dict(
        energy_units=round(float(scores[pick])),
        missing=int((counts == 0).sum()),
        multi=int((counts > 1).sum()),
        solution=values.tolist(),
    )


def check_sudoku(net, d=9):
    # Compare only after training. Never pass expected edges to the sampler.
    layout = sudoku_layout(d)
    f = net.build(layout)
    i, j = layout.pairs.T
    same = i // d == j // d
    adjacency = np.zeros((d * d, d * d), bool)
    adjacency[np.triu_indices(d * d, 1)] = peers(d)
    expected = same | (adjacency[i // d, j // d] & (i % d == j % d))
    # 小的正 logit 在多档模型中仍可能四舍五入为 0。只查实际前向权重。
    actual = net()[1].detach().numpy()[layout.ids] > 0
    return dict(
        width=layout.width,
        intra=int((same & actual).sum()),
        inter=int((~same & actual).sum()),
        extra=int((~expected & actual).sum()),
        missed=int((expected & ~actual).sum()),
        occupancy_reward=bool(np.all(f.b < 0)),
    )


def check_graph(net):
    expected = np.r_[
        (rules("typed")[:, :, None] == np.arange(3)).ravel(), np.ones(3, bool)
    ]
    actual = net()[1].detach().numpy() > 0
    return dict(
        intra=int(actual[-3:].sum()),
        inter=int(actual[:-3].sum()),
        extra=int((~expected & actual).sum()),
        missed=int((expected & ~actual).sum()),
    )


def evaluate(task, seed, chains, sweeps, workers, tag):
    root = ROOT / f"{tag}{task}-{seed}"
    net = load(root)
    if net.coupling == "continuous":
        # 原评分分支要求整数能量。连续数独统一走不取整的浮点/整数配对复测。
        if task != "sudoku":
            raise ValueError("paired continuous evaluation currently supports Sudoku")
        from continuous_eval import CONFIRM, evaluate as paired_eval, verify_split

        verify_split(CONFIRM)
        kernel()
        return paired_eval(None, seed, CONFIRM, chains, sweeps, workers, root=root)
    unit = float(torch.nn.functional.softplus(net.log_unit).detach())
    report = dict(
        task=task,
        seed=seed,
        unit=unit,
        bias_units=float(net()[0].detach() / unit),
        pair_units=8
        if net.coupling == "binary"
        else sorted(
            set(np.rint(net()[1].detach().numpy() / unit).astype(int).tolist())
        ),
        chains=chains,
        sweeps=sweeps,
        exports={},
        audit={},
        cases=[],
    )
    if task == "sudoku":
        report["audit"] = {d: check_sudoku(net, d) for d in (4, 9)}
        layout = sudoku_layout(9)
        poly = net.build(layout)
        jobs = list(puzzles(9, confirm=True))
        for num, given, answer in jobs[:2]:
            f, free = poly.condition(clues(given, 9))
            ref = occupancy(answer, 9)[0, free]
            report["exports"][str(num)] = export_check(
                f, unit, ref, root / f"test-{num}.npz", max_refs=8
            )

        def trial(job):
            num, given, answer = job
            r = solve(poly, clues(given, 9), 9, unit, 900000 + int(num), chains, sweeps)
            x = np.asarray(r["solution"])
            return dict(
                index=int(num),
                valid=judge(x, given, 9),
                matched=bool(np.array_equal(x, answer)),
                **r,
            )
    else:
        report["audit"] = check_graph(net)
        jobs = [
            (task_type, n, k, t, i)
            for t, task_type in enumerate(("standard", "typed"))
            for n in (50, 100, 250, 498)
            for k in (3, 4, 5)
            for i in range(5)
        ]
        for n in (300, 498):
            g, y = planted("standard", n, 5, [20261226, 0, n, 5, 0])
            f = net.build(graph_layout(g))
            report["exports"][str(n)] = export_check(
                f, unit, occupancy(y, 3)[0], root / f"graph-{n}.npz", max_refs=8
            )

        def trial(job):
            kind, n, k, t, i = job
            g, _ = planted(kind, n, k, [20261226, t, n, k, i])
            f = net.build(graph_layout(g))
            r = solve(
                f,
                np.full(3 * n, -1, dtype=np.int8),
                3,
                unit,
                10000 * n + 100 * k + i,
                chains,
                sweeps,
            )
            valid = (
                not (r["missing"] + r["multi"])
                and violations(kind, g, r["solution"]) == 0
            )
            return dict(index=i, kind=kind, n=n, degree=k, valid=valid, **r)

    kernel()
    with ThreadPoolExecutor(workers) as pool:
        report["cases"] = list(pool.map(trial, jobs))
    report["solved"] = sum(r["valid"] for r in report["cases"])
    report["decodable"] = sum(r["missing"] + r["multi"] == 0 for r in report["cases"])
    (root / f"local-{chains}x{sweeps}.json").write_text(json.dumps(report, indent=1))
    print(
        task, seed, report["solved"], len(jobs), report["decodable"], report["exports"]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=("graph", "sudoku"))
    cli.add_argument("--tag", default="")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--chains", type=int, default=20)
    cli.add_argument("--sweeps", type=int, default=800)
    cli.add_argument("--workers", type=int, default=8)
    torch.set_num_threads(1)
    evaluate(**vars(cli.parse_args()))
