"""Exact restricted QUBO for a trained same-colour repulsion model; no handwritten peer graph."""

import argparse
import json
from pathlib import Path
import numpy as np
from cram4x4_cim.encoding import QUBO
from graph_coloring_cim.encoding import compile_int8
from evaluate import HISTORICAL, cases, data_for, is_valid


def compile_board(given, edges, gate):
    if not np.array_equal(gate, np.eye(9)):
        raise ValueError("compact coding requires learned equality repulsion")
    w = np.zeros((81, 81))
    w[tuple(edges.T)] = 1
    w += w.T
    fixed = given >= 0
    fixed_bits = np.zeros((81, 9))
    fixed_bits[fixed, given[fixed]] = 1
    if ((w @ fixed_bits) * fixed_bits).any():
        raise ValueError("conflicting clues")
    # 只移除和固定值直接冲突的数字，保留所有零能量解；不执行递归消元。
    allowed = (w @ fixed_bits) == 0
    allowed[fixed] = fixed_bits[fixed].astype(bool)
    if not allowed.any(1).all():
        raise ValueError("empty domain")
    # 每格选邻接数较少的候选为默认值，d 个候选只用 d-1 位。全零码代表默认值。
    degree = w @ allowed
    default = np.where(allowed, degree, np.inf).argmin(1)
    rest = allowed.copy()
    rest[np.arange(81), default] = False
    cell, digit = np.nonzero(rest)
    base = np.eye(9)[default]
    delta = np.eye(9)[digit] - base[cell]
    field = w @ base
    linear = (delta * field[cell]).sum(1)
    quadratic = w[np.ix_(cell, cell)] * (delta @ delta.T)
    # 多选 s 位时，默认分量变成 1-s。每条可能的负贡献至多 s-1。
    # 取 λ 大于相邻可能用该默认数字的格子数，λ*s*(s-1)/2 严格压过它们。
    penalty = 1 + degree[np.arange(81), default]
    same = cell[:, None] == cell[None, :]
    quadratic += same * penalty[cell, None]
    np.fill_diagonal(quadratic, 0)
    q = QUBO(linear, quadratic, float((base * field).sum() / 2))
    return q, default, cell, digit


def decode(bits, default, cell, digit):
    active = np.flatnonzero(bits)
    if len(np.unique(cell[active])) != len(active):
        return None
    board = default.copy()
    board[cell[active]] = digit[active]
    return board


def execute(run, sweeps):
    from nqueens_cim.multisize_inference import anneal
    from nqueens_cim.multisize_gibbs import sweep_kernel

    seed, _, _, _, g, table = data_for(run)
    out = run / "compact"
    out.mkdir(exist_ok=True)
    records = []
    sweep_kernel()
    for i, given, answer in cases():
        q, default, cell, digit = compile_board(given, g.edges[:, :2], table[0])
        enc, matrix, factor = compile_int8(q)
        states, energies = anneal(
            q.quadratic, q.linear, [], [20261221, i, seed], chains=20, sweeps=sweeps
        )
        # anneal 只接收二次项和线性项。全默认数字的常数能量需加回。
        energies += q.offset
        j = int(energies.argmin())
        boards = [decode(x, default, cell, digit) for x in states]
        y = boards[j]
        valid = bool(y is not None and is_valid(y, given))
        # 先选解再用保留答案验证存在零能量编码，额外复核所有链与整数模型。
        truth = (answer[cell] == digit).astype(int)
        if (
            not np.array_equal(decode(truth, default, cell, digit), answer)
            or q.energy(truth) != 0
        ):
            raise RuntimeError("answer changed on reduction")
        states_all = np.vstack((states, truth))
        spins = np.column_stack((2 * states_all - 1, np.ones((21, 4))))
        restored = enc.offset - ((spins @ matrix) * spins).sum(1) / factor
        if not np.allclose(restored, np.r_[energies, 0.0], rtol=0, atol=1e-8):
            raise RuntimeError("int8 roundtrip failed")
        if valid != (energies[j] == 0):
            raise RuntimeError("validity mismatch")
        records.append(
            dict(
                index=i,
                spins=len(matrix),
                valid=valid,
                energy=float(energies[j]),
                scale=factor,
                invalid_code=y is None,
                correct=bool(np.array_equal(y, answer)),
                output=None if y is None else "".join(map(str, y + 1)),
            )
        )
        if i in HISTORICAL:
            np.savez_compressed(
                out / f"case-{i}.npz",
                matrix=matrix,
                scale=factor,
                offset=enc.offset,
                given=given,
                default=default,
                cell=cell,
                digit=digit,
            )
    (out / f"results-{sweeps}.json").write_text(json.dumps(records, indent=2))
    print(
        run.name,
        sweeps,
        [(r["index"], r["spins"], r["energy"]) for r in records[:5]],
        "holdout",
        sum(r["valid"] for r in records[5:]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--sweeps", type=int, default=100)
    args = p.parse_args()
    execute(args.run, args.sweeps)
