"""题面生成与条件退火。求解函数只接收已知皇后的位置和模型权重。"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
import time

import numpy as np

from .multisize_gibbs import MultisizeSampler
from .problem import conflict_counts, enumerate_solutions, is_valid_board


TEMPERATURES = (1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.10, 0.05)


def random_solution(n, rng):
    """大尺寸只构造一个可行终局，随机化回溯顺序。"""
    full = (1 << n) - 1
    path = []

    def visit(used, left, right):
        if used == full:
            return True
        available = full & ~(used | left | right)
        choices = []
        while available:
            bit = available & -available
            choices.append(bit)
            available ^= bit
        rng.shuffle(choices)
        for bit in choices:
            path.append(n * len(path) + bit.bit_length() - 1)
            if visit(used | bit, (left | bit) << 1, (right | bit) >> 1):
                return True
            path.pop()
        return False

    if not visit(0, 0, 0):
        raise ValueError("no solution")
    return path


def small_puzzles(solutions, count, limit, rng):
    """按题面均匀抽样。用 8 位编码每个下标，限制 12 阶六线索全枚举的内存。"""
    n = solutions.shape[1]
    columns = np.asarray(list(combinations(range(n), count)))
    shifts = np.arange(count) * 8
    codes = np.empty((len(solutions), len(columns)), dtype=np.int64)
    for j, cells in enumerate(solutions):
        codes[j] = (cells[columns] << shifts).sum(1)
    unique = np.unique(codes)
    for code in rng.choice(unique, min(limit, len(unique)), replace=False):
        clues = (code >> shifts) & 255
        # 同一题面可能对应多个终局，保存任意一个作为可解性凭证。
        compatible = np.flatnonzero(np.isin(solutions, clues).sum(1) == count)
        yield clues.tolist(), solutions[compatible[0]].tolist()


def puzzles(n: int, *, limit=100, empty_trials=20, seed=20261217, validation=False):
    if not 4 <= n <= 32 or limit < 1 or empty_trials < 0 or seed < 0:
        raise ValueError("invalid puzzle budget or size")
    if validation and n != 10:
        raise ValueError("validation uses N=10")
    cases = []
    if not validation:
        cases.extend(
            dict(clues=[], reference=[], seed=[seed, n, 0, trial, 1])
            for trial in range(empty_trials)
        )
    sizes = [1, 2, 3] if validation else sorted({1, 2, 3, n // 2})
    if n <= 12:
        solutions = np.nonzero(enumerate_solutions(n))[1].reshape(-1, n)
    for count in sizes:
        rng = np.random.default_rng([seed, n, count])
        if n <= 12:
            group = list(small_puzzles(solutions, count, limit, rng))
        else:
            distinct = {}
            for _ in range(100 * limit):
                target = random_solution(n, rng)
                clues = tuple(sorted(rng.choice(target, count, replace=False).tolist()))
                distinct.setdefault(clues, target)
                if len(distinct) == limit:
                    break
            if len(distinct) != limit:
                raise RuntimeError("unable to generate enough distinct puzzles")
            group = [(list(clues), target) for clues, target in distinct.items()]
        for i, (clues, reference) in enumerate(group):
            cases.append(dict(clues=clues, reference=reference, seed=[seed, n, count, i, 1]))
    return cases


def condition(matrix, unary, clues):
    """固定 x_c=1。自由位的局部场吸收所有线索，offset 用于核验能量。"""
    fixed = np.asarray(clues, dtype=np.int64)
    if (
        fixed.ndim != 1
        or len(np.unique(fixed)) != len(fixed)
        or np.any(fixed < 0)
        or np.any(fixed >= len(unary))
    ):
        raise ValueError("invalid clue positions")
    free = np.setdiff1d(np.arange(len(unary)), fixed)
    bias = unary[free] + matrix[np.ix_(free, fixed)].sum(1)
    offset = unary[fixed].sum() + 0.5 * matrix[np.ix_(fixed, fixed)].sum()
    return free, matrix[np.ix_(free, free)], bias, float(offset)


def anneal(
    matrix,
    unary,
    clues,
    seed,
    *,
    chains=20,
    sweeps=100,
    on_best: Callable[[np.ndarray, np.ndarray], None] | None = None,
):
    """每个 sweep 后可记录自由位下标及各链历史最优棋盘，降温仍从当前状态继续。"""
    if chains < 1 or sweeps < 1:
        raise ValueError("chains and sweeps must be positive")
    free, coupling, bias, offset = condition(matrix, unary, clues)
    rng = np.random.default_rng(seed)
    states = rng.integers(0, 2, size=(chains, len(free)), dtype=np.int8)
    fields = bias + states @ coupling
    best = states.copy()
    # fields = B + Kx，因此 E = offset + x·(fields+B)/2。
    scores = offset + 0.5 * (states * (fields + bias)).sum(1)
    for temperature in TEMPERATURES:
        for _ in range(sweeps):
            fields = MultisizeSampler._run_sweeps(
                states, fields, coupling, sweeps=1, temperature=temperature, rng=rng
            )
            current = offset + 0.5 * (states * (fields + bias)).sum(1)
            improved = current < scores - 1e-12
            scores[improved] = current[improved]
            best[improved] = states[improved]
            if on_best is not None:
                on_best(free.copy(), best.copy())
    boards = np.ones((chains, len(unary)), dtype=np.int8)
    boards[:, free] = best
    energies = boards @ unary + 0.5 * ((boards @ matrix) * boards).sum(1)
    if not np.allclose(energies, scores, atol=1e-8, rtol=1e-10):
        raise RuntimeError("incremental and full energies differ")
    return boards, energies


def evaluate_case(n, case, matrix, unary, chains, sweeps):
    clues = case["clues"]
    started = time.perf_counter()
    boards, energies = anneal(matrix, unary, clues, case["seed"], chains=chains, sweeps=sweeps)
    selected = int(np.argmin(energies))
    elapsed = time.perf_counter() - started
    if not np.all(boards[:, clues] == 1):
        raise RuntimeError("a fixed queen was lost")
    valid = np.array([is_valid_board(board, n) for board in boards])
    return dict(
        clues=clues,
        seed=case["seed"],
        selected_chain=selected,
        positions=np.flatnonzero(boards[selected]).tolist(),
        energy=float(energies[selected]),
        first_positions=np.flatnonzero(boards[0]).tolist(),
        first_energy=float(energies[0]),
        valid=bool(valid[selected]),
        first_valid=bool(valid[0]),
        clues_preserved=True,
        conflicts=conflict_counts(boards[selected], n),
        valid_chains=int(valid.sum()),
        unique_legal_outputs=len(np.unique(boards[valid], axis=0)),
        single_site_visits=chains * len(TEMPERATURES) * sweeps * (n * n - len(clues)),
        seconds=elapsed,
    )


def summarize(records):
    groups = {}
    for k in sorted({len(r["clues"]) for r in records}):
        rows = [r for r in records if len(r["clues"]) == k]
        groups[str(k)] = dict(
            total=len(rows),
            solved=sum(r["valid"] for r in rows),
            solve_rate=sum(r["valid"] for r in rows) / len(rows),
            first_chain_rate=sum(r["first_valid"] for r in rows) / len(rows),
            distinct_legal_boards=len({tuple(r["positions"]) for r in rows if r["valid"]}),
            mean_unique_legal_per_puzzle=float(np.mean([r["unique_legal_outputs"] for r in rows])),
        )
    macro = float(np.mean([groups[k]["solve_rate"] for k in ("1", "2", "3")]))
    return {"by_clues": groups, "macro_1_to_3": macro}
