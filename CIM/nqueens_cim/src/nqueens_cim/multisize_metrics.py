"""只在评估时使用规则标签与已知终局，诊断共享模型的能量排序。"""

from __future__ import annotations

import numpy as np

from .cardinality_probe import enumerate_nonattacking_partial_boards
from .evaluation import pair_structure_metrics
from .problem import attack_pair_mask, enumerate_solutions


def structure(energy, n, train_max, cases):
    k = energy.pair_costs
    i, j = energy.pairs.T
    attack = attack_pair_mask(n)[i, j]
    result = pair_structure_metrics(energy, n=n)
    # 同分数的边统一作为一个阈值，避免组内顺序影响平均精度。
    _, ranks = np.unique(-k, return_inverse=True)
    positive = np.bincount(ranks, weights=attack)
    precision = positive.cumsum() / np.bincount(ranks).cumsum()
    # 每个合法终局恰好激活 n 个一元项和 C(n,2) 个非攻击边。
    # 若满棋盘能量已低于这个下界，精确 MAP 也无法给出合法终局。
    full_energy = float(energy.offset + energy.unary.sum() + k.sum())
    legal_bound = float(
        energy.offset + n * energy.unary.min() + n * (n - 1) // 2 * k[~attack].min()
    )
    result.update(
        attack_prevalence=float(attack.mean()),
        missed_attack_edges=int(np.count_nonzero(attack & (k <= 0))),
        spurious_attack_edges=int(np.count_nonzero(~attack & (k > 0))),
        full_board_energy=full_energy,
        legal_energy_lower_bound=legal_bound,
        full_board_below_all_legal=full_energy < legal_bound - 1e-8,
        nonattack_signed_mean=float(k[~attack].mean()),
        attack_average_precision=float(positive @ precision / positive.sum()),
        zero_fraction=float((k == 0).mean()),
        near_zero_fraction=float((abs(k) < 1e-3).mean()),
    )
    dr, dc = abs(i // n - j // n), abs(i % n - j % n)
    divisor = np.gcd(dr, dc)
    dr //= divisor
    dc //= divisor
    seen = np.maximum(dr, dc) < train_max
    for group, mask in (("all", ~attack), ("seen", ~attack & seen), ("unseen", ~attack & ~seen)):
        values = np.abs(k[mask])
        result[group + "_nonattack"] = dict(
            edges=len(values),
            mean_abs=float(values.mean()) if len(values) else None,
            p95_abs=float(np.quantile(values, 0.95)) if len(values) else None,
            max_abs=float(values.max()) if len(values) else None,
        )
    result["directions"] = {}
    for a, b in ((0, 1), (1, 0), (1, 1), (5, 7), (7, 5), (6, 7), (7, 6)):
        values = k[(dr == a) & (dc == b)]
        if len(values):
            result["directions"][f"{a}_{b}"] = float(values.mean())

    if n <= 12:
        boards = enumerate_solutions(n)
    else:
        refs = sorted({tuple(case["reference"]) for case in cases if case["reference"]})
        boards = np.zeros((len(refs), n * n), dtype=np.int8)
        for row, indices in zip(boards, refs):
            row[list(indices)] = 1
    coupling = energy.to_qubo().quadratic
    fields = energy.unary + boards @ coupling
    changes = (1 - 2 * boards) * fields
    result["stability"] = dict(
        references=len(boards),
        strict_minima=int((changes.min(1) > 0).sum()),
        min_reference_energy=float(energy.evaluate(boards).min()),
        delete_decreases_energy=float((changes[boards == 1] < 0).mean()),
        worst_flip_margin=float(changes.min()),
        mean_abs_pair_sum=float(((boards @ abs(coupling)) * boards).sum(1).mean() / 2),
    )
    return result


def exact_ordering_n8(energy):
    """逐层删一个皇后，把每个子集的最优扩展能量向下传播。"""
    states = enumerate_nonattacking_partial_boards(8)
    keys = states.astype(np.uint64) @ (np.uint64(1) << np.arange(64, dtype=np.uint64))
    order = keys.argsort()
    keys, states = keys[order], states[order]
    scores = energy.evaluate(states)
    counts = states.sum(1)
    full = np.where(counts == 8, scores, np.inf)
    partial = np.where(counts < 8, scores, np.inf)
    rows = {}
    for q in range(8, 0, -1):
        indices = np.flatnonzero(counts == q)
        parent = np.repeat(indices, q)
        cells = np.nonzero(states[indices])[1].astype(np.uint64)
        child = np.searchsorted(keys, keys[parent] ^ (np.uint64(1) << cells))
        np.minimum.at(full, child, full[parent])
        np.minimum.at(partial, child, partial[parent])
    for q in range(8):
        mask = (counts == q) & np.isfinite(full)
        margin = full[mask] - partial[mask]
        rows[str(q)] = dict(
            total=len(margin),
            passed=int((margin < -1e-10).sum()),
            ties=int((abs(margin) <= 1e-10).sum()),
            mean_gap=float(margin.mean()),
        )
    return dict(
        by_clues=rows,
        total=sum(r["total"] for r in rows.values()),
        passed=sum(r["passed"] for r in rows.values()),
    )
