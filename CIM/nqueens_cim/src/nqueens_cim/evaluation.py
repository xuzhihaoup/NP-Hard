"""Deterministic offline evaluation for N-Queens binary energy models.

The functions in this module never alter sampling or candidate selection.  The
N-Queens rules are used only after CIM winners have been fixed, for reporting
structure, conflicts, diversity, mode coverage, and distribution quality.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .energy import BinaryEnergy
from .problem import attack_pair_mask, is_valid_board


def _checked_n(width: int, n: int | None = None) -> int:
    inferred = math.isqrt(int(width))
    if inferred * inferred != width:
        raise ValueError("N-Queens state width must be a perfect square")
    if n is not None and int(n) != inferred:
        raise ValueError("provided N does not match the state width")
    return inferred


def _binary_states(
    states: np.ndarray,
    width: int,
    *,
    name: str,
    allow_empty: bool = False,
) -> np.ndarray:
    values = np.asarray(states)
    if (
        values.ndim != 2
        or values.shape[1] != width
        or (not allow_empty and len(values) == 0)
    ):
        qualifier = "possibly empty" if allow_empty else "nonempty"
        raise ValueError(f"{name} must have shape ({qualifier},{width})")
    if np.any((values != 0) & (values != 1)):
        raise ValueError(f"{name} must contain only 0 and 1")
    return np.ascontiguousarray(values, dtype=np.int8)


def _validate_legal_solutions(
    legal_solutions: np.ndarray,
    width: int,
    n: int,
) -> np.ndarray:
    legal = _binary_states(legal_solutions, width, name="legal_solutions")
    if len(np.unique(legal, axis=0)) != len(legal):
        raise ValueError("legal_solutions contains duplicate boards")
    if any(not is_valid_board(board, n) for board in legal):
        raise ValueError("legal_solutions contains an invalid N-Queens board")
    return legal


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks with deterministic exact-tie handling."""

    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("rank inputs must be nonempty and finite")
    order = np.argsort(raw, kind="mergesort")
    sorted_values = raw[order]
    sorted_ranks = np.empty(len(raw), dtype=np.float64)
    start = 0
    while start < len(raw):
        stop = start + 1
        while stop < len(raw) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        # Positions start+1 through stop have this average one-based rank.
        sorted_ranks[start:stop] = 0.5 * ((start + 1) + stop)
        start = stop
    ranks = np.empty(len(raw), dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def spearman_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    """Tie-safe Spearman correlation, or ``None`` for a constant input."""

    first = np.asarray(left, dtype=np.float64).reshape(-1)
    second = np.asarray(right, dtype=np.float64).reshape(-1)
    if len(first) == 0 or first.shape != second.shape:
        raise ValueError("Spearman inputs must be nonempty and equally sized")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Spearman inputs must be finite")
    ranked_first = _average_ranks(first)
    ranked_second = _average_ranks(second)
    centered_first = ranked_first - ranked_first.mean()
    centered_second = ranked_second - ranked_second.mean()
    denominator = float(
        np.sqrt(
            np.dot(centered_first, centered_first)
            * np.dot(centered_second, centered_second)
        )
    )
    if denominator == 0.0:
        return None
    return float(np.dot(centered_first, centered_second) / denominator)


def _binary_auroc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(positive, dtype=bool).reshape(-1)
    if values.shape != labels.shape or len(values) == 0:
        raise ValueError("AUROC scores and labels must be nonempty and aligned")
    if not np.isfinite(values).all():
        raise ValueError("AUROC scores must be finite")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = _average_ranks(values)
    rank_sum = float(ranks[labels].sum())
    return float(
        (rank_sum - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


def _numeric_summary(values: np.ndarray) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(array) == 0:
        return {"count": 0, "mean": None, "median": None, "std": None}
    if not np.isfinite(array).all():
        raise ValueError("summary values must be finite")
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std(ddof=0)),
    }


def pair_structure_metrics(
    energy: BinaryEnergy,
    *,
    n: int | None = None,
) -> dict[str, Any]:
    """Compare learned K values on attacking and nonattacking cell pairs."""

    size = _checked_n(energy.n_bits, n)
    mask = attack_pair_mask(size)
    pairs = np.asarray(energy.pairs, dtype=np.int64)
    attacking = mask[pairs[:, 0], pairs[:, 1]] if len(pairs) else np.empty(0, bool)
    attack_values = energy.pair_costs[attacking]
    nonattack_values = energy.pair_costs[~attacking]
    attack_summary = _numeric_summary(attack_values)
    nonattack_summary = _numeric_summary(nonattack_values)
    mean_gap = (
        None
        if attack_summary["mean"] is None or nonattack_summary["mean"] is None
        else float(attack_summary["mean"] - nonattack_summary["mean"])
    )
    median_gap = (
        None
        if attack_summary["median"] is None or nonattack_summary["median"] is None
        else float(attack_summary["median"] - nonattack_summary["median"])
    )
    auroc = _binary_auroc(energy.pair_costs, attacking) if len(pairs) else None
    return {
        "attack_K": attack_summary,
        "nonattack_K": nonattack_summary,
        "attack_mean_minus_nonattack_mean": mean_gap,
        "attack_median_minus_nonattack_median": median_gap,
        "attack_vs_nonattack_auroc": auroc,
        "attack_vs_nonattack_auroc_defined": auroc is not None,
        "unary_B": _numeric_summary(energy.unary),
    }


def conflict_components(states: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Return per-board row, column, and both diagonal attack-pair counts."""

    size = int(n)
    if size < 1:
        raise ValueError("N must be positive")
    boards = _binary_states(states, size * size, name="states")
    rows = np.empty(len(boards), dtype=np.int64)
    columns = np.empty(len(boards), dtype=np.int64)
    descending = np.empty(len(boards), dtype=np.int64)
    ascending = np.empty(len(boards), dtype=np.int64)
    queen_counts = boards.sum(axis=1, dtype=np.int64)

    def pair_count(counts: np.ndarray) -> int:
        values = np.asarray(counts, dtype=np.int64)
        return int(np.sum(values * (values - 1) // 2))

    def diagonal_pair_count(diagonal: np.ndarray) -> int:
        count = int(np.asarray(diagonal, dtype=np.int64).sum())
        return count * (count - 1) // 2

    for index, board in enumerate(boards):
        grid = board.reshape(size, size)
        rows[index] = pair_count(grid.sum(axis=1))
        columns[index] = pair_count(grid.sum(axis=0))
        descending[index] = sum(
            diagonal_pair_count(np.diagonal(grid, offset=offset))
            for offset in range(-(size - 1), size)
        )
        flipped = np.fliplr(grid)
        ascending[index] = sum(
            diagonal_pair_count(np.diagonal(flipped, offset=offset))
            for offset in range(-(size - 1), size)
        )
    total = rows + columns + descending + ascending
    queen_error = np.abs(queen_counts - size)
    return {
        "queen_count": queen_counts,
        "queen_count_error": queen_error,
        "row_attack_pairs": rows,
        "column_attack_pairs": columns,
        "descending_diagonal_attack_pairs": descending,
        "ascending_diagonal_attack_pairs": ascending,
        "total_attack_pairs": total,
        # This rule score penalizes both attacking pairs and incorrect cardinality.
        "explicit_conflict_score": total + queen_error,
    }


def _distribution_summary(values: np.ndarray) -> dict[str, float | int]:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("distribution summary values must be nonempty and finite")
    return {
        "mean": float(raw.mean()),
        "median": float(np.median(raw)),
        "std": float(raw.std(ddof=0)),
        "minimum": float(raw.min()),
        "maximum": float(raw.max()),
        "sum": float(raw.sum()),
    }


def empirical_diversity(states: np.ndarray) -> dict[str, float | int]:
    """Report empirical state diversity without assuming N-Queens validity."""

    raw = np.asarray(states)
    if raw.ndim != 2 or raw.shape[1] < 1:
        raise ValueError("states must be a nonempty rank-2 array")
    boards = _binary_states(raw, raw.shape[1], name="states")
    _, counts = np.unique(boards, axis=0, return_counts=True)
    probabilities = counts.astype(np.float64) / len(boards)
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    inverse_simpson = float(1.0 / np.sum(probabilities**2))
    unique = int(len(counts))
    return {
        "sample_count": int(len(boards)),
        "unique_state_count": unique,
        "unique_rate": float(unique / len(boards)),
        "duplicate_rate": float(1.0 - unique / len(boards)),
        "entropy_nats": entropy,
        "inverse_simpson": inverse_simpson,
        "maximum_state_frequency": float(probabilities.max()),
    }


def d4_canonical_key(board: np.ndarray, n: int) -> bytes:
    """Return a deterministic canonical byte key over all eight D4 transforms."""

    values = np.asarray(board)
    if values.size != n * n or np.any((values != 0) & (values != 1)):
        raise ValueError("board must contain exactly N*N binary cells")
    grid = values.astype(np.int8, copy=False).reshape(n, n)
    variants: list[bytes] = []
    for turns in range(4):
        rotated = np.rot90(grid, turns)
        variants.append(np.ascontiguousarray(rotated).tobytes())
        variants.append(np.ascontiguousarray(np.fliplr(rotated)).tobytes())
    return min(variants)


def histogram_legal_plus_other(
    legal_solutions: np.ndarray,
    winners: np.ndarray,
    *,
    n: int | None = None,
) -> dict[str, Any]:
    """Return the ordered legal-mode bins followed by one catch-all other bin."""

    legal_raw = np.asarray(legal_solutions)
    if legal_raw.ndim != 2 or legal_raw.shape[1] < 1:
        raise ValueError("legal_solutions must be a nonempty rank-2 array")
    size = _checked_n(legal_raw.shape[1], n)
    legal = _validate_legal_solutions(legal_raw, size * size, size)
    samples = _binary_states(winners, size * size, name="winners")
    lookup = {
        np.ascontiguousarray(board).tobytes(): index
        for index, board in enumerate(legal)
    }
    counts = np.zeros(len(legal) + 1, dtype=np.int64)
    other = len(legal)
    for board in samples:
        counts[lookup.get(np.ascontiguousarray(board).tobytes(), other)] += 1
    probabilities = counts.astype(np.float64) / len(samples)
    return {
        "legal_mode_count": int(len(legal)),
        "other_index": other,
        "counts": counts.astype(int).tolist(),
        "probabilities": probabilities.tolist(),
        "other_count": int(counts[other]),
        "other_probability": float(probabilities[other]),
    }


def mode_coverage(
    legal_solutions: np.ndarray,
    winners: np.ndarray,
    *,
    n: int | None = None,
) -> dict[str, Any]:
    """Measure labelled-mode and D4 fundamental-class coverage."""

    histogram = histogram_legal_plus_other(legal_solutions, winners, n=n)
    legal_raw = np.asarray(legal_solutions)
    size = _checked_n(legal_raw.shape[1], n)
    legal = _validate_legal_solutions(legal_raw, size * size, size)
    mode_counts = np.asarray(histogram["counts"][:-1], dtype=np.int64)
    canonical = [d4_canonical_key(board, size) for board in legal]
    representatives = sorted(set(canonical))
    class_lookup = {key: index for index, key in enumerate(representatives)}
    class_counts = np.zeros(len(representatives), dtype=np.int64)
    for mode_index, count in enumerate(mode_counts):
        class_counts[class_lookup[canonical[mode_index]]] += count
    covered_modes = int(np.count_nonzero(mode_counts))
    covered_classes = int(np.count_nonzero(class_counts))
    return {
        "available_labelled_modes": int(len(legal)),
        "covered_labelled_modes": covered_modes,
        "labelled_mode_coverage_rate": float(covered_modes / len(legal)),
        "labelled_mode_counts": mode_counts.astype(int).tolist(),
        "available_fundamental_classes": int(len(representatives)),
        "covered_fundamental_classes": covered_classes,
        "fundamental_class_coverage_rate": float(
            covered_classes / len(representatives)
        ),
        "fundamental_class_counts": class_counts.astype(int).tolist(),
        "other_count": int(histogram["other_count"]),
    }


def _entropy(probabilities: np.ndarray, log_probabilities: np.ndarray | None = None) -> float:
    values = np.asarray(probabilities, dtype=np.float64)
    positive = values > 0
    if log_probabilities is None:
        logs = np.log(values[positive])
    else:
        logs = np.asarray(log_probabilities, dtype=np.float64)[positive]
    return float(-np.sum(values[positive] * logs))


def conditional_legal_distribution(
    energy: BinaryEnergy,
    legal_solutions: np.ndarray,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compare p_model(x | legal) with the uniform legal-data distribution."""

    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    size = _checked_n(energy.n_bits)
    legal = _validate_legal_solutions(
        legal_solutions, energy.n_bits, size
    )
    energies = np.asarray(energy.evaluate(legal), dtype=np.float64)
    logits = -energies / float(temperature)
    if not np.isfinite(energies).all() or not np.isfinite(logits).all():
        raise ValueError("legal-state energies overflowed distribution evaluation")
    maximum = float(logits.max())
    log_partition = maximum + float(np.log(np.exp(logits - maximum).sum()))
    log_probabilities = logits - log_partition
    probabilities = np.exp(log_probabilities)
    uniform = np.full(len(legal), 1.0 / len(legal), dtype=np.float64)
    log_uniform = -math.log(len(legal))
    midpoint = 0.5 * (probabilities + uniform)
    probability_positive = probabilities > 0
    js = 0.5 * (
        float(
            np.sum(
                probabilities[probability_positive]
                * (
                    log_probabilities[probability_positive]
                    - np.log(midpoint[probability_positive])
                )
            )
        )
        + float(np.sum(uniform * (log_uniform - np.log(midpoint))))
    )
    kl_uniform_to_model = float(
        np.sum(uniform * (log_uniform - log_probabilities))
    )
    kl_model_to_uniform = float(
        np.sum(
            probabilities[probability_positive]
            * (log_probabilities[probability_positive] - log_uniform)
        )
    )
    return {
        "legal_mode_count": int(len(legal)),
        "temperature": float(temperature),
        "probabilities": probabilities.tolist(),
        "energies": energies.tolist(),
        "tv_from_uniform": float(0.5 * np.abs(probabilities - uniform).sum()),
        "js_from_uniform_nats": js,
        "kl_uniform_to_model_nats": kl_uniform_to_model,
        "kl_model_to_uniform_nats": kl_model_to_uniform,
        "entropy_nats": _entropy(probabilities, log_probabilities),
        "inverse_simpson": float(1.0 / np.sum(probabilities**2)),
    }


def evaluate_nqueens(
    energy: BinaryEnergy,
    legal_solutions: np.ndarray,
    winners: np.ndarray,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compute all section-10 offline metrics in one JSON-serializable result."""

    size = _checked_n(energy.n_bits)
    legal = _validate_legal_solutions(legal_solutions, energy.n_bits, size)
    samples = _binary_states(winners, energy.n_bits, name="winners")
    components = conflict_components(samples, size)
    learned_energies = np.asarray(energy.evaluate(samples), dtype=np.float64)
    conflict_score = components["explicit_conflict_score"].astype(np.float64)
    correlation = spearman_correlation(learned_energies, conflict_score)
    conflict_report: dict[str, Any] = {
        "explicit_conflict_score_definition": (
            "queen_count_error + row_attack_pairs + column_attack_pairs + "
            "descending_diagonal_attack_pairs + ascending_diagonal_attack_pairs"
        ),
        "per_winner": {
            key: values.astype(int).tolist() for key, values in components.items()
        },
        "summary": {
            key: _distribution_summary(values)
            for key, values in components.items()
        },
    }
    return {
        "schema": "nqueens-offline-evaluation-v1",
        "n": size,
        "winner_count": int(len(samples)),
        "structure": pair_structure_metrics(energy, n=size),
        "winner_statistics": empirical_diversity(samples),
        "conflicts": conflict_report,
        "energy_conflict_spearman": {
            "value": correlation,
            "defined": correlation is not None,
        },
        "mode_coverage": mode_coverage(legal, samples, n=size),
        "conditional_legal_distribution": conditional_legal_distribution(
            energy, legal, temperature=temperature
        ),
        "histogram_92_plus_other": histogram_legal_plus_other(
            legal, samples, n=size
        ),
    }


__all__ = [
    "conditional_legal_distribution",
    "conflict_components",
    "d4_canonical_key",
    "empirical_diversity",
    "evaluate_nqueens",
    "histogram_legal_plus_other",
    "mode_coverage",
    "pair_structure_metrics",
    "spearman_correlation",
]
