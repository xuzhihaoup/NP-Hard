from __future__ import annotations

import math

import numpy as np

from nqueens_cim.energy import BinaryEnergy
from nqueens_cim.evaluation import (
    conditional_legal_distribution,
    conflict_components,
    empirical_diversity,
    evaluate_nqueens,
    histogram_legal_plus_other,
    mode_coverage,
    pair_structure_metrics,
    spearman_correlation,
)
from nqueens_cim.problem import attack_pair_mask, enumerate_solutions


def _dense_energy(n: int, pair_costs: np.ndarray | None = None) -> BinaryEnergy:
    bits = n * n
    left, right = np.triu_indices(bits, 1)
    pairs = np.stack([left, right], axis=1)
    costs = (
        np.zeros(len(pairs), dtype=np.float64)
        if pair_costs is None
        else np.asarray(pair_costs, dtype=np.float64)
    )
    return BinaryEnergy(
        unary=np.zeros(bits, dtype=np.float64),
        pair_costs=costs,
        pairs=pairs,
    )


def test_attack_nonattack_statistics_and_tie_safe_auroc() -> None:
    n = 8
    bits = n * n
    left, right = np.triu_indices(bits, 1)
    attack = attack_pair_mask(n)[left, right]
    energy = _dense_energy(n, attack.astype(np.float64))

    metrics = pair_structure_metrics(energy)

    assert metrics["attack_K"]["count"] == 728
    assert metrics["nonattack_K"]["count"] == 1288
    assert metrics["attack_K"]["mean"] == 1.0
    assert metrics["nonattack_K"]["mean"] == 0.0
    assert metrics["attack_mean_minus_nonattack_mean"] == 1.0
    assert metrics["attack_vs_nonattack_auroc"] == 1.0
    tied = pair_structure_metrics(_dense_energy(n))
    assert tied["attack_vs_nonattack_auroc"] == 0.5


def test_spearman_average_ranks_and_constant_input() -> None:
    first = np.asarray([1.0, 1.0, 2.0, 3.0])
    second = np.asarray([4.0, 4.0, 2.0, 1.0])
    assert spearman_correlation(first, first) == 1.0
    assert spearman_correlation(first, second) == -1.0
    assert spearman_correlation(np.ones(4), second) is None


def test_conflicts_split_rows_columns_and_both_diagonal_families() -> None:
    boards = np.zeros((4, 16), dtype=np.int8)
    boards[0, [0, 2]] = 1  # same row
    boards[1, [0, 8]] = 1  # same column
    boards[2, [0, 10]] = 1  # r-c diagonal
    boards[3, [2, 8]] = 1  # r+c diagonal

    counts = conflict_components(boards, 4)

    np.testing.assert_array_equal(counts["row_attack_pairs"], [1, 0, 0, 0])
    np.testing.assert_array_equal(counts["column_attack_pairs"], [0, 1, 0, 0])
    np.testing.assert_array_equal(
        counts["descending_diagonal_attack_pairs"], [0, 0, 1, 0]
    )
    np.testing.assert_array_equal(
        counts["ascending_diagonal_attack_pairs"], [0, 0, 0, 1]
    )
    np.testing.assert_array_equal(counts["total_attack_pairs"], np.ones(4))
    np.testing.assert_array_equal(counts["queen_count_error"], np.full(4, 2))
    np.testing.assert_array_equal(counts["explicit_conflict_score"], np.full(4, 3))


def test_empirical_diversity_exact_values() -> None:
    states = np.asarray(
        [[0, 0], [0, 0], [0, 1], [1, 0]], dtype=np.int8
    )

    metrics = empirical_diversity(states)

    assert metrics["sample_count"] == 4
    assert metrics["unique_state_count"] == 3
    assert metrics["unique_rate"] == 0.75
    assert metrics["duplicate_rate"] == 0.25
    np.testing.assert_allclose(
        metrics["entropy_nats"], 1.5 * math.log(2.0), atol=1e-15
    )
    np.testing.assert_allclose(metrics["inverse_simpson"], 8.0 / 3.0)
    assert metrics["maximum_state_frequency"] == 0.5


def test_d4_coverage_is_92_labelled_modes_and_12_classes() -> None:
    legal = enumerate_solutions(8)

    coverage = mode_coverage(legal, legal)

    assert coverage["available_labelled_modes"] == 92
    assert coverage["covered_labelled_modes"] == 92
    assert coverage["available_fundamental_classes"] == 12
    assert coverage["covered_fundamental_classes"] == 12
    assert coverage["other_count"] == 0


def test_zero_energy_conditional_legal_distribution_is_uniform() -> None:
    legal = enumerate_solutions(8)
    metrics = conditional_legal_distribution(_dense_energy(8), legal)

    np.testing.assert_allclose(metrics["probabilities"], np.full(92, 1 / 92))
    np.testing.assert_allclose(metrics["tv_from_uniform"], 0.0, atol=1e-15)
    np.testing.assert_allclose(metrics["js_from_uniform_nats"], 0.0, atol=1e-15)
    np.testing.assert_allclose(metrics["kl_uniform_to_model_nats"], 0.0, atol=1e-15)
    np.testing.assert_allclose(metrics["kl_model_to_uniform_nats"], 0.0, atol=1e-15)
    np.testing.assert_allclose(metrics["entropy_nats"], math.log(92), atol=1e-14)
    np.testing.assert_allclose(metrics["inverse_simpson"], 92.0, atol=1e-12)


def test_92_plus_other_histogram_preserves_legal_order() -> None:
    legal = enumerate_solutions(8)
    invalid = np.zeros(64, dtype=np.int8)
    winners = np.stack([legal[0], legal[0], legal[-1], invalid])

    histogram = histogram_legal_plus_other(legal, winners)

    assert histogram["legal_mode_count"] == 92
    assert histogram["other_index"] == 92
    assert len(histogram["counts"]) == 93
    assert histogram["counts"][0] == 2
    assert histogram["counts"][91] == 1
    assert histogram["counts"][92] == 1
    assert histogram["other_probability"] == 0.25
    assert sum(histogram["counts"]) == 4
    np.testing.assert_allclose(sum(histogram["probabilities"]), 1.0)


def test_combined_evaluation_is_json_like_and_deterministic() -> None:
    legal = enumerate_solutions(8)
    winners = np.stack([legal[0], legal[1], np.zeros(64, dtype=np.int8)])
    energy = _dense_energy(8)

    first = evaluate_nqueens(energy, legal, winners)
    second = evaluate_nqueens(energy, legal, winners)

    assert first == second
    assert first["schema"] == "nqueens-offline-evaluation-v1"
    assert first["n"] == 8
    assert first["winner_count"] == 3
    assert first["energy_conflict_spearman"]["defined"] is False
    assert first["mode_coverage"]["covered_labelled_modes"] == 2
    assert first["histogram_92_plus_other"]["other_count"] == 1
