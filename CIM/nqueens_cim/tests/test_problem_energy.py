from __future__ import annotations

import numpy as np
import pytest
import torch

from nqueens_cim.energy import BinaryBM, BinaryEnergy, sufficient_statistics
from nqueens_cim.exact import (
    enumerate_binary_states,
    exact_boltzmann_distribution,
    exact_nll_gradient,
)
from nqueens_cim.problem import (
    attack_pair_mask,
    conflict_counts,
    enumerate_solutions,
    is_valid_board,
)


@pytest.mark.parametrize(
    ("n", "expected"),
    [(4, 2), (5, 10), (6, 4), (7, 40), (8, 92)],
)
def test_standard_solution_counts(n: int, expected: int) -> None:
    solutions = enumerate_solutions(n)
    assert solutions.shape == (expected, n * n)
    assert solutions.dtype == np.int8
    assert all(is_valid_board(board, n) for board in solutions)
    assert len(np.unique(solutions, axis=0)) == expected


def test_conflict_diagnostics_and_attack_mask() -> None:
    valid = enumerate_solutions(8)[0]
    assert conflict_counts(valid, 8) == {
        "queen_count": 8,
        "queen_count_error": 0,
        "row_attack_pairs": 0,
        "column_attack_pairs": 0,
        "diagonal_attack_pairs": 0,
        "total_attack_pairs": 0,
    }
    invalid = np.zeros(64, dtype=np.int8)
    invalid[:3] = 1
    counts = conflict_counts(invalid, 8)
    assert counts["queen_count"] == 3
    assert counts["queen_count_error"] == 5
    assert counts["row_attack_pairs"] == 3
    assert counts["total_attack_pairs"] >= 3
    assert not is_valid_board(invalid, 8)

    attack = attack_pair_mask(8)
    assert attack.shape == (64, 64)
    assert np.array_equal(attack, attack.T)
    assert not np.diag(attack).any()
    assert int(np.triu(attack, 1).sum()) == 728


def test_binary_energy_qubo_and_torch_model_agree() -> None:
    pairs = np.asarray([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    unary = np.asarray([0.2, -0.3, 0.5])
    pair_costs = np.asarray([1.1, -0.7, 0.4])
    energy = BinaryEnergy(unary, pair_costs, pairs, offset=0.25)
    states = enumerate_binary_states(3)
    direct = np.asarray(energy.evaluate(states))
    np.testing.assert_allclose(
        direct, energy.to_qubo().energy(states), atol=0, rtol=0
    )

    model = BinaryBM(2)
    with torch.no_grad():
        model.B.copy_(
            torch.asarray([0.2, -0.3, 0.5, 0.1], dtype=torch.float64)
        )
        model.K.copy_(
            torch.linspace(-0.4, 0.6, len(model.K), dtype=torch.float64)
        )
    model_states = torch.asarray(enumerate_binary_states(4), dtype=torch.float64)
    np.testing.assert_allclose(
        model.energy(model_states).detach().numpy(),
        model.to_binary_energy().evaluate(model_states.numpy()),
        atol=1e-12,
    )
    assert model.parameter_count == 4 + 6


def test_sufficient_statistics_support_weights() -> None:
    states = np.asarray([[0, 0], [1, 0], [1, 1]], dtype=np.int8)
    pairs = np.asarray([[0, 1]], dtype=np.int64)
    pair, unary = sufficient_statistics(states, pairs)
    np.testing.assert_allclose(pair, [1 / 3])
    np.testing.assert_allclose(unary, [2 / 3, 1 / 3])
    pair, unary = sufficient_statistics(
        states, pairs, np.asarray([1.0, 1.0, 2.0])
    )
    np.testing.assert_allclose(pair, [0.5])
    np.testing.assert_allclose(unary, [0.75, 0.5])


def test_exact_distribution_and_gradient_match_finite_difference() -> None:
    pairs = np.asarray(
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        dtype=np.int64,
    )
    unary = np.asarray([0.2, -0.1, 0.4, -0.25])
    pair_costs = np.asarray([0.3, -0.2, 0.1, 0.5, -0.4, 0.25])
    data = np.asarray([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int8)
    energy = BinaryEnergy(unary, pair_costs, pairs)
    states, probabilities = exact_boltzmann_distribution(
        energy, temperature=0.7
    )
    assert states.shape == (16, 4)
    np.testing.assert_allclose(probabilities.sum(), 1.0, atol=1e-14)
    result = exact_nll_gradient(energy, data, temperature=0.7)

    epsilon = 1e-6
    for index in range(len(unary)):
        plus = unary.copy()
        minus = unary.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical = (
            exact_nll_gradient(
                BinaryEnergy(plus, pair_costs, pairs),
                data,
                temperature=0.7,
            ).nll
            - exact_nll_gradient(
                BinaryEnergy(minus, pair_costs, pairs),
                data,
                temperature=0.7,
            ).nll
        ) / (2 * epsilon)
        assert numerical == pytest.approx(
            result.unary_gradient[index], abs=1e-8
        )
    for index in range(len(pair_costs)):
        plus = pair_costs.copy()
        minus = pair_costs.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical = (
            exact_nll_gradient(
                BinaryEnergy(unary, plus, pairs),
                data,
                temperature=0.7,
            ).nll
            - exact_nll_gradient(
                BinaryEnergy(unary, minus, pairs),
                data,
                temperature=0.7,
            ).nll
        ) / (2 * epsilon)
        assert numerical == pytest.approx(
            result.pair_gradient[index], abs=1e-8
        )


def test_exact_n4_full_space_has_65536_states() -> None:
    states = enumerate_binary_states(16)
    assert states.shape == (65_536, 16)
    assert len(enumerate_solutions(4)) == 2
