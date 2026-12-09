import itertools

import numpy as np

from cram9x9_cim.exact_distribution_audit import (
    FactorizedGibbsDistribution,
    compare_factorized_gibbs_distributions,
)


def _matrix(delta: int = 0) -> np.ndarray:
    variables, values, refs = 2, 3, 2
    logical = variables * values
    matrix = np.zeros((logical + refs, logical + refs), dtype=np.float64)
    matrix[0, 1] = matrix[1, 0] = -0.7
    matrix[1, 2] = matrix[2, 1] = -0.4
    matrix[3, 4] = matrix[4, 3] = -0.6
    matrix[4, 5] = matrix[5, 4] = -0.5
    fields = np.asarray(
        [[0.2, -0.1], [-0.3, 0.1], [0.1, 0.0],
         [0.0, 0.2], [-0.2, -0.1], [0.3, 0.1]],
        dtype=np.float64,
    )
    fields[0, 0] += 0.03 * delta
    matrix[:logical, logical:] = fields
    matrix[logical:, :logical] = fields.T
    matrix[-2, -1] = matrix[-1, -2] = 0.8
    return matrix


def _brute_force(matrix: np.ndarray):
    variables, values, refs = 2, 3, 2
    logical = variables * values
    states = np.asarray(
        list(itertools.product((-1.0, 1.0), repeat=logical + refs))
    )
    scores = np.einsum("bi,ij,bj->b", states, matrix, states)
    maximum = scores.max()
    probabilities = np.exp(scores - maximum)
    probabilities /= probabilities.sum()
    references = states[:, -refs:]
    aligned = np.all(references == references[:, :1], axis=1)
    strict = np.zeros(len(states), dtype=bool)
    categorical = np.zeros((variables, values), dtype=np.float64)
    for row in np.flatnonzero(aligned):
        decoded = (
            states[row, :logical] * references[row, 0]
        ).reshape(variables, values)
        if np.all(np.sum(decoded == 1.0, axis=1) == 1):
            strict[row] = True
            for variable in range(variables):
                categorical[variable, np.argmax(decoded[variable])] += probabilities[row]
    categorical /= probabilities[strict].sum()
    return states, probabilities, aligned, strict, categorical


def test_exact_summary_matches_full_brute_force() -> None:
    matrix = _matrix()
    exact = FactorizedGibbsDistribution(
        matrix, n_variables=2, n_values=3, reference_spins=2
    ).summary()
    _, probabilities, aligned, strict, categorical = _brute_force(matrix)
    assert np.isclose(exact.strict_valid_probability, probabilities[strict].sum())
    assert np.isclose(exact.reference_aligned_probability, probabilities[aligned].sum())
    assert np.isclose(
        exact.strict_valid_given_reference_aligned,
        probabilities[strict].sum() / probabilities[aligned].sum(),
    )
    assert np.allclose(
        exact.categorical_marginals_given_strict_valid, categorical
    )


def test_exact_distances_match_full_brute_force() -> None:
    first_matrix = _matrix(0)
    second_matrix = _matrix(1)
    first = FactorizedGibbsDistribution(
        first_matrix, n_variables=2, n_values=3, reference_spins=2
    )
    second = FactorizedGibbsDistribution(
        second_matrix, n_variables=2, n_values=3, reference_spins=2
    )
    exact = compare_factorized_gibbs_distributions(first, second)
    _, p, _, _, _ = _brute_force(first_matrix)
    _, q, _, _, _ = _brute_force(second_matrix)
    forward = np.sum(p * np.log(p / q))
    reverse = np.sum(q * np.log(q / p))
    bhattacharyya = np.sum(np.sqrt(p * q))
    assert np.isclose(exact.forward_kl, forward)
    assert np.isclose(exact.reverse_kl, reverse)
    assert np.isclose(exact.bhattacharyya_coefficient, bhattacharyya)
    assert np.isclose(exact.squared_hellinger_distance, 1.0 - bhattacharyya)


def test_common_scale_requires_temperature_rescaling() -> None:
    matrix = _matrix()
    scale = 17.0
    base = FactorizedGibbsDistribution(
        matrix, n_variables=2, n_values=3, reference_spins=2
    )
    rescaled = FactorizedGibbsDistribution(
        matrix * scale / scale,
        n_variables=2,
        n_values=3,
        reference_spins=2,
    )
    wrong_temperature = FactorizedGibbsDistribution(
        matrix * scale,
        n_variables=2,
        n_values=3,
        reference_spins=2,
    )
    matched = compare_factorized_gibbs_distributions(base, rescaled)
    mismatched = compare_factorized_gibbs_distributions(base, wrong_temperature)
    assert matched.forward_kl < 1e-12
    assert matched.squared_hellinger_distance < 1e-12
    assert mismatched.forward_kl > 0.1

