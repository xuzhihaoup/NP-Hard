import itertools

import numpy as np
import pytest

from cram4x4_cim.encoding import categorical_to_qubo, qubo_to_ising
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    quantize_zero_preserving,
)
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.exact_ground_audit import (
    audit_factorized_multi_reference_matrix,
    spin_configurations,
)


def _brute_force(matrix: np.ndarray, variables: int, values: int, refs: int):
    valid_energies = []
    invalid_energies = []
    logical = variables * values
    for state in itertools.product((-1, 1), repeat=logical + refs):
        state = np.asarray(state, dtype=np.int64)
        energy = int(-(state @ matrix @ state))
        references = state[-refs:]
        aligned = bool(np.all(references == references[0]))
        onehot = False
        if aligned:
            decoded = (state[:logical] * references[0]).reshape(variables, values)
            onehot = bool(np.all(np.sum(decoded == 1, axis=1) == 1))
        (valid_energies if aligned and onehot else invalid_energies).append(energy)
    valid = min(valid_energies)
    invalid = min(invalid_energies)
    return min(valid, invalid), valid, invalid


def test_factorized_exact_audit_matches_full_brute_force() -> None:
    variables, values, refs = 2, 3, 2
    logical = variables * values
    matrix = np.zeros((logical + refs, logical + refs), dtype=np.int16)
    matrix[0, 1] = matrix[1, 0] = -3
    matrix[1, 2] = matrix[2, 1] = -2
    matrix[3, 4] = matrix[4, 3] = -4
    matrix[4, 5] = matrix[5, 4] = -1
    fields = np.asarray([[2, -1], [-3, 1], [1, 0], [0, 2], [-2, -1], [3, 1]])
    matrix[:logical, logical:] = fields
    matrix[logical:, :logical] = fields.T
    matrix[-2, -1] = matrix[-1, -2] = 5

    audited = audit_factorized_multi_reference_matrix(
        matrix,
        n_variables=variables,
        n_values=values,
        reference_spins=refs,
    )
    global_minimum, valid_minimum, invalid_minimum = _brute_force(
        matrix, variables, values, refs
    )
    assert audited.global_minimum_energy == global_minimum
    assert audited.strict_valid_minimum_energy == valid_minimum
    assert audited.strict_invalid_minimum_energy == invalid_minimum
    assert audited.invalid_minus_valid_gap == invalid_minimum - valid_minimum
    assert audited.some_global_ground_is_strict_valid == (
        valid_minimum <= invalid_minimum
    )
    assert audited.all_global_grounds_are_strict_valid == (
        valid_minimum < invalid_minimum
    )


def test_factorized_exact_audit_refuses_cross_cell_edge() -> None:
    matrix = np.zeros((8, 8), dtype=np.int16)
    matrix[0, 3] = matrix[3, 0] = 1
    with pytest.raises(ValueError, match="cross-cell"):
        audit_factorized_multi_reference_matrix(
            matrix, n_variables=2, n_values=3, reference_spins=2
        )


def test_spin_configurations_are_complete_and_binary() -> None:
    states = spin_configurations(4)
    assert states.shape == (16, 4)
    assert set(np.unique(states)) == {-1, 1}
    assert len(np.unique(states, axis=0)) == 16


def test_p12_g6_zero_model_submitted_matrix_has_only_valid_grounds() -> None:
    categorical = CRAM9x9().to_categorical().canonicalized()
    expected_hash = (
        "c9c7f1efe84544500e6948ab4322c41efc4ece81c1d9bcf39ce99ba25b1fc009"
    )
    compiled = {}
    for penalty in (8.0, 10.0, 12.0, 16.0):
        source = qubo_to_ising(categorical_to_qubo(categorical, penalty))
        encoding = compile_multi_reference_encoding(
            source,
            reference_spins=8,
            synchronization_penalty=penalty / 2.0,
        )
        integer = quantize_zero_preserving(encoding.matrix)
        assert integer.sha256 == expected_hash
        assert np.array_equal(np.unique(integer.integer), [-127, -111, 0, 127])
        compiled[penalty] = (encoding, integer)

    encoded, quantized = compiled[12.0]

    floating = audit_factorized_multi_reference_matrix(
        encoded.matrix, n_variables=81, n_values=9, reference_spins=8
    )
    integer = audit_factorized_multi_reference_matrix(
        quantized.integer, n_variables=81, n_values=9, reference_spins=8
    )
    assert floating.all_global_grounds_are_strict_valid
    assert integer.all_global_grounds_are_strict_valid
    assert floating.invalid_minus_valid_gap == pytest.approx(12.0)
    assert integer.invalid_minus_valid_gap == 504
