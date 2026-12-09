from __future__ import annotations

import numpy as np
import pytest

from cram4x4_cim.energy import CategoricalEnergy
from cram9x9_cim.exact_ground_audit import (
    audit_factorized_multi_reference_matrix,
)
from cram9x9_cim.fixed_integer_penalty_ab import (
    analyze_all_returned_rows,
    build_fixed_integer_penalty_bank,
    make_randomized_interleaved_schedule,
)


def _zero_energy(variables: int = 2, values: int = 3) -> CategoricalEnergy:
    return CategoricalEnergy(
        pair_costs=np.empty((0, values, values), dtype=np.float64),
        unary=np.zeros((variables, values), dtype=np.float64),
        pairs=np.empty((0, 2), dtype=np.int64),
    )


def test_fixed_integer_bank_changes_only_analytic_penalty_component() -> None:
    variants, unary, audit = build_fixed_integer_penalty_bank(
        _zero_energy(),
        target_onehot_integers=(-4, -6, -8),
        common_scale=4.0,
        unary_integer_amplitude=2,
        reference_sync_integer=5,
        reference_spins=2,
        perturbation_seed=91,
    )

    assert set(variants) == {-4, -6, -8}
    assert unary.shape == (6,)
    assert np.max(np.abs(unary)) == 2
    assert audit["status"] == "passed"
    assert audit["non_penalty_integer_component_identical"]
    assert audit["same_integer_unary_perturbation_for_all_conditions"]
    for target, variant in variants.items():
        matrix = variant.integer_matrix
        assert matrix.shape == (8, 8)
        assert np.all(matrix[-2:, -2:][~np.eye(2, dtype=bool)] == 5)
        for variable in range(2):
            block = matrix[variable * 3 : (variable + 1) * 3]
            off_diagonal = block[:, variable * 3 : (variable + 1) * 3][
                ~np.eye(3, dtype=bool)
            ]
            assert np.all(off_diagonal == target)
        exact = audit_factorized_multi_reference_matrix(
            matrix, n_variables=2, n_values=3, reference_spins=2
        )
        assert exact.all_global_grounds_are_strict_valid


def test_randomized_schedule_is_deterministic_balanced_and_interleaved() -> None:
    first = make_randomized_interleaved_schedule(
        (-64, -96, -127), repeats=7, seed=1234
    )
    second = make_randomized_interleaved_schedule(
        (-64, -96, -127), repeats=7, seed=1234
    )
    assert first == second
    assert [job["schedule_index"] for job in first] == list(range(21))
    for target in (-64, -96, -127):
        selected = [job for job in first if job["target_onehot_integer"] == target]
        assert len(selected) == 7
        assert sorted(job["repeat"] for job in selected) == list(range(7))
    # Every temporal block is balanced, while its internal order is randomized.
    for start in range(0, len(first), 3):
        assert {
            job["target_onehot_integer"] for job in first[start : start + 3]
        } == {-64, -96, -127}
    assert [job["target_onehot_integer"] for job in first[:3]] != [
        -64,
        -96,
        -127,
    ]


def test_all_returned_rows_are_counted_without_map_selection() -> None:
    variants, _, _ = build_fixed_integer_penalty_bank(
        _zero_energy(),
        target_onehot_integers=(-8,),
        common_scale=4.0,
        unary_integer_amplitude=0,
        reference_sync_integer=5,
        reference_spins=2,
        perturbation_seed=3,
    )
    logical_valid = np.asarray([1, -1, -1, -1, 1, -1], dtype=np.int8)
    logical_invalid = np.asarray([-1, -1, -1, -1, 1, -1], dtype=np.int8)
    raw = np.stack(
        [
            np.concatenate([logical_valid, [1, 1]]),
            np.concatenate([-logical_valid, [-1, -1]]),
            np.concatenate([logical_invalid, [1, 1]]),
            np.concatenate([logical_valid, [1, -1]]),
        ]
    ).astype(np.int8)

    summary, arrays = analyze_all_returned_rows(
        raw,
        variants[-8].integer_matrix,
        n_variables=2,
        n_values=3,
        reference_spins=2,
    )

    assert summary["candidate_policy"] == "all_returned"
    assert summary["all_returned_rows_counted"]
    assert summary["map_rows_selected"] == 0
    assert summary["returned_rows"] == 4
    assert summary["reference_aligned_rows"] == 3
    assert summary["strict_onehot_valid_rows"] == 2
    assert summary["strict_onehot_valid_rate"] == 0.5
    assert arrays["raw"].shape == (4, 8)
    assert arrays["strict_valid_row_indices"].tolist() == [0, 1]
    assert arrays["strict_valid_states"].shape == (2, 2)


def test_minimal_ab_refuses_nonzero_learned_energy() -> None:
    energy = _zero_energy()
    changed = CategoricalEnergy(
        pair_costs=energy.pair_costs,
        unary=np.ones_like(energy.unary),
        pairs=energy.pairs,
    )
    with pytest.raises(ValueError, match="K=B=offset=0"):
        build_fixed_integer_penalty_bank(changed)
