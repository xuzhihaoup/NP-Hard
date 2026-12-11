from __future__ import annotations

import numpy as np

from nqueens_cim.calibration import (
    compile_quantized_perturbations,
    distribution_metrics,
    exact_factor_perturb_and_map,
    exact_quantized_map,
)
from nqueens_cim.energy import BinaryEnergy


def _two_bit_energy() -> BinaryEnergy:
    return BinaryEnergy(
        unary=np.asarray([1.0, 2.0]),
        pair_costs=np.asarray([0.5]),
        pairs=np.asarray([[0, 1]], dtype=np.int64),
    )


def test_distribution_metrics_on_exact_empirical_distribution() -> None:
    target = np.asarray([0.5, 0.25, 0.25, 0.0])
    winners = np.asarray([0, 0, 1, 2])
    metrics = distribution_metrics(target, winners)
    assert metrics["total_variation"] == 0.0
    assert metrics["jensen_shannon"] == 0.0
    assert metrics["unique_states"] == 3


def test_exact_factor_map_finds_unique_unperturbed_minimum() -> None:
    result = exact_factor_perturb_and_map(
        _two_bit_energy(),
        perturbations=5,
        unary_scale=0.0,
        pairwise_scale=0.0,
        temperature=1.0,
        seed=3,
        device="cpu",
        batch_size=2,
        verification_topk=4,
    )
    np.testing.assert_array_equal(result.winner_indices, np.zeros(5, dtype=np.int64))


def test_quantized_global_map_preserves_reference_alignment_and_minimum() -> None:
    _, matrices, scale, summary = compile_quantized_perturbations(
        _two_bit_energy(),
        perturbations=3,
        unary_scale=0.0,
        pairwise_scale=0.0,
        temperature=1.0,
        reference_spins=4,
        synchronization_penalty=1.984375,
        scale_ceiling=128.0,
        seed=4,
    )
    result = exact_quantized_map(
        matrices,
        logical_spins=2,
        reference_spins=4,
        common_scale=scale,
        quantization_summary=summary,
        device="cpu",
        batch_size=2,
    )
    np.testing.assert_array_equal(result.winner_indices, np.zeros(3, dtype=np.int64))
    assert bool(result.reference_aligned.all())
    assert result.exact_zero_to_nonzero == 0

