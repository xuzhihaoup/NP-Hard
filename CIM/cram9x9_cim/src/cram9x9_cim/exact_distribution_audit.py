"""Exact Gibbs-distribution audit for factorized multi-reference matrices.

The zero-model pilots have no cross-cell logical couplings.  Conditional on
the small reference-spin subsystem, the categorical cells are independent.
This module uses that structure to compute partition functions, validity
probabilities, categorical marginals, KL divergence, and Hellinger distance
without sampling and without enumerating the full ``2**737`` state space.

All matrices follow the Kaiwu convention ``E(x) = -x.T @ M @ x``.  A matrix
passed to this module is a *natural* matrix: a physical matrix divided by its
temperature.  Consequently, comparing ``M_float / T`` with
``M_integer / (scale*T)`` isolates rounding, while comparing ``M_float / T``
with ``M_integer / T`` also includes the otherwise hidden temperature change
introduced by the global integer scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .exact_ground_audit import spin_configurations


@dataclass(frozen=True)
class ExactGibbsSummary:
    """Exact observables of one factorized Gibbs distribution."""

    log_partition: float
    mean_energy: float
    strict_valid_probability: float
    reference_aligned_probability: float
    strict_valid_given_reference_aligned: float
    expected_valid_cell_fraction_given_reference_aligned: float
    categorical_marginals_given_strict_valid: np.ndarray

    def to_dict(self) -> dict[str, float | list[list[float]]]:
        result = asdict(self)
        result["categorical_marginals_given_strict_valid"] = (
            self.categorical_marginals_given_strict_valid.tolist()
        )
        return result


@dataclass(frozen=True)
class ExactDistributionDistance:
    """Exact distances between two Gibbs distributions on the same states."""

    forward_kl: float
    reverse_kl: float
    jeffreys_divergence: float
    bhattacharyya_coefficient: float
    squared_hellinger_distance: float
    mean_categorical_total_variation_given_strict_valid: float
    maximum_categorical_probability_error_given_strict_valid: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _logsumexp(values: np.ndarray, axis: int | tuple[int, ...] | None = None):
    maximum = np.max(values, axis=axis, keepdims=True)
    shifted = np.exp(values - maximum)
    result = maximum + np.log(np.sum(shifted, axis=axis, keepdims=True))
    if axis is None:
        return float(result.reshape(()))
    return np.squeeze(result, axis=axis)


def _probability_from_log_ratio(log_numerator: float, log_denominator: float) -> float:
    log_probability = min(0.0, float(log_numerator - log_denominator))
    if log_probability < np.log(np.finfo(np.float64).tiny):
        return 0.0
    return float(np.exp(log_probability))


class FactorizedGibbsDistribution:
    """Prepared exact distribution for a cell-factorized natural matrix."""

    def __init__(
        self,
        natural_matrix: np.ndarray,
        *,
        n_variables: int,
        n_values: int,
        reference_spins: int,
    ) -> None:
        values = np.asarray(natural_matrix, dtype=np.float64)
        variables = int(n_variables)
        width = int(n_values)
        references = int(reference_spins)
        logical = variables * width
        expected = logical + references
        if variables < 1 or width < 2 or not 2 <= references <= 20:
            raise ValueError("invalid variable/value/reference dimensions")
        if values.shape != (expected, expected):
            raise ValueError(f"matrix must have shape ({expected},{expected})")
        if not np.isfinite(values).all() or not np.array_equal(values, values.T):
            raise ValueError("matrix must be finite and exactly symmetric")
        if np.any(np.diag(values) != 0.0):
            raise ValueError("matrix diagonal must be zero")

        logical_matrix = values[:logical, :logical]
        variable_ids = np.arange(logical) // width
        cross_cell = variable_ids[:, None] != variable_ids[None, :]
        if np.any(logical_matrix[cross_cell] != 0.0):
            raise ValueError(
                "exact factorized distribution requires zero cross-cell couplings"
            )

        self.n_variables = variables
        self.n_values = width
        self.reference_spins = references
        self.natural_matrix = values
        self.logical_states = spin_configurations(width).astype(np.float64)
        self.reference_states = spin_configurations(references).astype(np.float64)

        within = logical_matrix.reshape(variables, width, variables, width)[
            np.arange(variables), :, np.arange(variables), :
        ]
        to_reference = values[:logical, logical:].reshape(
            variables, width, references
        )
        reference_matrix = values[logical:, logical:]

        base_scores = np.einsum(
            "sd,vde,se->vs", self.logical_states, within, self.logical_states
        )
        reference_fields = np.einsum(
            "vdr,qr->qvd", to_reference, self.reference_states
        )
        self.local_scores = base_scores[None, :, :] + 2.0 * np.einsum(
            "sd,qvd->qvs", self.logical_states, reference_fields
        )
        self.reference_scores = np.einsum(
            "qr,rs,qs->q", self.reference_states, reference_matrix, self.reference_states
        )
        self.local_log_partitions = _logsumexp(self.local_scores, axis=2)
        self.reference_log_weights = self.reference_scores + np.sum(
            self.local_log_partitions, axis=1
        )
        self.log_partition = float(_logsumexp(self.reference_log_weights))
        self.reference_probabilities = np.exp(
            self.reference_log_weights - self.log_partition
        )

    def _aligned_reference_indices(self) -> np.ndarray:
        return np.flatnonzero(
            np.all(
                self.reference_states == self.reference_states[:, :1], axis=1
            )
        )

    def expected_score_of(self, target: "FactorizedGibbsDistribution") -> float:
        """Return ``E_self[x.T @ target_matrix @ x]`` exactly."""

        if (
            self.n_variables,
            self.n_values,
            self.reference_spins,
        ) != (
            target.n_variables,
            target.n_values,
            target.reference_spins,
        ):
            raise ValueError("source and target dimensions must match")
        expected_local = np.empty(
            (len(self.reference_states), self.n_variables), dtype=np.float64
        )
        for reference_index in range(len(self.reference_states)):
            source = self.local_scores[reference_index]
            probabilities = np.exp(
                source - self.local_log_partitions[reference_index, :, None]
            )
            expected_local[reference_index] = np.sum(
                probabilities * target.local_scores[reference_index], axis=1
            )
        conditional = target.reference_scores + np.sum(expected_local, axis=1)
        return float(np.dot(self.reference_probabilities, conditional))

    def summary(self) -> ExactGibbsSummary:
        aligned_indices = self._aligned_reference_indices()
        aligned_log_partition = float(
            _logsumexp(self.reference_log_weights[aligned_indices])
        )

        strict_reference_log_weights = []
        valid_local_log_partitions = []
        valid_state_indices = []
        for reference_index in aligned_indices:
            gauge = self.reference_states[reference_index, 0]
            decoded = self.logical_states * gauge
            masks = np.sum(decoded == 1.0, axis=1) == 1
            indices = np.flatnonzero(masks)
            local_log_z = _logsumexp(
                self.local_scores[reference_index, :, indices], axis=0
            )
            # Advanced indexing above yields (valid_state, variable), so the
            # reduction axis is zero and the result has one value per cell.
            strict_reference_log_weights.append(
                self.reference_scores[reference_index] + float(np.sum(local_log_z))
            )
            valid_local_log_partitions.append(np.asarray(local_log_z))
            valid_state_indices.append(indices)

        strict_reference_log_weights_array = np.asarray(
            strict_reference_log_weights, dtype=np.float64
        )
        strict_log_partition = float(
            _logsumexp(strict_reference_log_weights_array)
        )
        strict_probability = _probability_from_log_ratio(
            strict_log_partition, self.log_partition
        )
        aligned_probability = _probability_from_log_ratio(
            aligned_log_partition, self.log_partition
        )
        strict_given_aligned = _probability_from_log_ratio(
            strict_log_partition, aligned_log_partition
        )

        aligned_posterior = np.exp(
            self.reference_log_weights[aligned_indices] - aligned_log_partition
        )
        valid_cell_fraction = 0.0
        for aligned_weight, reference_index, local_valid_z in zip(
            aligned_posterior,
            aligned_indices,
            valid_local_log_partitions,
            strict=True,
        ):
            valid_probabilities = np.exp(
                local_valid_z - self.local_log_partitions[reference_index]
            )
            valid_cell_fraction += float(
                aligned_weight * np.mean(valid_probabilities)
            )

        strict_reference_posterior = np.exp(
            strict_reference_log_weights_array - strict_log_partition
        )
        categorical = np.zeros(
            (self.n_variables, self.n_values), dtype=np.float64
        )
        for reference_weight, reference_index, local_valid_z, indices in zip(
            strict_reference_posterior,
            aligned_indices,
            valid_local_log_partitions,
            valid_state_indices,
            strict=True,
        ):
            gauge = self.reference_states[reference_index, 0]
            decoded = self.logical_states[indices] * gauge
            digits = np.argmax(decoded, axis=1)
            local_scores = self.local_scores[reference_index][:, indices]
            probabilities = np.exp(local_scores - local_valid_z[:, None])
            categorical[:, digits] += reference_weight * probabilities

        expected_self_score = self.expected_score_of(self)
        return ExactGibbsSummary(
            log_partition=self.log_partition,
            mean_energy=-expected_self_score,
            strict_valid_probability=strict_probability,
            reference_aligned_probability=aligned_probability,
            strict_valid_given_reference_aligned=strict_given_aligned,
            expected_valid_cell_fraction_given_reference_aligned=(
                valid_cell_fraction
            ),
            categorical_marginals_given_strict_valid=categorical,
        )


def compare_factorized_gibbs_distributions(
    source: FactorizedGibbsDistribution,
    target: FactorizedGibbsDistribution,
) -> ExactDistributionDistance:
    """Compute exact KL/Hellinger and conditional categorical distances."""

    source_self = source.expected_score_of(source)
    source_target = source.expected_score_of(target)
    target_self = target.expected_score_of(target)
    target_source = target.expected_score_of(source)
    forward_kl = (
        source_self
        - source_target
        - source.log_partition
        + target.log_partition
    )
    reverse_kl = (
        target_self
        - target_source
        - target.log_partition
        + source.log_partition
    )
    # KL is nonnegative; tiny negative values can appear after subtracting
    # large partition-function terms.
    forward_kl = max(0.0, float(forward_kl))
    reverse_kl = max(0.0, float(reverse_kl))

    midpoint = FactorizedGibbsDistribution(
        0.5 * (source.natural_matrix + target.natural_matrix),
        n_variables=source.n_variables,
        n_values=source.n_values,
        reference_spins=source.reference_spins,
    )
    log_bhattacharyya = (
        midpoint.log_partition
        - 0.5 * (source.log_partition + target.log_partition)
    )
    coefficient = float(np.exp(min(0.0, log_bhattacharyya)))

    source_categorical = source.summary().categorical_marginals_given_strict_valid
    target_categorical = target.summary().categorical_marginals_given_strict_valid
    categorical_error = np.abs(source_categorical - target_categorical)
    categorical_tv = 0.5 * np.sum(categorical_error, axis=1)
    return ExactDistributionDistance(
        forward_kl=forward_kl,
        reverse_kl=reverse_kl,
        jeffreys_divergence=forward_kl + reverse_kl,
        bhattacharyya_coefficient=coefficient,
        squared_hellinger_distance=max(0.0, 1.0 - coefficient),
        mean_categorical_total_variation_given_strict_valid=float(
            np.mean(categorical_tv)
        ),
        maximum_categorical_probability_error_given_strict_valid=float(
            np.max(categorical_error, initial=0.0)
        ),
    )


__all__ = [
    "ExactDistributionDistance",
    "ExactGibbsSummary",
    "FactorizedGibbsDistribution",
    "compare_factorized_gibbs_distributions",
]
