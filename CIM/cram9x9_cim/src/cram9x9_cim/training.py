"""Moment matching with an empirical real-CIM mixture negative phase.

New experiments may either start from exact-zero parameters or inherit only
``K``/``B`` from a separately finalized parent run.  A warm-start is still a
new experiment: its optimizer, RNG stream, history, task counter, and evidence
directory all start from scratch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from cram4x4_cim.kaiwu_backend import KaiwuBackend

from .energy import CRAM9x9, CategoricalEnergy, rule_diagnostics
from .multi_reference_sampling import MultiReferenceCIMFactorSampler
from .sampling import RealCIMFactorSampler
from .sudoku import N_CELLS, N_VALUES, is_valid_solution, peer_mask


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 20
    perturbations_per_step: int = 4
    hardware_repeats_per_perturbation: int = 1
    candidate_policy: str = "all_returned"
    temperature: float = 1.0
    learning_rate: float = 0.03
    l2: float = 1e-3
    nonpeer_l1: float = 0.0
    nonpeer_l1_mode: str = "elementwise"
    gradient_clip: float = 5.0
    parameter_clip: float = 8.0
    seed: int = 20261203
    digit_permutation_augmentation: bool = True
    minimum_onehot_valid_rate: float = 0.10
    minimum_block_onehot_valid_rate: float = 0.05
    minimum_pair_perturbation_survival_rate: float = 0.10
    minimum_reference_perturbation_survival_rate: float = 0.80
    minimum_reference_alignment_rate: float = 0.90
    minimum_block_reference_alignment_rate: float = 0.0
    minimum_negative_samples: int = 512
    minimum_valid_samples_per_perturbation_cluster: int = 1
    maximum_nonzero_to_zero_rate: float = 1.0
    minimum_cross_variable_logical_edge_survival_rate: float = 0.0
    minimum_cross_variable_logical_edge_survival_rate_warmup: float | None = None
    quantization_warmup_steps: int = 0
    minimum_same_variable_onehot_edge_survival_rate: float = 0.0
    minimum_reference_sync_coupling_survival_rate: float = 0.0
    required_quantization_scale: float | None = None


def _checked_probability(value: Any, label: str) -> float:
    rate = float(value)
    if not np.isfinite(rate) or not 0.0 <= rate <= 1.0:
        raise RuntimeError(f"{label} is not a finite probability")
    return rate


def _validate_quantization_evidence(
    block_records: list[dict[str, Any]],
    config: TrainingConfig,
    *,
    multi_reference: bool,
    step: int | None = None,
) -> None:
    """Gate submitted integer matrices independently of hardware outputs.

    This helper is shared by the offline preflight and the post-hardware
    evidence gate.  Consequently the exact matrices reviewed before submission
    are judged by the same thresholds as the matrices recorded after sampling.
    """

    if len(block_records) != config.perturbations_per_step:
        raise RuntimeError("negative phase block count differs from the training plan")
    if min(
        _checked_probability(
            block["logical_pair_perturbation_survival_rate"],
            "pair perturbation survival rate",
        )
        for block in block_records
    ) < config.minimum_pair_perturbation_survival_rate:
        raise RuntimeError(
            "a perturbation cluster's pair perturbation survival fell below "
            "the quantization gate"
        )
    if min(
        _checked_probability(
            block["reference_field_perturbation_survival_rate"],
            "reference-field perturbation survival rate",
        )
        for block in block_records
    ) < config.minimum_reference_perturbation_survival_rate:
        raise RuntimeError("unary/reference perturbation survival fell below the gate")

    common_scales = []
    for block in block_records:
        scale = float(block["common_step_scale"])
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError("quantization scale is not finite and positive")
        common_scales.append(scale)
        if int(block.get("exact_zero_to_nonzero", -1)) != 0:
            raise RuntimeError("zero-preserving quantization changed an exact zero")
        integer_minimum = int(block["integer_minimum"])
        integer_maximum = int(block["integer_maximum"])
        if integer_minimum < -128 or integer_maximum > 127:
            raise RuntimeError("quantized matrix exceeds signed int8")
        nonzero_to_zero_rate = _checked_probability(
            block["nonzero_to_zero_rate"], "nonzero-to-zero quantization rate"
        )
        if nonzero_to_zero_rate > config.maximum_nonzero_to_zero_rate:
            raise RuntimeError("nonzero-to-zero quantization exceeded the training gate")
    if any(scale != common_scales[0] for scale in common_scales[1:]):
        raise RuntimeError("perturbation blocks do not share one quantization scale")
    if config.required_quantization_scale is not None:
        ceiling = float(config.required_quantization_scale)
        policies = {
            str(block.get("quantization_scale_policy", "unreported"))
            for block in block_records
        }
        if policies == {"fixed-across-training"}:
            if common_scales[0] != ceiling:
                raise RuntimeError(
                    "submitted fixed quantization scale differs from training scale"
                )
        elif policies == {"adaptive-under-fixed-ceiling"}:
            if common_scales[0] > ceiling:
                raise RuntimeError(
                    "submitted quantization scale exceeds the training ceiling"
                )
            for block in block_records:
                safe = float(
                    block.get("maximum_safe_zero_preserving_scale", float("nan"))
                )
                if not np.isfinite(safe) or safe <= 0:
                    raise RuntimeError(
                        "ceiling-adaptive quantization omits its safe scale"
                    )
                if not np.isclose(
                    common_scales[0],
                    min(ceiling, safe),
                    atol=0.0,
                    rtol=0.0,
                ):
                    raise RuntimeError(
                        "effective quantization scale is not the declared safe ceiling"
                    )
        else:
            raise RuntimeError(
                "quantization policy is inconsistent with the configured ceiling"
            )

    def require_minimum_block_rate(key: str, threshold: float, label: str) -> None:
        if threshold <= 0:
            return
        if any(key not in block for block in block_records):
            raise RuntimeError(f"negative phase omits {label}")
        minimum = min(
            _checked_probability(block[key], label) for block in block_records
        )
        if minimum < threshold:
            raise RuntimeError(f"{label} fell below the training gate")

    cross_variable_threshold = (
        config.minimum_cross_variable_logical_edge_survival_rate_warmup
        if step is not None
        and step < config.quantization_warmup_steps
        and config.minimum_cross_variable_logical_edge_survival_rate_warmup
        is not None
        else config.minimum_cross_variable_logical_edge_survival_rate
    )
    require_minimum_block_rate(
        "learned_k_cross_variable_logical_edge_survival_rate",
        cross_variable_threshold,
        "cross-variable learned-edge survival rate",
    )
    require_minimum_block_rate(
        "same_variable_onehot_edge_survival_rate",
        config.minimum_same_variable_onehot_edge_survival_rate,
        "one-hot edge survival rate",
    )
    if multi_reference:
        for block in block_records:
            if int(block.get("same_variable_onehot_float_delta_nonzero", -1)) != 0:
                raise RuntimeError(
                    "pairwise Gumbel changed a floating one-hot constraint edge"
                )
            if int(block.get("same_variable_onehot_integer_delta_nonzero", -1)) != 0:
                raise RuntimeError(
                    "pairwise Gumbel changed an integer one-hot constraint edge"
                )
        require_minimum_block_rate(
            "reference_sync_coupling_survival_rate",
            config.minimum_reference_sync_coupling_survival_rate,
            "reference synchronization coupling survival rate",
        )
        for block in block_records:
            if int(block.get("reference_sync_float_delta_nonzero", -1)) != 0:
                raise RuntimeError("Gumbel perturbation changed a reference-sync edge")
            if int(block.get("reference_sync_integer_delta_nonzero", -1)) != 0:
                raise RuntimeError("quantization changed a repeated reference-sync edge")


def _validate_training_evidence(
    evidence: dict[str, Any], config: TrainingConfig, *, step: int | None = None
) -> tuple[list[dict[str, Any]], float | None]:
    """Enforce the evidence gates before any parameter update.

    Single-reference sampling has no independently synchronizable reference
    bank, so the alignment gate is intentionally applied only to the
    multi-reference encoding.  Its whole-step rate is measured over every raw
    hardware row, before one-hot rejection.
    """

    if evidence.get("evidence") != "real-cim" or evidence.get(
        "hardware_generated"
    ) is not True:
        raise RuntimeError("negative phase lacks real-CIM evidence")
    candidate_policy = str(evidence.get("candidate_policy", ""))
    if candidate_policy != config.candidate_policy:
        raise RuntimeError("negative-phase candidate policy differs from the training plan")
    if candidate_policy == "all_returned":
        if evidence.get("all_returned_samples_used") is not True:
            raise RuntimeError("negative phase discarded returned valid rows")
    elif candidate_policy == "blockwise_map":
        if evidence.get("all_returned_samples_used") is not False:
            raise RuntimeError("blockwise-MAP evidence has inconsistent row-retention semantics")
        if config.hardware_repeats_per_perturbation != 1:
            raise RuntimeError(
                "blockwise-MAP training requires one hardware submission per perturbation"
            )
    else:
        raise RuntimeError("negative phase has an unknown candidate policy")
    reference_spins = evidence.get("reference_spins_per_block")
    sampler_name = str(evidence.get("sampler", ""))
    is_multi_reference = "multi-reference" in sampler_name or (
        reference_spins is not None and int(reference_spins) >= 2
    )
    if int(evidence.get("post_cim_gibbs_sweeps", -1)) != 0:
        raise RuntimeError("post-CIM Gibbs correction is forbidden")
    if int(evidence.get("post_cim_local_moves", -1)) != 0:
        raise RuntimeError("post-CIM local search is forbidden")
    if evidence.get("sudoku_oracle_filtering") is not False:
        raise RuntimeError("Sudoku-oracle filtering is forbidden in the negative phase")

    task_block_records = [
        block
        for task in evidence.get("task_records", [])
        for block in task.get("blocks", [])
    ]
    if not task_block_records:
        raise RuntimeError("negative phase contains no auditable perturbation blocks")
    if int(evidence.get("perturbations", -1)) != config.perturbations_per_step:
        raise RuntimeError("negative phase perturbation count differs from the training plan")
    repeats = int(evidence.get("hardware_repeats_per_perturbation", 1))
    if repeats != config.hardware_repeats_per_perturbation:
        raise RuntimeError("hardware repeat count differs from the training plan")
    if len(task_block_records) != config.perturbations_per_step * repeats:
        raise RuntimeError("negative phase task-block count differs from the training plan")

    cluster_records = evidence.get("perturbation_clusters")
    if not isinstance(cluster_records, list) or len(cluster_records) != (
        config.perturbations_per_step
    ):
        raise RuntimeError("negative phase omits one record per perturbation cluster")
    cluster_records = [dict(record) for record in cluster_records]
    cluster_ids = [int(record.get("perturbation_id", -1)) for record in cluster_records]
    if sorted(cluster_ids) != list(range(config.perturbations_per_step)):
        raise RuntimeError("perturbation cluster IDs are incomplete or duplicated")
    cluster_by_id = {
        int(record["perturbation_id"]): record for record in cluster_records
    }
    for cluster in cluster_records:
        if int(cluster.get("hardware_repeats_planned", -1)) != repeats or int(
            cluster.get("hardware_repeats_completed", -1)
        ) != repeats:
            raise RuntimeError("a perturbation cluster did not complete all repeats")
        if cluster.get("repeat_matrix_hash_consistent") is not True:
            raise RuntimeError("a perturbation matrix hash changed across repeats")

    # Every pre-registered repeat must be present exactly once for every
    # perturbation, irrespective of the quality of that individual repeat.
    observed_pairs = [
        (int(block.get("perturbation_id", -1)), int(block.get("repeat_id", -1)))
        for block in task_block_records
    ]
    expected_pairs = [
        (perturbation_id, repeat_id)
        for repeat_id in range(repeats)
        for perturbation_id in range(config.perturbations_per_step)
    ]
    if sorted(observed_pairs) != sorted(expected_pairs):
        raise RuntimeError("pre-registered perturbation/repeat schedule is incomplete")
    for block in task_block_records:
        cluster = cluster_by_id[int(block["perturbation_id"])]
        if block.get("integer_matrix_sha256") != cluster.get(
            "integer_matrix_sha256"
        ):
            raise RuntimeError("a perturbation matrix changed across hardware repeats")
        if candidate_policy == "blockwise_map":
            retained = int(block.get("retained_states", -1))
            if retained not in (0, 1):
                raise RuntimeError("blockwise-MAP retained more than one state")
            selected_index = int(block.get("selected_row_index", -1))
            if not 0 <= selected_index < int(block.get("returned_rows", -1)):
                raise RuntimeError("blockwise-MAP selected row index is invalid")
            if float(block.get("selected_integer_energy", float("nan"))) != float(
                block.get("integer_energy_minimum", float("nan"))
            ):
                raise RuntimeError("blockwise-MAP did not select the returned energy minimum")
            selected_valid = block.get("selected_onehot_valid") is True
            if is_multi_reference:
                selected_valid = (
                    block.get("selected_reference_aligned") is True
                    and selected_valid
                )
            if selected_valid != (retained == 1):
                raise RuntimeError("blockwise-MAP validity and retained-state count disagree")
    schedule = evidence.get("pre_registered_randomized_complete_block_schedule")
    if not isinstance(schedule, list) or len(schedule) != repeats:
        raise RuntimeError("negative phase omits the pre-registered repeat schedule")
    for repeat_id, round_record in enumerate(schedule):
        if int(round_record.get("repeat_id", -1)) != repeat_id or sorted(
            int(value) for value in round_record.get("perturbation_order", [])
        ) != list(range(config.perturbations_per_step)):
            raise RuntimeError("a repeat round is not a complete perturbation block")
    requires_pre_registered_tasks = "multi-reference" in str(
        evidence.get("sampler", "")
    ) or int(evidence.get("reference_spins_per_block", 1)) >= 2
    if requires_pre_registered_tasks:
        planned_tasks = evidence.get("pre_registered_planned_tasks")
        if not isinstance(planned_tasks, list) or len(planned_tasks) != len(
            evidence.get("task_records", [])
        ):
            raise RuntimeError("negative phase omits its pre-registered task plan")
        planned_by_name = {
            str(record.get("task_name")): record for record in planned_tasks
        }
        if len(planned_by_name) != len(planned_tasks):
            raise RuntimeError("pre-registered task names are not unique")
        for task in evidence.get("task_records", []):
            name = str(task.get("task_name"))
            planned = planned_by_name.get(name)
            if planned is None or planned.get("packed_matrix_sha256") != task.get(
                "packed_matrix_sha256"
            ):
                raise RuntimeError("executed task differs from the pre-registered plan")

    if (
        _checked_probability(evidence["onehot_valid_rate"], "whole-step one-hot valid rate")
        < config.minimum_onehot_valid_rate
    ):
        raise RuntimeError("whole-step one-hot valid rate fell below the training gate")
    if (
        min(
            _checked_probability(
                block["onehot_valid_rate"], "perturbation-cluster one-hot valid rate"
            )
            for block in cluster_records
        )
        < config.minimum_block_onehot_valid_rate
    ):
        raise RuntimeError(
            "a perturbation cluster fell below the one-hot validity gate"
        )
    if min(int(block["retained_states"]) for block in cluster_records) < (
        config.minimum_valid_samples_per_perturbation_cluster
    ):
        raise RuntimeError(
            "a perturbation cluster has too few valid retained samples"
        )
    _validate_quantization_evidence(
        cluster_records, config, multi_reference=is_multi_reference, step=step
    )
    reference_alignment_rate: float | None = None
    if is_multi_reference:
        if reference_spins is None or int(reference_spins) < 2:
            raise RuntimeError("multi-reference evidence omits its reference-spin count")
        if "reference_alignment_rate" not in evidence:
            raise RuntimeError("multi-reference evidence omits reference alignment")
        reference_alignment_rate = _checked_probability(
            evidence["reference_alignment_rate"], "multi-reference alignment rate"
        )
        if reference_alignment_rate < config.minimum_reference_alignment_rate:
            raise RuntimeError(
                "whole-step reference alignment rate fell below the training gate"
            )
        if any("reference_alignment_rate" not in block for block in cluster_records):
            raise RuntimeError(
                "multi-reference block evidence omits reference alignment"
            )
        block_reference_alignment_rates = [
            _checked_probability(
                block["reference_alignment_rate"],
                "block reference alignment rate",
            )
            for block in cluster_records
        ]
        if (
            min(block_reference_alignment_rates)
            < config.minimum_block_reference_alignment_rate
        ):
            raise RuntimeError(
                "a perturbation cluster fell below the reference alignment gate"
            )
        candidates = int(evidence["candidate_rows"])
        aligned = int(evidence["reference_aligned_rows"])
        misaligned = int(evidence["reference_misaligned_rows"])
        valid = int(evidence["onehot_valid_rows"])
        invalid = int(evidence["onehot_invalid_rows"])
        if candidates != aligned + misaligned or aligned != valid + invalid:
            raise RuntimeError("multi-reference evidence counts do not conserve rows")
    else:
        candidates = int(evidence["candidate_rows"])
        valid = int(evidence["onehot_valid_rows"])
        invalid = int(evidence["onehot_invalid_rows"])
        if candidates != valid + invalid:
            raise RuntimeError("single-reference evidence counts do not conserve rows")
    retained = int(evidence["retained_states"])
    if candidate_policy == "all_returned":
        if retained != valid:
            raise RuntimeError("retained-state count differs from valid hardware rows")
    elif retained != config.perturbations_per_step:
        raise RuntimeError(
            "blockwise-MAP did not retain exactly one minimum per perturbation"
        )
    block_candidates = sum(int(block["returned_rows"]) for block in task_block_records)
    block_valid = sum(int(block["onehot_valid_rows"]) for block in task_block_records)
    block_invalid = sum(int(block["onehot_invalid_rows"]) for block in task_block_records)
    block_retained = sum(int(block["retained_states"]) for block in task_block_records)
    if (
        block_candidates != candidates
        or block_valid != valid
        or block_invalid != invalid
        or block_retained != retained
    ):
        raise RuntimeError("per-block evidence does not conserve all returned rows")
    cluster_candidates = sum(int(block["returned_rows"]) for block in cluster_records)
    cluster_valid = sum(int(block["onehot_valid_rows"]) for block in cluster_records)
    cluster_retained = sum(int(block["retained_states"]) for block in cluster_records)
    if (
        cluster_candidates != candidates
        or cluster_valid != valid
        or cluster_retained != retained
    ):
        raise RuntimeError("perturbation-cluster evidence does not conserve rows")
    return cluster_records, reference_alignment_rate


def equal_perturbation_sample_weights(
    source_perturbation_ids: np.ndarray, perturbations: int
) -> np.ndarray:
    """Give every perturbation total mass ``1/B`` and preserve row multiplicity.

    Rows within a perturbation cluster are equiprobable empirical observations,
    including exact duplicates and rows from every pre-registered hardware
    repeat.  A cluster with no valid row makes the nested estimator undefined
    and therefore rejects the complete optimizer step.
    """

    source = np.asarray(source_perturbation_ids, dtype=np.int64).reshape(-1)
    if perturbations < 1 or len(source) == 0:
        raise ValueError("source IDs and perturbation count must be nonempty")
    if np.any((source < 0) | (source >= perturbations)):
        raise ValueError("source perturbation ID is outside the registered range")
    counts = np.bincount(source, minlength=perturbations)
    if np.any(counts == 0):
        raise RuntimeError(
            "a perturbation cluster has zero valid rows; reject the entire step"
        )
    weights = 1.0 / (float(perturbations) * counts[source].astype(np.float64))
    if not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise AssertionError("equal-perturbation weights do not sum to one")
    return weights


def _normalized_sample_weights(
    sample_weights: np.ndarray | None, sample_count: int
) -> np.ndarray:
    if sample_weights is None:
        return np.full(sample_count, 1.0 / sample_count, dtype=np.float64)
    weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    if weights.shape != (sample_count,):
        raise ValueError("sample_weights must have shape (N,)")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("sample_weights must be finite and nonnegative")
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("sample_weights must have positive total mass")
    return weights / total


def sufficient_statistics_chunked(
    samples: np.ndarray,
    pairs: np.ndarray,
    *,
    n_values: int = N_VALUES,
    edge_chunk: int = 256,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact empirical categorical moments without a multi-GB tensor."""

    states = np.asarray(samples, dtype=np.int64)
    edges = np.asarray(pairs, dtype=np.int64)
    if states.ndim != 2 or states.shape[1] != N_CELLS or len(states) == 0:
        raise ValueError("samples must have nonempty shape (N,81)")
    if np.any((states < 0) | (states >= n_values)):
        raise ValueError("categorical samples are outside 0..8")
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("pairs must have shape (E,2)")
    weights = (
        None
        if sample_weights is None
        else _normalized_sample_weights(sample_weights, len(states))
    )
    unary = np.zeros((N_CELLS, n_values), dtype=np.float64)
    cell_offsets = np.arange(N_CELLS, dtype=np.int64) * n_values
    unary_counts = np.bincount(
        (states + cell_offsets[None, :]).ravel(),
        minlength=N_CELLS * n_values,
        weights=(
            None
            if weights is None
            else np.broadcast_to(weights[:, None], states.shape).ravel()
        ),
    )
    unary[:] = unary_counts.reshape(N_CELLS, n_values)
    if weights is None:
        unary /= len(states)
    pair = np.empty((len(edges), n_values, n_values), dtype=np.float64)
    categories = n_values * n_values
    for start in range(0, len(edges), edge_chunk):
        stop = min(start + edge_chunk, len(edges))
        chunk = edges[start:stop]
        codes = (
            states[:, chunk[:, 0]] * n_values + states[:, chunk[:, 1]]
        )
        offsets = np.arange(stop - start, dtype=np.int64) * categories
        counts = np.bincount(
            (codes + offsets[None, :]).ravel(),
            minlength=(stop - start) * categories,
            weights=(
                None
                if weights is None
                else np.broadcast_to(weights[:, None], codes.shape).ravel()
            ),
        )
        pair[start:stop] = counts.reshape(stop - start, n_values, n_values)
        if weights is None:
            pair[start:stop] /= len(states)
    return pair, unary


def mean_energy_chunked(
    energy: CategoricalEnergy,
    samples: np.ndarray,
    *,
    edge_chunk: int = 256,
    sample_weights: np.ndarray | None = None,
) -> float:
    states = np.asarray(samples, dtype=np.int64)
    if states.ndim != 2 or states.shape[1] != energy.n_variables:
        raise ValueError("sample width and energy variables differ")
    if len(states) == 0:
        raise ValueError("samples must be nonempty")
    weights = (
        None
        if sample_weights is None
        else _normalized_sample_weights(sample_weights, len(states))
    )
    values = energy.unary[np.arange(energy.n_variables)[None, :], states].sum(axis=1)
    for start in range(0, len(energy.pairs), edge_chunk):
        stop = min(start + edge_chunk, len(energy.pairs))
        chunk = energy.pairs[start:stop]
        tables = energy.pair_costs[start:stop]
        edge_ids = np.arange(stop - start)[None, :]
        values += tables[
            edge_ids,
            states[:, chunk[:, 0]],
            states[:, chunk[:, 1]],
        ].sum(axis=1)
    shifted = values + energy.offset
    return float(shifted.mean() if weights is None else np.dot(weights, shifted))


def _parameter_norm(model: CRAM9x9) -> float:
    return math.sqrt(
        sum(float(torch.sum(parameter.detach() ** 2)) for parameter in model.parameters())
    )


def _nonpeer_pair_mask(model: CRAM9x9) -> torch.Tensor:
    """Return an edge-aligned mask for cell pairs outside Sudoku constraints."""

    pairs = model.pairs.detach().cpu().numpy()
    expected_peers = peer_mask()[pairs[0], pairs[1]]
    return torch.as_tensor(~expected_peers, dtype=torch.bool, device=model.K.device)


def proximal_nonpeer_l1_(
    model: CRAM9x9,
    *,
    strength: float,
    step_size: float,
    mode: str = "elementwise",
) -> dict[str, float | int]:
    """Apply a Euclidean proximal map to the nonpeer K tables.

    The operation is deliberately separate from the Adam gradient.  It runs
    immediately after every ``optimizer.step()``.  ``elementwise`` applies
    scalar soft-thresholding (an L1 penalty); ``table-group`` applies the group
    lasso proximal map to each complete 9x9 table using its Frobenius norm, so
    a nonpeer interaction can become exactly absent as a unit.  Sudoku-peer
    tables and all unary parameters ``B`` are outside both regularizers.
    """

    strength = float(strength)
    step_size = float(step_size)
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("nonpeer L1 strength must be finite and nonnegative")
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("proximal step size must be finite and positive")
    if mode not in {"elementwise", "table-group"}:
        raise ValueError("nonpeer proximal mode must be elementwise or table-group")
    mask = _nonpeer_pair_mask(model)
    threshold = strength * step_size
    with torch.no_grad():
        values = model.K[mask]
        before_l1 = float(values.abs().sum())
        before_nonzero = int(torch.count_nonzero(values))
        before_table_norms = torch.linalg.vector_norm(values.reshape(len(values), -1), dim=1)
        before_nonzero_tables = int(torch.count_nonzero(before_table_norms))
        if mode == "elementwise":
            shrunk = values.sign() * torch.clamp(
                values.abs() - threshold, min=0.0
            )
        else:
            factors = torch.where(
                before_table_norms > threshold,
                1.0 - threshold / before_table_norms.clamp_min(
                    torch.finfo(values.dtype).tiny
                ),
                torch.zeros_like(before_table_norms),
            )
            shrunk = values * factors[:, None, None]
        model.K[mask] = shrunk
        after_l1 = float(shrunk.abs().sum())
        after_nonzero = int(torch.count_nonzero(shrunk))
        after_table_norms = torch.linalg.vector_norm(
            shrunk.reshape(len(shrunk), -1), dim=1
        )
        after_nonzero_tables = int(torch.count_nonzero(after_table_norms))
    return {
        "mode": mode,
        "strength": strength,
        "step_size": step_size,
        "soft_threshold": threshold,
        "penalized_pair_tables": int(mask.sum()),
        "penalized_parameters": int(mask.sum()) * N_VALUES * N_VALUES,
        "nonzero_before": before_nonzero,
        "nonzero_after": after_nonzero,
        "newly_zeroed": before_nonzero - after_nonzero,
        "nonzero_tables_before": before_nonzero_tables,
        "nonzero_tables_after": after_nonzero_tables,
        "newly_zeroed_tables": before_nonzero_tables - after_nonzero_tables,
        "l1_norm_before": before_l1,
        "l1_norm_after": after_l1,
        "l1_norm_removed": before_l1 - after_l1,
    }


def _augment_digits(samples: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    random_scores = rng.random((len(samples), N_VALUES))
    permutations = np.argsort(random_scores, axis=1)
    return np.take_along_axis(permutations, samples, axis=1)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_model_parameters(model: CRAM9x9) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        values = np.ascontiguousarray(parameter.detach().cpu().numpy())
        digest.update(name.encode("utf-8"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _rejected_step_path(output: Path, step: int) -> Path:
    return output / "rejected_steps" / f"step_{step:04d}.json"


def _overflow_recovery_path(output: Path, step: int) -> Path:
    return output / "overflow_recovery" / f"authorize_step_{step:04d}.json"


def _pre_submit_overflow_replay_is_authorized(
    output: Path, step: int, latest_checkpoint: Path
) -> bool:
    """Verify an explicit migration that permits one compile-only replay.

    Ordinary quality rejections remain terminal.  The sole exception is an
    audited fixed-scale overflow that happened before any task submission or
    parameter/optimizer update.  The migration record binds both the original
    rejection and the unchanged checkpoint, so this cannot authorize
    selective resampling after observing hardware output.
    """

    rejected_path = _rejected_step_path(output, step)
    authorization_path = _overflow_recovery_path(output, step)
    if not rejected_path.is_file() or not authorization_path.is_file():
        return False
    try:
        rejected = json.loads(rejected_path.read_text(encoding="utf-8"))
        authorization = json.loads(
            authorization_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    checkpoint_sha256 = _sha256_file(latest_checkpoint)
    return bool(
        authorization.get("status")
        == "authorized-pre-submit-overflow-replay"
        and int(authorization.get("step", -1)) == step
        and authorization.get("quantization_scale_policy")
        == "adaptive-under-fixed-ceiling"
        and authorization.get("rejected_step_sha256")
        == _sha256_file(rejected_path)
        and authorization.get("latest_checkpoint_sha256")
        == checkpoint_sha256
        and rejected.get("status") == "quality_rejected_before_update"
        and int(rejected.get("step", -1)) == step
        and rejected.get("reason_type") == "OverflowError"
        and rejected.get("parameters_updated") is False
        and rejected.get("optimizer_updated") is False
        and rejected.get("latest_checkpoint_advanced") is False
        and rejected.get("quality_retry_allowed") is False
        and int(rejected.get("checkpoint_step", -999)) == step - 1
        and rejected.get("latest_checkpoint_sha256") == checkpoint_sha256
        and rejected.get("task_names") == []
        and rejected.get("blocks") == []
    )


def _record_rejected_step(
    *,
    output: Path,
    latest_checkpoint: Path,
    model: CRAM9x9,
    sampler: RealCIMFactorSampler | MultiReferenceCIMFactorSampler,
    step: int,
    reason: Exception,
    evidence: dict[str, Any] | None,
    elapsed_seconds: float,
) -> None:
    """Persist a terminal quality rejection without advancing train state."""

    rejected_path = _rejected_step_path(output, step)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    block_summaries: list[dict[str, Any]] = []
    task_names: list[str] = []
    if evidence is not None:
        for task in evidence.get("task_records", []):
            task_names.append(str(task.get("task_name", "")))
            for block in task.get("blocks", []):
                block_summaries.append(
                    {
                        key: block.get(key)
                        for key in (
                            "block_index",
                            "returned_rows",
                            "reference_alignment_rate",
                            "onehot_valid_rows",
                            "onehot_invalid_rows",
                            "onehot_valid_rate",
                            "retained_states",
                            "common_step_scale",
                            "nonzero_to_zero_rate",
                            "logical_pair_perturbation_survival_rate",
                            "reference_field_perturbation_survival_rate",
                            "learned_k_cross_variable_logical_edge_survival_rate",
                            "submitted_cross_variable_logical_edge_survival_rate",
                            "cross_variable_logical_edge_survival_rate",
                            "same_variable_onehot_edge_survival_rate",
                            "reference_sync_coupling_survival_rate",
                        )
                        if key in block
                    }
                )
        for cluster in evidence.get("perturbation_clusters", []):
            block_summaries.append(
                {
                    "record_scope": "perturbation_cluster",
                    "perturbation_id": cluster.get("perturbation_id"),
                    "hardware_repeats_planned": cluster.get(
                        "hardware_repeats_planned"
                    ),
                    "hardware_repeats_completed": cluster.get(
                        "hardware_repeats_completed"
                    ),
                    "returned_rows": cluster.get("returned_rows"),
                    "onehot_valid_rows": cluster.get("onehot_valid_rows"),
                    "retained_states": cluster.get("retained_states"),
                    "onehot_valid_rate": cluster.get("onehot_valid_rate"),
                    "negative_phase_total_weight": cluster.get(
                        "negative_phase_total_weight"
                    ),
                }
            )
    checkpoint_payload = torch.load(
        latest_checkpoint, map_location="cpu", weights_only=True
    )
    payload = {
        "status": "quality_rejected_before_update",
        "step": step,
        "reason_type": type(reason).__name__,
        "reason": str(reason),
        "parameters_updated": False,
        "optimizer_updated": False,
        "latest_checkpoint_advanced": False,
        "quality_retry_allowed": False,
        "checkpoint_step": int(checkpoint_payload["step"]),
        "latest_checkpoint_sha256": _sha256_file(latest_checkpoint),
        "model_parameter_sha256": _sha256_model_parameters(model),
        "remote_tasks_used_observed": int(sampler.remote_tasks_used),
        "elapsed_seconds": elapsed_seconds,
        "candidate_policy": (
            evidence.get("candidate_policy") if evidence is not None else None
        ),
        "all_returned_samples_used": (
            evidence.get("all_returned_samples_used")
            if evidence is not None
            else None
        ),
        "candidate_rows": (
            evidence.get("candidate_rows") if evidence is not None else None
        ),
        "retained_states": (
            evidence.get("retained_states") if evidence is not None else None
        ),
        "task_names": task_names,
        "blocks": block_summaries,
    }
    _atomic_json(payload, rejected_path)
    _atomic_json(
        {
            "status": "quality_rejected_before_update",
            "completed_steps": step,
            "configured_steps": int(checkpoint_payload["config"]["steps"]),
            "rejected_step": step,
            "rejection_record": str(rejected_path.resolve()),
            "parameters_updated": False,
            "remote_tasks_used_observed": int(sampler.remote_tasks_used),
            "seconds": elapsed_seconds,
        },
        output / "progress.json",
    )


def train_from_zero(
    model: CRAM9x9,
    positive_solutions: np.ndarray,
    sampler: RealCIMFactorSampler | MultiReferenceCIMFactorSampler,
    output_dir: str | Path,
    config: TrainingConfig = TrainingConfig(),
    *,
    run_metadata: dict[str, Any] | None = None,
    resume: bool = False,
    max_steps_this_invocation: int | None = None,
    warm_start_provenance: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Train K/B in a new or resumed real-CIM experiment.

    ``all_returned`` retains every encoding-valid row with multiplicity.
    ``blockwise_map`` instead retains exactly the first returned minimum-energy
    row of each independently perturbed integer Hamiltonian and rejects the
    complete step if any such minimum is encoding-invalid.  A non-``None``
    ``warm_start_provenance`` authorizes nonzero initial K/B only for a *new*
    output directory and must cryptographically describe those exact tensors.
    Optimizer state is never accepted through that argument.
    """

    if (
        config.steps < 1
        or config.perturbations_per_step < 1
        or config.hardware_repeats_per_perturbation < 1
    ):
        raise ValueError("steps, perturbations, and hardware repeats must be positive")
    if (
        config.temperature <= 0
        or config.learning_rate <= 0
        or config.l2 < 0
        or config.candidate_policy not in {"all_returned", "blockwise_map"}
        or (
            config.candidate_policy == "blockwise_map"
            and config.hardware_repeats_per_perturbation != 1
        )
        or not np.isfinite(config.nonpeer_l1)
        or config.nonpeer_l1 < 0
        or config.nonpeer_l1_mode not in {"elementwise", "table-group"}
        or config.gradient_clip <= 0
        or config.parameter_clip <= 0
        or not 0 <= config.minimum_onehot_valid_rate <= 1
        or not 0 <= config.minimum_block_onehot_valid_rate <= 1
        or not 0 <= config.minimum_pair_perturbation_survival_rate <= 1
        or not 0 <= config.minimum_reference_perturbation_survival_rate <= 1
        or not 0 <= config.minimum_reference_alignment_rate <= 1
        or not 0 <= config.minimum_block_reference_alignment_rate <= 1
        or not 0 <= config.maximum_nonzero_to_zero_rate <= 1
        or not 0
        <= config.minimum_cross_variable_logical_edge_survival_rate
        <= 1
        or (
            config.minimum_cross_variable_logical_edge_survival_rate_warmup
            is not None
            and not 0
            <= config.minimum_cross_variable_logical_edge_survival_rate_warmup
            <= 1
        )
        or config.quantization_warmup_steps < 0
        or not 0 <= config.minimum_same_variable_onehot_edge_survival_rate <= 1
        or not 0 <= config.minimum_reference_sync_coupling_survival_rate <= 1
        or (
            config.required_quantization_scale is not None
            and (
                not np.isfinite(config.required_quantization_scale)
                or config.required_quantization_scale <= 0
            )
        )
        or config.minimum_negative_samples < 1
        or config.minimum_valid_samples_per_perturbation_cluster < 1
    ):
        raise ValueError("training rates, clips, and evidence gates are invalid")
    positives = np.asarray(positive_solutions, dtype=np.int64)
    if positives.ndim != 2 or positives.shape[1:] != (N_CELLS,) or len(positives) < 1:
        raise ValueError("positive_solutions must have shape (N,81)")
    if np.any((positives < 0) | (positives >= N_VALUES)):
        raise ValueError("positive solutions must use 0..8")
    if any(not is_valid_solution(board) for board in positives):
        raise ValueError("positive dataset contains an invalid Sudoku solution")
    if resume and warm_start_provenance is not None:
        raise ValueError("resume and warm-start initialization are mutually exclusive")
    if warm_start_provenance is not None:
        warm_start_provenance = dict(warm_start_provenance)
        json.dumps(warm_start_provenance, ensure_ascii=False, allow_nan=False)
        if warm_start_provenance.get("optimizer_reset") is not True or (
            warm_start_provenance.get("optimizer_state_loaded") is not False
        ):
            raise ValueError("warm-start provenance must attest an optimizer reset")
        if warm_start_provenance.get("loaded_tensors") != ["K", "B"]:
            raise ValueError("warm-start may load exactly K and B, and no other state")
        if warm_start_provenance.get("child_initial_model_parameter_sha256") != (
            _sha256_model_parameters(model)
        ):
            raise ValueError(
                "warm-start child-initial parameter hash differs from initial K/B"
            )
    elif not resume and (
        bool(torch.count_nonzero(model.K)) or bool(torch.count_nonzero(model.B))
    ):
        raise ValueError(
            "nonzero K/B require verified warm-start provenance in a new run"
        )
    if type(sampler.backend) is not KaiwuBackend:
        raise ValueError("real-CIM training requires the exact KaiwuBackend")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    latest_checkpoint = checkpoints / "latest.pt"
    if latest_checkpoint.exists() != resume:
        raise ValueError(
            "resume=True requires checkpoints/latest.pt; a new run requires it absent"
        )
    metadata = {} if run_metadata is None else dict(run_metadata)
    json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    pairs = model.pairs.T.detach().cpu().numpy()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(config.seed)
    history: list[dict[str, Any]] = []
    start_step = 0
    started = time.perf_counter()
    previous_seconds = 0.0
    initialization_record: dict[str, Any]
    if resume:
        saved = torch.load(latest_checkpoint, map_location="cpu", weights_only=True)
        saved_config = dict(saved["config"])
        requested_config = asdict(config)
        for key, value in requested_config.items():
            if key != "steps" and saved_config.get(key) != value:
                raise ValueError(f"resume config mismatch for {key}")
        if config.steps < int(saved["step"]) + 1:
            raise ValueError("configured steps precede the saved checkpoint")
        if saved.get("metadata", {}) != metadata:
            raise ValueError("resume metadata mismatch")
        with torch.no_grad():
            model.K.copy_(saved["K"])
            model.B.copy_(saved["B"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng_state"]
        history = list(saved["history"])
        start_step = int(saved["step"]) + 1
        previous_seconds = float(saved.get("seconds", 0.0))
        sampler.remote_tasks_used = int(saved.get("remote_tasks_used", 0))
        initialization_record = dict(
            saved.get(
                "initialization",
                {"mode": "exact-zero", "optimizer_reset": True},
            )
        )
    else:
        initialization_record = (
            {"mode": "exact-zero", "optimizer_reset": True}
            if warm_start_provenance is None
            else {
                "mode": "finalized-parent-K-B-only",
                **warm_start_provenance,
            }
        )
        initial = {
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "metadata": metadata,
            "step": -1,
            "history": history,
            "rng_state": rng.bit_generator.state,
            "seconds": 0.0,
            "remote_tasks_used": 0,
            "initialization": initialization_record,
        }
        _atomic_torch_save(initial, checkpoints / "initial.pt")
        _atomic_torch_save(initial, latest_checkpoint)

    if max_steps_this_invocation is not None and max_steps_this_invocation < 1:
        raise ValueError("max_steps_this_invocation must be positive or None")
    stop_step = config.steps
    if max_steps_this_invocation is not None:
        stop_step = min(stop_step, start_step + max_steps_this_invocation)

    for step in range(start_step, stop_step):
        rejected_path = _rejected_step_path(output, step)
        if rejected_path.exists() and not _pre_submit_overflow_replay_is_authorized(
            output, step, latest_checkpoint
        ):
            raise RuntimeError(
                "the next step was already quality-rejected; selectively retrying "
                "it in the same run is forbidden"
            )
        energy_before = model.to_categorical()
        positive_batch = (
            _augment_digits(positives, rng)
            if config.digit_permutation_augmentation
            else positives
        )
        positive_pair, positive_unary = sufficient_statistics_chunked(
            positive_batch, pairs
        )
        try:
            sampled = sampler.sample(
                energy_before,
                perturbations=config.perturbations_per_step,
                temperature=config.temperature,
                rng=rng,
                step=step,
                candidate_policy=config.candidate_policy,
            )
        except OverflowError as error:
            _record_rejected_step(
                output=output,
                latest_checkpoint=latest_checkpoint,
                model=model,
                sampler=sampler,
                step=step,
                reason=error,
                evidence=None,
                elapsed_seconds=(previous_seconds + time.perf_counter() - started),
            )
            raise
        evidence = sampled.diagnostics
        try:
            block_records, reference_alignment_rate = _validate_training_evidence(
                evidence, config, step=step
            )
            negatives = sampled.states
            if len(negatives) != int(evidence["retained_states"]):
                raise RuntimeError(
                    "negative tensor length differs from retained-state evidence"
                )
            if len(negatives) < config.minimum_negative_samples:
                raise RuntimeError(
                    "too few one-hot-valid negative rows for a stable update"
                )
            source_perturbation_ids = sampled.source_perturbation_ids
            if source_perturbation_ids is None:
                raise RuntimeError(
                    "negative phase omits per-state perturbation provenance"
                )
            source_perturbation_ids = np.asarray(
                source_perturbation_ids, dtype=np.int64
            ).reshape(-1)
            if len(source_perturbation_ids) != len(negatives):
                raise RuntimeError(
                    "negative-state provenance length differs from the sample tensor"
                )
            negative_weights = equal_perturbation_sample_weights(
                source_perturbation_ids, config.perturbations_per_step
            )
            cluster_weight_records: list[dict[str, Any]] = []
            for cluster in block_records:
                perturbation_id = int(cluster["perturbation_id"])
                mask = source_perturbation_ids == perturbation_id
                source_rows = int(mask.sum())
                if source_rows != int(cluster["retained_states"]):
                    raise RuntimeError(
                        "sample provenance disagrees with perturbation-cluster evidence"
                    )
                total_weight = float(negative_weights[mask].sum())
                expected_weight = 1.0 / config.perturbations_per_step
                if not np.isclose(total_weight, expected_weight, atol=1e-12, rtol=0.0):
                    raise RuntimeError(
                        "a perturbation cluster does not have equal negative-phase mass"
                    )
                cluster_weight_records.append(
                    {
                        "perturbation_id": perturbation_id,
                        "retained_rows_with_multiplicity": source_rows,
                        "total_weight": total_weight,
                        "per_row_weight": float(negative_weights[mask][0]),
                    }
                )
        except (RuntimeError, ValueError) as error:
            _record_rejected_step(
                output=output,
                latest_checkpoint=latest_checkpoint,
                model=model,
                sampler=sampler,
                step=step,
                reason=error,
                evidence=evidence,
                elapsed_seconds=(
                    previous_seconds + time.perf_counter() - started
                ),
            )
            raise
        negative_pair, negative_unary = sufficient_statistics_chunked(
            negatives, pairs, sample_weights=negative_weights
        )
        pooled_negative_pair, pooled_negative_unary = sufficient_statistics_chunked(
            negatives, pairs
        )
        equal_negative_mean_energy = mean_energy_chunked(
            energy_before, negatives, sample_weights=negative_weights
        )
        pooled_negative_mean_energy = mean_energy_chunked(
            energy_before, negatives
        )
        pooled_weights = np.full(len(negatives), 1.0 / len(negatives))
        equal_vs_pooled = {
            "equal_cluster_mean_energy": equal_negative_mean_energy,
            "pooled_row_mean_energy": pooled_negative_mean_energy,
            "mean_energy_difference_equal_minus_pooled": (
                equal_negative_mean_energy - pooled_negative_mean_energy
            ),
            "pair_moment_mean_absolute_difference": float(
                np.mean(np.abs(negative_pair - pooled_negative_pair))
            ),
            "pair_moment_maximum_absolute_difference": float(
                np.max(np.abs(negative_pair - pooled_negative_pair), initial=0.0)
            ),
            "unary_moment_mean_absolute_difference": float(
                np.mean(np.abs(negative_unary - pooled_negative_unary))
            ),
            "unary_moment_maximum_absolute_difference": float(
                np.max(np.abs(negative_unary - pooled_negative_unary), initial=0.0)
            ),
            "sample_weight_l1_difference": float(
                np.sum(np.abs(negative_weights - pooled_weights))
            ),
        }
        estimator_policy = (
            "equal-perturbation-nested-monte-carlo"
            if config.candidate_policy == "all_returned"
            else "one-winner-perturb-and-map"
        )
        evidence["negative_phase_estimator"] = {
            "policy": estimator_policy,
            "all_valid_rows_within_cluster_retained_with_multiplicity": (
                config.candidate_policy == "all_returned"
            ),
            "one_integer_map_winner_per_perturbation": (
                config.candidate_policy == "blockwise_map"
            ),
            "cluster_weights": cluster_weight_records,
            "equal_vs_pooled": equal_vs_pooled,
        }

        pair_gradient = (positive_pair - negative_pair) / config.temperature
        unary_gradient = (positive_unary - negative_unary) / config.temperature
        optimizer.zero_grad(set_to_none=True)
        model.K.grad = torch.as_tensor(pair_gradient, dtype=model.K.dtype)
        model.B.grad = torch.as_tensor(unary_gradient, dtype=model.B.dtype)
        if config.l2:
            model.K.grad.add_(model.K.detach(), alpha=config.l2)
            model.B.grad.add_(model.B.detach(), alpha=config.l2)
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        )
        optimizer.step()
        proximal_diagnostics = proximal_nonpeer_l1_(
            model,
            strength=config.nonpeer_l1,
            step_size=config.learning_rate,
            mode=config.nonpeer_l1_mode,
        )
        with torch.no_grad():
            model.K.clamp_(-config.parameter_clip, config.parameter_clip)
            model.B.clamp_(-config.parameter_clip, config.parameter_clip)

        metric: dict[str, Any] = {
            "step": step,
            "positive_samples": int(len(positive_batch)),
            "negative_samples": int(len(negatives)),
            "negative_unique_states": int(len(np.unique(negatives, axis=0))),
            "positive_mean_energy_before_update": mean_energy_chunked(
                energy_before, positive_batch
            ),
            "negative_mean_energy_before_update": mean_energy_chunked(
                energy_before, negatives, sample_weights=negative_weights
            ),
            "negative_pooled_row_mean_energy_before_update": (
                pooled_negative_mean_energy
            ),
            "negative_phase_weighting_policy": estimator_policy,
            "negative_phase_cluster_weights": cluster_weight_records,
            "negative_equal_vs_pooled": equal_vs_pooled,
            "pair_moment_mae": float(np.mean(np.abs(positive_pair - negative_pair))),
            "unary_moment_mae": float(np.mean(np.abs(positive_unary - negative_unary))),
            "gradient_norm_before_clip": gradient_norm,
            "nonpeer_l1_proximal_after_optimizer": proximal_diagnostics,
            "parameter_norm_after_update": _parameter_norm(model),
            "negative_sudoku_valid_rate_reporting_only": float(
                np.mean([is_valid_solution(board) for board in negatives])
            ),
            "mean_logical_pair_perturbation_survival_rate": float(
                np.mean(
                    [
                        block["logical_pair_perturbation_survival_rate"]
                        for block in block_records
                    ]
                )
            ),
            "mean_reference_field_perturbation_survival_rate": float(
                np.mean(
                    [
                        block["reference_field_perturbation_survival_rate"]
                        for block in block_records
                    ]
                )
            ),
            "whole_step_reference_alignment_rate": reference_alignment_rate,
            "minimum_block_reference_alignment_rate": (
                min(
                    float(block["reference_alignment_rate"])
                    for block in block_records
                )
                if reference_alignment_rate is not None
                else None
            ),
            "mean_nonzero_to_zero_rate": float(
                np.mean([block["nonzero_to_zero_rate"] for block in block_records])
            ),
            "maximum_nonzero_to_zero_rate": float(
                max(block["nonzero_to_zero_rate"] for block in block_records)
            ),
            "common_quantization_scale": float(block_records[0]["common_step_scale"]),
            "active_minimum_cross_variable_edge_survival_gate": float(
                config.minimum_cross_variable_logical_edge_survival_rate_warmup
                if step < config.quantization_warmup_steps
                and config.minimum_cross_variable_logical_edge_survival_rate_warmup
                is not None
                else config.minimum_cross_variable_logical_edge_survival_rate
            ),
            "active_minimum_learned_k_cross_variable_edge_survival_gate": float(
                config.minimum_cross_variable_logical_edge_survival_rate_warmup
                if step < config.quantization_warmup_steps
                and config.minimum_cross_variable_logical_edge_survival_rate_warmup
                is not None
                else config.minimum_cross_variable_logical_edge_survival_rate
            ),
            "quantization_scale_policy": block_records[0].get(
                "quantization_scale_policy", "unreported"
            ),
            "maximum_absolute_quantization_reconstruction_error": float(
                max(
                    block["maximum_absolute_reconstruction_error"]
                    for block in block_records
                )
            ),
            "mean_quantization_root_mean_square_error": float(
                np.mean(
                    [
                        block["root_mean_square_reconstruction_error"]
                        for block in block_records
                    ]
                )
            ),
            "minimum_same_variable_onehot_edge_survival_rate": float(
                min(
                    block["same_variable_onehot_edge_survival_rate"]
                    for block in block_records
                )
            ),
            "rule_diagnostics_after_update": rule_diagnostics(model),
            "sampler": evidence,
        }
        cross_variable_support = [
            block
            for block in block_records
            if "cross_variable_logical_edge_survival_rate" in block
        ]
        if len(cross_variable_support) == len(block_records):
            cross_float_nonzero = sum(
                int(block["cross_variable_logical_edges_float_nonzero"])
                for block in cross_variable_support
            )
            cross_integer_nonzero = sum(
                int(block["cross_variable_logical_edges_integer_nonzero"])
                for block in cross_variable_support
            )
            metric.update(
                {
                    "mean_cross_variable_logical_edge_survival_rate": float(
                        np.mean(
                            [
                                block[
                                    "cross_variable_logical_edge_survival_rate"
                                ]
                                for block in cross_variable_support
                            ]
                        )
                    ),
                    "minimum_cross_variable_logical_edge_survival_rate": float(
                        min(
                            block[
                                "cross_variable_logical_edge_survival_rate"
                            ]
                            for block in cross_variable_support
                        )
                    ),
                    "pooled_cross_variable_logical_edge_survival_rate": (
                        cross_integer_nonzero / cross_float_nonzero
                        if cross_float_nonzero
                        else 1.0
                    ),
                    "cross_variable_logical_edges_float_nonzero": (
                        cross_float_nonzero
                    ),
                    "cross_variable_logical_edges_integer_nonzero": (
                        cross_integer_nonzero
                    ),
                    "cross_variable_logical_edges_nonzero_to_zero": sum(
                        int(block["cross_variable_logical_edges_nonzero_to_zero"])
                        for block in cross_variable_support
                    ),
                }
            )
            # Explicit aliases document that the historical unprefixed
            # cross-variable metrics describe the complete submitted matrix
            # (learned K plus pair perturbation), not learned K alone.
            metric.update(
                {
                    "mean_submitted_cross_variable_logical_edge_survival_rate": metric[
                        "mean_cross_variable_logical_edge_survival_rate"
                    ],
                    "minimum_submitted_cross_variable_logical_edge_survival_rate": metric[
                        "minimum_cross_variable_logical_edge_survival_rate"
                    ],
                    "pooled_submitted_cross_variable_logical_edge_survival_rate": metric[
                        "pooled_cross_variable_logical_edge_survival_rate"
                    ],
                    "submitted_cross_variable_logical_edges_float_nonzero": (
                        cross_float_nonzero
                    ),
                    "submitted_cross_variable_logical_edges_integer_nonzero": (
                        cross_integer_nonzero
                    ),
                    "submitted_cross_variable_logical_edges_nonzero_to_zero": metric[
                        "cross_variable_logical_edges_nonzero_to_zero"
                    ],
                }
            )
        learned_k_cross_support = [
            block
            for block in block_records
            if "learned_k_cross_variable_logical_edge_survival_rate" in block
        ]
        if len(learned_k_cross_support) == len(block_records):
            learned_float_nonzero = sum(
                int(
                    block[
                        "learned_k_cross_variable_logical_edges_float_nonzero"
                    ]
                )
                for block in learned_k_cross_support
            )
            learned_integer_nonzero = sum(
                int(
                    block[
                        "learned_k_cross_variable_logical_edges_integer_nonzero"
                    ]
                )
                for block in learned_k_cross_support
            )
            metric.update(
                {
                    "mean_learned_k_cross_variable_logical_edge_survival_rate": float(
                        np.mean(
                            [
                                block[
                                    "learned_k_cross_variable_logical_edge_survival_rate"
                                ]
                                for block in learned_k_cross_support
                            ]
                        )
                    ),
                    "minimum_learned_k_cross_variable_logical_edge_survival_rate": float(
                        min(
                            block[
                                "learned_k_cross_variable_logical_edge_survival_rate"
                            ]
                            for block in learned_k_cross_support
                        )
                    ),
                    "pooled_learned_k_cross_variable_logical_edge_survival_rate": (
                        learned_integer_nonzero / learned_float_nonzero
                        if learned_float_nonzero
                        else 1.0
                    ),
                    "learned_k_cross_variable_logical_edges_float_nonzero": (
                        learned_float_nonzero
                    ),
                    "learned_k_cross_variable_logical_edges_integer_nonzero": (
                        learned_integer_nonzero
                    ),
                    "learned_k_cross_variable_logical_edges_nonzero_to_zero": sum(
                        int(
                            block[
                                "learned_k_cross_variable_logical_edges_nonzero_to_zero"
                            ]
                        )
                        for block in learned_k_cross_support
                    ),
                }
            )
        reference_sync_support = [
            block
            for block in block_records
            if "reference_sync_coupling_survival_rate" in block
        ]
        if len(reference_sync_support) == len(block_records):
            metric["minimum_reference_sync_coupling_survival_rate"] = float(
                min(
                    block["reference_sync_coupling_survival_rate"]
                    for block in reference_sync_support
                )
            )
        history.append(metric)
        elapsed = previous_seconds + time.perf_counter() - started
        payload = {
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "metadata": metadata,
            "step": step,
            "history": history,
            "rng_state": rng.bit_generator.state,
            "seconds": elapsed,
            "remote_tasks_used": sampler.remote_tasks_used,
            "initialization": initialization_record,
        }
        _atomic_torch_save(payload, checkpoints / f"step_{step:04d}.pt")
        _atomic_torch_save(payload, checkpoints / "latest.pt")
        _atomic_json(
            {
                "status": "running",
                "completed_steps": step + 1,
                "configured_steps": config.steps,
                "remote_tasks_used": sampler.remote_tasks_used,
                "seconds": elapsed,
                "latest_metric": metric,
            },
            output / "progress.json",
        )
        print(
            json.dumps(
                {
                    "step": step,
                    "negative_samples": len(negatives),
                    "onehot_valid_rate": evidence["onehot_valid_rate"],
                    "reference_alignment_rate": reference_alignment_rate,
                    "negative_unique_states": metric["negative_unique_states"],
                    "pair_moment_mae": metric["pair_moment_mae"],
                    "gradient_norm": gradient_norm,
                    "tasks": evidence["tasks"],
                    "elapsed_seconds": elapsed,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    if len(history) < config.steps:
        _atomic_json(
            {
                "status": "checkpointed",
                "completed_steps": len(history),
                "configured_steps": config.steps,
                "remote_tasks_used": sampler.remote_tasks_used,
                "seconds": previous_seconds + time.perf_counter() - started,
            },
            output / "progress.json",
        )
        return history

    final = {
        "K": model.K.detach().cpu(),
        "B": model.B.detach().cpu(),
        "config": asdict(config),
        "metadata": metadata,
        "history": history,
        "seconds": previous_seconds + time.perf_counter() - started,
        "remote_tasks_used": sampler.remote_tasks_used,
        "initialization": initialization_record,
    }
    _atomic_torch_save(final, output / "model.pt")
    _atomic_json(
        {
            "status": "complete",
            "config": asdict(config),
            "metadata": metadata,
            "initialization": initialization_record,
            "seconds": final["seconds"],
            "remote_tasks_used": sampler.remote_tasks_used,
            "history": history,
        },
        output / "metrics.json",
    )
    return history


__all__ = [
    "TrainingConfig",
    "equal_perturbation_sample_weights",
    "mean_energy_chunked",
    "proximal_nonpeer_l1_",
    "sufficient_statistics_chunked",
    "train_from_zero",
]
