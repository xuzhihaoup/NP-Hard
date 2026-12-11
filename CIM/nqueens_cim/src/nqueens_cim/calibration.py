"""Exact small-model calibration for factor perturb-and-MAP and int8 encoding."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from cram4x4_cim.encoding import compile_reference_matrix
from cram4x4_cim.kaiwu_backend import perturb_ising_factors, sample_gumbel
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
)

from .encoding import binary_energy_to_ising
from .energy import BinaryEnergy
from .exact import enumerate_binary_states


@dataclass(frozen=True)
class PerturbAndMapResult:
    winner_indices: np.ndarray
    floating_top1_corrections: int
    device: str


@dataclass(frozen=True)
class QuantizedMapResult:
    winner_indices: np.ndarray
    reference_aligned: np.ndarray
    common_scale: float
    integer_minimum: int
    integer_maximum: int
    exact_zero_to_nonzero: int
    nonzero_to_zero: int
    nonzero_coefficients: int


def distribution_metrics(
    target: np.ndarray,
    winner_indices: np.ndarray,
    *,
    legal_mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compare an empirical winner distribution with an exact target."""

    probabilities = np.asarray(target, dtype=np.float64).reshape(-1)
    winners = np.asarray(winner_indices, dtype=np.int64).reshape(-1)
    if (
        len(probabilities) < 1
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1.0, atol=1e-12, rtol=0.0)
        or len(winners) < 1
        or np.any(winners < 0)
        or np.any(winners >= len(probabilities))
    ):
        raise ValueError("invalid exact distribution or empirical winner indices")
    counts = np.bincount(winners, minlength=len(probabilities))
    empirical = counts.astype(np.float64) / len(winners)
    midpoint = 0.5 * (probabilities + empirical)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        support = left > 0
        return float(np.sum(left[support] * np.log(left[support] / right[support])))

    positive = empirical > 0
    entropy = float(-np.sum(empirical[positive] * np.log(empirical[positive])))
    result: dict[str, float | int] = {
        "samples": int(len(winners)),
        "unique_states": int(np.count_nonzero(counts)),
        "total_variation": float(0.5 * np.abs(probabilities - empirical).sum()),
        "jensen_shannon": float(
            0.5 * kl(probabilities, midpoint) + 0.5 * kl(empirical, midpoint)
        ),
        "empirical_entropy": entropy,
        "empirical_inverse_simpson": float(1.0 / np.square(empirical).sum()),
        "maximum_empirical_probability": float(empirical.max()),
    }
    if legal_mask is not None:
        legal = np.asarray(legal_mask, dtype=bool).reshape(-1)
        if legal.shape != probabilities.shape:
            raise ValueError("legal_mask must match the exact distribution")
        result["target_legal_mass"] = float(probabilities[legal].sum())
        result["empirical_legal_mass"] = float(empirical[legal].sum())
    return result


def _features(n_bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    states = enumerate_binary_states(n_bits)
    spins = (2 * states - 1).astype(np.int8)
    pairs = np.asarray(np.triu_indices(n_bits, 1)).T
    pair_features = (
        spins[:, pairs[:, 0]] * spins[:, pairs[:, 1]]
    ).astype(np.int8)
    return states, spins, pairs, pair_features


def _resolve_device(device: str) -> torch.device:
    requested = str(device)
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    resolved = torch.device(requested)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this process")
    return resolved


def exact_factor_perturb_and_map(
    energy: BinaryEnergy,
    *,
    perturbations: int,
    unary_scale: float,
    pairwise_scale: float,
    temperature: float,
    seed: int,
    device: str = "auto",
    batch_size: int = 32,
    verification_topk: int = 16,
) -> PerturbAndMapResult:
    """Enumerate every binary state and retain one exact factor-perturbed MAP.

    CUDA uses float32 only to shortlist candidates.  The final choice among the
    shortlist is recomputed in float64, which avoids reporting a float32 tie as
    an exact MAP decision.
    """

    if energy.n_bits > 20:
        raise ValueError("exact perturb-and-MAP is limited to at most 20 bits")
    if perturbations < 1 or batch_size < 1 or verification_topk < 1:
        raise ValueError("perturbations, batch_size and verification_topk must be positive")
    if unary_scale < 0 or pairwise_scale < 0:
        raise ValueError("perturbation scales must be nonnegative")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")

    _, spins, pairs, pair_features = _features(energy.n_bits)
    ising = binary_energy_to_ising(energy)
    base_energy = np.asarray(ising.energy(spins), dtype=np.float64)
    resolved = _resolve_device(device)
    torch_dtype = torch.float32 if resolved.type == "cuda" else torch.float64
    spin_t = torch.as_tensor(spins.T.copy(), dtype=torch_dtype, device=resolved)
    pair_t = torch.as_tensor(
        pair_features.T.copy(), dtype=torch_dtype, device=resolved
    )
    base_t = torch.as_tensor(base_energy, dtype=torch_dtype, device=resolved)
    topk = min(int(verification_topk), len(spins))
    rng = np.random.default_rng(seed)
    winners: list[np.ndarray] = []
    corrections = 0
    edge_scale = (
        pairwise_scale * temperature / math.sqrt(max(1, energy.n_bits - 1))
    )

    for start in range(0, perturbations, batch_size):
        count = min(batch_size, perturbations - start)
        plus = sample_gumbel(
            (count, energy.n_bits), unary_scale * temperature, rng
        )
        minus = sample_gumbel(
            (count, energy.n_bits), unary_scale * temperature, rng
        )
        bias_delta = 0.5 * (plus - minus)
        pair_delta = np.zeros((count, len(pairs)), dtype=np.float64)
        if pairwise_scale:
            factors = sample_gumbel((count, len(pairs), 4), edge_scale, rng)
            pp, pm, mp, mm = np.moveaxis(factors, 2, 0)
            left_linear = (pp + pm - mp - mm) / 4.0
            right_linear = (pp - pm + mp - mm) / 4.0
            pair_delta = (pp - pm - mp + mm) / 4.0
            for edge, (left, right) in enumerate(pairs):
                bias_delta[:, left] += left_linear[:, edge]
                bias_delta[:, right] += right_linear[:, edge]

        bias_t = torch.as_tensor(bias_delta, dtype=torch_dtype, device=resolved)
        scores = base_t[None, :] - bias_t @ spin_t
        if pairwise_scale:
            pair_delta_t = torch.as_tensor(
                pair_delta, dtype=torch_dtype, device=resolved
            )
            scores = scores - pair_delta_t @ pair_t
        candidates = torch.topk(
            scores, k=topk, dim=1, largest=False, sorted=True
        ).indices.cpu().numpy()

        selected = np.empty(count, dtype=np.int64)
        for row in range(count):
            candidate = candidates[row]
            exact_scores = (
                base_energy[candidate]
                - spins[candidate] @ bias_delta[row]
                - pair_features[candidate] @ pair_delta[row]
            )
            best = int(candidate[int(np.argmin(exact_scores))])
            selected[row] = best
            corrections += int(best != int(candidate[0]))
        winners.append(selected)

    return PerturbAndMapResult(
        winner_indices=np.concatenate(winners),
        floating_top1_corrections=corrections,
        device=str(resolved),
    )


def compile_quantized_perturbations(
    energy: BinaryEnergy,
    *,
    perturbations: int,
    unary_scale: float,
    pairwise_scale: float,
    temperature: float,
    reference_spins: int,
    synchronization_penalty: float,
    scale_ceiling: float,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], float, dict[str, int]]:
    """Compile one shared-scale int8 matrix per independent perturbation."""

    if perturbations < 1 or reference_spins < 1:
        raise ValueError("perturbations and reference_spins must be positive")
    rng = np.random.default_rng(seed)
    base = binary_energy_to_ising(energy)
    floating: list[np.ndarray] = []
    for _ in range(perturbations):
        perturbed = perturb_ising_factors(
            base,
            unary_scale=unary_scale * temperature,
            pairwise_scale=pairwise_scale * temperature,
            rng=rng,
        )
        if reference_spins == 1:
            matrix = compile_reference_matrix(perturbed)
        else:
            matrix = compile_multi_reference_encoding(
                perturbed,
                reference_spins=reference_spins,
                synchronization_penalty=synchronization_penalty,
            ).matrix
        floating.append(np.asarray(matrix, dtype=np.float64))
    common_scale = min(
        float(scale_ceiling), maximum_zero_preserving_scale(np.stack(floating))
    )
    integer: list[np.ndarray] = []
    summary = {
        "integer_minimum": 0,
        "integer_maximum": 0,
        "exact_zero_to_nonzero": 0,
        "nonzero_to_zero": 0,
        "nonzero_coefficients": 0,
    }
    for matrix in floating:
        quantized = quantize_zero_preserving(matrix, scale=common_scale)
        integer.append(quantized.integer)
        summary["integer_minimum"] = min(
            summary["integer_minimum"], int(quantized.integer.min(initial=0))
        )
        summary["integer_maximum"] = max(
            summary["integer_maximum"], int(quantized.integer.max(initial=0))
        )
        summary["nonzero_to_zero"] += int(quantized.nonzero_to_zero)
        summary["nonzero_coefficients"] += int(quantized.nonzero_coefficients)
        summary["exact_zero_to_nonzero"] += int(
            np.count_nonzero((matrix == 0.0) & (quantized.integer != 0))
        )
    return floating, integer, common_scale, summary


def exact_quantized_map(
    matrices: list[np.ndarray],
    *,
    logical_spins: int,
    reference_spins: int,
    common_scale: float,
    quantization_summary: dict[str, int],
    device: str = "auto",
    batch_size: int = 4,
) -> QuantizedMapResult:
    """Exactly minimize quantized matrices over all logical/reference states."""

    if not matrices or reference_spins < 1 or batch_size < 1:
        raise ValueError("matrices, reference_spins and batch_size are required")
    expected = logical_spins + reference_spins
    if any(np.asarray(matrix).shape != (expected, expected) for matrix in matrices):
        raise ValueError("quantized matrix shape does not match logical/reference spins")
    states, spins, pairs, pair_features = _features(logical_spins)
    del states
    reference_binary = enumerate_binary_states(reference_spins)
    reference_states = (2 * reference_binary - 1).astype(np.int8)
    features = np.concatenate([spins, pair_features], axis=1).astype(np.float32)
    resolved = _resolve_device(device)
    feature_t = torch.as_tensor(features.T.copy(), device=resolved)
    winners: list[np.ndarray] = []
    alignments: list[np.ndarray] = []

    for start in range(0, len(matrices), batch_size):
        block = matrices[start : start + batch_size]
        coefficients = []
        constants = []
        for matrix in block:
            values = np.asarray(matrix, dtype=np.float64)
            logical_matrix = values[:logical_spins, :logical_spins]
            to_reference = values[:logical_spins, logical_spins:]
            reference_matrix = values[logical_spins:, logical_spins:]
            pair_coefficients = -2 * logical_matrix[pairs[:, 0], pairs[:, 1]]
            for reference in reference_states:
                spin_coefficients = -2 * (to_reference @ reference)
                coefficients.append(
                    np.concatenate([spin_coefficients, pair_coefficients])
                )
                constants.append(-int(reference @ reference_matrix @ reference))
        coefficient_t = torch.as_tensor(
            np.asarray(coefficients, dtype=np.float32), device=resolved
        )
        constant_t = torch.as_tensor(
            np.asarray(constants, dtype=np.float32), device=resolved
        )
        scores = coefficient_t @ feature_t + constant_t[:, None]
        score_rows = scores.reshape(
            len(block), len(reference_states), len(spins)
        )
        flat = score_rows.reshape(len(block), -1)
        selected = torch.argmin(flat, dim=1).cpu().numpy()
        reference_index = selected // len(spins)
        logical_index = selected % len(spins)
        selected_reference = reference_states[reference_index]
        aligned = np.all(
            selected_reference == selected_reference[:, :1], axis=1
        )
        decoded = spins[logical_index] * selected_reference[:, :1]
        binary = ((decoded + 1) // 2).astype(np.uint64)
        powers = np.left_shift(np.uint64(1), np.arange(logical_spins, dtype=np.uint64))
        decoded_index = binary @ powers
        winners.append(decoded_index.astype(np.int64))
        alignments.append(aligned)

    return QuantizedMapResult(
        winner_indices=np.concatenate(winners),
        reference_aligned=np.concatenate(alignments),
        common_scale=float(common_scale),
        integer_minimum=int(quantization_summary["integer_minimum"]),
        integer_maximum=int(quantization_summary["integer_maximum"]),
        exact_zero_to_nonzero=int(quantization_summary["exact_zero_to_nonzero"]),
        nonzero_to_zero=int(quantization_summary["nonzero_to_zero"]),
        nonzero_coefficients=int(quantization_summary["nonzero_coefficients"]),
    )


__all__ = [
    "PerturbAndMapResult",
    "QuantizedMapResult",
    "compile_quantized_perturbations",
    "distribution_metrics",
    "exact_factor_perturb_and_map",
    "exact_quantized_map",
]
