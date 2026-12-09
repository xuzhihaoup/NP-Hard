"""Exact full-state calculations for small binary models, notably N=4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .energy import BinaryEnergy, sufficient_statistics


def enumerate_binary_states(
    n_bits: int, *, maximum_bits: int = 20
) -> np.ndarray:
    """Enumerate all binary states in deterministic order."""

    if not isinstance(n_bits, (int, np.integer)) or int(n_bits) < 1:
        raise ValueError("n_bits must be a positive integer")
    bits = int(n_bits)
    if bits > maximum_bits:
        raise ValueError(
            f"exact enumeration needs 2**{bits} states; maximum_bits={maximum_bits}"
        )
    integers = np.arange(1 << bits, dtype=np.uint64)
    shifts = np.arange(bits, dtype=np.uint64)
    return ((integers[:, None] >> shifts[None, :]) & 1).astype(np.int8)


def exact_boltzmann_distribution(
    energy: BinaryEnergy,
    temperature: float = 1.0,
    *,
    maximum_bits: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Return every binary state and its normalized Boltzmann probability."""

    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    states = enumerate_binary_states(energy.n_bits, maximum_bits=maximum_bits)
    energies = np.asarray(energy.evaluate(states), dtype=np.float64)
    logits = -energies / float(temperature)
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()
    return states, probabilities


@dataclass(frozen=True)
class ExactBoltzmannResult:
    nll: float
    log_partition: float
    positive_pair: np.ndarray
    positive_unary: np.ndarray
    negative_pair: np.ndarray
    negative_unary: np.ndarray
    pair_gradient: np.ndarray
    unary_gradient: np.ndarray


def exact_nll_gradient(
    energy: BinaryEnergy,
    data: np.ndarray,
    temperature: float = 1.0,
    *,
    maximum_bits: int = 20,
) -> ExactBoltzmannResult:
    """Compute exact average NLL and parameter gradients for a small model."""

    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    observations = np.asarray(data)
    if (
        observations.ndim != 2
        or len(observations) == 0
        or observations.shape[1] != energy.n_bits
    ):
        raise ValueError(
            f"data must have shape (nonempty,{energy.n_bits})"
        )
    if np.any((observations != 0) & (observations != 1)):
        raise ValueError("data must contain only 0 and 1")
    states = enumerate_binary_states(energy.n_bits, maximum_bits=maximum_bits)
    energies = np.asarray(energy.evaluate(states), dtype=np.float64)
    scaled = -energies / float(temperature)
    maximum = float(scaled.max())
    log_partition = maximum + float(np.log(np.exp(scaled - maximum).sum()))
    probabilities = np.exp(scaled - log_partition)
    positive_pair, positive_unary = sufficient_statistics(
        observations, energy.pairs
    )
    negative_pair, negative_unary = sufficient_statistics(
        states, energy.pairs, probabilities
    )
    nll = float(
        np.asarray(energy.evaluate(observations), dtype=np.float64).mean()
        / float(temperature)
        + log_partition
    )
    inverse_temperature = 1.0 / float(temperature)
    return ExactBoltzmannResult(
        nll=nll,
        log_partition=log_partition,
        positive_pair=positive_pair,
        positive_unary=positive_unary,
        negative_pair=negative_pair,
        negative_unary=negative_unary,
        pair_gradient=(positive_pair - negative_pair) * inverse_temperature,
        unary_gradient=(positive_unary - negative_unary) * inverse_temperature,
    )


__all__ = [
    "ExactBoltzmannResult",
    "enumerate_binary_states",
    "exact_boltzmann_distribution",
    "exact_nll_gradient",
]
