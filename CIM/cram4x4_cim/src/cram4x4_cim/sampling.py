"""SDK-independent negative-phase sampler interfaces and software baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import Any, Protocol

import numpy as np

from .energy import CategoricalEnergy
from .sudoku import N_CELLS, N_VALUES, is_valid_solution


@dataclass(frozen=True)
class SampleBatch:
    states: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        states = np.asarray(self.states, dtype=np.int64)
        if states.ndim != 2 or len(states) == 0:
            raise ValueError("sample batch states must be a nonempty rank-2 array")
        object.__setattr__(self, "states", states)


class NegativePhaseSampler(Protocol):
    def sample(
        self,
        energy: CategoricalEnergy,
        n_samples: int,
        temperature: float,
        rng: np.random.Generator,
        *,
        step: int = 0,
    ) -> SampleBatch: ...


def _sample_costs(costs: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    logits = -np.asarray(costs, dtype=np.float64) / temperature
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()
    return int(rng.choice(len(costs), p=probabilities))


@dataclass(frozen=True)
class CategoricalGibbsSampler:
    """Multiple-chain random-scan Gibbs baseline for the full categorical model."""

    chains: int = 32
    burn_in_sweeps: int = 20
    thinning_sweeps: int = 2

    def sample(
        self,
        energy: CategoricalEnergy,
        n_samples: int,
        temperature: float,
        rng: np.random.Generator,
        *,
        step: int = 0,
    ) -> SampleBatch:
        del step
        if self.chains < 1 or self.burn_in_sweeps < 0 or self.thinning_sweeps < 1:
            raise ValueError("invalid Gibbs chain/burn-in/thinning configuration")
        if n_samples < 1 or temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("n_samples and temperature must be positive")
        chain_count = min(self.chains, n_samples)
        states = rng.integers(
            0,
            energy.n_values,
            size=(chain_count, energy.n_variables),
            dtype=np.int64,
        )

        def sweep() -> None:
            for cell in rng.permutation(energy.n_variables):
                for chain in range(chain_count):
                    costs = energy.fields(states[chain])[cell]
                    states[chain, cell] = _sample_costs(costs, temperature, rng)

        for _ in range(self.burn_in_sweeps):
            sweep()
        collected: list[np.ndarray] = []
        while sum(len(batch) for batch in collected) < n_samples:
            for _ in range(self.thinning_sweeps):
                sweep()
            collected.append(states.copy())
        samples = np.concatenate(collected, axis=0)[:n_samples]
        energies = np.asarray(energy.evaluate(samples), dtype=np.float64)
        diagnostics: dict[str, Any] = {
            "sampler": "categorical_gibbs",
            "chains": chain_count,
            "burn_in_sweeps": self.burn_in_sweeps,
            "thinning_sweeps": self.thinning_sweeps,
            "mean_energy": float(energies.mean()),
            "unique_states": int(len(np.unique(samples, axis=0))),
        }
        if energy.n_variables == N_CELLS and energy.n_values == N_VALUES:
            diagnostics["sudoku_valid_rate"] = float(
                np.mean([is_valid_solution(state) for state in samples])
            )
        return SampleBatch(samples, diagnostics)


@dataclass(frozen=True)
class ExactCategoricalSampler:
    """Exact enumerator for toy models only; deliberately refuses large state spaces."""

    maximum_states: int = 100_000

    def distribution(
        self, energy: CategoricalEnergy, temperature: float
    ) -> tuple[np.ndarray, np.ndarray]:
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        state_count = energy.n_values**energy.n_variables
        if state_count > self.maximum_states:
            raise ValueError(
                f"exact enumeration would require {state_count:,} states; "
                f"limit is {self.maximum_states:,}"
            )
        states = np.asarray(
            list(itertools.product(range(energy.n_values), repeat=energy.n_variables)),
            dtype=np.int64,
        )
        energies = np.asarray(energy.evaluate(states), dtype=np.float64)
        logits = -energies / temperature
        logits -= logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        return states, probabilities

    def sample(
        self,
        energy: CategoricalEnergy,
        n_samples: int,
        temperature: float,
        rng: np.random.Generator,
        *,
        step: int = 0,
    ) -> SampleBatch:
        del step
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        states, probabilities = self.distribution(energy, temperature)
        selected = rng.choice(len(states), size=n_samples, replace=True, p=probabilities)
        samples = states[selected]
        return SampleBatch(
            samples,
            {
                "sampler": "exact_categorical",
                "enumerated_states": len(states),
                "unique_states": int(len(np.unique(samples, axis=0))),
            },
        )
