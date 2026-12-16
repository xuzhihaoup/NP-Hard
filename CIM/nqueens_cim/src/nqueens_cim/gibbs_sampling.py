"""Persistent single-site Gibbs negative phase for the binary N-Queens BM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .energy import BinaryEnergy
from .sampling import BinarySampleBatch


def _lag1_correlations(series: np.ndarray) -> np.ndarray:
    """Return one finite lag-1 correlation per chain, using zero for constants."""

    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        return np.zeros(values.shape[1] if values.ndim == 2 else 0)
    correlations = np.zeros(values.shape[1], dtype=np.float64)
    for chain in range(values.shape[1]):
        left = values[:-1, chain]
        right = values[1:, chain]
        left = left - left.mean()
        right = right - right.mean()
        denominator = float(
            np.sqrt(np.square(left).sum() * np.square(right).sum())
        )
        if denominator > 0:
            correlations[chain] = float(np.dot(left, right) / denominator)
    return np.clip(correlations, -0.999, 0.999)


def _bit_lag1_correlations(samples: np.ndarray) -> np.ndarray:
    """Summarize bit-level lag-1 correlation independently for every chain."""

    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] < 2:
        return np.zeros(values.shape[1] if values.ndim == 3 else 0)
    correlations = np.zeros(values.shape[1], dtype=np.float64)
    for chain in range(values.shape[1]):
        left = values[:-1, chain].reshape(-1)
        right = values[1:, chain].reshape(-1)
        left = left - left.mean()
        right = right - right.mean()
        denominator = float(
            np.sqrt(np.square(left).sum() * np.square(right).sum())
        )
        if denominator > 0:
            correlations[chain] = float(np.dot(left, right) / denominator)
    return np.clip(correlations, -0.999, 0.999)


def _lag1_ess(samples_per_chain: int, correlations: np.ndarray) -> np.ndarray:
    """AR(1) effective-sample approximation, clipped to a valid range."""

    rho = np.asarray(correlations, dtype=np.float64)
    estimate = samples_per_chain * (1.0 - rho) / (1.0 + rho)
    return np.clip(estimate, 1.0, float(samples_per_chain))


@dataclass
class LocalGibbsSampler:
    """Maintain independent persistent boards and sample the float BM directly.

    Every sweep gives each chain an independent random permutation of all bits.
    At a permutation position the chains are vectorized, while each chain still
    sees every earlier update in its own current board.
    """

    chains: int = 15
    initial_burn_in_sweeps: int = 1000
    adaptation_sweeps: int = 100
    samples_per_chain: int = 2000
    thinning_sweeps: int = 1
    random_scan: bool = True
    remote_tasks_used: int = 0
    _states: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_completed_step: int = field(default=-1, init=False, repr=False)

    def _validate(self, energy: BinaryEnergy, perturbations: int) -> None:
        if self.chains < 1:
            raise ValueError("chains must be positive")
        if perturbations != self.chains:
            raise ValueError("training perturbations must equal Gibbs chains")
        if self.initial_burn_in_sweeps < 0 or self.adaptation_sweeps < 0:
            raise ValueError("burn-in and adaptation sweeps must be nonnegative")
        if self.samples_per_chain < 1 or self.thinning_sweeps < 1:
            raise ValueError("sample count and thinning must be positive")
        if not self.random_scan:
            raise ValueError("the reviewed Gibbs protocol requires random scan")
        if energy.n_bits < 1:
            raise ValueError("energy must contain at least one bit")

    @staticmethod
    def _coupling(energy: BinaryEnergy) -> np.ndarray:
        coupling = np.zeros((energy.n_bits, energy.n_bits), dtype=np.float64)
        if len(energy.pairs):
            left, right = energy.pairs.T
            coupling[left, right] = energy.pair_costs
            coupling[right, left] = energy.pair_costs
        return coupling

    @staticmethod
    def _run_sweeps(
        states: np.ndarray,
        fields: np.ndarray,
        coupling: np.ndarray,
        *,
        sweeps: int,
        temperature: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        chains, n_bits = states.shape
        chain_index = np.arange(chains)
        for _ in range(sweeps):
            # Independent random update order for every persistent chain.
            orders = np.argsort(rng.random((chains, n_bits)), axis=1)
            for position in range(n_bits):
                cells = orders[:, position]
                delta = fields[chain_index, cells]
                logits = np.clip(-delta / temperature, -60.0, 60.0)
                probability_one = 1.0 / (1.0 + np.exp(-logits))
                old = states[chain_index, cells].copy()
                new = (rng.random(chains) < probability_one).astype(np.int8)
                difference = new.astype(np.float64) - old.astype(np.float64)
                states[chain_index, cells] = new
                # Changing x_i shifts every other local field by K_ij * dx_i.
                fields += difference[:, None] * coupling[cells, :]
        return fields

    def sample(
        self,
        energy: BinaryEnergy,
        *,
        perturbations: int,
        temperature: float,
        rng: np.random.Generator,
        step: int,
    ) -> BinarySampleBatch:
        self._validate(energy, perturbations)
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        if step < 0:
            raise ValueError("step must be nonnegative")

        initialized_this_step = self._states is None
        if initialized_this_step:
            if step != 0 or self._last_completed_step != -1:
                raise RuntimeError("Gibbs chains are missing for a resumed step")
            self._states = rng.integers(
                0,
                2,
                size=(self.chains, energy.n_bits),
                dtype=np.int8,
            )
        elif self._last_completed_step != step - 1:
            raise RuntimeError("Gibbs sampler steps are not contiguous")

        states = self._states
        if states is None:  # pragma: no cover - narrowed above
            raise RuntimeError("Gibbs states were not initialized")
        if states.shape != (self.chains, energy.n_bits):
            raise RuntimeError("persistent chain shape does not match the energy")

        coupling = self._coupling(energy)
        fields = energy.unary[None, :] + states.astype(np.float64) @ coupling.T
        warmup_sweeps = (
            self.initial_burn_in_sweeps
            if initialized_this_step
            else self.adaptation_sweeps
        )
        fields = self._run_sweeps(
            states,
            fields,
            coupling,
            sweeps=warmup_sweeps,
            temperature=temperature,
            rng=rng,
        )

        collected = np.empty(
            (self.samples_per_chain, self.chains, energy.n_bits),
            dtype=np.int8,
        )
        for sample_index in range(self.samples_per_chain):
            fields = self._run_sweeps(
                states,
                fields,
                coupling,
                sweeps=self.thinning_sweeps,
                temperature=temperature,
                rng=rng,
            )
            collected[sample_index] = states

        self._states = states.copy()
        self._last_completed_step = int(step)
        flattened = collected.reshape(-1, energy.n_bits)
        source_chains = np.tile(
            np.arange(self.chains, dtype=np.int64), self.samples_per_chain
        )
        queen_counts = collected.sum(axis=2)
        queen_rho = _lag1_correlations(queen_counts)
        bit_rho = _bit_lag1_correlations(collected)
        queen_ess = _lag1_ess(self.samples_per_chain, queen_rho)
        bit_ess = _lag1_ess(self.samples_per_chain, bit_rho)
        energies = np.asarray(energy.evaluate(flattened), dtype=np.float64)
        unique_states = int(len(np.unique(flattened, axis=0)))
        all_zero = int(np.sum(flattened.sum(axis=1) == 0))
        diagnostics: dict[str, Any] = {
            "evidence": "local-float-gibbs",
            "hardware_generated": False,
            "candidate_policy": "all_gibbs_samples",
            "all_returned_samples_used": True,
            "nqueens_oracle_filtering": False,
            "post_gibbs_local_moves": 0,
            "chains": int(self.chains),
            "perturbations": int(perturbations),
            "initialized_this_step": initialized_this_step,
            "initial_burn_in_sweeps": int(self.initial_burn_in_sweeps),
            "adaptation_sweeps": int(self.adaptation_sweeps),
            "warmup_sweeps_executed": int(warmup_sweeps),
            "samples_per_chain": int(self.samples_per_chain),
            "thinning_sweeps": int(self.thinning_sweeps),
            "retained_states": int(len(flattened)),
            "all_zero_retained_count": all_zero,
            "all_zero_retained_rate": float(all_zero / len(flattened)),
            "unique_retained_states": unique_states,
            "duplicate_rate": float(1.0 - unique_states / len(flattened)),
            "mean_energy": float(energies.mean()),
            "minimum_energy": float(energies.min()),
            "maximum_energy": float(energies.max()),
            "mean_queen_count": float(queen_counts.mean()),
            "minimum_queen_count": int(queen_counts.min()),
            "maximum_queen_count": int(queen_counts.max()),
            "mean_queen_count_lag1_correlation": float(queen_rho.mean()),
            "maximum_queen_count_lag1_correlation": float(queen_rho.max()),
            "mean_bit_lag1_correlation": float(bit_rho.mean()),
            "maximum_bit_lag1_correlation": float(bit_rho.max()),
            "queen_count_lag1_ess_total": float(queen_ess.sum()),
            "bit_lag1_ess_total": float(bit_ess.sum()),
            "queen_count_lag1_ess_minimum_per_chain": float(queen_ess.min()),
            "bit_lag1_ess_minimum_per_chain": float(bit_ess.min()),
            "remote_tasks_used": 0,
        }
        return BinarySampleBatch(
            states=flattened,
            source_perturbation_ids=source_chains,
            diagnostics=diagnostics,
        )

    def state_dict(self) -> dict[str, Any]:
        states = (
            torch.empty((0, 0), dtype=torch.int8)
            if self._states is None
            else torch.as_tensor(self._states.copy(), dtype=torch.int8)
        )
        return {
            "states": states,
            "last_completed_step": int(self._last_completed_step),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if set(payload) != {"states", "last_completed_step"}:
            raise ValueError("saved Gibbs state has unexpected fields")
        tensor = payload["states"]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int8:
            raise ValueError("saved Gibbs states must be an int8 tensor")
        values = tensor.detach().cpu().numpy().copy()
        last_step = int(payload["last_completed_step"])
        if values.size == 0:
            if values.shape != (0, 0) or last_step != -1:
                raise ValueError("empty Gibbs state must describe step -1")
            self._states = None
            self._last_completed_step = -1
            return
        if (
            values.ndim != 2
            or values.shape[0] != self.chains
            or np.any((values != 0) & (values != 1))
            or last_step < 0
        ):
            raise ValueError("saved Gibbs chain state is invalid")
        self._states = values
        self._last_completed_step = last_step


__all__ = ["LocalGibbsSampler"]
