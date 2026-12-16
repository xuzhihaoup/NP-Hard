"""Local distribution and annealed-Gibbs inference for a trained binary BM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .energy import BinaryEnergy
from .evaluation import conflict_components, empirical_diversity, mode_coverage
from .gibbs_sampling import LocalGibbsSampler
from .problem import conflict_counts, enumerate_solutions


def _numeric_summary(values: np.ndarray) -> dict[str, float]:
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("summary values must be nonempty and finite")
    return {
        "minimum": float(raw.min()),
        "p05": float(np.quantile(raw, 0.05)),
        "p25": float(np.quantile(raw, 0.25)),
        "median": float(np.median(raw)),
        "mean": float(raw.mean()),
        "p75": float(np.quantile(raw, 0.75)),
        "p95": float(np.quantile(raw, 0.95)),
        "maximum": float(raw.max()),
    }


def summarize_local_candidates(
    energy: BinaryEnergy,
    states: np.ndarray,
    *,
    n: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, int]:
    """Evaluate already-selected states; rules never affect selection."""

    values = np.asarray(states, dtype=np.int8)
    if (
        values.ndim != 2
        or values.shape[1] != energy.n_bits
        or len(values) < 1
        or np.any((values != 0) & (values != 1))
    ):
        raise ValueError("states must be a nonempty binary matrix matching energy")
    energies = np.asarray(energy.evaluate(values), dtype=np.float64)
    components = conflict_components(values, n)
    valid = (
        (components["queen_count_error"] == 0)
        & (components["total_attack_pairs"] == 0)
    )
    selected = int(np.flatnonzero(energies == energies.min())[0])
    queen_counts = np.asarray(components["queen_count"], dtype=np.int64)
    conflict_summary = {
        key: _numeric_summary(array)
        for key, array in components.items()
    }
    legal = enumerate_solutions(n)
    summary: dict[str, Any] = {
        "candidate_count": int(len(values)),
        "valid_candidate_count_reporting_only": int(valid.sum()),
        "valid_candidate_rate_reporting_only": float(valid.mean()),
        "all_zero_count": int(np.sum(queen_counts == 0)),
        "all_zero_rate": float(np.mean(queen_counts == 0)),
        "queen_count_histogram_0_to_n_squared": np.bincount(
            queen_counts, minlength=n * n + 1
        ).astype(int).tolist(),
        "energy": _numeric_summary(energies),
        "conflicts": conflict_summary,
        "diversity": empirical_diversity(values),
        "mode_coverage": mode_coverage(legal, values, n=n),
        "selection_rule": "first minimum under original float binary energy",
        "nqueens_oracle_used_for_selection": False,
        "selected_index": selected,
        "selected_float_energy": float(energies[selected]),
        "selected_state": values[selected].astype(int).tolist(),
        "selected_valid_reporting_only": bool(valid[selected]),
        "selected_conflicts_reporting_only": conflict_counts(values[selected], n),
    }
    return summary, energies, valid, selected


@dataclass(frozen=True)
class FixedTemperatureInference:
    states: np.ndarray
    source_chain_ids: np.ndarray
    energies: np.ndarray
    valid: np.ndarray
    selected_index: int
    sampler_diagnostics: dict[str, Any]
    summary: dict[str, Any]


def run_fixed_temperature_gibbs(
    energy: BinaryEnergy,
    *,
    n: int,
    chains: int,
    temperature: float,
    burn_in_sweeps: int,
    samples_per_chain: int,
    thinning_sweeps: int,
    seed: int,
) -> FixedTemperatureInference:
    sampler = LocalGibbsSampler(
        chains=chains,
        initial_burn_in_sweeps=burn_in_sweeps,
        adaptation_sweeps=0,
        samples_per_chain=samples_per_chain,
        thinning_sweeps=thinning_sweeps,
    )
    batch = sampler.sample(
        energy,
        perturbations=chains,
        temperature=temperature,
        rng=np.random.default_rng(seed),
        step=0,
    )
    summary, energies, valid, selected = summarize_local_candidates(
        energy, batch.states, n=n
    )
    summary.update(
        {
            "inference_method": "local-fixed-temperature-single-site-gibbs",
            "temperature": float(temperature),
            "chains": int(chains),
            "burn_in_sweeps": int(burn_in_sweeps),
            "samples_per_chain": int(samples_per_chain),
            "thinning_sweeps": int(thinning_sweeps),
            "seed": int(seed),
        }
    )
    return FixedTemperatureInference(
        states=batch.states,
        source_chain_ids=batch.source_perturbation_ids,
        energies=energies,
        valid=valid,
        selected_index=selected,
        sampler_diagnostics=batch.diagnostics,
        summary=summary,
    )


@dataclass(frozen=True)
class AnnealedInference:
    chain_best_states: np.ndarray
    chain_best_energies: np.ndarray
    final_states: np.ndarray
    final_energies: np.ndarray
    selected_index: int
    stages: list[dict[str, Any]]
    summary: dict[str, Any]


def run_annealed_gibbs(
    energy: BinaryEnergy,
    *,
    n: int,
    chains: int,
    temperatures: Sequence[float],
    sweeps_per_temperature: int,
    seed: int,
) -> AnnealedInference:
    schedule = np.asarray(temperatures, dtype=np.float64)
    if (
        chains < 1
        or len(schedule) < 1
        or not np.isfinite(schedule).all()
        or np.any(schedule <= 0)
        or sweeps_per_temperature < 1
    ):
        raise ValueError("invalid annealed-Gibbs configuration")
    rng = np.random.default_rng(seed)
    states = rng.integers(0, 2, size=(chains, energy.n_bits), dtype=np.int8)
    coupling = LocalGibbsSampler._coupling(energy)
    fields = energy.unary[None, :] + states.astype(np.float64) @ coupling.T
    best_states = states.copy()
    best_energies = np.asarray(energy.evaluate(states), dtype=np.float64)
    stages: list[dict[str, Any]] = []
    total_sweeps = 0
    for temperature in schedule:
        for _ in range(sweeps_per_temperature):
            fields = LocalGibbsSampler._run_sweeps(
                states,
                fields,
                coupling,
                sweeps=1,
                temperature=float(temperature),
                rng=rng,
            )
            total_sweeps += 1
            current_energies = np.asarray(
                energy.evaluate(states), dtype=np.float64
            )
            improved = current_energies < best_energies
            best_energies[improved] = current_energies[improved]
            best_states[improved] = states[improved]
        components = conflict_components(states, n)
        valid = (
            (components["queen_count_error"] == 0)
            & (components["total_attack_pairs"] == 0)
        )
        stages.append(
            {
                "temperature": float(temperature),
                "completed_sweeps": int(total_sweeps),
                "current_energy_minimum": float(current_energies.min()),
                "current_energy_mean": float(current_energies.mean()),
                "best_energy_minimum": float(best_energies.min()),
                "best_energy_mean": float(best_energies.mean()),
                "current_valid_count_reporting_only": int(valid.sum()),
                "current_valid_rate_reporting_only": float(valid.mean()),
                "current_mean_queen_count": float(states.sum(axis=1).mean()),
            }
        )

    summary, recomputed_best, _, selected = summarize_local_candidates(
        energy, best_states, n=n
    )
    if not np.array_equal(recomputed_best, best_energies):
        raise RuntimeError("annealed best-energy tracking failed recomputation")
    final_energies = np.asarray(energy.evaluate(states), dtype=np.float64)
    summary.update(
        {
            "inference_method": "local-annealed-single-site-gibbs",
            "chains": int(chains),
            "temperature_schedule": schedule.tolist(),
            "sweeps_per_temperature": int(sweeps_per_temperature),
            "total_sweeps_per_chain": int(total_sweeps),
            "seed": int(seed),
        }
    )
    return AnnealedInference(
        chain_best_states=best_states,
        chain_best_energies=best_energies,
        final_states=states.copy(),
        final_energies=final_energies,
        selected_index=selected,
        stages=stages,
        summary=summary,
    )


__all__ = [
    "AnnealedInference",
    "FixedTemperatureInference",
    "run_annealed_gibbs",
    "run_fixed_temperature_gibbs",
    "summarize_local_candidates",
]
