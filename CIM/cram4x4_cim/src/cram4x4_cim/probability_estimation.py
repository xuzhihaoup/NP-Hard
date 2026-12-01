"""Probability diagnostics for independent perturb-and-MAP block winners.

The real CIM backend may return many search rows for one programmed Ising
instance.  Those rows are *not* independent samples from the requested
distribution.  The probability protocol used here therefore accepts exactly
one categorical winner per independently perturbed block and gives every input
row one vote.  ``task_indices`` only describe which winners shared one remote
hardware submission; they are used for a cluster bootstrap and never reweight
the histogram.

The caller supplies the exactly enumerated categorical probabilities.  This
keeps the module independent of how those probabilities were obtained (for
example, ``exact_boltzmann_distribution``) and makes all comparisons explicit.
An ideal multinomial experiment with the same number of votes is simulated to
show how much TV/JS and marginal error would remain from finite sampling alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from statistics import NormalDist
from typing import Any

import numpy as np

from .energy import CategoricalEnergy


@dataclass(frozen=True)
class MonteCarloSummary:
    """Central tendency and equal-tailed interval across Monte Carlo repeats."""

    mean: float
    standard_deviation: float
    lower: float
    median: float
    upper: float


@dataclass(frozen=True)
class FiniteSampleBaseline:
    """Metrics obtained by exact multinomial sampling at the observed sample size."""

    sample_count: int
    replicates: int
    seed: int
    confidence_level: float
    metrics: dict[str, MonteCarloSummary]


@dataclass(frozen=True)
class ClusterBootstrapInterval:
    """Task-cluster bootstrap interval for the empirical target probability."""

    task_count: int
    replicates: int
    seed: int
    confidence_level: float
    lower: float
    median: float
    upper: float


@dataclass(frozen=True)
class StateMode:
    """One deterministic representative of a possibly tied distribution mode."""

    state_index: int
    state: tuple[int, ...]
    count: int
    empirical_probability: float
    exact_probability: float
    energy: float
    tied_state_count: int


@dataclass(frozen=True)
class ProbabilityHistogram:
    """Sparse observed histogram aligned to the exact C-order state space."""

    state_indices: np.ndarray
    states: np.ndarray
    counts: np.ndarray
    probabilities: np.ndarray
    exact_probabilities: np.ndarray
    energies: np.ndarray
    is_target: np.ndarray
    is_valid: np.ndarray | None

    def __post_init__(self) -> None:
        arrays = {
            "state_indices": np.asarray(self.state_indices, dtype=np.int64),
            "states": np.asarray(self.states, dtype=np.int64),
            "counts": np.asarray(self.counts, dtype=np.int64),
            "probabilities": np.asarray(self.probabilities, dtype=np.float64),
            "exact_probabilities": np.asarray(
                self.exact_probabilities, dtype=np.float64
            ),
            "energies": np.asarray(self.energies, dtype=np.float64),
            "is_target": np.asarray(self.is_target, dtype=bool),
        }
        length = len(arrays["state_indices"])
        if arrays["states"].ndim != 2 or arrays["states"].shape[0] != length:
            raise ValueError("histogram states must have shape (unique, variables)")
        for name, values in arrays.items():
            if name != "states" and values.shape != (length,):
                raise ValueError(f"histogram {name} must have shape ({length},)")
        if self.is_valid is not None:
            valid = np.asarray(self.is_valid, dtype=bool)
            if valid.shape != (length,):
                raise ValueError(f"histogram is_valid must have shape ({length},)")
            valid = np.array(valid, copy=True)
            valid.setflags(write=False)
            object.__setattr__(self, "is_valid", valid)
        for name, values in arrays.items():
            copied = np.array(values, copy=True)
            copied.setflags(write=False)
            object.__setattr__(self, name, copied)

    def dense_counts(self, state_count: int) -> np.ndarray:
        """Reconstruct counts aligned to all exact states."""

        if state_count < 1 or (
            len(self.state_indices) and int(self.state_indices.max()) >= state_count
        ):
            raise ValueError("state_count does not cover the sparse histogram")
        result = np.zeros(state_count, dtype=np.int64)
        result[self.state_indices] = self.counts
        return result

    def to_records(self) -> list[dict[str, Any]]:
        """Return strict-JSON-compatible observed-state records."""

        records: list[dict[str, Any]] = []
        for row in range(len(self.state_indices)):
            record: dict[str, Any] = {
                "state_index": int(self.state_indices[row]),
                "state": self.states[row].tolist(),
                "count": int(self.counts[row]),
                "probability": float(self.probabilities[row]),
                "exact_probability": float(self.exact_probabilities[row]),
                "energy": float(self.energies[row]),
                "is_target": bool(self.is_target[row]),
            }
            if self.is_valid is not None:
                record["is_valid"] = bool(self.is_valid[row])
            records.append(record)
        return records


@dataclass(frozen=True)
class PerturbedProbabilityAnalysis:
    """Probability estimate and exact finite-sample comparison."""

    sample_count: int
    state_count: int
    histogram: ProbabilityHistogram
    unique_states: int
    inverse_simpson: float
    entropy_nats: float
    total_variation: float
    jensen_shannon_nats: float
    exact_energy_mean: float
    empirical_energy_mean: float
    energy_mean_error: float
    unary_marginal_mae: float
    pair_marginal_mae: float
    empirical_mode: StateMode
    exact_mode: StateMode
    target_state_index: int | None
    target_count: int | None
    target_probability: float | None
    target_exact_probability: float | None
    target_wilson_interval: tuple[float, float] | None
    valid_count: int | None
    valid_probability: float | None
    valid_exact_probability: float | None
    finite_sample_baseline: FiniteSampleBaseline | None
    target_task_cluster_bootstrap: ClusterBootstrapInterval | None

    def to_dict(self) -> dict[str, Any]:
        """Return a strict-JSON-compatible compact representation."""

        result = _json_safe(asdict(self))
        # ``asdict`` includes NumPy arrays from the histogram.  Replace them by
        # sparse row records to make the alignment and one-vote counts explicit.
        result["histogram"] = self.histogram.to_records()
        json.dumps(result, allow_nan=False)
        return result


def analyze_perturbed_probability(
    energy: CategoricalEnergy,
    exact_probabilities: np.ndarray,
    observed_states: np.ndarray,
    *,
    target_state: np.ndarray | None = None,
    valid_state_mask: np.ndarray | None = None,
    task_indices: np.ndarray | None = None,
    seed: int = 0,
    baseline_replicates: int = 200,
    cluster_bootstrap_replicates: int = 2_000,
    confidence_level: float = 0.95,
) -> PerturbedProbabilityAnalysis:
    """Compare independent perturb-and-MAP winners with an exact distribution.

    Parameters
    ----------
    energy:
        Categorical energy over the free variables.  It supplies state energies
        and the pair list used for marginal diagnostics.
    exact_probabilities:
        Normalized probabilities in C-order lexicographic state order.  For
        ``n_values=4`` and two variables the order is ``00, 01, ..., 33``.
    observed_states:
        Shape ``(R, variables)``.  Each row must be the single winner from one
        independently perturbed block; consequently every row contributes one
        and only one histogram vote.
    target_state:
        Optional reference completion in the same free-variable encoding.
    valid_state_mask:
        Optional Boolean vector over the exact state space, for example the
        Sudoku-valid completions.  Both exact and empirical mass are reported.
    task_indices:
        Optional shape-``(R,)`` labels identifying the remote task that produced
        each block winner.  These labels are only used for a task-cluster
        bootstrap of target probability; they do not affect the histogram.
    """

    probabilities = _validate_exact_probabilities(energy, exact_probabilities)
    states = _enumerate_states(energy.n_variables, energy.n_values)
    energies = np.asarray(energy.evaluate(states), dtype=np.float64)
    observations = _validate_observations(energy, observed_states)
    sample_count = len(observations)
    state_count = len(states)

    observed_indices = np.ravel_multi_index(
        observations.T,
        dims=(energy.n_values,) * energy.n_variables,
    )
    # This bincount is the probability estimator: exactly one vote per supplied
    # block winner.  Remote task grouping deliberately does not appear here.
    counts = np.bincount(observed_indices, minlength=state_count).astype(np.int64)
    empirical = counts.astype(np.float64) / sample_count
    positive = np.flatnonzero(counts)

    if not isinstance(baseline_replicates, (int, np.integer)) or baseline_replicates < 0:
        raise ValueError("baseline_replicates must be a nonnegative integer")
    if (
        not isinstance(cluster_bootstrap_replicates, (int, np.integer))
        or cluster_bootstrap_replicates < 0
    ):
        raise ValueError(
            "cluster_bootstrap_replicates must be a nonnegative integer"
        )
    if not 0.0 < confidence_level < 1.0 or not np.isfinite(confidence_level):
        raise ValueError("confidence_level must be finite and strictly between 0 and 1")

    target_index: int | None = None
    target_count: int | None = None
    target_probability: float | None = None
    target_exact_probability: float | None = None
    target_wilson: tuple[float, float] | None = None
    target_hits: np.ndarray | None = None
    if target_state is not None:
        target = np.asarray(target_state, dtype=np.int64).reshape(-1)
        if target.shape != (energy.n_variables,) or np.any(
            (target < 0) | (target >= energy.n_values)
        ):
            raise ValueError("target_state has the wrong shape or categorical range")
        target_index = int(
            np.ravel_multi_index(
                target,
                dims=(energy.n_values,) * energy.n_variables,
            )
        )
        target_count = int(counts[target_index])
        target_probability = float(empirical[target_index])
        target_exact_probability = float(probabilities[target_index])
        target_wilson = _wilson_interval(
            target_count, sample_count, confidence_level
        )
        target_hits = observed_indices == target_index

    valid_mask: np.ndarray | None = None
    valid_count: int | None = None
    valid_probability: float | None = None
    valid_exact_probability: float | None = None
    if valid_state_mask is not None:
        valid_mask = np.asarray(valid_state_mask)
        if valid_mask.dtype != np.bool_ or valid_mask.shape != (state_count,):
            raise ValueError(
                f"valid_state_mask must be Boolean with shape ({state_count},)"
            )
        valid_count = int(counts[valid_mask].sum())
        valid_probability = float(empirical[valid_mask].sum())
        valid_exact_probability = float(probabilities[valid_mask].sum())

    tasks: np.ndarray | None = None
    if task_indices is not None:
        tasks = np.asarray(task_indices)
        if tasks.ndim != 1 or tasks.shape != (sample_count,):
            raise ValueError(
                f"task_indices must have shape ({sample_count},), got {tasks.shape}"
            )

    exact_unary, exact_pair = _marginals(
        states, probabilities, energy.pairs, energy.n_values
    )
    empirical_unary, empirical_pair = _marginals(
        states[positive], empirical[positive], energy.pairs, energy.n_values
    )

    empirical_entropy = _entropy(empirical)
    empirical_inverse_simpson = float(1.0 / np.square(empirical).sum())
    exact_energy_mean = float(np.dot(probabilities, energies))
    empirical_energy_mean = float(np.dot(empirical, energies))

    empirical_mode_index = int(np.argmax(counts))
    exact_mode_index = int(np.argmax(probabilities))
    empirical_max = int(counts[empirical_mode_index])
    exact_max = float(probabilities[exact_mode_index])
    empirical_mode = _state_mode(
        empirical_mode_index,
        states,
        counts,
        empirical,
        probabilities,
        energies,
        tied_state_count=int(np.count_nonzero(counts == empirical_max)),
    )
    exact_mode = _state_mode(
        exact_mode_index,
        states,
        counts,
        empirical,
        probabilities,
        energies,
        tied_state_count=int(
            np.count_nonzero(
                np.isclose(probabilities, exact_max, rtol=0.0, atol=1e-15)
            )
        ),
    )

    histogram = ProbabilityHistogram(
        state_indices=positive,
        states=states[positive],
        counts=counts[positive],
        probabilities=empirical[positive],
        exact_probabilities=probabilities[positive],
        energies=energies[positive],
        is_target=(positive == target_index)
        if target_index is not None
        else np.zeros(len(positive), dtype=bool),
        is_valid=valid_mask[positive] if valid_mask is not None else None,
    )

    seed_sequence = np.random.SeedSequence(int(seed))
    baseline_seed_sequence, bootstrap_seed_sequence = seed_sequence.spawn(2)
    baseline_seed = int(baseline_seed_sequence.generate_state(1, dtype=np.uint64)[0])
    bootstrap_seed = int(bootstrap_seed_sequence.generate_state(1, dtype=np.uint64)[0])
    baseline = None
    if baseline_replicates:
        baseline = _finite_sample_baseline(
            states=states,
            energies=energies,
            exact_probabilities=probabilities,
            exact_energy_mean=exact_energy_mean,
            exact_unary=exact_unary,
            exact_pair=exact_pair,
            pairs=energy.pairs,
            n_values=energy.n_values,
            sample_count=sample_count,
            target_index=target_index,
            valid_mask=valid_mask,
            replicates=int(baseline_replicates),
            seed=baseline_seed,
            confidence_level=float(confidence_level),
        )

    cluster_interval = None
    if tasks is not None and target_hits is not None and cluster_bootstrap_replicates:
        cluster_interval = _task_cluster_bootstrap(
            target_hits,
            tasks,
            replicates=int(cluster_bootstrap_replicates),
            seed=bootstrap_seed,
            confidence_level=float(confidence_level),
        )

    result = PerturbedProbabilityAnalysis(
        sample_count=sample_count,
        state_count=state_count,
        histogram=histogram,
        unique_states=len(positive),
        inverse_simpson=empirical_inverse_simpson,
        entropy_nats=empirical_entropy,
        total_variation=_total_variation(probabilities, empirical),
        jensen_shannon_nats=_jensen_shannon(probabilities, empirical),
        exact_energy_mean=exact_energy_mean,
        empirical_energy_mean=empirical_energy_mean,
        energy_mean_error=empirical_energy_mean - exact_energy_mean,
        unary_marginal_mae=float(np.mean(np.abs(empirical_unary - exact_unary))),
        pair_marginal_mae=float(np.mean(np.abs(empirical_pair - exact_pair)))
        if len(energy.pairs)
        else 0.0,
        empirical_mode=empirical_mode,
        exact_mode=exact_mode,
        target_state_index=target_index,
        target_count=target_count,
        target_probability=target_probability,
        target_exact_probability=target_exact_probability,
        target_wilson_interval=target_wilson,
        valid_count=valid_count,
        valid_probability=valid_probability,
        valid_exact_probability=valid_exact_probability,
        finite_sample_baseline=baseline,
        target_task_cluster_bootstrap=cluster_interval,
    )
    # Keep strict JSON as part of the public contract.
    result.to_dict()
    return result


def _validate_exact_probabilities(
    energy: CategoricalEnergy, exact_probabilities: np.ndarray
) -> np.ndarray:
    state_count = energy.n_values**energy.n_variables
    probabilities = np.asarray(exact_probabilities, dtype=np.float64)
    if probabilities.shape != (state_count,):
        raise ValueError(
            f"exact_probabilities must have shape ({state_count},), "
            f"got {probabilities.shape}"
        )
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("exact_probabilities must be finite, nonnegative, and sum to one")
    return np.array(probabilities, copy=True)


def _validate_observations(
    energy: CategoricalEnergy, observed_states: np.ndarray
) -> np.ndarray:
    observations = np.asarray(observed_states, dtype=np.int64)
    if observations.ndim != 2 or observations.shape[1:] != (energy.n_variables,):
        raise ValueError(
            f"observed_states must have shape (samples, {energy.n_variables})"
        )
    if len(observations) == 0:
        raise ValueError("observed_states must contain at least one block winner")
    if np.any((observations < 0) | (observations >= energy.n_values)):
        raise ValueError("observed_states contain an out-of-range categorical value")
    return observations


def _enumerate_states(n_variables: int, n_values: int) -> np.ndarray:
    state_count = n_values**n_variables
    return np.stack(
        np.unravel_index(np.arange(state_count), (n_values,) * n_variables),
        axis=1,
    ).astype(np.int64, copy=False)


def _marginals(
    states: np.ndarray,
    weights: np.ndarray,
    pairs: np.ndarray,
    n_values: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_variables = states.shape[1]
    unary = np.zeros((n_variables, n_values), dtype=np.float64)
    for variable in range(n_variables):
        np.add.at(unary[variable], states[:, variable], weights)
    pair = np.zeros((len(pairs), n_values, n_values), dtype=np.float64)
    for edge, (left, right) in enumerate(pairs):
        np.add.at(
            pair[edge],
            (states[:, int(left)], states[:, int(right)]),
            weights,
        )
    return unary, pair


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities > 0
    return float(-np.sum(probabilities[positive] * np.log(probabilities[positive])))


def _total_variation(left: np.ndarray, right: np.ndarray) -> float:
    return float(0.5 * np.abs(left - right).sum())


def _jensen_shannon(left: np.ndarray, right: np.ndarray) -> float:
    mixture = 0.5 * (left + right)
    left_positive = left > 0
    right_positive = right > 0
    left_kl = np.sum(
        left[left_positive] * np.log(left[left_positive] / mixture[left_positive])
    )
    right_kl = np.sum(
        right[right_positive] * np.log(right[right_positive] / mixture[right_positive])
    )
    return float(0.5 * (left_kl + right_kl))


def _state_mode(
    index: int,
    states: np.ndarray,
    counts: np.ndarray,
    empirical: np.ndarray,
    exact: np.ndarray,
    energies: np.ndarray,
    *,
    tied_state_count: int,
) -> StateMode:
    return StateMode(
        state_index=index,
        state=tuple(int(value) for value in states[index]),
        count=int(counts[index]),
        empirical_probability=float(empirical[index]),
        exact_probability=float(exact[index]),
        energy=float(energies[index]),
        tied_state_count=tied_state_count,
    )


def _finite_sample_baseline(
    *,
    states: np.ndarray,
    energies: np.ndarray,
    exact_probabilities: np.ndarray,
    exact_energy_mean: float,
    exact_unary: np.ndarray,
    exact_pair: np.ndarray,
    pairs: np.ndarray,
    n_values: int,
    sample_count: int,
    target_index: int | None,
    valid_mask: np.ndarray | None,
    replicates: int,
    seed: int,
    confidence_level: float,
) -> FiniteSampleBaseline:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        "unique_states": [],
        "inverse_simpson": [],
        "entropy_nats": [],
        "total_variation": [],
        "jensen_shannon_nats": [],
        "energy_mean": [],
        "absolute_energy_mean_error": [],
        "unary_marginal_mae": [],
        "pair_marginal_mae": [],
    }
    if target_index is not None:
        values["target_probability"] = []
    if valid_mask is not None:
        values["valid_probability"] = []

    for _ in range(replicates):
        sampled_indices = rng.choice(
            len(states), size=sample_count, replace=True, p=exact_probabilities
        )
        counts = np.bincount(sampled_indices, minlength=len(states)).astype(np.int64)
        empirical = counts.astype(np.float64) / sample_count
        positive = np.flatnonzero(counts)
        unary, pair = _marginals(
            states[positive], empirical[positive], pairs, n_values
        )
        energy_mean = float(energies[sampled_indices].mean())
        values["unique_states"].append(float(len(positive)))
        values["inverse_simpson"].append(float(1.0 / np.square(empirical).sum()))
        values["entropy_nats"].append(_entropy(empirical))
        values["total_variation"].append(
            _total_variation(exact_probabilities, empirical)
        )
        values["jensen_shannon_nats"].append(
            _jensen_shannon(exact_probabilities, empirical)
        )
        values["energy_mean"].append(energy_mean)
        values["absolute_energy_mean_error"].append(
            abs(energy_mean - exact_energy_mean)
        )
        values["unary_marginal_mae"].append(
            float(np.mean(np.abs(unary - exact_unary)))
        )
        values["pair_marginal_mae"].append(
            float(np.mean(np.abs(pair - exact_pair))) if len(pairs) else 0.0
        )
        if target_index is not None:
            values["target_probability"].append(float(empirical[target_index]))
        if valid_mask is not None:
            values["valid_probability"].append(float(empirical[valid_mask].sum()))

    metrics = {
        name: _monte_carlo_summary(data, confidence_level)
        for name, data in values.items()
    }
    return FiniteSampleBaseline(
        sample_count=sample_count,
        replicates=replicates,
        seed=seed,
        confidence_level=confidence_level,
        metrics=metrics,
    )


def _task_cluster_bootstrap(
    target_hits: np.ndarray,
    task_indices: np.ndarray,
    *,
    replicates: int,
    seed: int,
    confidence_level: float,
) -> ClusterBootstrapInterval:
    unique_tasks, inverse = np.unique(task_indices, return_inverse=True)
    task_count = len(unique_tasks)
    if task_count < 1:
        raise ValueError("task_indices must identify at least one task")
    cluster_sizes = np.bincount(inverse, minlength=task_count).astype(np.int64)
    cluster_hits = np.bincount(
        inverse, weights=target_hits.astype(np.float64), minlength=task_count
    )
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        selected = rng.integers(0, task_count, size=task_count)
        estimates[replicate] = float(
            cluster_hits[selected].sum() / cluster_sizes[selected].sum()
        )
    lower_q = (1.0 - confidence_level) / 2.0
    lower, median, upper = np.quantile(
        estimates, [lower_q, 0.5, 1.0 - lower_q]
    )
    return ClusterBootstrapInterval(
        task_count=task_count,
        replicates=replicates,
        seed=seed,
        confidence_level=confidence_level,
        lower=float(lower),
        median=float(median),
        upper=float(upper),
    )


def _wilson_interval(
    successes: int, trials: int, confidence_level: float
) -> tuple[float, float]:
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    probability = successes / trials
    denominator = 1.0 + z * z / trials
    center = (probability + z * z / (2.0 * trials)) / denominator
    half_width = (
        z
        * np.sqrt(
            probability * (1.0 - probability) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return float(max(0.0, center - half_width)), float(min(1.0, center + half_width))


def _monte_carlo_summary(
    values: list[float], confidence_level: float
) -> MonteCarloSummary:
    array = np.asarray(values, dtype=np.float64)
    lower_q = (1.0 - confidence_level) / 2.0
    lower, median, upper = np.quantile(
        array, [lower_q, 0.5, 1.0 - lower_q]
    )
    return MonteCarloSummary(
        mean=float(array.mean()),
        standard_deviation=float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        lower=float(lower),
        median=float(median),
        upper=float(upper),
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
