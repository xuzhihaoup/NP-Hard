"""Moment-matching training for the fully visible binary N-Queens model.

The N-Queens rules are used only to validate the positive data and to report
metrics. Every retained binary state contributes to the model expectation with
the sampler-supplied probability weight, including illegal boards.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Protocol

import numpy as np
import torch

from .energy import BinaryBM, BinaryEnergy
from .evaluation import conflict_components, empirical_diversity, mode_coverage
from .problem import is_valid_board


class BinarySampleBatchLike(Protocol):
    states: np.ndarray
    sample_weights: np.ndarray | None
    diagnostics: dict[str, Any]


class BinaryNegativeSampler(Protocol):
    def sample(
        self,
        energy: BinaryEnergy,
        *,
        perturbations: int,
        temperature: float,
        rng: np.random.Generator,
        step: int,
    ) -> BinarySampleBatchLike: ...


class MetricLogger(Protocol):
    """Minimal interface implemented by W&B runs and lightweight test loggers."""

    def log(self, metrics: dict[str, float | int], *, step: int) -> None: ...


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 20
    perturbations_per_step: int = 104
    temperature: float = 1.0
    learning_rate: float = 0.03
    l2: float = 0.0
    gradient_clip: float = 5.0
    parameter_clip: float = 4.0
    seed: int = 20261209


@dataclass(frozen=True)
class TrainingResult:
    history: list[dict[str, Any]]
    seconds: float
    complete: bool


def _pairs_numpy(model: BinaryBM) -> np.ndarray:
    pairs = np.asarray(model.pairs.detach().cpu(), dtype=np.int64)
    if pairs.ndim != 2:
        raise ValueError("model.pairs must be a rank-2 tensor")
    if pairs.shape[0] == 2:
        pairs = pairs.T
    if pairs.shape != (model.K.numel(), 2):
        raise ValueError("model.pairs does not match K")
    return pairs


def _moments(
    states: np.ndarray,
    pairs: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 2 or len(values) < 1:
        raise ValueError("states must be a nonempty rank-2 array")
    if np.any((values != 0.0) & (values != 1.0)):
        raise ValueError("binary states must contain only 0 and 1")
    if weights is None:
        sample_weights = np.full(len(values), 1.0 / len(values), dtype=np.float64)
    else:
        sample_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if (
            len(sample_weights) != len(values)
            or not np.isfinite(sample_weights).all()
            or np.any(sample_weights < 0)
            or not np.isclose(sample_weights.sum(), 1.0, atol=1e-12, rtol=0.0)
        ):
            raise ValueError("weights must be finite, nonnegative, and sum to one")
    unary = sample_weights @ values
    pair = sample_weights @ (
        values[:, pairs[:, 0]] * values[:, pairs[:, 1]]
    )
    return pair, unary


def _parameter_norm(model: BinaryBM) -> float:
    return math.sqrt(
        sum(
            float(torch.sum(parameter.detach() ** 2))
            for parameter in model.parameters()
        )
    )


def _sampler_signature(sampler: BinaryNegativeSampler) -> dict[str, Any]:
    """Capture public settings that must remain identical across resume."""

    names = (
        "reference_spins",
        "synchronization_penalty",
        "unary_scale",
        "pairwise_scale",
        "quantization_scale",
        "quantization_scale_ceiling",
        "sample_number",
        "max_physical_spins",
        "requested_device_profile",
        "task_mode",
        "candidate_policy",
        "task_prefix",
        "maximum_remote_tasks",
        "chains",
        "initial_burn_in_sweeps",
        "adaptation_sweeps",
        "samples_per_chain",
        "thinning_sweeps",
        "random_scan",
    )
    signature: dict[str, Any] = {"type": type(sampler).__qualname__}
    for name in names:
        if hasattr(sampler, name):
            value = getattr(sampler, name)
            if isinstance(value, np.generic):
                value = value.item()
            signature[name] = value
    backend = getattr(sampler, "backend", None)
    if backend is not None:
        signature["backend_type"] = type(backend).__qualname__
        if hasattr(backend, "project_no"):
            signature["project_no"] = getattr(backend, "project_no")
    json.dumps(signature, ensure_ascii=False, allow_nan=False)
    return signature


def _sampler_state_dict(sampler: BinaryNegativeSampler) -> dict[str, Any] | None:
    """Return optional state needed to resume a persistent sampler exactly."""

    state_dict = getattr(sampler, "state_dict", None)
    if state_dict is None:
        return None
    state = state_dict()
    if state is not None and not isinstance(state, dict):
        raise TypeError("sampler.state_dict() must return a dict or None")
    return state


def _load_sampler_state_dict(
    sampler: BinaryNegativeSampler,
    state: dict[str, Any] | None,
) -> None:
    """Restore a persistent sampler, rejecting unsupported saved state."""

    load_state_dict = getattr(sampler, "load_state_dict", None)
    if state is None:
        return
    if load_state_dict is None:
        raise ValueError("checkpoint contains state for a stateless sampler")
    load_state_dict(state)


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


def _mean_energy(
    energy: BinaryEnergy,
    states: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    values = np.asarray(energy.evaluate(states), dtype=np.float64)
    if weights is None:
        return float(values.mean())
    return float(np.asarray(weights, dtype=np.float64) @ values)


def _normalized_sample_weights(
    sampled: BinarySampleBatchLike,
    sample_count: int,
) -> np.ndarray:
    """Use sampler distribution weights, falling back to uniform rows."""

    raw = getattr(sampled, "sample_weights", None)
    if raw is None:
        return np.full(sample_count, 1.0 / sample_count, dtype=np.float64)
    weights = np.asarray(raw, dtype=np.float64).reshape(-1)
    if (
        weights.shape != (sample_count,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0)
    ):
        raise RuntimeError(
            "negative sampler weights must be finite, nonnegative, and sum to one"
        )
    return weights


def _weighted_state_diversity(
    states: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float | int]:
    """Diversity of the weighted distribution used by moment matching."""

    _, inverse = np.unique(states, axis=0, return_inverse=True)
    probabilities = np.bincount(inverse, weights=weights)
    probabilities = probabilities[probabilities > 0]
    return {
        "unique_state_count": int(len(probabilities)),
        "entropy_nats": float(
            -np.sum(probabilities * np.log(probabilities))
        ),
        "inverse_simpson": float(1.0 / np.square(probabilities).sum()),
        "maximum_state_frequency": float(probabilities.max()),
    }


def binary_pseudolikelihood_nll(
    energy: BinaryEnergy,
    states: np.ndarray,
    *,
    temperature: float = 1.0,
) -> float:
    """Return exact mean -log p(x_i | x_-i) over boards and binary cells.

    This conditional objective is tractable for a dense binary pair energy and
    does not require the global partition function.
    """

    values = np.asarray(states, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != energy.n_bits
        or len(values) < 1
        or np.any((values != 0.0) & (values != 1.0))
    ):
        raise ValueError("states must be a nonempty binary matrix matching energy")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    coupling = np.zeros((energy.n_bits, energy.n_bits), dtype=np.float64)
    if len(energy.pairs):
        left, right = energy.pairs.T
        coupling[left, right] = energy.pair_costs
        coupling[right, left] = energy.pair_costs
    # delta[b,i] = E(x_i=1,x_-i)-E(x_i=0,x_-i).
    delta = energy.unary[None, :] + values @ coupling
    signed_delta = (2.0 * values - 1.0) * delta / temperature
    return float(np.logaddexp(0.0, signed_delta).mean())


def flatten_numeric_metrics(
    payload: dict[str, Any],
    *,
    prefix: str = "",
) -> dict[str, float | int]:
    """Flatten nested scalar metrics while skipping arrays and evidence blobs."""

    flattened: dict[str, float | int] = {}
    for key, value in payload.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(flatten_numeric_metrics(value, prefix=name))
        elif isinstance(value, (bool, np.bool_)):
            flattened[name] = int(value)
        elif isinstance(value, (int, np.integer)):
            flattened[name] = int(value)
        elif isinstance(value, (float, np.floating)) and np.isfinite(value):
            flattened[name] = float(value)
    return flattened


def _checkpoint_payload(
    *,
    model: BinaryBM,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
    config: TrainingConfig,
    sampler_signature: dict[str, Any],
    metadata: dict[str, Any],
    step: int,
    history: list[dict[str, Any]],
    seconds: float,
    remote_tasks_used: int,
    sampler_state: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "K": model.K.detach().cpu(),
        "B": model.B.detach().cpu(),
        "optimizer": optimizer.state_dict(),
        "rng_state": rng.bit_generator.state,
        "config": asdict(config),
        "sampler_signature": sampler_signature,
        "metadata": metadata,
        "n": int(model.n),
        "step": int(step),
        "history": history,
        "seconds": float(seconds),
        "remote_tasks_used": int(remote_tasks_used),
        "sampler_state": sampler_state,
    }


def train(
    model: BinaryBM,
    positive_solutions: np.ndarray,
    sampler: BinaryNegativeSampler,
    output_dir: str | Path,
    config: TrainingConfig = TrainingConfig(),
    *,
    resume: bool = False,
    max_steps_this_invocation: int | None = None,
    metadata: dict[str, Any] | None = None,
    metric_logger: MetricLogger | None = None,
) -> TrainingResult:
    """Train from zero or resume an exact checkpoint.

    The gradient is positive moment minus negative moment. Since Adam performs
    gradient descent, features overrepresented by the negative phase acquire a
    larger positive energy cost.
    """

    finite = (
        config.temperature,
        config.learning_rate,
        config.l2,
        config.gradient_clip,
        config.parameter_clip,
    )
    if (
        config.steps < 1
        or config.perturbations_per_step < 1
        or not all(np.isfinite(value) for value in finite)
        or config.temperature <= 0
        or config.learning_rate <= 0
        or config.l2 < 0
        or config.gradient_clip <= 0
        or config.parameter_clip <= 0
    ):
        raise ValueError("invalid training steps, rates, or clip limits")
    if max_steps_this_invocation is not None and max_steps_this_invocation < 1:
        raise ValueError("max_steps_this_invocation must be positive or None")

    positives = np.asarray(positive_solutions, dtype=np.int8)
    width = int(model.n) ** 2
    if (
        positives.ndim != 2
        or positives.shape[1] != width
        or len(positives) < 1
        or np.any((positives != 0) & (positives != 1))
    ):
        raise ValueError(f"positive_solutions must have shape (batch,{width})")
    if any(not is_valid_board(board, int(model.n)) for board in positives):
        raise ValueError("positive_solutions contains an invalid N-Queens board")

    run_metadata = {} if metadata is None else dict(metadata)
    json.dumps(run_metadata, ensure_ascii=False, allow_nan=False)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    latest = checkpoints / "latest.pt"
    if latest.exists() != resume:
        raise ValueError(
            "resume=True requires checkpoints/latest.pt; a new run requires it absent"
        )
    if not resume and (
        bool(torch.count_nonzero(model.K)) or bool(torch.count_nonzero(model.B))
    ):
        raise ValueError("a new N-Queens training run must start from exact-zero K/B")

    pairs = _pairs_numpy(model)
    positive_pair, positive_unary = _moments(positives, pairs)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(config.seed)
    signature = _sampler_signature(sampler)
    history: list[dict[str, Any]] = []
    start_step = 0
    previous_seconds = 0.0
    if resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if int(saved.get("n", -1)) != int(model.n):
            raise ValueError("resume checkpoint uses a different board size")
        saved_config = dict(saved["config"])
        for key, value in asdict(config).items():
            if key != "steps" and saved_config.get(key) != value:
                raise ValueError(f"resume config mismatch for {key}")
        if config.steps < int(saved["step"]) + 1:
            raise ValueError("configured steps precede the saved checkpoint")
        if saved.get("sampler_signature") != signature:
            raise ValueError("resume sampler configuration mismatch")
        if saved.get("metadata", {}) != run_metadata:
            raise ValueError("resume metadata mismatch")
        with torch.no_grad():
            model.K.copy_(saved["K"])
            model.B.copy_(saved["B"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng_state"]
        history = list(saved["history"])
        start_step = int(saved["step"]) + 1
        previous_seconds = float(saved.get("seconds", 0.0))
        if hasattr(sampler, "remote_tasks_used"):
            sampler.remote_tasks_used = int(saved.get("remote_tasks_used", 0))
        _load_sampler_state_dict(sampler, saved.get("sampler_state"))
    else:
        initial = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            rng=rng,
            config=config,
            sampler_signature=signature,
            metadata=run_metadata,
            step=-1,
            history=history,
            seconds=0.0,
            remote_tasks_used=int(getattr(sampler, "remote_tasks_used", 0)),
            sampler_state=_sampler_state_dict(sampler),
        )
        _atomic_torch_save(initial, checkpoints / "initial.pt")
        _atomic_torch_save(initial, latest)

    stop_step = config.steps
    if max_steps_this_invocation is not None:
        stop_step = min(stop_step, start_step + max_steps_this_invocation)
    started = time.perf_counter()
    for step in range(start_step, stop_step):
        energy_before = model.to_binary_energy()
        positive_pseudolikelihood_before = binary_pseudolikelihood_nll(
            energy_before,
            positives,
            temperature=config.temperature,
        )
        sampled = sampler.sample(
            energy_before,
            perturbations=config.perturbations_per_step,
            temperature=config.temperature,
            rng=rng,
            step=step,
        )
        negatives = np.asarray(sampled.states, dtype=np.int8)
        if (
            negatives.ndim != 2
            or negatives.shape[1] != width
            or len(negatives) < 1
            or np.any((negatives != 0) & (negatives != 1))
        ):
            raise RuntimeError(
                "negative sampler must return a nonempty binary state matrix"
            )
        negative_weights = _normalized_sample_weights(sampled, len(negatives))
        # Deliberately no N-Queens legality filter here.
        negative_pair, negative_unary = _moments(
            negatives, pairs, weights=negative_weights
        )
        pair_gradient = (positive_pair - negative_pair) / config.temperature
        unary_gradient = (positive_unary - negative_unary) / config.temperature
        optimizer.zero_grad(set_to_none=True)
        model.K.grad = torch.as_tensor(
            pair_gradient, dtype=model.K.dtype, device=model.K.device
        )
        model.B.grad = torch.as_tensor(
            unary_gradient, dtype=model.B.dtype, device=model.B.device
        )
        if config.l2:
            model.K.grad.add_(model.K.detach(), alpha=config.l2)
            model.B.grad.add_(model.B.detach(), alpha=config.l2)
        gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip
            )
        )
        optimizer.step()
        with torch.no_grad():
            model.K.clamp_(-config.parameter_clip, config.parameter_clip)
            model.B.clamp_(-config.parameter_clip, config.parameter_clip)

        validity = np.asarray(
            [is_valid_board(board, int(model.n)) for board in negatives],
            dtype=bool,
        )
        conflicts = conflict_components(negatives, int(model.n))
        conflict_counts = np.asarray(
            conflicts["total_attack_pairs"], dtype=np.int64
        )
        raw_diversity = empirical_diversity(negatives)
        diversity = _weighted_state_diversity(negatives, negative_weights)
        coverage = mode_coverage(
            positives,
            negatives,
            n=int(model.n),
        )
        elapsed = previous_seconds + time.perf_counter() - started
        diagnostics = dict(getattr(sampled, "diagnostics", {}))
        positive_energies_before = np.asarray(
            energy_before.evaluate(positives), dtype=np.float64
        )
        empty = np.zeros(width, dtype=np.int8)
        empty_energy_before = float(energy_before.evaluate(empty))
        positive_mean_energy = float(positive_energies_before.mean())
        negative_mean_energy = _mean_energy(
            energy_before, negatives, negative_weights
        )
        negative_unique_states = int(len(np.unique(negatives, axis=0)))
        energy_after = model.to_binary_energy()
        positive_energies_after = np.asarray(
            energy_after.evaluate(positives), dtype=np.float64
        )
        empty_energy_after = float(energy_after.evaluate(empty))
        metric: dict[str, Any] = {
            "step": step,
            "positive_samples": int(len(positives)),
            "negative_samples": int(len(negatives)),
            "negative_weight_effective_rows": float(
                1.0 / np.square(negative_weights).sum()
            ),
            "negative_unique_states": negative_unique_states,
            "negative_unique_ratio": float(
                negative_unique_states / len(negatives)
            ),
            "positive_mean_energy_before_update": positive_mean_energy,
            "negative_mean_energy_before_update": negative_mean_energy,
            "energy_gap_positive_minus_negative_before_update": float(
                positive_mean_energy - negative_mean_energy
            ),
            "positive_minimum_energy_before_update": float(
                positive_energies_before.min()
            ),
            "positive_maximum_energy_before_update": float(
                positive_energies_before.max()
            ),
            "empty_energy_before_update": empty_energy_before,
            "minimum_legal_minus_empty_energy_before_update": float(
                positive_energies_before.min() - empty_energy_before
            ),
            "mean_legal_minus_empty_energy_before_update": float(
                positive_energies_before.mean() - empty_energy_before
            ),
            "positive_minimum_energy_after_update": float(
                positive_energies_after.min()
            ),
            "positive_mean_energy_after_update": float(
                positive_energies_after.mean()
            ),
            "positive_maximum_energy_after_update": float(
                positive_energies_after.max()
            ),
            "empty_energy_after_update": empty_energy_after,
            "minimum_legal_minus_empty_energy_after_update": float(
                positive_energies_after.min() - empty_energy_after
            ),
            "mean_legal_minus_empty_energy_after_update": float(
                positive_energies_after.mean() - empty_energy_after
            ),
            "positive_pseudolikelihood_nll_before_update": (
                positive_pseudolikelihood_before
            ),
            "positive_pseudolikelihood_nll_after_update": (
                binary_pseudolikelihood_nll(
                    energy_after,
                    positives,
                    temperature=config.temperature,
                )
            ),
            "unary_moment_mae": float(
                np.mean(np.abs(positive_unary - negative_unary))
            ),
            "pair_moment_mae": float(
                np.mean(np.abs(positive_pair - negative_pair))
            ),
            "gradient_norm_before_clip": gradient_norm,
            "parameter_norm_after_update": _parameter_norm(model),
            "K_norm_after_update": float(
                torch.linalg.vector_norm(model.K.detach()).cpu()
            ),
            "B_norm_after_update": float(
                torch.linalg.vector_norm(model.B.detach()).cpu()
            ),
            "maximum_absolute_K_after_update": float(
                model.K.detach().abs().max().cpu()
            ),
            "maximum_absolute_B_after_update": float(
                model.B.detach().abs().max().cpu()
            ),
            "negative_valid_rate_reporting_only": float(
                negative_weights @ validity.astype(np.float64)
            ),
            "negative_valid_count_reporting_only": int(validity.sum()),
            "negative_mean_queen_count": float(
                negative_weights @ negatives.sum(axis=1)
            ),
            "negative_minimum_queen_count": int(negatives.sum(axis=1).min()),
            "negative_maximum_queen_count": int(negatives.sum(axis=1).max()),
            "negative_mean_attack_pairs": float(
                negative_weights @ conflict_counts
            ),
            "negative_minimum_attack_pairs": int(conflict_counts.min()),
            "negative_maximum_attack_pairs": int(conflict_counts.max()),
            "negative_mean_row_attack_pairs": float(
                negative_weights @ np.asarray(conflicts["row_attack_pairs"])
            ),
            "negative_minimum_row_attack_pairs": int(
                np.asarray(conflicts["row_attack_pairs"]).min()
            ),
            "negative_maximum_row_attack_pairs": int(
                np.asarray(conflicts["row_attack_pairs"]).max()
            ),
            "negative_mean_column_attack_pairs": float(
                negative_weights @ np.asarray(conflicts["column_attack_pairs"])
            ),
            "negative_minimum_column_attack_pairs": int(
                np.asarray(conflicts["column_attack_pairs"]).min()
            ),
            "negative_maximum_column_attack_pairs": int(
                np.asarray(conflicts["column_attack_pairs"]).max()
            ),
            "negative_mean_descending_diagonal_attack_pairs": float(
                negative_weights
                @ np.asarray(conflicts["descending_diagonal_attack_pairs"])
            ),
            "negative_minimum_descending_diagonal_attack_pairs": int(
                np.asarray(
                    conflicts["descending_diagonal_attack_pairs"]
                ).min()
            ),
            "negative_maximum_descending_diagonal_attack_pairs": int(
                np.asarray(
                    conflicts["descending_diagonal_attack_pairs"]
                ).max()
            ),
            "negative_mean_ascending_diagonal_attack_pairs": float(
                negative_weights
                @ np.asarray(conflicts["ascending_diagonal_attack_pairs"])
            ),
            "negative_minimum_ascending_diagonal_attack_pairs": int(
                np.asarray(
                    conflicts["ascending_diagonal_attack_pairs"]
                ).min()
            ),
            "negative_maximum_ascending_diagonal_attack_pairs": int(
                np.asarray(
                    conflicts["ascending_diagonal_attack_pairs"]
                ).max()
            ),
            "negative_duplicate_rate": float(raw_diversity["duplicate_rate"]),
            "negative_entropy_nats": float(diversity["entropy_nats"]),
            "negative_inverse_simpson": float(diversity["inverse_simpson"]),
            "negative_maximum_state_frequency": float(
                diversity["maximum_state_frequency"]
            ),
            "negative_covered_labelled_modes": int(
                coverage["covered_labelled_modes"]
            ),
            "negative_labelled_mode_coverage_rate": float(
                coverage["labelled_mode_coverage_rate"]
            ),
            "negative_covered_fundamental_classes": int(
                coverage["covered_fundamental_classes"]
            ),
            "negative_fundamental_class_coverage_rate": float(
                coverage["fundamental_class_coverage_rate"]
            ),
            "negative_other_count_reporting_only": int(
                coverage["other_count"]
            ),
            "sampler": diagnostics,
            "remote_tasks_used": int(getattr(sampler, "remote_tasks_used", 0)),
            "elapsed_seconds": elapsed,
        }
        history.append(metric)
        payload = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            rng=rng,
            config=config,
            sampler_signature=signature,
            metadata=run_metadata,
            step=step,
            history=history,
            seconds=elapsed,
            remote_tasks_used=int(getattr(sampler, "remote_tasks_used", 0)),
            sampler_state=_sampler_state_dict(sampler),
        )
        _atomic_torch_save(payload, checkpoints / f"step_{step:04d}.pt")
        _atomic_torch_save(payload, latest)
        _atomic_json(
            {
                "status": (
                    "complete" if step + 1 == config.steps else "checkpointed"
                ),
                "completed_steps": step + 1,
                "configured_steps": config.steps,
                "latest_checkpoint": str(latest.resolve()),
                "remote_tasks_used": int(
                    getattr(sampler, "remote_tasks_used", 0)
                ),
                "seconds": elapsed,
            },
            output / "progress.json",
        )
        # Logging happens only after the complete checkpoint/progress commit.
        # A resumed invocation starts at the next step, so accepted steps are
        # never emitted twice by this training loop.
        if metric_logger is not None:
            metric_logger.log(
                flatten_numeric_metrics(metric),
                step=step,
            )

    seconds = previous_seconds + time.perf_counter() - started
    complete = len(history) == config.steps
    if complete:
        _atomic_json(
            {
                "status": "complete",
                "n": int(model.n),
                "steps": len(history),
                "history": history,
                "seconds": seconds,
                "remote_tasks_used": int(
                    getattr(sampler, "remote_tasks_used", 0)
                ),
            },
            output / "metrics.json",
        )
        _atomic_torch_save(
            {
                "K": model.K.detach().cpu(),
                "B": model.B.detach().cpu(),
                "n": int(model.n),
                "step": config.steps - 1,
                "history": history,
                "config": asdict(config),
                "metadata": run_metadata,
            },
            output / "model.pt",
        )
    return TrainingResult(history=history, seconds=seconds, complete=complete)


__all__ = [
    "BinaryNegativeSampler",
    "MetricLogger",
    "TrainingConfig",
    "TrainingResult",
    "binary_pseudolikelihood_nll",
    "flatten_numeric_metrics",
    "train",
]
