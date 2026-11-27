"""Moment-matching maximum-likelihood training with a pluggable negative phase."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .energy import CRAM4x4, sufficient_statistics
from .sampling import NegativePhaseSampler
from .sudoku import N_CELLS, N_VALUES, is_valid_solution


@dataclass(frozen=True)
class MLTrainingConfig:
    steps: int = 20
    negative_samples: int = 256
    temperature: float = 1.0
    learning_rate: float = 0.05
    l2: float = 1e-3
    gradient_clip: float = 10.0
    parameter_clip: float | None = 8.0
    seed: int = 0


@dataclass(frozen=True)
class MLTrainingResult:
    history: list[dict[str, Any]]
    seconds: float


def _parameter_norm(model: CRAM4x4) -> float:
    return math.sqrt(
        sum(float(torch.sum(parameter.detach() ** 2)) for parameter in model.parameters())
    )


def _sampler_signature(sampler: NegativePhaseSampler) -> dict[str, Any]:
    """Return resume-critical public settings without serializing SDK/backend secrets."""

    fields = (
        "chains",
        "burn_in_sweeps",
        "thinning_sweeps",
        "onehot_penalty",
        "matrix_scale",
        "unary_scale",
        "pairwise_scale",
        "inner_sample_number",
        "maximum_submission_factor",
        "maximum_remote_tasks",
        "maximum_quantization_resamples",
        "canonicalize_gauge",
        "task_prefix",
    )
    signature: dict[str, Any] = {"type": type(sampler).__qualname__}
    for name in fields:
        if hasattr(sampler, name):
            signature[name] = getattr(sampler, name)
    return signature


def fit_maximum_likelihood(
    model: CRAM4x4,
    positive_samples: np.ndarray,
    negative_sampler: NegativePhaseSampler,
    config: MLTrainingConfig = MLTrainingConfig(),
    *,
    checkpoint_dir: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
) -> MLTrainingResult:
    """Minimize NLL using grad=(positive moments-negative moments)/T.

    Negative samples are never filtered by Sudoku validity.  A sampler may reject an
    invalid one-hot hardware encoding before it becomes a categorical state, but every
    valid categorical state participates in the model expectation.
    """

    if config.steps < 1 or config.negative_samples < 1:
        raise ValueError("steps and negative_samples must be positive")
    finite_values = [
        config.temperature,
        config.learning_rate,
        config.l2,
        config.gradient_clip,
    ]
    if config.parameter_clip is not None:
        finite_values.append(config.parameter_clip)
    if (
        not all(np.isfinite(value) for value in finite_values)
        or
        config.temperature <= 0
        or config.learning_rate <= 0
        or config.l2 < 0
        or config.gradient_clip <= 0
        or (config.parameter_clip is not None and config.parameter_clip <= 0)
    ):
        raise ValueError(
            "temperature, learning rate, and clip limits must be positive; L2 must be nonnegative"
        )
    positives = np.asarray(positive_samples, dtype=np.int64)
    if positives.ndim != 2 or positives.shape[1] != N_CELLS or np.any(
        (positives < 0) | (positives >= N_VALUES)
    ):
        raise ValueError("positive_samples must have shape (N,16) with values 0..3")
    pairs = model.pairs.T.detach().cpu().numpy()
    positive_pair, positive_unary = sufficient_statistics(positives, pairs)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(config.seed)
    history: list[dict[str, Any]] = []
    start_step = 0
    previous_seconds = 0.0
    if resume_checkpoint is not None:
        payload = torch.load(resume_checkpoint, map_location=model.K.device, weights_only=True)
        saved_config = payload["config"]
        for key, value in asdict(config).items():
            if key != "steps" and saved_config.get(key) != value:
                raise ValueError(f"resume config mismatch for {key!r}")
        if payload.get("sampler_signature") != _sampler_signature(negative_sampler):
            raise ValueError("resume sampler type or configuration does not match")
        with torch.no_grad():
            model.K.copy_(payload["K"])
            model.B.copy_(payload["B"])
        optimizer.load_state_dict(payload["optimizer"])
        rng.bit_generator.state = payload["rng_state"]
        history = list(payload["history"])
        start_step = int(payload["step"]) + 1
        previous_seconds = float(payload.get("seconds", 0.0))
        if hasattr(negative_sampler, "remote_tasks_used"):
            negative_sampler.remote_tasks_used = int(payload.get("remote_tasks_used", 0))
    started = time.perf_counter()

    for step in range(start_step, config.steps):
        energy_before = model.to_categorical()
        sample_batch = negative_sampler.sample(
            energy_before,
            config.negative_samples,
            config.temperature,
            rng,
            step=step,
        )
        negatives = sample_batch.states
        if negatives.shape != (config.negative_samples, N_CELLS):
            raise ValueError(
                "negative sampler returned "
                f"{negatives.shape}, expected ({config.negative_samples}, {N_CELLS})"
            )
        negative_pair, negative_unary = sufficient_statistics(negatives, pairs)

        # These are gradients of negative log likelihood. Adam performs gradient descent.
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        )
        optimizer.step()
        if config.parameter_clip is not None:
            with torch.no_grad():
                model.K.clamp_(-config.parameter_clip, config.parameter_clip)
                model.B.clamp_(-config.parameter_clip, config.parameter_clip)

        positive_energy = np.asarray(energy_before.evaluate(positives), dtype=np.float64)
        negative_energy = np.asarray(energy_before.evaluate(negatives), dtype=np.float64)
        metric: dict[str, Any] = {
            "step": step,
            "positive_mean_energy": float(positive_energy.mean()),
            "negative_mean_energy": float(negative_energy.mean()),
            "energy_gap_positive_minus_negative": float(
                positive_energy.mean() - negative_energy.mean()
            ),
            "pair_moment_mae": float(np.mean(np.abs(positive_pair - negative_pair))),
            "unary_moment_mae": float(np.mean(np.abs(positive_unary - negative_unary))),
            "gradient_norm_before_clip": gradient_norm,
            "parameter_norm": _parameter_norm(model),
            "negative_unique_states": int(len(np.unique(negatives, axis=0))),
            # Diagnostic only: no negative state is discarded based on this value.
            "negative_sudoku_valid_rate": float(
                np.mean([is_valid_solution(state) for state in negatives])
            ),
            "sampler": sample_batch.diagnostics,
        }
        history.append(metric)

        if checkpoint_dir is not None:
            directory = Path(checkpoint_dir)
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint_payload = {
                "K": model.K.detach().cpu(),
                "B": model.B.detach().cpu(),
                "optimizer": optimizer.state_dict(),
                "rng_state": rng.bit_generator.state,
                "config": asdict(config),
                "sampler_signature": _sampler_signature(negative_sampler),
                "step": step,
                "history": history,
                "seconds": previous_seconds + time.perf_counter() - started,
                "remote_tasks_used": int(
                    getattr(negative_sampler, "remote_tasks_used", 0)
                ),
            }
            step_path = directory / f"step_{step:04d}.pt"
            temporary = step_path.with_suffix(".pt.tmp")
            torch.save(checkpoint_payload, temporary)
            temporary.replace(step_path)
            latest = directory / "latest.pt"
            latest_temporary = latest.with_suffix(".pt.tmp")
            torch.save(checkpoint_payload, latest_temporary)
            latest_temporary.replace(latest)

    return MLTrainingResult(history, previous_seconds + time.perf_counter() - started)


def save_training_run(
    output_dir: str | Path,
    model: CRAM4x4,
    config: MLTrainingConfig,
    result: MLTrainingResult,
    *,
    sampler_name: str,
) -> tuple[Path, Path]:
    """Write a compact checkpoint and JSON report without any environment secrets."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = destination / "model.pt"
    report = destination / "metrics.json"
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save(
        {
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "config": asdict(config),
            "sampler": sampler_name,
            "history": result.history,
            "seconds": result.seconds,
        },
        temporary,
    )
    temporary.replace(checkpoint)
    payload = {
        "checkpoint": str(checkpoint),
        "config": asdict(config),
        "sampler": sampler_name,
        "seconds": result.seconds,
        "history": result.history,
    }
    report.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    return checkpoint, report
