#!/usr/bin/env python3
"""Audit frozen evidence and build the final Chinese 9x9 training/inference report.

The CLI always uses the formal pre-registered evidence profile.  Tests may
provide an explicit smaller profile, but there is deliberately no relaxed CLI
switch: missing or inconsistent evidence stops report generation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from cram9x9_cim.sudoku import load_official_npz

try:  # Module invocation and unit tests.
    from scripts.finalize_quality_gated_training import (
        ExpectedRun,
        FinalizationError,
        _sha256_model_parameters,
        audit_run,
    )
except ModuleNotFoundError:  # pragma: no cover - direct-script fallback
    from finalize_quality_gated_training import (  # type: ignore[no-redef]
        ExpectedRun,
        FinalizationError,
        _sha256_model_parameters,
        audit_run,
    )


STATUS = "quality_gated_early_stop"


@dataclass(frozen=True)
class EvidenceProfile:
    """Expected evidence cardinalities and identities."""

    planned_steps: int
    accepted_steps: int
    rejected_step: int
    observed_training_tasks: int
    perturbations_per_step: int
    hardware_repeats_per_perturbation: int
    training_sample_number: int
    training_rows: int
    model_cells: int
    model_values: int
    model_pairs: int
    model_parameters: int
    full_physical_spins: int
    quantization_scale: float
    onehot_integer_level: int
    rejected_candidate_rows: int
    rejected_retained_states: int
    heldout_indices: tuple[int, ...]
    heldout_clues: tuple[int, ...]
    inference_replicas_per_puzzle: int
    inference_tasks_per_puzzle: int
    inference_sample_number: int
    expected_recovery_events: tuple[str, ...] = ()
    require_gif: bool = True

    @property
    def training_tasks_per_step(self) -> int:
        return self.perturbations_per_step * self.hardware_repeats_per_perturbation

    @property
    def accepted_training_tasks(self) -> int:
        return self.accepted_steps * self.training_tasks_per_step

    @property
    def inference_total_tasks(self) -> int:
        return len(self.heldout_indices) * self.inference_tasks_per_puzzle


FORMAL_PROFILE = EvidenceProfile(
    planned_steps=30,
    accepted_steps=14,
    rejected_step=14,
    observed_training_tasks=360,
    perturbations_per_step=8,
    hardware_repeats_per_perturbation=3,
    training_sample_number=100,
    training_rows=1000,
    model_cells=81,
    model_values=9,
    model_pairs=3240,
    model_parameters=263169,
    full_physical_spins=737,
    quantization_scale=48.0,
    onehot_integer_level=-96,
    rejected_candidate_rows=2400,
    rejected_retained_states=1083,
    heldout_indices=(8014, 6133, 9750, 3522, 5921),
    heldout_clues=(33, 34, 33, 34, 34),
    inference_replicas_per_puzzle=30,
    inference_tasks_per_puzzle=15,
    inference_sample_number=100,
    expected_recovery_events=(
        "step_0008_network_resume.md",
        "step_0009_sigterm_resume.md",
    ),
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    """Dtype/shape-bound convention used by training and inference."""

    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"missing required JSON: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read valid JSON {path}: {error}") from error
    _require(isinstance(value, dict), f"JSON root must be an object: {path}")
    return value


def _load_checkpoint(path: Path) -> dict[str, Any]:
    _require(path.is_file(), f"missing checkpoint: {path}")
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"cannot safely load checkpoint {path}: {error}") from error
    _require(isinstance(value, dict), f"checkpoint root must be a dict: {path}")
    return value


def _relative(path: Path, report: Path) -> str:
    return os.path.relpath(path.resolve(), report.parent.resolve())


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):.{digits}f}"


def _bound_path(value: Any, expected: Path, label: str) -> None:
    _require(isinstance(value, str) and value, f"{label} path is missing")
    _require(Path(value).resolve() == expected.resolve(), f"{label} path mismatch")


def _parse_board(text: Any, *, allow_blanks: bool) -> np.ndarray:
    _require(isinstance(text, str) and len(text) == 81, "board must contain 81 cells")
    blanks = ".0_" if allow_blanks else ""
    _require(all(char in blanks + "123456789" for char in text), "board contains unsupported symbols")
    values = np.asarray(
        [-1 if char in ".0_" else int(char) - 1 for char in text], dtype=np.int64
    )
    if not allow_blanks:
        _require(bool(np.all(values >= 0)), "complete board contains blanks")
    return values


def _is_valid_solution(board: np.ndarray, puzzle: np.ndarray) -> bool:
    board = np.asarray(board, dtype=np.int64).reshape(-1)
    puzzle = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    if board.shape != (81,) or puzzle.shape != (81,):
        return False
    if np.any((board < 0) | (board >= 9)) or np.any((puzzle >= 0) & (board != puzzle)):
        return False
    target = np.arange(9)
    square = board.reshape(9, 9)
    if any(not np.array_equal(np.sort(row), target) for row in square):
        return False
    if any(not np.array_equal(np.sort(square[:, col]), target) for col in range(9)):
        return False
    for row in range(0, 9, 3):
        for col in range(0, 9, 3):
            if not np.array_equal(
                np.sort(square[row : row + 3, col : col + 3].ravel()), target
            ):
                return False
    return True


def _dense_pairs(cells: int, edges: int) -> np.ndarray:
    """Return the implicit CRAM edge order used by the frozen dense model."""

    pairs = np.stack(np.triu_indices(cells, 1), axis=1)
    _require(0 < edges <= len(pairs), "model K has an impossible edge count")
    return pairs[:edges]


def _model_arrays(
    model: Mapping[str, Any], profile: EvidenceProfile
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load K/B as immutable NumPy values and reconstruct their edge order."""

    pair_costs = np.asarray(model["K"].detach().cpu().numpy(), dtype=np.float64)
    unary = np.asarray(model["B"].detach().cpu().numpy(), dtype=np.float64)
    _require(
        pair_costs.shape
        == (profile.model_pairs, profile.model_values, profile.model_values),
        "model K shape changed during attribution",
    )
    _require(
        unary.shape == (profile.model_cells, profile.model_values),
        "model B shape changed during attribution",
    )
    _require(
        np.isfinite(pair_costs).all() and np.isfinite(unary).all(),
        "model contains non-finite energy parameters",
    )
    return pair_costs, unary, _dense_pairs(profile.model_cells, len(pair_costs))


def _evaluate_boards(
    boards: np.ndarray,
    pair_costs: np.ndarray,
    unary: np.ndarray,
    pairs: np.ndarray,
) -> np.ndarray:
    """Evaluate the frozen unquantized CRAM energy without trusting results.json."""

    values = np.asarray(boards, dtype=np.int64)
    if values.ndim == 1:
        values = values[None, :]
    _require(
        values.ndim == 2 and values.shape[1] == unary.shape[0],
        "candidate board tensor has the wrong shape",
    )
    _require(
        bool(np.all((values >= 0) & (values < unary.shape[1]))),
        "candidate board contains an invalid digit",
    )
    result = unary[np.arange(unary.shape[0])[None, :], values].sum(axis=1)
    for start in range(0, len(pairs), 256):
        stop = min(start + 256, len(pairs))
        chunk = pairs[start:stop]
        edge_ids = np.arange(stop - start)[None, :]
        result += pair_costs[start:stop][
            edge_ids,
            values[:, chunk[:, 0]],
            values[:, chunk[:, 1]],
        ].sum(axis=1)
    return result


def _peer_mask(pairs: np.ndarray) -> np.ndarray:
    """Classify implicit 9x9 edges as Sudoku peer or non-peer edges."""

    left_row, left_col = np.divmod(pairs[:, 0], 9)
    right_row, right_col = np.divmod(pairs[:, 1], 9)
    return (
        (left_row == right_row)
        | (left_col == right_col)
        | (
            (left_row // 3 == right_row // 3)
            & (left_col // 3 == right_col // 3)
        )
    )


def _energy_components(
    board: np.ndarray,
    pair_costs: np.ndarray,
    unary: np.ndarray,
    pairs: np.ndarray,
) -> tuple[float, float, float]:
    """Split one frozen-model energy into peer, non-peer, and unary terms."""

    values = np.asarray(board, dtype=np.int64).reshape(-1)
    edge_ids = np.arange(len(pairs))
    pair_values = pair_costs[
        edge_ids, values[pairs[:, 0]], values[pairs[:, 1]]
    ]
    peers = _peer_mask(pairs)
    return (
        float(pair_values[peers].sum()),
        float(pair_values[~peers].sum()),
        float(unary[np.arange(len(values)), values].sum()),
    )


def _unit_conflict_pairs(board: np.ndarray) -> tuple[int, int, int]:
    """Count equal-digit pairs separately in rows, columns, and 3x3 boxes."""

    square = np.asarray(board, dtype=np.int64).reshape(9, 9)

    def duplicate_pairs(unit: np.ndarray) -> int:
        counts = np.bincount(np.asarray(unit).reshape(-1), minlength=9)
        return int(np.sum(counts * (counts - 1) // 2))

    rows = sum(duplicate_pairs(square[row]) for row in range(9))
    columns = sum(duplicate_pairs(square[:, column]) for column in range(9))
    boxes = sum(
        duplicate_pairs(square[row : row + 3, column : column + 3])
        for row in range(0, 9, 3)
        for column in range(0, 9, 3)
    )
    return rows, columns, boxes


def _validate_training(
    training_dir: Path, profile: EvidenceProfile
) -> dict[str, Any]:
    """Re-run the finalizer audit and bind every terminal artifact."""

    training_dir = training_dir.resolve()
    model_path = training_dir / "model.pt"
    metrics_path = training_dir / "metrics.json"
    manifest_path = training_dir / "run_manifest.json"
    subset_path = training_dir / "positive_subset.npz"
    finalization_path = training_dir / "finalization.json"
    sidecar_path = training_dir / "finalization.sha256"
    progress_path = training_dir / "progress.json"
    rejection_path = (
        training_dir / "rejected_steps" / f"step_{profile.rejected_step:04d}.json"
    )
    for path in (
        model_path,
        metrics_path,
        manifest_path,
        subset_path,
        finalization_path,
        sidecar_path,
        progress_path,
        rejection_path,
    ):
        _require(path.is_file(), f"missing frozen training evidence: {path}")

    expected_run = ExpectedRun(
        planned_steps=profile.planned_steps,
        accepted_steps=profile.accepted_steps,
        rejected_step=profile.rejected_step,
        observed_remote_tasks=profile.observed_training_tasks,
        quantization_scale=profile.quantization_scale,
        onehot_integer_level=profile.onehot_integer_level,
    )
    try:
        accepted_checkpoint, audited_facts = audit_run(training_dir, expected_run)
    except FinalizationError as error:
        raise ValueError(f"training evidence audit failed: {error}") from error

    finalization = _load(finalization_path)
    finalization_sha = _sha256(finalization_path)
    _require(
        sidecar_path.read_text(encoding="utf-8")
        == f"{finalization_sha}  finalization.json\n",
        "finalization.sha256 does not bind finalization.json",
    )
    for key, expected in audited_facts.items():
        _require(finalization.get(key) == expected, f"finalization audit fact mismatch: {key}")
    _require(finalization.get("status") == STATUS, "finalization status is not quality-gated early stop")
    _require(finalization.get("status") != "complete", "early-stop run is mislabeled complete")
    artifacts = finalization.get("artifacts")
    _require(isinstance(artifacts, dict), "finalization artifact hashes are missing")
    _require(
        artifacts.get("model.pt", {}).get("sha256") == _sha256(model_path),
        "finalization does not bind model.pt",
    )
    _require(
        artifacts.get("metrics.json", {}).get("sha256") == _sha256(metrics_path),
        "finalization does not bind metrics.json",
    )

    manifest = _load(manifest_path)
    metrics = _load(metrics_path)
    progress = _load(progress_path)
    rejection = _load(rejection_path)
    model = _load_checkpoint(model_path)
    run_id = manifest.get("run_id")
    _require(isinstance(run_id, str) and run_id, "manifest run_id is missing")
    _require(metrics.get("run_id") == run_id, "metrics/manifest run_id mismatch")
    _require(finalization.get("run_id") == run_id, "finalization/manifest run_id mismatch")
    _require(model.get("metadata", {}).get("run_id") == run_id, "model/manifest run_id mismatch")
    _bound_path(model.get("metadata", {}).get("manifest"), manifest_path, "model manifest")
    _require(model.get("metadata", {}).get("sampler") == manifest.get("sampler"), "model/manifest sampler mismatch")
    _require(metrics.get("metadata") == model.get("metadata"), "metrics/model metadata mismatch")
    _require(metrics.get("config") == model.get("config"), "metrics/model config mismatch")
    _require(metrics.get("status") == STATUS, "metrics status is not quality-gated early stop")
    _require(model.get("status") == STATUS, "model status is not quality-gated early stop")
    _require(metrics.get("status") != "complete" and model.get("status") != "complete", "terminal run is mislabeled complete")

    history = metrics.get("history")
    _require(isinstance(history, list), "metrics history is missing")
    _require(len(history) == profile.accepted_steps, "accepted training history length mismatch")
    _require(
        [int(row.get("step", -1)) for row in history]
        == list(range(profile.accepted_steps)),
        "training history is not exactly 0..last accepted step",
    )
    _require(model.get("history") == history, "model/metrics history mismatch")
    _require(accepted_checkpoint.get("history") == history, "checkpoint/metrics history mismatch")
    _require(int(model.get("step", -1)) == profile.rejected_step - 1, "model is not the last accepted step")
    _require(
        torch.equal(model["K"], accepted_checkpoint["K"])
        and torch.equal(model["B"], accepted_checkpoint["B"]),
        "model parameters differ from the accepted checkpoint",
    )
    _require(
        _sha256_model_parameters(model)
        == finalization["source_evidence_sha256"]["accepted_model_parameter_sha256"],
        "model parameter hash differs from finalization evidence",
    )
    _require(model.get("finalization") == metrics.get("finalization"), "model/metrics embedded finalization mismatch")
    for key in (
        "status",
        "planned_steps",
        "accepted_steps",
        "last_accepted_step",
        "rejected_step",
        "parameters_updated_on_rejected_step",
        "quality_retry_allowed",
        "evidence_statement_sha256",
        "source_evidence_sha256",
    ):
        _require(model["finalization"].get(key) == finalization.get(key), f"embedded finalization mismatch: {key}")

    expected_terminal = {
        "planned_steps": profile.planned_steps,
        "accepted_steps": profile.accepted_steps,
        "last_accepted_step": profile.rejected_step - 1,
        "rejected_step": profile.rejected_step,
        "parameters_updated_on_rejected_step": False,
        "optimizer_updated_on_rejected_step": False,
        "latest_checkpoint_advanced_on_rejected_step": False,
        "quality_retry_allowed": False,
    }
    for document_name, document in (("metrics", metrics), ("finalization", finalization)):
        for key, expected in expected_terminal.items():
            _require(document.get(key) == expected, f"{document_name} terminal mismatch: {key}")
    _require(progress.get("status") == "quality_rejected_before_update", "progress is not terminal rejection")
    _require(int(progress.get("completed_steps", -1)) == profile.accepted_steps, "progress accepted-step mismatch")
    _require(int(progress.get("configured_steps", -1)) == profile.planned_steps, "progress planned-step mismatch")
    _require(int(progress.get("rejected_step", -1)) == profile.rejected_step, "progress rejected-step mismatch")
    _require(progress.get("parameters_updated") is False, "rejected step changed parameters")

    training_config = manifest.get("training_config", {})
    hardware = manifest.get("hardware", {})
    sampler = manifest.get("sampler", {})
    model_spec = manifest.get("model", {})
    _require(int(training_config.get("steps", -1)) == profile.planned_steps, "manifest planned steps mismatch")
    _require(int(training_config.get("perturbations_per_step", -1)) == profile.perturbations_per_step, "manifest perturbation count mismatch")
    _require(int(training_config.get("hardware_repeats_per_perturbation", -1)) == profile.hardware_repeats_per_perturbation, "manifest repeat count mismatch")
    _require(int(manifest.get("training_rows", -1)) == profile.training_rows, "training row count mismatch")
    _require(int(hardware.get("remote_tasks_per_step", -1)) == profile.training_tasks_per_step, "training tasks-per-step mismatch")
    _require(int(hardware.get("planned_remote_tasks", -1)) == profile.planned_steps * profile.training_tasks_per_step, "planned training task count mismatch")
    _require(int(hardware.get("sample_number_per_task", -1)) == profile.training_sample_number, "training sample-number mismatch")
    _require(int(hardware.get("physical_spins_per_full_block", -1)) == profile.full_physical_spins, "full training spin width mismatch")
    _require(int(model_spec.get("cells", -1)) == profile.model_cells, "model cell count mismatch")
    _require(int(model_spec.get("values", -1)) == profile.model_values, "model value count mismatch")
    _require(int(model_spec.get("pairs", -1)) == profile.model_pairs, "model pair count mismatch")
    _require(int(model_spec.get("parameters", -1)) == profile.model_parameters, "model parameter count mismatch")
    _require(tuple(model["K"].shape) == (profile.model_pairs, profile.model_values, profile.model_values), "model K shape mismatch")
    _require(tuple(model["B"].shape) == (profile.model_cells, profile.model_values), "model B shape mismatch")
    _require(float(sampler.get("quantization_scale", math.nan)) == profile.quantization_scale, "training scale is not fixed at 48")
    _require(int(sampler.get("requested_onehot_integer_level", 999)) == profile.onehot_integer_level, "training one-hot integer level mismatch")

    expected_accepted_tasks = profile.accepted_training_tasks
    expected_rejected_tasks = profile.training_tasks_per_step
    _require(int(metrics.get("remote_tasks_used", -1)) == profile.observed_training_tasks, "metrics observed task count mismatch")
    _require(int(metrics.get("accepted_remote_tasks", -1)) == expected_accepted_tasks, "metrics accepted task count mismatch")
    _require(int(metrics.get("rejected_step_remote_tasks", -1)) == expected_rejected_tasks, "metrics rejected task count mismatch")
    _require(int(model.get("remote_tasks_used_observed", -1)) == profile.observed_training_tasks, "model observed task count mismatch")
    _require(int(model.get("accepted_remote_tasks", -1)) == expected_accepted_tasks, "model accepted task count mismatch")
    _require(int(model.get("rejected_step_remote_tasks", -1)) == expected_rejected_tasks, "model rejected task count mismatch")

    tasks_fact = finalization.get("tasks", {})
    _require(int(tasks_fact.get("accepted_task_records", -1)) == expected_accepted_tasks, "accepted task evidence count mismatch")
    _require(int(tasks_fact.get("rejected_step_task_records", -1)) == expected_rejected_tasks, "rejected task evidence count mismatch")
    _require(int(tasks_fact.get("observed_remote_tasks", -1)) == profile.observed_training_tasks, "observed task evidence count mismatch")
    _require(int(tasks_fact.get("zero_to_nonzero_leak_count", -1)) == 0, "training evidence contains zero leakage")
    for row in history:
        step = int(row["step"])
        evidence = row.get("sampler", {})
        _require(evidence.get("evidence") == "real-cim" and evidence.get("hardware_generated") is True, f"step {step} is not true-CIM evidence")
        _require(evidence.get("candidate_policy") == "all_returned", f"step {step} did not use all returned rows")
        _require(evidence.get("all_returned_samples_used") is True, f"step {step} omitted returned rows")
        _require(int(evidence.get("post_cim_gibbs_sweeps", -1)) == 0, f"step {step} used Gibbs correction")
        _require(int(evidence.get("post_cim_local_moves", -1)) == 0, f"step {step} used local repair")
        _require(evidence.get("sudoku_oracle_filtering") is False, f"step {step} used a Sudoku oracle")
        _require(int(evidence.get("perturbations", -1)) == profile.perturbations_per_step, f"step {step} perturbation count mismatch")
        _require(int(evidence.get("hardware_repeats_per_perturbation", -1)) == profile.hardware_repeats_per_perturbation, f"step {step} repeat count mismatch")
        _require(int(evidence.get("tasks", -1)) == profile.training_tasks_per_step, f"step {step} task count mismatch")
        _require(float(row.get("common_quantization_scale", math.nan)) == profile.quantization_scale, f"step {step} scale mismatch")
        _require(row.get("quantization_scale_policy") == "fixed-across-training", f"step {step} used adaptive scale")
        _require(float(row.get("minimum_same_variable_onehot_edge_survival_rate", math.nan)) == 1.0, f"step {step} lost one-hot edges")
        _require(float(row.get("minimum_reference_sync_coupling_survival_rate", math.nan)) == 1.0, f"step {step} lost reference-sync edges")
        weights = row.get("negative_phase_cluster_weights")
        _require(isinstance(weights, list) and len(weights) == profile.perturbations_per_step, f"step {step} cluster weights missing")
        _require(
            sorted(int(item.get("perturbation_id", -1)) for item in weights)
            == list(range(profile.perturbations_per_step)),
            f"step {step} cluster ids mismatch",
        )
        for item in weights:
            _require(
                math.isclose(float(item.get("total_weight", math.nan)), 1.0 / profile.perturbations_per_step, rel_tol=0, abs_tol=1e-12),
                f"step {step} is not equal-cluster weighted",
            )

    last_history = history[-1]
    last_positive_energy = float(
        last_history.get("positive_mean_energy_before_update", math.nan)
    )
    last_negative_energy = float(
        last_history.get("negative_mean_energy_before_update", math.nan)
    )
    _require(
        math.isfinite(last_positive_energy) and math.isfinite(last_negative_energy),
        "last accepted step lacks finite positive/negative mean energies",
    )
    last_negative_minus_positive = last_negative_energy - last_positive_energy

    _require(int(rejection.get("candidate_rows", -1)) == profile.rejected_candidate_rows, "rejected-step candidate count mismatch")
    _require(int(rejection.get("retained_states", -1)) == profile.rejected_retained_states, "rejected-step retained count mismatch")
    rejection_rate = profile.rejected_retained_states / profile.rejected_candidate_rows
    minimum_onehot_rate = float(metrics["config"].get("minimum_onehot_valid_rate", math.nan))
    minimum_negative = int(metrics["config"].get("minimum_negative_samples", -1))
    _require(rejection_rate < minimum_onehot_rate, "rejected step did not fail the one-hot gate")
    _require(profile.rejected_retained_states < minimum_negative, "rejected step did not fall below the sample gate")
    _require(rejection.get("parameters_updated") is False, "rejection changed parameters")
    _require(rejection.get("optimizer_updated") is False, "rejection changed optimizer")
    _require(rejection.get("latest_checkpoint_advanced") is False, "rejection advanced checkpoint")
    _require(rejection.get("quality_retry_allowed") is False, "rejection permits quality-dependent retry")

    with np.load(subset_path, allow_pickle=False) as archive:
        _require(set(archive.files) >= {"solutions", "indices"}, "training subset lacks solutions/indices")
        subset_solutions = np.asarray(archive["solutions"], dtype=np.int64)
        subset_indices = np.asarray(archive["indices"])
    _require(subset_solutions.shape == (profile.training_rows, profile.model_cells), "training subset solution shape mismatch")
    _require(subset_indices.shape == (profile.training_rows,), "training subset index shape mismatch")
    _require(_sha256_array(subset_solutions) == manifest.get("positive_solutions_sha256"), "training subset solution hash mismatch")
    _require(_sha256_array(subset_indices) == manifest.get("subset_indices_sha256"), "training subset index hash mismatch")

    recovery_dir = training_dir / "recovery_events"
    recovery_paths = sorted(recovery_dir.glob("*.md")) if recovery_dir.is_dir() else []
    _require(tuple(path.name for path in recovery_paths) == profile.expected_recovery_events, "recovery-event file set mismatch")
    return {
        "model_path": model_path,
        "metrics_path": metrics_path,
        "manifest_path": manifest_path,
        "subset_path": subset_path,
        "finalization_path": finalization_path,
        "sidecar_path": sidecar_path,
        "progress_path": progress_path,
        "rejection_path": rejection_path,
        "model": model,
        "metrics": metrics,
        "manifest": manifest,
        "finalization": finalization,
        "rejection": rejection,
        "history": history,
        "subset_solutions": subset_solutions,
        "subset_indices": subset_indices,
        "rejection_rate": rejection_rate,
        "minimum_onehot_rate": minimum_onehot_rate,
        "minimum_negative": minimum_negative,
        "recovery_paths": recovery_paths,
        "last_positive_energy_before_update": last_positive_energy,
        "last_negative_energy_before_update": last_negative_energy,
        "last_negative_minus_positive": last_negative_minus_positive,
    }


def _validate_preflight(
    preflight: Mapping[str, Any], profile: EvidenceProfile, label: str
) -> None:
    _require(preflight.get("passed") is True, f"{label} preflight did not pass")
    _require(preflight.get("perturbation_during_inference") is False, f"{label} preflight used perturbation")
    _require(int(preflight.get("replicas", -1)) == profile.inference_replicas_per_puzzle, f"{label} replica count mismatch")
    _require(int(preflight.get("planned_remote_tasks", -1)) == profile.inference_tasks_per_puzzle, f"{label} planned task count mismatch")
    _require(float(preflight.get("quantization_scale", math.nan)) == profile.quantization_scale, f"{label} scale mismatch")
    _require(preflight.get("quantization_scale_policy") == "fixed-across-training", f"{label} used adaptive scale")
    _require(int(preflight.get("expected_onehot_integer_edge", 999)) == profile.onehot_integer_level, f"{label} one-hot edge mismatch")
    _require(int(preflight.get("expected_reference_sync_integer_edge", 999)) == 127, f"{label} reference-sync edge mismatch")
    _require(int(preflight.get("exact_zero_to_nonzero", -1)) == 0, f"{label} has zero leakage")
    _require(float(preflight.get("minimum_onehot_edge_survival_rate", math.nan)) == 1.0, f"{label} lost one-hot edges")
    _require(float(preflight.get("minimum_reference_sync_survival_rate", math.nan)) == 1.0, f"{label} lost reference-sync edges")
    _require(int(preflight.get("max_physical_spins", 1001)) <= 1000, f"{label} exceeds 1000 spins")
    _require(int(preflight.get("physical_spins_per_replica", 1001)) <= 1000, f"{label} conditioned replica exceeds 1000 spins")
    _require(int(preflight.get("integer_minimum", -129)) >= -128, f"{label} integer minimum overflow")
    _require(int(preflight.get("integer_maximum", 128)) <= 127, f"{label} integer maximum overflow")
    identity = preflight.get("clue_reduction_energy_identity", {})
    _require(identity.get("passed") is True, f"{label} clue-reduction identity failed")
    _require(float(identity.get("maximum_absolute_error", math.inf)) <= 1e-8, f"{label} clue-reduction error exceeded tolerance")
    individual = preflight.get("integer_matrix_sha256")
    packed = preflight.get("packed_matrix_sha256")
    counts = preflight.get("packed_replica_counts")
    _require(isinstance(individual, list) and len(individual) == profile.inference_replicas_per_puzzle, f"{label} individual matrix hashes incomplete")
    _require(isinstance(packed, list) and len(packed) == profile.inference_tasks_per_puzzle, f"{label} packed matrix hashes incomplete")
    _require(isinstance(counts, list) and len(counts) == profile.inference_tasks_per_puzzle and sum(int(x) for x in counts) == profile.inference_replicas_per_puzzle, f"{label} packed replica counts mismatch")


def _validate_inference(
    inference_results: Path,
    training: dict[str, Any],
    profile: EvidenceProfile,
) -> dict[str, Any]:
    inference_results = inference_results.resolve()
    inference = _load(inference_results)
    model_path = training["model_path"]
    manifest_path = training["manifest_path"]
    subset_path = training["subset_path"]
    finalization_path = training["finalization_path"]
    finalization = training["finalization"]

    _bound_path(inference.get("checkpoint"), model_path, "inference checkpoint")
    _require(inference.get("checkpoint_sha256") == _sha256(model_path), "inference checkpoint hash mismatch")
    _require(inference.get("checkpoint_parameter_sha256") == _sha256_model_parameters(training["model"]), "inference parameter hash mismatch")
    _require(int(inference.get("checkpoint_step", -1)) == profile.rejected_step - 1, "inference checkpoint step mismatch")
    _bound_path(inference.get("training_manifest"), manifest_path, "inference manifest")
    _require(inference.get("training_manifest_sha256") == _sha256(manifest_path), "inference manifest hash mismatch")
    _bound_path(inference.get("training_subset"), subset_path, "inference training subset")
    _require(inference.get("training_subset_sha256") == _sha256(subset_path), "inference subset hash mismatch")
    _require(inference.get("training_subset_solutions_sha256") == _sha256_array(training["subset_solutions"]), "inference subset-solution hash mismatch")
    _require(inference.get("training_subset_indices_sha256") == _sha256_array(training["subset_indices"]), "inference subset-index hash mismatch")

    terminal = inference.get("training_terminal_state", {})
    expected_terminal = {
        "mode": STATUS,
        "accepted_steps": profile.accepted_steps,
        "configured_steps": profile.planned_steps,
        "rejected_step": profile.rejected_step,
        "parameters_updated_on_rejected_step": False,
    }
    for key, expected in expected_terminal.items():
        _require(terminal.get(key) == expected, f"inference terminal-state mismatch: {key}")
    binding = terminal.get("formal_finalization_binding", {})
    _bound_path(binding.get("finalization"), finalization_path, "inference finalization")
    _require(binding.get("finalization_sha256") == _sha256(finalization_path), "inference finalization hash mismatch")
    _require(binding.get("evidence_statement_sha256") == finalization.get("evidence_statement_sha256"), "inference finalization statement mismatch")

    indices = inference.get("selected_dataset_indices")
    _require(indices == list(profile.heldout_indices), "held-out dataset indices mismatch")
    _require(len(set(int(x) for x in indices)) == len(profile.heldout_indices), "held-out indices are not unique")
    records = inference.get("records")
    _require(isinstance(records, list) and len(records) == len(profile.heldout_indices), "inference records are incomplete")
    _require(int(inference.get("puzzles", -1)) == len(records), "inference puzzle count mismatch")
    _require(int(inference.get("replicas_per_puzzle", -1)) == profile.inference_replicas_per_puzzle, "inference replica count mismatch")
    _require(int(inference.get("sample_number_per_task", -1)) == profile.inference_sample_number, "inference sample-number mismatch")
    _require(int(inference.get("planned_remote_tasks", -1)) == profile.inference_total_tasks, "planned inference task count mismatch")
    _require(int(inference.get("actual_remote_tasks", -1)) == profile.inference_total_tasks, "actual inference task count mismatch")
    _require(inference.get("solution_oracle_used_for_selection") is False, "inference used a solution oracle")
    _require(inference.get("perturbation_during_inference") is False, "inference used perturbation")
    _require(inference.get("formal_recompilation_matches_reviewed_preflight") is True, "formal recompilation did not match preflight")
    _require(inference.get("all_submitted_matrices_match_preflight") is True, "submitted inference matrices differ from preflight")
    _require(inference.get("candidate_generation_policy") == "at most one strict integer-MAP winner per zero-perturbation replica", "candidate generation policy mismatch")
    _require(inference.get("selection_policy") == "minimum learned float CRAM energy among replica winners", "candidate selection policy mismatch")

    sampler = inference.get("sampler", {})
    _require(float(sampler.get("quantization_scale", math.nan)) == profile.quantization_scale, "inference scale is not 48")
    _require(float(sampler.get("unary_scale", math.nan)) == 0.0 and float(sampler.get("pairwise_scale", math.nan)) == 0.0, "inference perturbation scales are nonzero")
    _require(int(sampler.get("sample_number", -1)) == profile.inference_sample_number, "inference sampler sample-number mismatch")
    _require(sampler.get("candidate_policy") == "blockwise_map", "inference sampler policy mismatch")

    reviewed_path = Path(str(inference.get("reviewed_preflight_plan", ""))).resolve()
    _require(reviewed_path.is_file(), "reviewed preflight plan is missing")
    _require(inference.get("reviewed_preflight_plan_sha256") == _sha256(reviewed_path), "reviewed preflight hash mismatch")
    reviewed = _load(reviewed_path)
    _require(reviewed.get("status") == "dry-run" and reviewed.get("remote_submitted") is False, "reviewed preflight is not a dry run")
    contract = reviewed.get("preflight_contract")
    _require(isinstance(contract, dict), "reviewed preflight contract is missing")
    contract_sha = _sha256_json(contract)
    _require(reviewed.get("preflight_contract_sha256") == contract_sha, "reviewed preflight contract hash mismatch")
    _require(inference.get("preflight_contract_sha256") == contract_sha, "results/preflight contract mismatch")
    _require(contract.get("selected_dataset_indices") == list(profile.heldout_indices), "preflight selected indices mismatch")
    _require(int(contract.get("replicas_per_puzzle", -1)) == profile.inference_replicas_per_puzzle, "preflight replicas mismatch")
    _require(contract.get("sampler") == sampler, "preflight/results sampler mismatch")
    puzzle_plans = contract.get("puzzles")
    _require(isinstance(puzzle_plans, list) and len(puzzle_plans) == len(records), "preflight puzzle plans incomplete")
    _require(int(reviewed.get("total_planned_remote_tasks", -1)) == profile.inference_total_tasks, "preflight total task count mismatch")

    formal_plan_path = inference_results.parent / "inference_plan.json"
    formal_plan = _load(formal_plan_path)
    _require(formal_plan.get("status") == "planned" and formal_plan.get("remote_submitted") is False, "formal inference plan status mismatch")
    _require(formal_plan.get("preflight_contract") == contract, "formal/reviewed preflight contract mismatch")
    _require(formal_plan.get("preflight_contract_sha256") == contract_sha, "formal preflight hash mismatch")
    _bound_path(formal_plan.get("reviewed_preflight_plan"), reviewed_path, "formal reviewed plan")
    _require(formal_plan.get("reviewed_preflight_plan_sha256") == _sha256(reviewed_path), "formal reviewed-plan hash mismatch")

    data_path = Path(str(inference.get("data", ""))).resolve()
    _require(data_path.is_file(), "evaluation dataset is missing")
    _require(inference.get("data_sha256") == _sha256(data_path), "evaluation dataset hash mismatch")
    # Use exactly the same decoder as the formal inference entry point.  The
    # official dev.npz stores completed boards as digits 1..9, whereas every
    # CRAM tensor and result NPZ uses classes 0..8.  Reading the raw archive
    # here would therefore compare two different encodings of the same board
    # and falsely report an evaluation-data mismatch.
    try:
        evaluation_solutions, clue_mask = load_official_npz(data_path)
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"cannot decode evaluation data: {error}") from error

    target_overlap = 0
    prediction_overlap = 0
    valid_flags: list[bool] = []
    equal_flags: list[bool] = []
    reported_retained_candidates = 0
    retained_candidates = 0
    valid_unique_candidates = 0
    valid_retained_candidates = 0
    attribution_rows: list[dict[str, Any]] = []
    pair_costs, unary, pairs = _model_arrays(training["model"], profile)
    training_identities = {row.tobytes() for row in training["subset_solutions"]}
    for order, (expected_index, expected_clues, record, puzzle_plan) in enumerate(
        zip(profile.heldout_indices, profile.heldout_clues, records, puzzle_plans, strict=True)
    ):
        label = f"puzzle {expected_index}"
        _require(int(record.get("order", -1)) == order, f"{label} order mismatch")
        _require(int(record.get("dataset_index", -1)) == expected_index, f"{label} dataset index mismatch")
        _require(int(record.get("clues", -1)) == expected_clues, f"{label} clue count mismatch")
        _require(int(record.get("remote_tasks", -1)) == profile.inference_tasks_per_puzzle, f"{label} remote task count mismatch")
        _require(int(puzzle_plan.get("order", -1)) == order and int(puzzle_plan.get("dataset_index", -1)) == expected_index, f"{label} preflight identity mismatch")
        _require(int(puzzle_plan.get("clues", -1)) == expected_clues, f"{label} preflight clue count mismatch")
        _require(int(puzzle_plan.get("planned_remote_tasks", -1)) == profile.inference_tasks_per_puzzle, f"{label} preflight task count mismatch")
        preflight = puzzle_plan.get("preflight")
        _require(isinstance(preflight, dict), f"{label} preflight missing")
        _validate_preflight(preflight, profile, label)

        puzzle = _parse_board(record.get("puzzle"), allow_blanks=True)
        solution = _parse_board(record.get("dataset_solution"), allow_blanks=False)
        prediction = _parse_board(record.get("prediction"), allow_blanks=False)
        _require(expected_index < len(evaluation_solutions), f"{label} dataset index out of range")
        expected_solution = evaluation_solutions[expected_index]
        expected_puzzle = np.where(clue_mask[expected_index], expected_solution, -1)
        _require(np.array_equal(solution, expected_solution), f"{label} solution differs from evaluation data")
        _require(np.array_equal(puzzle, expected_puzzle), f"{label} clues differ from evaluation data")
        recomputed_valid = _is_valid_solution(prediction, puzzle)
        recomputed_equal = bool(np.array_equal(prediction, solution))
        _require(record.get("valid") is recomputed_valid, f"{label} valid flag mismatch")
        _require(record.get("equals_dataset_solution") is recomputed_equal, f"{label} equality flag mismatch")
        valid_flags.append(recomputed_valid)
        equal_flags.append(recomputed_equal)
        target_overlap += int(solution.tobytes() in training_identities)
        prediction_overlap += int(prediction.tobytes() in training_identities)

        diagnostics = record.get("diagnostics", {})
        _require(diagnostics.get("solution_oracle_used_for_selection") is False, f"{label} diagnostics report an oracle")
        _require(diagnostics.get("selection_policy") == "learned_float_energy_only", f"{label} float-energy policy mismatch")
        _require(int(diagnostics.get("requested_replicas", -1)) == profile.inference_replicas_per_puzzle, f"{label} requested replicas mismatch")
        retained = int(diagnostics.get("retained_replica_candidates", -1))
        _require(0 < retained <= profile.inference_replicas_per_puzzle, f"{label} retained candidate count invalid")
        reported_retained_candidates += retained
        sampler_diagnostics = diagnostics.get("sampler", {})
        _require(int(sampler_diagnostics.get("tasks", -1)) == profile.inference_tasks_per_puzzle, f"{label} sampler task count mismatch")
        task_records = sampler_diagnostics.get("task_records")
        _require(isinstance(task_records, list) and len(task_records) == profile.inference_tasks_per_puzzle, f"{label} backend task records incomplete")
        for task in task_records:
            backend = task.get("backend_record", {})
            _require(backend.get("source") == "kaiwu.cim.CIMOptimizer.solve", f"{label} lacks real-CIM backend evidence")
            _require(backend.get("task_mode") == "sampling", f"{label} backend mode mismatch")
            _require(backend.get("matrix_sha256") == task.get("packed_matrix_sha256"), f"{label} backend matrix hash mismatch")

        matrix_evidence = record.get("matrix_hash_evidence", {})
        _require(matrix_evidence.get("offline_preflight_match") is True, f"{label} matrices did not match preflight")
        _require(matrix_evidence.get("preflight_contract_sha256") == contract_sha, f"{label} contract hash mismatch")
        _require(matrix_evidence.get("individual_replica_matrix_sha256") == preflight.get("integer_matrix_sha256"), f"{label} replica matrix hashes mismatch")
        _require(matrix_evidence.get("submitted_packed_matrix_sha256") == preflight.get("packed_matrix_sha256"), f"{label} packed matrix hashes mismatch")
        _require(matrix_evidence.get("backend_record_matrix_sha256") == preflight.get("packed_matrix_sha256"), f"{label} backend/preflight hashes mismatch")
        _require(int(matrix_evidence.get("submitted_tasks", -1)) == profile.inference_tasks_per_puzzle, f"{label} submitted task count mismatch")

        record_json = inference_results.parent / f"puzzle_{expected_index:05d}_result.json"
        record_npz = inference_results.parent / f"puzzle_{expected_index:05d}_result.npz"
        _require(_load(record_json) == record, f"{label} per-puzzle JSON differs from results")
        _require(record_npz.is_file(), f"{label} per-puzzle NPZ is missing")
        with np.load(record_npz, allow_pickle=False) as archive:
            required_arrays = {
                "puzzle",
                "dataset_solution",
                "prediction",
                "raw_candidate_boards",
                "raw_candidate_float_energies",
                "raw_candidate_to_unique_index",
                "unique_candidate_boards",
                "unique_candidate_float_energies",
                "unique_candidate_multiplicities",
                "unique_candidate_valid_reporting_only",
            }
            _require(
                set(archive.files) >= required_arrays,
                f"{label} NPZ lacks candidate attribution arrays",
            )
            _require(np.array_equal(archive["puzzle"], puzzle), f"{label} NPZ puzzle mismatch")
            _require(np.array_equal(archive["dataset_solution"], solution), f"{label} NPZ solution mismatch")
            _require(np.array_equal(archive["prediction"], prediction), f"{label} NPZ prediction mismatch")

            raw_boards = np.asarray(archive["raw_candidate_boards"], dtype=np.int64)
            raw_energies = np.asarray(
                archive["raw_candidate_float_energies"], dtype=np.float64
            )
            raw_to_unique = np.asarray(
                archive["raw_candidate_to_unique_index"], dtype=np.int64
            )
            unique_boards = np.asarray(
                archive["unique_candidate_boards"], dtype=np.int64
            )
            unique_energies = np.asarray(
                archive["unique_candidate_float_energies"], dtype=np.float64
            )
            multiplicities = np.asarray(
                archive["unique_candidate_multiplicities"], dtype=np.int64
            )
            stored_valid = np.asarray(
                archive["unique_candidate_valid_reporting_only"], dtype=bool
            )

        _require(
            raw_boards.ndim == 2 and raw_boards.shape[1] == profile.model_cells,
            f"{label} raw candidate board shape mismatch",
        )
        _require(
            unique_boards.ndim == 2
            and unique_boards.shape[1] == profile.model_cells
            and len(unique_boards) > 0,
            f"{label} unique candidate board shape mismatch",
        )
        _require(len(raw_boards) == retained, f"{label} retained MAP count/NPZ mismatch")
        _require(
            int(diagnostics.get("unique_candidate_count", -1)) == len(unique_boards),
            f"{label} unique candidate count mismatch",
        )
        _require(
            raw_energies.shape == (len(raw_boards),)
            and raw_to_unique.shape == (len(raw_boards),),
            f"{label} raw candidate energy/index shape mismatch",
        )
        _require(
            unique_energies.shape == (len(unique_boards),)
            and multiplicities.shape == (len(unique_boards),)
            and stored_valid.shape == (len(unique_boards),),
            f"{label} unique candidate metadata shape mismatch",
        )
        _require(
            bool(np.all((raw_to_unique >= 0) & (raw_to_unique < len(unique_boards)))),
            f"{label} raw-to-unique index is out of range",
        )
        _require(
            np.array_equal(raw_boards, unique_boards[raw_to_unique]),
            f"{label} raw candidate boards disagree with unique mapping",
        )
        _require(
            np.array_equal(
                multiplicities,
                np.bincount(raw_to_unique, minlength=len(unique_boards)),
            ),
            f"{label} candidate multiplicities disagree with raw mapping",
        )
        _require(
            np.allclose(
                raw_energies,
                unique_energies[raw_to_unique],
                rtol=0,
                atol=1e-10,
            ),
            f"{label} raw/unique candidate energies disagree",
        )
        _require(
            bool(np.all(unique_boards[:, puzzle >= 0] == puzzle[puzzle >= 0])),
            f"{label} candidate does not preserve clues",
        )

        recomputed_energies = _evaluate_boards(
            unique_boards, pair_costs, unary, pairs
        )
        _require(
            np.allclose(
                unique_energies, recomputed_energies, rtol=0, atol=1e-8
            ),
            f"{label} candidate energies disagree with frozen model",
        )
        recomputed_candidate_valid = np.asarray(
            [_is_valid_solution(board, puzzle) for board in unique_boards],
            dtype=bool,
        )
        _require(
            np.array_equal(stored_valid, recomputed_candidate_valid),
            f"{label} candidate validity flags disagree with recomputation",
        )
        if "candidate_boards" in diagnostics:
            _require(
                np.array_equal(
                    np.asarray(diagnostics["candidate_boards"], dtype=np.int64),
                    unique_boards,
                ),
                f"{label} JSON/NPZ candidate boards disagree",
            )
        if "candidate_float_energies" in diagnostics:
            _require(
                np.allclose(
                    np.asarray(
                        diagnostics["candidate_float_energies"], dtype=np.float64
                    ),
                    unique_energies,
                    rtol=0,
                    atol=1e-10,
                ),
                f"{label} JSON/NPZ candidate energies disagree",
            )
        if "candidate_multiplicities" in diagnostics:
            _require(
                np.array_equal(
                    np.asarray(diagnostics["candidate_multiplicities"], dtype=np.int64),
                    multiplicities,
                ),
                f"{label} JSON/NPZ candidate multiplicities disagree",
            )

        selected_unique = int(diagnostics.get("selected_unique_index", -1))
        _require(
            0 <= selected_unique < len(unique_boards),
            f"{label} selected unique index is invalid",
        )
        _require(
            np.array_equal(unique_boards[selected_unique], prediction),
            f"{label} selected candidate differs from prediction",
        )
        _require(
            math.isclose(
                float(unique_energies[selected_unique]),
                float(unique_energies.min()),
                rel_tol=0,
                abs_tol=1e-10,
            ),
            f"{label} selected candidate is not a minimum-energy candidate",
        )
        selected_energy = float(recomputed_energies[selected_unique])
        _require(
            math.isclose(
                float(record.get("prediction_energy", math.nan)),
                selected_energy,
                rel_tol=0,
                abs_tol=1e-8,
            ),
            f"{label} prediction energy disagrees with frozen model",
        )
        true_energy = float(
            _evaluate_boards(solution, pair_costs, unary, pairs)[0]
        )
        selected_components = np.asarray(
            _energy_components(prediction, pair_costs, unary, pairs),
            dtype=np.float64,
        )
        true_components = np.asarray(
            _energy_components(solution, pair_costs, unary, pairs),
            dtype=np.float64,
        )
        component_delta = selected_components - true_components
        energy_delta = selected_energy - true_energy
        _require(
            math.isclose(
                float(component_delta.sum()), energy_delta, rel_tol=0, abs_tol=1e-8
            ),
            f"{label} energy component attribution does not sum to total",
        )
        row_conflicts, column_conflicts, box_conflicts = _unit_conflict_pairs(
            prediction
        )
        _require(
            _unit_conflict_pairs(solution) == (0, 0, 0),
            f"{label} dataset solution has Sudoku conflicts",
        )
        retained_candidates += len(raw_boards)
        valid_unique_candidates += int(recomputed_candidate_valid.sum())
        valid_retained_candidates += int(
            recomputed_candidate_valid[raw_to_unique].sum()
        )
        attribution_rows.append(
            {
                "dataset_index": expected_index,
                "retained_candidates": len(raw_boards),
                "unique_candidates": len(unique_boards),
                "valid_unique_candidates": int(recomputed_candidate_valid.sum()),
                "valid_retained_candidates": int(
                    recomputed_candidate_valid[raw_to_unique].sum()
                ),
                "selected_energy": selected_energy,
                "true_energy": true_energy,
                "energy_delta": energy_delta,
                "row_conflicts": row_conflicts,
                "column_conflicts": column_conflicts,
                "box_conflicts": box_conflicts,
                "peer_energy_delta": float(component_delta[0]),
                "nonpeer_energy_delta": float(component_delta[1]),
                "unary_energy_delta": float(component_delta[2]),
            }
        )

    solved = sum(valid_flags)
    accuracy = solved / len(records)
    _require(int(inference.get("solved", -1)) == solved, "inference solved count disagrees with recomputation")
    _require(math.isclose(float(inference.get("accuracy", math.nan)), accuracy, rel_tol=0, abs_tol=1e-15), "inference accuracy disagrees with recomputation")
    _require(int(inference.get("equals_dataset_solution", -1)) == sum(equal_flags), "dataset-solution equality count mismatch")
    _require(target_overlap == 0, "evaluation targets overlap the training positive subset")
    _require(int(inference.get("training_evaluation_solution_overlap", -1)) == target_overlap, "reported training overlap disagrees with recomputation")
    _require(
        retained_candidates == reported_retained_candidates,
        "reported MAP retention disagrees with candidate NPZ recomputation",
    )

    component_totals = {
        "peer": float(sum(row["peer_energy_delta"] for row in attribution_rows)),
        "nonpeer": float(
            sum(row["nonpeer_energy_delta"] for row in attribution_rows)
        ),
        "unary": float(sum(row["unary_energy_delta"] for row in attribution_rows)),
        "total": float(sum(row["energy_delta"] for row in attribution_rows)),
    }
    nonpeer_share = (
        abs(component_totals["nonpeer"]) / abs(component_totals["total"])
        if component_totals["total"] != 0
        else 0.0
    )
    requested_candidates = (
        len(records) * profile.inference_replicas_per_puzzle
    )
    all_selected_below_truth = all(
        row["energy_delta"] < 0 for row in attribution_rows
    )
    dense_nonpeer_dominates = bool(
        component_totals["total"] < 0
        and component_totals["nonpeer"] < 0
        and nonpeer_share >= 0.75
    )

    progress = _load(inference_results.parent / "progress.json")
    _require(progress.get("status") == "complete", "inference progress is not complete")
    _require(int(progress.get("completed", -1)) == len(records), "inference progress count mismatch")
    _require(int(progress.get("actual_remote_tasks", -1)) == profile.inference_total_tasks, "inference progress task count mismatch")
    return {
        "inference": inference,
        "records": records,
        "accuracy": accuracy,
        "solved": solved,
        "target_overlap": target_overlap,
        "prediction_overlap": prediction_overlap,
        "retained_candidates": retained_candidates,
        "failure_attribution": {
            "rows": attribution_rows,
            "requested_candidates": requested_candidates,
            "retained_candidates": retained_candidates,
            "valid_unique_candidates": valid_unique_candidates,
            "valid_retained_candidates": valid_retained_candidates,
            "all_selected_below_truth": all_selected_below_truth,
            "component_totals": component_totals,
            "nonpeer_absolute_share_of_total_delta": nonpeer_share,
            "dense_nonpeer_dominates": dense_nonpeer_dominates,
        },
        "reviewed_plan_path": reviewed_path,
        "formal_plan_path": formal_plan_path,
        "preflight_contract_sha256": contract_sha,
        "data_path": data_path,
    }


def _validate_gif(
    gif_trace: Path | None,
    inference_results: Path,
    inference_evidence: dict[str, Any],
    training: dict[str, Any],
    profile: EvidenceProfile,
) -> dict[str, Any] | None:
    if gif_trace is None:
        _require(not profile.require_gif, "formal report requires a GIF trace")
        return None
    gif_trace = gif_trace.resolve()
    trace = _load(gif_trace)
    _bound_path(trace.get("results"), inference_results.resolve(), "GIF results")
    _require(trace.get("results_sha256") == _sha256(inference_results), "GIF trace/results hash mismatch")
    gif_path = Path(str(trace.get("gif", ""))).resolve()
    png_path = Path(str(trace.get("final_png", ""))).resolve()
    _require(gif_path.is_file() and trace.get("gif_sha256") == _sha256(gif_path), "GIF artifact/hash mismatch")
    _require(png_path.is_file() and trace.get("final_png_sha256") == _sha256(png_path), "final PNG artifact/hash mismatch")
    _require(trace.get("candidate_frames_are_parallel_not_iterative") is True, "GIF misstates parallel candidates as a trajectory")
    _require(int(trace.get("dataset_index", -1)) in profile.heldout_indices, "GIF puzzle is not in the held-out set")
    record_order = int(trace.get("record_order", -1))
    _require(0 <= record_order < len(inference_evidence["records"]), "GIF record order is invalid")
    record = inference_evidence["records"][record_order]
    _require(int(trace["dataset_index"]) == int(record["dataset_index"]), "GIF trace selected a different record")
    _require(trace.get("prediction_is_valid") is bool(record["valid"]), "GIF validity differs from results")
    _require(trace.get("checkpoint_sha256") == _sha256(training["model_path"]), "GIF/model binding mismatch")
    _require(trace.get("model_parameter_sha256") == _sha256_model_parameters(training["model"]), "GIF/model-parameter binding mismatch")
    _require(trace.get("training_manifest_sha256") == _sha256(training["manifest_path"]), "GIF/manifest binding mismatch")
    _require(trace.get("training_subset_sha256") == _sha256(training["subset_path"]), "GIF/training-subset binding mismatch")
    _require(trace.get("preflight_contract_sha256") == inference_evidence["preflight_contract_sha256"], "GIF/preflight binding mismatch")
    _require(trace.get("reviewed_preflight_plan_sha256") == _sha256(inference_evidence["reviewed_plan_path"]), "GIF/reviewed-plan binding mismatch")
    return {
        "trace": trace,
        "trace_path": gif_trace,
        "gif_path": gif_path,
        "png_path": png_path,
    }


def build_report(
    training_dir: Path,
    inference_results: Path,
    output: Path,
    *,
    gif_trace: Path | None = None,
    expected_profile: EvidenceProfile = FORMAL_PROFILE,
) -> str:
    """Fail closed on inconsistencies, then return the Markdown report."""

    training = _validate_training(training_dir, expected_profile)
    inference_evidence = _validate_inference(
        inference_results, training, expected_profile
    )
    gif = _validate_gif(
        gif_trace,
        inference_results.resolve(),
        inference_evidence,
        training,
        expected_profile,
    )
    metrics = training["metrics"]
    manifest = training["manifest"]
    history = training["history"]
    rejection = training["rejection"]
    records = inference_evidence["records"]
    sampler = manifest["sampler"]
    hardware = manifest["hardware"]
    config = metrics["config"]
    attribution = inference_evidence["failure_attribution"]

    lines = [
        "# 9×9 CRAM–CIM 训练与推理实验报告",
        "",
        "> 本报告由冻结证据自动生成，并在输出前重新核验训练任务、早停语义、checkpoint、固定保零量化、条件推理矩阵、真实 CIM 后端、候选选择、数据隔离及 GIF 哈希链。",
        "> Sudoku 规则和数据集答案仅用于事后评价，不参与负相采样、硬件返回过滤或候选选择。",
        "",
        "## 1. 核心结论",
        "",
        f"- 训练原计划 `{expected_profile.planned_steps}` 个 step；实际接受并更新参数 `{expected_profile.accepted_steps}` 次（step `0..{expected_profile.rejected_step - 1}`），随后在 step `{expected_profile.rejected_step}` 触发预注册质量门控而终止。**这不是完成了 {expected_profile.planned_steps} 步训练。**",
        f"- 真机共观察 `{expected_profile.observed_training_tasks}` 个训练任务：已接受 step 使用 `{expected_profile.accepted_training_tasks}` 个，门控拒绝 step 使用 `{expected_profile.training_tasks_per_step}` 个。拒绝发生在参数、优化器和 latest checkpoint 更新之前。",
        f"- step `{expected_profile.rejected_step}` 的严格 one-hot 保留率为 `{100 * training['rejection_rate']:.3f}%`（`{expected_profile.rejected_retained_states}/{expected_profile.rejected_candidate_rows}`），低于 `{100 * training['minimum_onehot_rate']:.1f}%`；保留样本 `{expected_profile.rejected_retained_states}` 也低于最低要求 `{training['minimum_negative']}`，因此没有把该批次用于更新。",
        f"- 条件推理在 `{len(records)}` 道固定 held-out 题上解出 `{inference_evidence['solved']}` 道，重新计算准确率为 `{100 * inference_evidence['accuracy']:.2f}%`；共执行 `{expected_profile.inference_total_tasks}` 个真实 CIM 任务。",
        f"- 从 `positive_subset.npz` 的真实 solutions 与逐题 dataset solution 重新计算，测试目标与训练正样本重叠为 `{inference_evidence['target_overlap']}`；预测棋盘与训练正样本重叠为 `{inference_evidence['prediction_overlap']}`。",
        "",
        "## 2. 数据、模型与训练设计",
        "",
        "| 项目 | 冻结值 |",
        "|---|---:|",
        f"| 训练完整终盘 | `{manifest['training_rows']}` |",
        f"| CRAM 参数 | `{manifest['model']['parameters']}`（K `{tuple(training['model']['K'].shape)}`，B `{tuple(training['model']['B'].shape)}`） |",
        f"| 计划 / 接受 / 拒绝 step | `{expected_profile.planned_steps} / {expected_profile.accepted_steps} / {expected_profile.rejected_step}` |",
        f"| 每 step 扰动 × 真机重复 | `{expected_profile.perturbations_per_step} × {expected_profile.hardware_repeats_per_perturbation}` |",
        f"| 每任务返回行 | `{expected_profile.training_sample_number}` |",
        f"| 每完整训练 block 的物理 spins | `{hardware['physical_spins_per_full_block']}` |",
        f"| 学习率 / L2 / 梯度裁剪 | `{config['learning_rate']} / {config['l2']} / {config['gradient_clip']}` |",
        f"| unary / pairwise Gumbel 扰动 | `{sampler['unary_scale']} / {sampler['pairwise_scale']}` |",
        f"| 参考 spins / 同步 penalty | `{sampler['reference_spins']} / {sampler['synchronization_penalty']}` |",
        "",
        f"每个接受 step 先为 {expected_profile.perturbations_per_step} 个扰动分别编译矩阵，再按预注册 randomized complete-block 顺序执行 {expected_profile.hardware_repeats_per_perturbation} 轮真机重复。每个扰动簇内部保留所有参考对齐且 one-hot 合法的返回行及其重数，然后让各簇等权进入负相。训练没有 Gibbs 矫正、局部修复、择优重跑或 Sudoku oracle。",
        "",
        "## 3. 固定保零量化",
        "",
        f"训练和推理都固定使用 `scale={expected_profile.quantization_scale:g}`，而非逐矩阵自适应缩放。精确零始终映射为整数零；全部 `{expected_profile.observed_training_tasks}` 份训练 task evidence 的 `exact_zero_to_nonzero` 总数经复核为 `0`。one-hot 耦合固定为 `{expected_profile.onehot_integer_level}`，参考同步耦合固定为 `127`，二者存活率均为 `100%`。",
        "",
        "每个 step 都记录 learned-K 交叉变量边存活率、非零到零率、重建误差和扰动存活率；门控在更新前执行。推理还对每题重新验证 int8 范围、保零、learned-K 存活率、one-hot/同步边和 clue reduction 能量恒等式（最大允许误差 `1e-8`）。",
        "",
        "## 4. 已接受 step 的训练结果",
        "",
        "| step | 负样本 | one-hot 合法率 | 参考对齐率 | learned-K 最低存活率 | 最大非零→零率 | pair moment MAE | 参数范数 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in history:
        evidence = row["sampler"]
        lines.append(
            "| {step} | {negative} | {onehot} | {alignment} | {survival} | {zero} | {mae} | {norm} |".format(
                step=row["step"],
                negative=row["negative_samples"],
                onehot=f"{100 * float(evidence['onehot_valid_rate']):.3f}%",
                alignment=f"{100 * float(row['whole_step_reference_alignment_rate']):.3f}%",
                survival=f"{100 * float(row['minimum_learned_k_cross_variable_logical_edge_survival_rate']):.3f}%",
                zero=f"{100 * float(row['maximum_nonzero_to_zero_rate']):.3f}%",
                mae=_fmt(row["pair_moment_mae"], 6),
                norm=_fmt(row["parameter_norm_after_update"], 4),
            )
        )

    lines.extend(
        [
            "",
            "## 5. 质量门控早停",
            "",
            f"step `{expected_profile.rejected_step}` 的 `{expected_profile.training_tasks_per_step}` 个预注册任务全部执行后才做整体门控。它返回 `{rejection['candidate_rows']}` 行，严格保留 `{rejection['retained_states']}` 行；触发原因是“{rejection['reason']}”。证据明确记录 `parameters_updated=false`、`optimizer_updated=false`、`latest_checkpoint_advanced=false` 和 `quality_retry_allowed=false`。因此最终 `model.pt` 是 step `{expected_profile.rejected_step - 1}` 的最后接受状态，而不是失败 batch 的状态。",
            "",
            "## 6. 中断恢复事件",
            "",
        ]
    )
    if training["recovery_paths"]:
        lines.append("恢复只复用了原任务名、原矩阵和已有结果缓存，不改变预注册计划，也没有按质量选择重试：")
        lines.append("")
        for path in training["recovery_paths"]:
            lines.append(
                f"- [{path.name}]({_relative(path, output)}) — SHA-256 `{_sha256(path)}`"
            )
    else:
        lines.append("该证据 profile 没有恢复事件。")

    lines.extend(
        [
            "",
            "## 7. 真实 CIM 条件推理流程",
            "",
            "1. 从冻结的最后接受模型读取浮点 K/B，并验证 model、manifest、subset、finalization 与 checkpoint 的 SHA-256 绑定。",
            "2. 对每题精确代入 clues：clue–free 相互作用并入自由格 unary，clue–clue 相互作用并入常数；在非平凡状态上验证裁剪前后能量恒等。",
            f"3. 每题编译 `{expected_profile.inference_replicas_per_puzzle}` 个零扰动 replica；固定 `scale=48`、one-hot `-96`、同步 `127`，离线计划为 `{expected_profile.inference_tasks_per_puzzle}` 个任务。",
            "4. 将离线矩阵哈希与正式重编译、sampler task record 及 `kaiwu.cim.CIMOptimizer.solve` 后端记录逐一比较。",
            "5. 每个 replica 至多保留一个严格可解码的整数 MAP winner；最后只按训练得到的原始浮点 CRAM 能量选最低者。答案和 Sudoku 合法性均不参与选择。",
            "",
            f"held-out indices 固定为 `{list(expected_profile.heldout_indices)}`。推理没有 unary/pairwise 扰动，总计请求 `{len(records) * expected_profile.inference_replicas_per_puzzle}` 个 replica，严格解码后保留 `{inference_evidence['retained_candidates']}` 个候选。",
            "",
            "## 8. 逐题推理结果",
            "",
            "| 顺序 | 数据行 | clues | replica 保留/请求 | 唯一候选 | 真机任务 | 输出能量 | 合法 | 等于数据答案 | 墙钟/s |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in records:
        diagnostic = row["diagnostics"]
        lines.append(
            "| {order} | {index} | {clues} | {kept}/{requested} | {unique} | {tasks} | {energy} | {valid} | {equal} | {seconds} |".format(
                order=row["order"],
                index=row["dataset_index"],
                clues=row["clues"],
                kept=diagnostic["retained_replica_candidates"],
                requested=diagnostic["requested_replicas"],
                unique=diagnostic["unique_candidate_count"],
                tasks=row["remote_tasks"],
                energy=_fmt(row["prediction_energy"], 6),
                valid="是" if row["valid"] else "否",
                equal="是" if row["equals_dataset_solution"] else "否",
                seconds=_fmt(row["seconds"], 3),
            )
        )

    unique_candidates = sum(
        int(row["unique_candidates"]) for row in attribution["rows"]
    )
    map_retention_rate = (
        attribution["retained_candidates"] / attribution["requested_candidates"]
    )
    last_energy_gap = training["last_negative_minus_positive"]
    failure_signature = bool(
        inference_evidence["solved"] == 0
        and attribution["valid_unique_candidates"] == 0
        and attribution["all_selected_below_truth"]
    )
    lines.extend(
        [
            "",
            "## 9. 失败归因与下一轮方案",
            "",
            "下表不信任 `results.json` 中的能量或合法性汇总：报告构建器从冻结 `model.pt` 重新计算每个候选的浮点 CRAM 能量，从逐题 NPZ 重新计算 MAP 保留数、Sudoku 合法性与行/列/宫冲突对，并把总能量差拆成 peer、nonpeer 和 B 三部分。",
            "",
            f"整个推理实验的整数 MAP 保留为 `{attribution['retained_candidates']}/{attribution['requested_candidates']}`（`{100 * map_retention_rate:.2f}%`）；共 `{unique_candidates}` 个唯一候选，重算后合法唯一候选为 `{attribution['valid_unique_candidates']}`，按重数计的合法保留候选为 `{attribution['valid_retained_candidates']}`。",
            "",
            "| 数据行 | MAP 保留 | 合法唯一候选 | 行/列/宫冲突对 | 输出 E | 真解 E | 输出−真解 | peer 差 | nonpeer 差 | B 差 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in attribution["rows"]:
        lines.append(
            "| {index} | {retained} | {valid} | {rows}/{columns}/{boxes} | {selected} | {truth} | {delta} | {peer} | {nonpeer} | {unary} |".format(
                index=row["dataset_index"],
                retained=row["retained_candidates"],
                valid=row["valid_unique_candidates"],
                rows=row["row_conflicts"],
                columns=row["column_conflicts"],
                boxes=row["box_conflicts"],
                selected=_fmt(row["selected_energy"], 6),
                truth=_fmt(row["true_energy"], 6),
                delta=_fmt(row["energy_delta"], 6),
                peer=_fmt(row["peer_energy_delta"], 6),
                nonpeer=_fmt(row["nonpeer_energy_delta"], 6),
                unary=_fmt(row["unary_energy_delta"], 6),
            )
        )
    lines.extend(
        [
            "",
            f"训练最后一个接受 step `{expected_profile.rejected_step - 1}` 在更新前的正相均能量为 `{training['last_positive_energy_before_update']:.6f}`，等权负相均能量为 `{training['last_negative_energy_before_update']:.6f}`，动态计算 `E_negative − E_positive = {last_energy_gap:.6f}`。对以低能量表示高概率的模型，该差值若为负，说明硬件负相仍被模型评为比数据正相更低能量。",
            "",
        ]
    )
    if failure_signature:
        lines.append(
            "**归因结论：这是能量模型/训练失败，不是真解在最后 rerank 中被选择策略误丢。** 保留的候选里没有一个合法数独，且每题被选冲突棋盘的未量化浮点能量都低于数据真解。因此保零量化不是这个排序反转的根因。"
        )
        if map_retention_rate >= 0.9:
            lines.append(
                f"- reference/one-hot 缺陷不是 `0/{len(records)}` 的主因：整数 MAP 已严格保留 `{100 * map_retention_rate:.2f}%`，但这些可解码候选仍全部违反 Sudoku 约束。"
            )
        if attribution["dense_nonpeer_dominates"]:
            totals = attribution["component_totals"]
            lines.append(
                f"- 错误能量优势由 dense nonpeer 项主导：五题累计总能量差为 `{totals['total']:.6f}`，nonpeer 差为 `{totals['nonpeer']:.6f}`，其绝对值为总差绝对值的 `{100 * attribution['nonpeer_absolute_share_of_total_delta']:.2f}%`。"
            )
        if last_energy_gap < 0:
            lines.append(
                "- 训练未收敛：最后接受 step 的负相仍比正相低能，随后训练又因 one-hot 质量门在更新前终止。"
            )
        lines.append(
            "- 简单增加推理 replicas 不是直接修复：当前选择目标会继续偏好能量更低的无效态；必须先修复学得能量的全局排序。"
        )
    else:
        lines.append(
            "该证据 profile 没有同时满足“零解、零合法候选、且每题无效输出能量低于真解”的失败签名，因此构建器不会硬编造上述失败结论。"
        )

    lines.extend(
        [
            "",
            "### 下一轮预注册改进",
            "",
            "1. 先增加正样本覆盖和可接受更新次数，降低学习率，不再用少量 step 的 peer 识别率代替全局能量分离。",
            "2. 对 dense nonpeer K 引入 proximal L1、更强稀疏或对称参数共享；若实验允许使用显式 Sudoku 结构，可将 nonpeer K 固定为零作强基线。",
            "3. 在正式重训前重做 learned-scale one-hot penalty 预飞行，并用更多预注册真机 repeats 降低负相可用行数波动；任何 penalty 改动都必须重新通过 int8、保零和边存活门。",
            "4. 增加独立 held-out 能量分离门：在发起正式推理前，必须证明真解能量低于硬件负样本并留有正 margin。",
            "5. 只有模型通过上述门控后，才评估增加推理 replicas 或改为保留更多严格候选再做浮点 rerank。不使用 Sudoku 合法性后过滤来掩盖纯 EBM 排序失败。",
            "",
            "## 10. 一次性推理 GIF",
            "",
        ]
    )
    if gif is None:
        lines.append("此非正式 profile 未要求 GIF。")
    else:
        lines.extend(
            [
                f"![9×9 真实 CIM 一次性并行推理]({_relative(gif['gif_path'], output)})",
                "",
                "GIF 的候选帧来自同一次真实 CIM 推理批次中的并行 replicas，是能量排序展示，不是软件逐步搜索轨迹。trace 同时绑定 results、冻结模型、训练 manifest、预飞行 contract、GIF 和最终 PNG。",
            ]
        )

    artifacts: list[tuple[str, Path]] = [
        ("最后接受模型", training["model_path"]),
        ("训练 metrics", training["metrics_path"]),
        ("训练 manifest", training["manifest_path"]),
        ("训练正样本子集", training["subset_path"]),
        ("早停 finalization", training["finalization_path"]),
        ("训练 progress", training["progress_path"]),
        ("拒绝 step 证据", training["rejection_path"]),
        ("推理预飞行计划", inference_evidence["reviewed_plan_path"]),
        ("正式推理计划", inference_evidence["formal_plan_path"]),
        ("推理 results", inference_results.resolve()),
    ]
    if gif is not None:
        artifacts.extend(
            [
                ("GIF trace", gif["trace_path"]),
                ("GIF", gif["gif_path"]),
                ("最终 PNG", gif["png_path"]),
            ]
        )
    lines.extend(
        [
            "",
            "## 11. 可审计产物",
            "",
            "| 产物 | 路径 | SHA-256 |",
            "|---|---|---|",
        ]
    )
    for label, path in artifacts:
        lines.append(f"| {label} | `{_relative(path, output)}` | `{_sha256(path)}` |")
    lines.extend(
        [
            "",
            f"训练审计重新读取了 `{expected_profile.accepted_steps + 1}` 份 submission schedule、`{expected_profile.observed_training_tasks}` 份 task record、`{expected_profile.observed_training_tasks}` 份输入矩阵和 `{expected_profile.observed_training_tasks}` 份原始返回，并验证每个扰动的 {expected_profile.hardware_repeats_per_perturbation} 次重复使用同一整数矩阵。推理审计重新读取逐题 JSON/NPZ、真实后端 task records、预飞行矩阵哈希和 held-out 数据。任何缺失、篡改或汇总不一致都会使报告构建失败。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--inference-results", type=Path, required=True)
    parser.add_argument("--gif-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = build_report(
            args.training_dir,
            args.inference_results,
            args.output,
            gif_trace=args.gif_trace,
            expected_profile=FORMAL_PROFILE,
        )
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(args.output)
    print(str(args.output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
