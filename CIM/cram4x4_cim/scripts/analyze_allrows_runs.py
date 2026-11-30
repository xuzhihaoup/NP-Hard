#!/usr/bin/env python3
"""Compare pure-CIM all-returned training trajectories without remote calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.sudoku import N_CELLS, N_VALUES, enumerate_solutions


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _distribution(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(array) == 0 or not np.isfinite(array).all():
        raise ValueError("distribution input must be finite and nonempty")
    return {
        "minimum": float(array.min()),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "maximum": float(array.max()),
        "standard_deviation": float(array.std()),
    }


def _reported_integer(value: Any, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} is not an integer")
    return int(value)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} is not numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is not numeric") from error
    if not np.isfinite(result):
        raise ValueError(f"{name} is not finite")
    return result


def _integer_like(value: float, name: str, *, tolerance: float = 1e-8) -> int:
    nearest = int(round(value))
    _require(
        math.isclose(value, nearest, abs_tol=tolerance, rel_tol=0.0),
        f"{name} is not compatible with integer observations",
    )
    return nearest


def _validate_per_block_journal(
    blocks: Any,
    *,
    returned_rows_per_task: Any,
    submitted_blocks_per_task: Any,
) -> dict[str, int]:
    """Validate persisted per-block summaries without claiming a raw-result replay."""

    _require(isinstance(blocks, list) and blocks, "per-block journal is missing")
    _require(
        isinstance(returned_rows_per_task, list)
        and isinstance(submitted_blocks_per_task, list)
        and len(returned_rows_per_task) == len(submitted_blocks_per_task) > 0,
        "task/block row journals are not aligned",
    )
    task_rows = [
        _reported_integer(value, f"returned_rows_per_task[{index}]")
        for index, value in enumerate(returned_rows_per_task)
    ]
    task_blocks = [
        _reported_integer(value, f"submitted_blocks_per_task[{index}]")
        for index, value in enumerate(submitted_blocks_per_task)
    ]
    _require(all(value > 0 for value in task_rows), "returned task rows must be positive")
    _require(all(value > 0 for value in task_blocks), "submitted block counts must be positive")
    expected_locations = [
        (task_index, block_index)
        for task_index, block_count in enumerate(task_blocks)
        for block_index in range(block_count)
    ]
    _require(len(blocks) == len(expected_locations), "per-block journal length is wrong")

    returned_total = valid_total = invalid_total = 0
    for position, (block, expected_location) in enumerate(zip(blocks, expected_locations)):
        _require(isinstance(block, dict), f"block[{position}] is not an object")
        task_index = _reported_integer(block.get("task_index"), f"block[{position}].task_index")
        block_index = _reported_integer(
            block.get("block_in_task"), f"block[{position}].block_in_task"
        )
        _require(
            (task_index, block_index) == expected_location,
            f"block[{position}] has the wrong task/block location",
        )
        returned = _reported_integer(block.get("returned_rows"), f"block[{position}].returned_rows")
        valid = _reported_integer(block.get("onehot_valid"), f"block[{position}].onehot_valid")
        invalid = _reported_integer(block.get("onehot_invalid"), f"block[{position}].onehot_invalid")
        _require(
            returned == task_rows[task_index] and valid >= 0 and invalid >= 0
            and valid + invalid == returned,
            f"block[{position}] row counts do not conserve",
        )
        valid_rate = _finite_float(block.get("onehot_valid_rate"), f"block[{position}].onehot_valid_rate")
        _require(
            0.0 <= valid_rate <= 1.0
            and math.isclose(valid_rate, valid / returned, abs_tol=1e-12, rel_tol=1e-12),
            f"block[{position}] valid rate disagrees with counts",
        )
        unique = _reported_integer(block.get("unique_valid_states"), f"block[{position}].unique_valid_states")
        _require(
            (valid == 0 and unique == 0) or (valid > 0 and 1 <= unique <= valid),
            f"block[{position}] unique-state count is impossible",
        )
        duplicate_rate = _finite_float(block.get("duplicate_rate"), f"block[{position}].duplicate_rate")
        expected_duplicate = 0.0 if valid == 0 else 1.0 - unique / valid
        _require(
            0.0 <= duplicate_rate <= 1.0
            and math.isclose(duplicate_rate, expected_duplicate, abs_tol=1e-12, rel_tol=1e-12),
            f"block[{position}] duplicate rate disagrees with counts",
        )
        maximum_frequency = _finite_float(
            block.get("maximum_state_frequency"), f"block[{position}].maximum_state_frequency"
        )
        effective_states = _finite_float(
            block.get("frequency_effective_states"), f"block[{position}].frequency_effective_states"
        )
        if valid == 0:
            _require(
                maximum_frequency == 0.0 and effective_states == 0.0,
                f"block[{position}] empty-valid frequency statistics are nonzero",
            )
        else:
            maximum_count = _integer_like(
                maximum_frequency * valid, f"block[{position}] maximum multiplicity"
            )
            _require(
                math.ceil(valid / unique) <= maximum_count <= valid - unique + 1,
                f"block[{position}] maximum state frequency is impossible",
            )
            square_sum = _integer_like(
                valid * valid / effective_states,
                f"block[{position}] inverse-Simpson square sum",
            )
            _require(
                1.0 <= effective_states <= unique
                and square_sum % 2 == valid % 2
                and maximum_count**2 <= square_sum <= maximum_count * valid,
                f"block[{position}] inverse-Simpson statistic is impossible",
            )
        minimum_energy = _finite_float(
            block.get("integer_energy_minimum"), f"block[{position}].integer_energy_minimum"
        )
        mean_energy = _finite_float(
            block.get("integer_energy_mean"), f"block[{position}].integer_energy_mean"
        )
        deviation = _finite_float(
            block.get("integer_energy_standard_deviation"),
            f"block[{position}].integer_energy_standard_deviation",
        )
        _require(deviation >= 0.0 and mean_energy >= minimum_energy, f"block[{position}] energy moments are invalid")
        _integer_like(minimum_energy, f"block[{position}] minimum integer energy")
        _integer_like(mean_energy * returned, f"block[{position}] integer energy sum", tolerance=1e-6)
        minimum_rate = _finite_float(
            block.get("minimum_energy_hit_rate"), f"block[{position}].minimum_energy_hit_rate"
        )
        minimum_count = _integer_like(
            minimum_rate * returned, f"block[{position}] minimum-energy count"
        )
        unique_energies = _reported_integer(
            block.get("unique_integer_energies"), f"block[{position}].unique_integer_energies"
        )
        _require(
            1 <= unique_energies <= returned
            and 1 <= minimum_count <= returned - unique_energies + 1,
            f"block[{position}] integer-energy counts are impossible",
        )
        if unique_energies == 1:
            _require(
                minimum_count == returned and deviation == 0.0 and mean_energy == minimum_energy,
                f"block[{position}] constant-energy statistics disagree",
            )
        else:
            _require(deviation > 0.0 and mean_energy > minimum_energy, f"block[{position}] multi-energy statistics disagree")
        returned_total += returned
        valid_total += valid
        invalid_total += invalid
    return {
        "blocks": len(blocks),
        "returned_rows": returned_total,
        "onehot_valid": valid_total,
        "onehot_invalid": invalid_total,
    }


def _load_model(payload: dict[str, Any]) -> CRAM4x4:
    model = CRAM4x4(dtype=torch.float64)
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    return model


def _model_metrics(
    model: CRAM4x4,
    random_boards: np.ndarray,
    *,
    temperature: float,
    parameter_clip: float | None,
) -> dict[str, Any]:
    _require(np.isfinite(temperature) and temperature > 0.0, "temperature must be positive")
    if parameter_clip is not None:
        _require(
            np.isfinite(parameter_clip) and parameter_clip > 0.0,
            "parameter_clip must be positive or null",
        )
    energy = model.to_categorical()
    solutions = enumerate_solutions()
    legal_energy = np.asarray(energy.evaluate(solutions), dtype=np.float64)
    margins: list[float] = []
    nll: list[float] = []
    correct = 0
    corruptions: list[np.ndarray] = []
    source_energy: list[float] = []
    for solution, board_energy in zip(solutions, legal_energy):
        fields = energy.fields(solution)
        for cell in range(N_CELLS):
            target = int(solution[cell])
            alternatives = np.delete(fields[cell], target)
            margins.append(float(alternatives.min() - fields[cell, target]))
            correct += int(int(np.argmin(fields[cell])) == target)
            logits = -np.asarray(fields[cell], dtype=np.float64) / temperature
            maximum = float(logits.max())
            log_partition = maximum + float(np.log(np.exp(logits - maximum).sum()))
            nll.append(log_partition - float(logits[target]))
            for value in range(N_VALUES):
                if value != target:
                    changed = solution.copy()
                    changed[cell] = value
                    corruptions.append(changed)
                    source_energy.append(float(board_energy))
    corruption_energy = np.asarray(
        energy.evaluate(np.asarray(corruptions, dtype=np.int64)), dtype=np.float64
    )
    corruption_delta = corruption_energy - np.asarray(source_energy, dtype=np.float64)
    random_energy = np.asarray(energy.evaluate(random_boards), dtype=np.float64)
    parameters = np.concatenate(
        (
            model.K.detach().cpu().numpy().reshape(-1),
            model.B.detach().cpu().numpy().reshape(-1),
        )
    )
    margin_array = np.asarray(margins, dtype=np.float64)
    clip_hits = (
        None
        if parameter_clip is None
        else int(np.count_nonzero(np.abs(parameters) >= parameter_clip))
    )
    return {
        "pseudolikelihood_nll": float(np.mean(nll)),
        "conditional_top1_accuracy": float(correct / len(nll)),
        "conditional_strict_minimum_rate": float(np.mean(margin_array > 0.0)),
        "conditional_tied_minimum_rate": float(np.mean(margin_array == 0.0)),
        "conditional_margin": _distribution(margin_array),
        "corruption_above_source_rate": float(np.mean(corruption_delta > 0.0)),
        "corruption_delta": _distribution(corruption_delta),
        "legal_energy": _distribution(legal_energy),
        "random_energy": _distribution(random_energy),
        "random_at_or_below_maximum_legal_rate": float(
            np.mean(random_energy <= legal_energy.max())
        ),
        "parameter_l2_norm": float(np.linalg.norm(parameters)),
        "parameter_maximum_absolute": float(np.abs(parameters).max(initial=0.0)),
        "parameter_clip_threshold": parameter_clip,
        "parameter_clip_hits": clip_hits,
        "temperature": temperature,
        "argmin_tie_qualification": (
            "conditional_top1_accuracy uses first-index tie breaking; "
            "conditional_strict_minimum_rate is tie independent"
        ),
    }


def _step_sampling_metrics(metric: dict[str, Any]) -> dict[str, Any]:
    sampler = metric["sampler"]
    blocks = sampler.get("per_block_sampling", [])
    _require(sampler.get("candidate_policy") == "all_returned", "step is not all_returned")
    _require(sampler.get("all_returned_samples_used") is True, "all-row attestation is missing")
    discarded = _reported_integer(
        sampler.get("discarded_valid_candidates"), "discarded_valid_candidates"
    )
    _require(discarded == 0, "a valid row was discarded")
    independent = _reported_integer(
        sampler.get("independent_factor_perturbations"),
        "independent_factor_perturbations",
    )
    candidates = _reported_integer(
        sampler.get("candidate_states_before_onehot"),
        "candidate_states_before_onehot",
    )
    valid = _reported_integer(
        sampler.get("onehot_valid_candidates"), "onehot_valid_candidates"
    )
    invalid = _reported_integer(
        sampler.get("onehot_invalid_candidates"), "onehot_invalid_candidates"
    )
    _require(independent > 0 and len(blocks) == independent, "per-block journal is incomplete")
    _require(
        candidates > 0 and valid >= 0 and invalid >= 0 and valid + invalid == candidates,
        "candidate counts do not conserve",
    )
    used = _reported_integer(metric.get("negative_samples_used"), "negative_samples_used")
    _require(used == valid, "valid rows were not all used")
    block_audit = _validate_per_block_journal(
        blocks,
        returned_rows_per_task=sampler.get("returned_rows_per_task"),
        submitted_blocks_per_task=sampler.get("submitted_blocks_per_task"),
    )
    _require(
        block_audit["returned_rows"] == candidates,
        "per-block returned rows disagree with aggregate",
    )
    _require(
        block_audit["onehot_valid"] == valid
        and block_audit["onehot_invalid"] == invalid,
        "per-block one-hot counts disagree with aggregate",
    )
    aggregate_valid_rate = _finite_float(
        sampler.get("onehot_valid_rate"), "onehot_valid_rate"
    )
    _require(
        0.0 <= aggregate_valid_rate <= 1.0
        and math.isclose(
            aggregate_valid_rate, valid / candidates, abs_tol=1e-12, rel_tol=1e-12
        ),
        "aggregate one-hot valid rate disagrees with counts",
    )
    result = {
        "step": _reported_integer(metric["step"], "step"),
        "pair_moment_mae": float(metric["pair_moment_mae"]),
        "unary_moment_mae": float(metric["unary_moment_mae"]),
        "gradient_norm_before_clip": float(metric["gradient_norm_before_clip"]),
        "parameter_norm_recorded": float(metric["parameter_norm"]),
        "negative_samples_used": used,
        "negative_unique_states": _reported_integer(
            metric["negative_unique_states"], "negative_unique_states"
        ),
        "negative_sudoku_valid_rate": float(metric["negative_sudoku_valid_rate"]),
        "independent_factor_perturbations": independent,
        "block_row_candidates": candidates,
        "onehot_valid_candidates": valid,
        "onehot_invalid_candidates": invalid,
        "onehot_valid_rate": aggregate_valid_rate,
        "discarded_valid_candidates": discarded,
        "remote_tasks": _reported_integer(sampler["tasks"], "tasks"),
        "per_block_journal_structure_validated": True,
        "raw_result_rows_replayed": False,
    }
    if blocks:
        for key in (
            "onehot_valid_rate",
            "duplicate_rate",
            "maximum_state_frequency",
            "frequency_effective_states",
            "minimum_energy_hit_rate",
        ):
            result[f"per_block_{key}"] = _distribution(
                np.asarray([block[key] for block in blocks], dtype=np.float64)
            )
    return result


def analyze_run(run_dir: Path, random_boards: np.ndarray) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"missing {metrics_path}")
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    _require(isinstance(report, dict), f"metrics root is not an object in {run_dir}")
    _require(
        report.get("sampler") == "kaiwu-real-cim-only-from-zero",
        f"run is not the fail-closed real-CIM path: {run_dir}",
    )
    metadata = report.get("run_metadata")
    _require(isinstance(metadata, dict), f"run has no lineage: {run_dir}")
    required_lineage = {
        "provenance": "real-cim-from-zero",
        "initialization": "all-zero-K-B-and-Adam",
        "positive_dataset": "all-288-valid-4x4-solutions",
        "negative_phase": "kaiwu-real-cim-factor-perturbed-all-returned-rows",
        "candidate_policy": "all_returned",
        "software_negative_samples": 0,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "fallback_backend": None,
        "sudoku_filter_on_negative_states": False,
        "task_mode": "sampling",
    }
    for key, expected in required_lineage.items():
        _require(metadata.get(key) == expected, f"lineage mismatch for {key!r} in {run_dir}")

    config = report.get("config")
    history = report.get("history")
    _require(isinstance(config, dict), f"run has no config: {run_dir}")
    _require(isinstance(history, list) and history, f"run has no history: {run_dir}")
    _require(int(config.get("steps", -1)) == len(history), f"steps/history mismatch in {run_dir}")
    temperature = float(config.get("temperature", float("nan")))
    parameter_clip_raw = config.get("parameter_clip")
    parameter_clip = None if parameter_clip_raw is None else float(parameter_clip_raw)

    checkpoints = [
        run_dir / "checkpoints" / f"step_{step:04d}.pt"
        for step in range(len(history))
    ]
    _require(all(path.is_file() for path in checkpoints), f"checkpoint sequence is incomplete in {run_dir}")

    zero = CRAM4x4(dtype=torch.float64)
    trajectory: list[dict[str, Any]] = [
        {
            "step": -1,
            "model": _model_metrics(
                zero,
                random_boards,
                temperature=temperature,
                parameter_clip=parameter_clip,
            ),
        }
    ]
    previous_parameters = np.zeros(zero.parameter_count, dtype=np.float64)
    checkpoint_evidence: list[dict[str, Any]] = []
    final_payload: dict[str, Any] | None = None
    for expected_step, (checkpoint, metric) in enumerate(zip(checkpoints, history)):
        _require(isinstance(metric, dict), f"history step {expected_step} is not an object")
        _require(int(metric.get("step", -1)) == expected_step, f"history is reordered in {run_dir}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        _require(isinstance(payload, dict), f"checkpoint is not a mapping: {checkpoint}")
        _require(int(payload.get("step", -1)) == expected_step, f"checkpoint step mismatch: {checkpoint}")
        _require(payload.get("run_metadata") == metadata, f"checkpoint lineage mismatch: {checkpoint}")
        saved_config = payload.get("config")
        _require(isinstance(saved_config, dict), f"checkpoint config missing: {checkpoint}")
        for key, value in config.items():
            if key != "steps":
                _require(saved_config.get(key) == value, f"checkpoint config mismatch for {key}: {checkpoint}")
        _require(
            int(saved_config.get("steps", -1)) >= expected_step + 1
            and int(saved_config.get("steps", -1)) <= len(history),
            f"checkpoint stage step limit is invalid: {checkpoint}",
        )
        _require(
            payload.get("history") == history[: expected_step + 1],
            f"checkpoint history prefix mismatch: {checkpoint}",
        )
        _require(
            payload.get("required_negative_evidence") == "real-cim-all-returned",
            f"checkpoint does not require all-returned real-CIM evidence: {checkpoint}",
        )
        model = _load_model(payload)
        current_parameters = np.concatenate(
            (
                model.K.detach().cpu().numpy().reshape(-1),
                model.B.detach().cpu().numpy().reshape(-1),
            )
        )
        update = current_parameters - previous_parameters
        trajectory.append(
            {
                "step": int(metric["step"]),
                "model": _model_metrics(
                    model,
                    random_boards,
                    temperature=temperature,
                    parameter_clip=parameter_clip,
                ),
                "optimizer_update_l2_norm": float(np.linalg.norm(update)),
                "relative_optimizer_update": float(
                    np.linalg.norm(update) / max(np.linalg.norm(current_parameters), 1e-300)
                ),
                "sampling": _step_sampling_metrics(metric),
            }
        )
        previous_parameters = current_parameters
        checkpoint_evidence.append(
            {
                "step": expected_step,
                "path": str(checkpoint.resolve()),
                "sha256": _sha256_file(checkpoint),
                "stage_steps": int(saved_config["steps"]),
            }
        )
        final_payload = payload

    model_path = run_dir / "model.pt"
    _require(model_path.is_file(), f"compact model is missing in {run_dir}")
    compact = torch.load(model_path, map_location="cpu", weights_only=True)
    _require(isinstance(compact, dict) and final_payload is not None, f"compact model is invalid in {run_dir}")
    _require(compact.get("sampler") == "kaiwu-real-cim-only-from-zero", "compact sampler mismatch")
    _require(compact.get("config") == config, "compact model config mismatch")
    _require(compact.get("run_metadata") == metadata, "compact model lineage mismatch")
    _require(compact.get("history") == history, "compact model history mismatch")
    for name in ("K", "B"):
        _require(
            isinstance(compact.get(name), torch.Tensor)
            and isinstance(final_payload.get(name), torch.Tensor)
            and torch.equal(compact[name].cpu(), final_payload[name].cpu()),
            f"compact model {name} differs from final resumable checkpoint",
        )

    return {
        "run_dir": str(run_dir.resolve()),
        "run_id": metadata.get("run_id"),
        "config": config,
        "seconds": float(report["seconds"]),
        "evidence": {
            "metrics_path": str(metrics_path.resolve()),
            "metrics_sha256": _sha256_file(metrics_path),
            "model_path": str(model_path.resolve()),
            "model_sha256": _sha256_file(model_path),
            "compact_model_matches_final_checkpoint": True,
            "checkpoint_sequence": checkpoint_evidence,
            "lineage_validated": True,
            "all_returned_count_conservation_validated": True,
            "per_block_journal_structure_validated": True,
            "raw_cim_result_rows_replayed_by_this_analyzer": False,
            "qualification": (
                "This comparison validates persisted journal structure and count "
                "conservation. The dedicated model audit performs stricter moment "
                "feasibility checks; this analyzer does not reopen raw SDK result files."
            ),
        },
        "trajectory": trajectory,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-states", type=int, default=20_000)
    parser.add_argument("--random-seed", type=int, default=20261129)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.random_states < 1:
        parser.error("random-states must be positive")
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite {output}; pass --overwrite")
    rng = np.random.default_rng(args.random_seed)
    random_boards = rng.integers(
        0,
        N_VALUES,
        size=(args.random_states, N_CELLS),
        dtype=np.int64,
    )
    payload = {
        "analysis": "all-returned-pure-cim-training-comparison",
        "offline_only": True,
        "remote_tasks_submitted": 0,
        "random_states": args.random_states,
        "random_seed": args.random_seed,
        "random_boards_typed_array_sha256": _sha256_array(random_boards),
        "estimator_qualification": (
            "Each task pools every valid returned block-row with multiplicity. "
            "Rows within a block share one factor perturbation; raw rows are not "
            "independent perturb-and-MAP samples and this analysis does not prove "
            "an exact or target-temperature Boltzmann distribution."
        ),
        "runs": [analyze_run(path.resolve(), random_boards) for path in args.run_dirs],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(json.dumps({"output": str(output), "runs": len(payload["runs"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
