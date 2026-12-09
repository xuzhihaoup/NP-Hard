from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "finalize_complete_continuation.py"
)
SPEC = importlib.util.spec_from_file_location("finalize_complete_continuation", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_completed_history_accepts_strict_blockwise_map_evidence() -> None:
    config = {
        "candidate_policy": "blockwise_map",
        "perturbations_per_step": 2,
        "hardware_repeats_per_perturbation": 1,
        "minimum_negative_samples": 2,
        "minimum_onehot_valid_rate": 0.0,
        "minimum_reference_alignment_rate": 0.0,
        "minimum_block_reference_alignment_rate": 0.0,
        "minimum_pair_perturbation_survival_rate": 0.0,
        "minimum_reference_perturbation_survival_rate": 0.0,
        "maximum_nonzero_to_zero_rate": 1.0,
        "minimum_same_variable_onehot_edge_survival_rate": 1.0,
        "minimum_reference_sync_coupling_survival_rate": 1.0,
        "required_quantization_scale": 48.0,
        "minimum_valid_samples_per_perturbation_cluster": 1,
        "minimum_block_onehot_valid_rate": 0.0,
        "nonpeer_l1_mode": "elementwise",
        "nonpeer_l1": 0.0,
        "learning_rate": 0.03,
    }
    row = {
        "step": 0,
        "negative_samples": 2,
        "whole_step_reference_alignment_rate": 0.5,
        "minimum_block_reference_alignment_rate": 0.0,
        "mean_logical_pair_perturbation_survival_rate": 1.0,
        "mean_reference_field_perturbation_survival_rate": 1.0,
        "maximum_nonzero_to_zero_rate": 0.5,
        "minimum_learned_k_cross_variable_logical_edge_survival_rate": 0.0,
        "active_minimum_learned_k_cross_variable_edge_survival_gate": 0.0,
        "minimum_same_variable_onehot_edge_survival_rate": 1.0,
        "minimum_reference_sync_coupling_survival_rate": 1.0,
        "common_quantization_scale": 48.0,
        "sampler": {
            "evidence": "real-cim",
            "hardware_generated": True,
            "candidate_policy": "blockwise_map",
            "all_returned_samples_used": False,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "sudoku_oracle_filtering": False,
            "tasks": 2,
            "cumulative_remote_tasks": 2,
            "onehot_valid_rate": 0.5,
            "perturbation_clusters": [
                {"perturbation_id": 0, "retained_states": 1, "onehot_valid_rate": 0.5},
                {"perturbation_id": 1, "retained_states": 1, "onehot_valid_rate": 0.5},
            ],
            "negative_phase_estimator": {
                "policy": "one-winner-perturb-and-map",
                "one_integer_map_winner_per_perturbation": True,
            },
        },
        "nonpeer_l1_proximal_after_optimizer": {
            "mode": "elementwise",
            "strength": 0.0,
            "soft_threshold": 0.0,
        },
    }

    MODULE._validate_history_gates([row], config)

    row["sampler"]["perturbation_clusters"][1]["retained_states"] = 0
    with pytest.raises(MODULE.FinalizationError, match="cluster evidence"):
        MODULE._validate_history_gates([row], config)


def test_history_accepts_step0_fixed_then_common_scale_ceiling() -> None:
    config = {
        "candidate_policy": "blockwise_map",
        "perturbations_per_step": 1,
        "hardware_repeats_per_perturbation": 1,
        "minimum_negative_samples": 1,
        "minimum_onehot_valid_rate": 0.0,
        "minimum_reference_alignment_rate": 0.0,
        "minimum_block_reference_alignment_rate": 0.0,
        "minimum_pair_perturbation_survival_rate": 0.0,
        "minimum_reference_perturbation_survival_rate": 0.0,
        "maximum_nonzero_to_zero_rate": 1.0,
        "minimum_same_variable_onehot_edge_survival_rate": 1.0,
        "minimum_reference_sync_coupling_survival_rate": 1.0,
        "required_quantization_scale": 48.0,
        "minimum_valid_samples_per_perturbation_cluster": 1,
        "minimum_block_onehot_valid_rate": 0.0,
        "nonpeer_l1_mode": "elementwise",
        "nonpeer_l1": 0.0,
        "learning_rate": 0.03,
    }

    def row(step: int, scale: float, policy: str) -> dict:
        return {
            "step": step,
            "negative_samples": 1,
            "whole_step_reference_alignment_rate": 1.0,
            "minimum_block_reference_alignment_rate": 1.0,
            "mean_logical_pair_perturbation_survival_rate": 1.0,
            "mean_reference_field_perturbation_survival_rate": 1.0,
            "maximum_nonzero_to_zero_rate": 0.0,
            "minimum_learned_k_cross_variable_logical_edge_survival_rate": 1.0,
            "active_minimum_learned_k_cross_variable_edge_survival_gate": 0.0,
            "minimum_same_variable_onehot_edge_survival_rate": 1.0,
            "minimum_reference_sync_coupling_survival_rate": 1.0,
            "common_quantization_scale": scale,
            "quantization_scale_policy": policy,
            "sampler": {
                "evidence": "real-cim",
                "hardware_generated": True,
                "candidate_policy": "blockwise_map",
                "all_returned_samples_used": False,
                "post_cim_gibbs_sweeps": 0,
                "post_cim_local_moves": 0,
                "sudoku_oracle_filtering": False,
                "tasks": 1,
                "cumulative_remote_tasks": step + 1,
                "onehot_valid_rate": 1.0,
                "configured_quantization_scale": 48.0,
                "quantization_scale_policy": policy,
                "perturbation_clusters": [
                    {
                        "perturbation_id": 0,
                        "retained_states": 1,
                        "onehot_valid_rate": 1.0,
                    }
                ],
                "negative_phase_estimator": {
                    "policy": "one-winner-perturb-and-map",
                    "one_integer_map_winner_per_perturbation": True,
                },
            },
            "nonpeer_l1_proximal_after_optimizer": {
                "mode": "elementwise",
                "strength": 0.0,
                "soft_threshold": 0.0,
            },
        }

    history = [
        row(0, 48.0, "fixed-across-training"),
        row(1, 47.713907165984956, "adaptive-under-fixed-ceiling"),
    ]
    MODULE._validate_history_gates(history, config)

    invalid = copy.deepcopy(history)
    invalid[1]["quantization_scale_policy"] = "fixed-across-training"
    invalid[1]["sampler"]["quantization_scale_policy"] = "fixed-across-training"
    with pytest.raises(MODULE.FinalizationError, match="legacy fixed-scale"):
        MODULE._validate_history_gates(invalid, config)

    invalid = copy.deepcopy(history)
    invalid[1]["common_quantization_scale"] = 48.1
    with pytest.raises(MODULE.FinalizationError, match="outside its ceiling"):
        MODULE._validate_history_gates(invalid, config)


def test_manifest_classifies_fixed_ceiling_policy() -> None:
    manifest = {
        "negative_phase": {
            "quantization_scale_policy": "adaptive-under-fixed-ceiling",
            "quantization_scale_ceiling": 48.0,
            "quantization": (
                "one common zero-preserving int8 scale per optimizer step, "
                "bounded above by the configured ceiling"
            ),
        },
        "sampler": {
            "quantization_scale_semantics": "adaptive-under-fixed-ceiling"
        },
        "training_config": {
            "quantization_scale_semantics": "adaptive-under-fixed-ceiling"
        },
    }
    self_expected = MODULE.ExpectedCompleteRun()
    assert (
        MODULE._quantization_manifest_policy(manifest, self_expected)
        == "adaptive-under-fixed-ceiling"
    )
    manifest["negative_phase"]["quantization_scale_ceiling"] = 49.0
    with pytest.raises(MODULE.FinalizationError, match="inconsistent"):
        MODULE._quantization_manifest_policy(manifest, self_expected)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _array_hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _index_hash(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _valid_board() -> np.ndarray:
    return np.asarray(
        [(row * 3 + row // 3 + column) % 9 for row in range(9) for column in range(9)],
        dtype=np.int64,
    )


def _history_row(step: int, schedule_path: Path, schedule_hash: str) -> dict:
    planned_tasks = json.loads(schedule_path.read_text())["planned_tasks"]
    clusters = [
        {
            "perturbation_id": index,
            "retained_states": 150,
            "onehot_valid_rate": 1.0,
        }
        for index in range(8)
    ]
    return {
        "step": step,
        "negative_samples": 1200,
        "whole_step_reference_alignment_rate": 1.0,
        "minimum_block_reference_alignment_rate": 1.0,
        "mean_logical_pair_perturbation_survival_rate": 1.0,
        "mean_reference_field_perturbation_survival_rate": 1.0,
        "maximum_nonzero_to_zero_rate": 0.0,
        "active_minimum_learned_k_cross_variable_edge_survival_gate": 0.6,
        "minimum_learned_k_cross_variable_logical_edge_survival_rate": 1.0,
        "minimum_same_variable_onehot_edge_survival_rate": 1.0,
        "minimum_reference_sync_coupling_survival_rate": 1.0,
        "common_quantization_scale": 48.0,
        "nonpeer_l1_proximal_after_optimizer": {
            "mode": "elementwise",
            "strength": 2.0,
            "soft_threshold": 0.02,
        },
        "sampler": {
            "evidence": "real-cim",
            "hardware_generated": True,
            "candidate_policy": "all_returned",
            "all_returned_samples_used": True,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "sudoku_oracle_filtering": False,
            "tasks": 24,
            "cumulative_remote_tasks": (step + 1) * 24,
            "onehot_valid_rate": 1.0,
            "perturbation_clusters": clusters,
            "pre_registered_schedule_path": str(schedule_path.resolve()),
            "pre_registered_schedule_sha256": schedule_hash,
            "pre_registered_planned_tasks": planned_tasks,
        },
    }


def _build_complete_run(root: Path) -> tuple[Path, Path, Path, object]:
    run = root / "run"
    for name in (
        "checkpoints",
        "task_records",
        "raw_tasks",
        "inputs",
        "submission_schedules",
        "kaiwu_checkpoints",
    ):
        (run / name).mkdir(parents=True, exist_ok=True)
    source = root / "frozen_source.py"
    source.write_text("FROZEN = True\n", encoding="utf-8")
    board = _valid_board()
    training_data = root / "train.npz"
    training_solutions = np.repeat(board[None, :], 2, axis=0)
    np.savez(
        training_data,
        solutions=training_solutions,
        clue_mask=np.zeros((2, 81), dtype=bool),
    )
    subset_indices = np.asarray([0, 1], dtype=np.int64)
    np.savez(
        run / "positive_subset.npz",
        solutions=training_solutions,
        indices=subset_indices,
    )
    run_id = "synthetic_complete_continuation"
    initialization = {"mode": "exact-zero", "optimizer_reset": True}
    regularization = {
        "smooth_l2_on_K_and_B": 0.001,
        "nonpeer_l1": 2.0,
        "nonpeer_l1_mode": "elementwise",
        "nonpeer_l1_soft_threshold_per_accepted_update": 0.02,
    }
    sampler_manifest = {
        "quantization_scale": 48.0,
        "requested_onehot_integer_level": -96,
    }
    manifest = {
        "run_id": run_id,
        "data_path": str(training_data.resolve()),
        "data_file_sha256": _sha256(training_data),
        "training_rows": 2,
        "positive_solutions_sha256": _index_hash(training_solutions),
        "subset_indices_sha256": _index_hash(subset_indices),
        "model": {"initialization": "exactly zero K and B"},
        "initialization": initialization,
        "regularization": regularization,
        "training_config": {
            "steps": 10,
            "perturbations_per_step": 8,
            "hardware_repeats_per_perturbation": 3,
            "quantization_scale": 48.0,
            "onehot_integer_level": -96,
            "learning_rate": 0.01,
            "l2": 0.001,
            "nonpeer_l1": 2.0,
            "nonpeer_l1_mode": "elementwise",
        },
        "hardware": {
            "remote_tasks_per_step": 24,
            "planned_remote_tasks": 240,
            "sample_number_per_task": 1,
            "physical_spins_per_full_block": 2,
        },
        "negative_phase": {
            "quantization_scale": 48.0,
            "expected_onehot_same_variable_integer_edge": -96,
            "quantization": "one fixed positive zero-preserving int8 scale across training",
            "quality_retry_policy": (
                "execute every pre-registered repeat regardless of row quality, then "
                "reject the entire optimizer step before update if any perturbation "
                "cluster fails; never resubmit or selectively discard a repeat"
            ),
        },
        "sampler": sampler_manifest,
        "source_sha256": {str(source.resolve()): _sha256(source)},
    }
    manifest_path = run / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "steps": 10,
        "perturbations_per_step": 8,
        "hardware_repeats_per_perturbation": 3,
        "minimum_negative_samples": 1200,
        "minimum_onehot_valid_rate": 0.5,
        "minimum_reference_alignment_rate": 0.9,
        "minimum_block_reference_alignment_rate": 0.7,
        "minimum_pair_perturbation_survival_rate": 0.25,
        "minimum_reference_perturbation_survival_rate": 0.7,
        "maximum_nonzero_to_zero_rate": 0.75,
        "minimum_same_variable_onehot_edge_survival_rate": 1.0,
        "minimum_reference_sync_coupling_survival_rate": 1.0,
        "minimum_valid_samples_per_perturbation_cluster": 30,
        "minimum_block_onehot_valid_rate": 0.1,
        "required_quantization_scale": 48.0,
        "learning_rate": 0.01,
        "l2": 0.001,
        "nonpeer_l1": 2.0,
        "nonpeer_l1_mode": "elementwise",
    }
    metadata = {
        "run_id": run_id,
        "manifest": str(manifest_path.resolve()),
        "provenance": "real-Kaiwu-CIM-only-from-zero",
        "sampler": sampler_manifest,
        "initialization": initialization,
        "regularization": regularization,
    }
    K = torch.zeros((3240, 9, 9), dtype=torch.float64)
    B0 = torch.zeros((81, 9), dtype=torch.float64)
    optimizer = {"state": {}, "param_groups": []}
    initial = {
        "K": K,
        "B": B0,
        "optimizer": optimizer,
        "config": config,
        "metadata": metadata,
        "step": -1,
        "history": [],
        "rng_state": {},
        "seconds": 0.0,
        "remote_tasks_used": 0,
        "initialization": initialization,
    }
    torch.save(initial, run / "checkpoints" / "initial.pt")

    histories: list[dict] = []
    matrices: dict[tuple[int, int], np.ndarray] = {}
    for step in range(10):
        rounds = []
        planned = []
        for repeat in range(3):
            order = list(range(8))
            rounds.append({"repeat_id": repeat, "perturbation_order": order})
            for shard, perturbation in enumerate(order):
                matrix = matrices.setdefault(
                    (step, perturbation),
                    np.asarray([[0, step + perturbation + 1], [step + perturbation + 1, 0]], dtype=np.int8),
                )
                matrix_hash = _array_hash(matrix)
                task_name = f"synthetic_s{step:04d}_r{repeat:03d}_p{shard:04d}"
                planned.append(
                    {
                        "repeat_id": repeat,
                        "round_shard": shard,
                        "perturbation_ids": [perturbation],
                        "packed_matrix_sha256": matrix_hash,
                        "task_name": task_name,
                    }
                )
        schedule = {
            "status": "pre_registered_before_any_remote_submission",
            "step": step,
            "perturbations": 8,
            "hardware_repeats_per_perturbation": 3,
            "randomized_complete_block_rounds": rounds,
            "planned_tasks": planned,
        }
        schedule_path = run / "submission_schedules" / f"step_{step:04d}.json"
        schedule_path.write_text(json.dumps(schedule), encoding="utf-8")
        histories.append(_history_row(step, schedule_path, _sha256(schedule_path)))

        scale = 3.0 if step == 4 else 1.0
        B = torch.zeros((81, 9), dtype=torch.float64)
        B[torch.arange(81), torch.as_tensor(board)] = -scale
        payload = {
            "K": K,
            "B": B,
            "optimizer": optimizer,
            "config": config,
            "metadata": metadata,
            "step": step,
            "history": list(histories),
            "rng_state": {},
            "seconds": float(step + 1),
            "remote_tasks_used": (step + 1) * 24,
            "initialization": initialization,
        }
        torch.save(payload, run / "checkpoints" / f"step_{step:04d}.pt")
        if step == 9:
            torch.save(payload, run / "checkpoints" / "latest.pt")
            final_checkpoint = payload

        for item in planned:
            repeat = int(item["repeat_id"])
            shard = int(item["round_shard"])
            perturbation = int(item["perturbation_ids"][0])
            matrix = matrices[(step, perturbation)]
            raw = np.asarray([[1, -1]], dtype=np.int8)
            stem = f"step_{step:04d}_repeat_{repeat:03d}_task_{shard:04d}"
            input_path = run / "inputs" / f"{stem}.npy"
            raw_path = run / "raw_tasks" / f"{stem}.npz"
            np.save(input_path, matrix)
            np.savez(raw_path, raw=raw, packed_matrix=matrix)
            matrix_md5 = hashlib.md5(matrix.tobytes(), usedforsecurity=False).hexdigest()
            checkpoint_filename = f"{item['task_name']}_{matrix_md5}_results.pkl"
            (run / "kaiwu_checkpoints" / checkpoint_filename).write_bytes(
                b"synthetic-sdk-checkpoint"
            )
            record = {
                "step": step,
                "task_index": repeat * 8 + shard,
                "repeat_id": repeat,
                "round_shard": shard,
                "perturbation_ids": [perturbation],
                "task_name": item["task_name"],
                "packed_shape": [2, 2],
                "packed_matrix_sha256": _array_hash(matrix),
                "raw_result_sha256": _array_hash(raw),
                "returned_shape": [1, 2],
                "blocks": [
                    {
                        "integer_matrix_sha256": _array_hash(matrix),
                        "task_name": item["task_name"],
                        "returned_rows": 1,
                        "exact_zero_to_nonzero": 0,
                        "same_variable_onehot_edge_survival_rate": 1.0,
                        "reference_sync_coupling_survival_rate": 1.0,
                        "expected_onehot_same_variable_integer_edge": -96,
                        "quantization_scale_policy": "fixed-across-training",
                        "zero_preserving_scale": 48.0,
                        "common_step_scale": 48.0,
                        "configured_quantization_scale": 48.0,
                    }
                ],
                "backend_record": {
                    "source": "kaiwu.cim.CIMOptimizer.solve",
                    "task_mode": "sampling",
                    "task_name": item["task_name"],
                    "matrix_sha256": _array_hash(matrix),
                    "result_sha256": _array_hash(raw),
                    "returned_shape": [1, 2],
                    "checkpoint_preexisting": False,
                    "checkpoint_result_files": [checkpoint_filename],
                    "checkpoint_matrix_hashes": [matrix_md5],
                    "platform_task_ids_from_checkpoint": [matrix_md5],
                    "platform_task_ids_from_checkpoint_deprecated": True,
                    "checkpoint_suffix_semantics": (
                        "SDK MD5 of submitted matrix CSV; not a platform task ID"
                    ),
                },
            }
            (run / "task_records" / f"{stem}.json").write_text(
                json.dumps(record), encoding="utf-8"
            )

    model = {
        "K": final_checkpoint["K"],
        "B": final_checkpoint["B"],
        "config": config,
        "metadata": metadata,
        "history": histories,
        "seconds": 10.1,
        "remote_tasks_used": 240,
        "initialization": initialization,
    }
    torch.save(model, run / "model.pt")
    metrics = {
        "status": "complete",
        "config": config,
        "metadata": metadata,
        "history": histories,
        "seconds": 10.1,
        "remote_tasks_used": 240,
        "initialization": initialization,
    }
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    progress = {
        "status": "running",
        "completed_steps": 10,
        "configured_steps": 10,
        "remote_tasks_used": 240,
        "seconds": 10.0,
        "latest_metric": histories[-1],
    }
    (run / "progress.json").write_text(json.dumps(progress), encoding="utf-8")

    validation = root / "dev.npz"
    np.savez(
        validation,
        solutions=np.repeat(board[None, :], 12, axis=0),
        clue_mask=np.zeros((12, 81), dtype=bool),
    )
    indices = MODULE.frozen_validation_indices(12, 8, 42, set())
    validation_hash = _sha256(validation)
    indices_hash = _index_hash(indices)
    validation_spec = root / "validation_spec.json"
    spec = {
        "selection_seed": 42,
        "validation_rows": 8,
        "excluded_indices": [],
        "data_sha256": validation_hash,
        "validation_indices_sha256": indices_hash,
        "validation_indices": indices.tolist(),
    }
    validation_spec.write_text(json.dumps(spec), encoding="utf-8")
    expected = MODULE.ExpectedCompleteRun(
        validation_rows=8,
        validation_seed=42,
        excluded_indices=(),
        validation_data_sha256=validation_hash,
        validation_indices_sha256=indices_hash,
        validation_spec_sha256=_sha256(validation_spec),
    )
    return run, validation, validation_spec, expected


def _convert_fixture_to_scale_ceiling(run: Path) -> None:
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["negative_phase"].update(
        {
            "quantization": (
                "one common zero-preserving int8 scale per optimizer step, "
                "bounded above by the configured ceiling"
            ),
            "quantization_scale_policy": "adaptive-under-fixed-ceiling",
            "quantization_scale_ceiling": 48.0,
        }
    )
    manifest["sampler"]["quantization_scale_semantics"] = (
        "adaptive-under-fixed-ceiling"
    )
    manifest["training_config"]["quantization_scale_semantics"] = (
        "adaptive-under-fixed-ceiling"
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def convert_history(history: list[dict]) -> None:
        for row in history:
            if int(row["step"]) == 0:
                continue
            row["common_quantization_scale"] = 47.5
            row["quantization_scale_policy"] = (
                "adaptive-under-fixed-ceiling"
            )
            row["sampler"]["configured_quantization_scale"] = 48.0
            row["sampler"]["quantization_scale_policy"] = (
                "adaptive-under-fixed-ceiling"
            )

    for checkpoint_path in sorted((run / "checkpoints").glob("*.pt")):
        payload = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        convert_history(payload["history"])
        torch.save(payload, checkpoint_path)
    model_path = run / "model.pt"
    model = torch.load(model_path, map_location="cpu", weights_only=True)
    convert_history(model["history"])
    torch.save(model, model_path)
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    convert_history(metrics["history"])
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    progress_path = run / "progress.json"
    progress = json.loads(progress_path.read_text())
    convert_history([progress["latest_metric"]])
    progress_path.write_text(json.dumps(progress), encoding="utf-8")

    for record_path in sorted((run / "task_records").glob("step_*.json")):
        record = json.loads(record_path.read_text())
        if int(record["step"]) == 0:
            continue
        block = record["blocks"][0]
        block.update(
            {
                "expected_onehot_same_variable_integer_edge": -95,
                "quantization_scale_policy": (
                    "adaptive-under-fixed-ceiling"
                ),
                "zero_preserving_scale": 47.5,
                "common_step_scale": 47.5,
                "configured_quantization_scale": 48.0,
                "maximum_safe_zero_preserving_scale": 47.5,
                "quantization_scale_limited_by_ceiling": False,
            }
        )
        record_path.write_text(json.dumps(record), encoding="utf-8")


def test_complete_finalizer_selects_dev_checkpoint_and_never_overwrites_training(tmp_path: Path) -> None:
    run, validation, validation_spec, expected = _build_complete_run(tmp_path)
    original_hashes = {name: _sha256(run / name) for name in ("model.pt", "metrics.json", "progress.json")}
    result = MODULE.finalize_complete_run(
        run,
        validation_data=validation,
        validation_spec=validation_spec,
        expected=expected,
    )
    assert result["selected_step"] == 4
    assert result["dry_run"] is False
    assert original_hashes == {name: _sha256(run / name) for name in original_hashes}
    for name in MODULE.OUTPUT_NAMES:
        assert (run / name).is_file()
    selected = torch.load(run / "selected_model.pt", map_location="cpu", weights_only=True)
    assert selected["step"] == 4
    assert selected["status"] == MODULE.STATUS
    finalization = json.loads((run / "continuation_finalization.json").read_text())
    assert finalization["progress_record_preserved"]["status"] == "running"
    assert finalization["tasks"]["observed_remote_tasks"] == 240
    assert finalization["development_selection"]["readiness_gate_passed"] is True
    with pytest.raises(MODULE.FinalizationError, match="overwrite"):
        MODULE.finalize_complete_run(
            run,
            validation_data=validation,
            validation_spec=validation_spec,
            expected=expected,
        )


def test_complete_audit_accepts_common_scale_below_ceiling(tmp_path: Path) -> None:
    run, _, _, expected = _build_complete_run(tmp_path)
    _convert_fixture_to_scale_ceiling(run)
    _, audit = MODULE.audit_complete_run(run, expected)
    assert audit["tasks"]["observed_remote_tasks"] == 240
    assert audit["tasks"]["authorized_pre_submit_overflow_replays"] == []


def test_complete_finalizer_fails_closed_on_task_or_terminal_tamper(tmp_path: Path) -> None:
    run, validation, validation_spec, expected = _build_complete_run(tmp_path)
    record_path = run / "task_records" / "step_0003_repeat_001_task_0002.json"
    record = json.loads(record_path.read_text())
    record["backend_record"]["checkpoint_preexisting"] = True
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(MODULE.FinalizationError, match="checkpoint_preexisting"):
        MODULE.finalize_complete_run(
            run,
            validation_data=validation,
            validation_spec=validation_spec,
            expected=expected,
            dry_run=True,
        )


def test_complete_finalizer_rejects_non_preregistered_development_split(tmp_path: Path) -> None:
    run, validation, validation_spec, expected = _build_complete_run(tmp_path)
    spec = json.loads(validation_spec.read_text())
    spec["selection_seed"] = 43
    validation_spec.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(MODULE.FinalizationError, match="specification hash"):
        MODULE.finalize_complete_run(
            run,
            validation_data=validation,
            validation_spec=validation_spec,
            expected=expected,
            dry_run=True,
        )


def test_inference_accepts_only_the_bound_selected_model_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_real_cim_inference as inference

    run, validation, validation_spec, expected = _build_complete_run(tmp_path)
    MODULE.finalize_complete_run(
        run,
        validation_data=validation,
        validation_spec=validation_spec,
        expected=expected,
    )
    monkeypatch.setattr(
        inference, "_COMPLETE_SELECTION_DATA_SHA256", expected.validation_data_sha256
    )
    monkeypatch.setattr(
        inference,
        "_COMPLETE_SELECTION_INDICES_SHA256",
        expected.validation_indices_sha256,
    )
    monkeypatch.setattr(
        inference, "_COMPLETE_SELECTION_SPEC_SHA256", expected.validation_spec_sha256
    )
    checkpoint = run / "selected_model.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    manifest = json.loads((run / "run_manifest.json").read_text())
    binding = inference._validate_complete_selection_binding(
        checkpoint=checkpoint,
        payload=payload,
        run_root=run,
        manifest=manifest,
        checkpoint_sha=inference._sha256_file(checkpoint),
        parameter_sha=inference._sha256_model_parameters(payload),
    )
    assert binding["mode"] == "complete_run_frozen_development_selection"
    assert binding["selected_step"] == 4

    (run / "selected_model.sha256").write_text(
        f"{'0' * 64}  selected_model.pt\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not bind"):
        inference._validate_complete_selection_binding(
            checkpoint=checkpoint,
            payload=payload,
            run_root=run,
            manifest=manifest,
            checkpoint_sha=inference._sha256_file(checkpoint),
            parameter_sha=inference._sha256_model_parameters(payload),
        )


def test_exact_resume_recovery_requires_slot_allowlist_and_hashed_attestation(
    tmp_path: Path,
) -> None:
    run, _, _, baseline_expected = _build_complete_run(tmp_path)
    local_stem = "step_0003_repeat_000_task_0000"
    remote_stem = "step_0003_repeat_000_task_0001"
    records = {}
    original_record_paths = {}
    for stem in (local_stem, remote_stem):
        path = run / "task_records" / f"{stem}.json"
        records[stem] = json.loads(path.read_text())
        if stem == local_stem:
            original_path = tmp_path / f"{stem}.pre_restart.json"
            original_path.write_bytes(path.read_bytes())
            original_record_paths[stem] = original_path
    records[local_stem]["backend_record"]["checkpoint_preexisting"] = True
    (run / "task_records" / f"{local_stem}.json").write_text(
        json.dumps(records[local_stem]), encoding="utf-8"
    )
    attestation = {
        "schema_version": 1,
        "run_id": "synthetic_complete_continuation",
        "incident_id": "synthetic-delivery-stall",
        "incident_type": "sdk-result-delivery-stall",
        "observed_utc": "2026-12-03T02:00:00+00:00",
        "description": "SDK result delivery stalled; exact deterministic resume was used.",
        "last_durable_checkpoint": {
            "step": 2,
            "sha256": _sha256(run / "checkpoints" / "step_0002.pt"),
        },
        "affected_slots": [],
    }
    for stem, classification in (
        (local_stem, "local-checkpoint-takeover"),
        (remote_stem, "remote-completed-result-retrieval"),
    ):
        record = records[stem]
        backend = record["backend_record"]
        checkpoint_file_sha256 = {
            filename: _sha256(run / "kaiwu_checkpoints" / filename)
            for filename in backend["checkpoint_result_files"]
        }
        input_path = run / "inputs" / f"{stem}.npy"
        raw_path = run / "raw_tasks" / f"{stem}.npz"
        pre_restart_evidence = {
            "observed_utc": "2026-12-03T01:59:00+00:00",
            "input_file_sha256": _sha256(input_path),
            "schedule_file_sha256": _sha256(
                run / "submission_schedules" / "step_0003.json"
            ),
        }
        if classification == "local-checkpoint-takeover":
            original_path = original_record_paths[stem]
            pre_restart_evidence.update(
                {
                    "task_record_existed": True,
                    "raw_file_existed": True,
                    "sdk_checkpoint_existed": True,
                    "raw_file_sha256": _sha256(raw_path),
                    "original_task_record_sha256": _sha256(original_path),
                    "reconstructed_original_record_path": str(original_path.resolve()),
                    "reconstructed_original_record_sha256": _sha256(original_path),
                }
            )
        else:
            pre_restart_evidence.update(
                {
                    "task_record_existed": False,
                    "raw_file_existed": False,
                    "sdk_checkpoint_existed": False,
                    "remote_status": "completed",
                    "remote_completed_observed_utc": "2026-12-03T02:00:00+00:00",
                }
            )
        attestation["affected_slots"].append(
            {
                "stem": stem,
                "classification": classification,
                "task_name": record["task_name"],
                "matrix_sha256": record["packed_matrix_sha256"],
                "result_sha256": record["raw_result_sha256"],
                "checkpoint_result_files": backend["checkpoint_result_files"],
                "checkpoint_matrix_hashes": backend["checkpoint_matrix_hashes"],
                "checkpoint_file_sha256": checkpoint_file_sha256,
                "pre_restart_evidence": pre_restart_evidence,
            }
        )
    attestation_path = tmp_path / "incident_attestation.json"
    attestation_path.write_text(json.dumps(attestation), encoding="utf-8")
    expected = replace(
        baseline_expected,
        local_checkpoint_takeover_slots=(local_stem,),
        remote_completed_retrieval_slots=(remote_stem,),
        recovery_attestation_sha256=_sha256(attestation_path),
    )
    _, facts = MODULE.audit_complete_run(
        run,
        expected,
        recovery_attestation=attestation_path,
    )
    assert facts["tasks"]["sdk_checkpoint_recovery_count"] == 2
    assert facts["tasks"]["local_checkpoint_takeover_slots"] == [local_stem]
    assert facts["tasks"]["remote_completed_retrieval_slots"] == [remote_stem]

    with pytest.raises(MODULE.FinalizationError, match="checkpoint_preexisting"):
        MODULE.audit_complete_run(run, baseline_expected)
