from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.build_training_inference_report import (
    EvidenceProfile,
    build_report,
)
from scripts.finalize_quality_gated_training import (
    ExpectedRun,
    _sha256_model_parameters,
    finalize_run,
)


QUALITY_POLICY = (
    "execute every pre-registered repeat regardless of row quality, then "
    "reject the entire optimizer step before update if any perturbation "
    "cluster fails; never resubmit or selectively discard a repeat"
)


SMALL_PROFILE = EvidenceProfile(
    planned_steps=3,
    accepted_steps=1,
    rejected_step=1,
    observed_training_tasks=4,
    perturbations_per_step=2,
    hardware_repeats_per_perturbation=1,
    training_sample_number=2,
    training_rows=1,
    model_cells=81,
    model_values=9,
    model_pairs=1,
    model_parameters=810,
    full_physical_spins=3,
    quantization_scale=48.0,
    onehot_integer_level=-96,
    rejected_candidate_rows=4,
    rejected_retained_states=1,
    heldout_indices=(0,),
    heldout_clues=(33,),
    inference_replicas_per_puzzle=2,
    inference_tasks_per_puzzle=1,
    inference_sample_number=2,
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_raw_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _sha_bound_array(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _sha_json(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _valid_board(offset: int = 0) -> np.ndarray:
    base = np.asarray(
        [
            (row * 3 + row // 3 + col) % 9
            for row in range(9)
            for col in range(9)
        ],
        dtype=np.int64,
    )
    return (base + offset) % 9


def _compact(board: np.ndarray) -> str:
    return "".join("." if value < 0 else str(int(value) + 1) for value in board)


def _rebind_finalization(training: Path) -> None:
    """Allow a test to reach a deeper semantic check after editing metrics."""

    finalization_path = training / "finalization.json"
    finalization = json.loads(finalization_path.read_text())
    finalization["artifacts"]["metrics.json"]["sha256"] = _sha_file(
        training / "metrics.json"
    )
    _write_json(finalization_path, finalization)
    (training / "finalization.sha256").write_text(
        f"{_sha_file(finalization_path)}  finalization.json\n", encoding="ascii"
    )


def _make_training(root: Path) -> Path:
    training = root / "training"
    for directory in (
        "checkpoints",
        "rejected_steps",
        "submission_schedules",
        "task_records",
        "inputs",
        "raw_tasks",
    ):
        (training / directory).mkdir(parents=True)
    source = root / "frozen_source.py"
    source.write_text("FROZEN = True\n", encoding="utf-8")

    training_solution = _valid_board(1)[None, :]
    subset_indices = np.asarray([17], dtype=np.int64)
    np.savez_compressed(
        training / "positive_subset.npz",
        solutions=training_solution,
        indices=subset_indices,
    )
    sampler = {
        "implementation": "synchronized-multi-reference",
        "onehot_penalty": 8.0,
        "requested_onehot_integer_level": -96,
        "unary_scale": 0.2,
        "pairwise_scale": 0.9,
        "quantization_scale": 48.0,
        "sample_number": 2,
        "hardware_repeats_per_perturbation": 1,
        "reference_spins": 8,
        "synchronization_penalty": 127.0 / 24.0,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "task_mode": "sampling",
        "canonicalize_gauge": True,
        "kaiwu_project_no": None,
    }
    training_config = {
        "steps": 3,
        "perturbations_per_step": 2,
        "hardware_repeats_per_perturbation": 1,
        "quantization_scale": 48.0,
        "onehot_integer_level": -96,
        "learning_rate": 0.1,
        "l2": 0.001,
        "gradient_clip": 5.0,
    }
    manifest = {
        "run_id": "synthetic-report-run",
        "training_rows": 1,
        "positive_solutions_sha256": _sha_bound_array(training_solution),
        "subset_indices_sha256": _sha_bound_array(subset_indices),
        "model": {
            "cells": 81,
            "values": 9,
            "pairs": 1,
            "parameters": 810,
        },
        "training_config": training_config,
        "hardware": {
            "remote_tasks_per_step": 2,
            "planned_remote_tasks": 6,
            "sample_number_per_task": 2,
            "physical_spins_per_full_block": 3,
        },
        "negative_phase": {
            "quantization": "one fixed positive zero-preserving int8 scale across training",
            "quantization_scale": 48.0,
            "expected_onehot_same_variable_integer_edge": -96,
            "quality_retry_policy": QUALITY_POLICY,
        },
        "sampler": sampler,
        "source_sha256": {str(source): _sha_file(source)},
    }
    _write_json(training / "run_manifest.json", manifest)

    history = [
        {
            "step": 0,
            "negative_samples": 3,
            "negative_unique_states": 3,
            "positive_mean_energy_before_update": -1.0,
            "negative_mean_energy_before_update": 0.0,
            "pair_moment_mae": 0.01,
            "parameter_norm_after_update": 1.25,
            "negative_sudoku_valid_rate_reporting_only": 0.0,
            "whole_step_reference_alignment_rate": 1.0,
            "common_quantization_scale": 48.0,
            "quantization_scale_policy": "fixed-across-training",
            "minimum_same_variable_onehot_edge_survival_rate": 1.0,
            "minimum_reference_sync_coupling_survival_rate": 1.0,
            "minimum_learned_k_cross_variable_logical_edge_survival_rate": 0.8,
            "maximum_nonzero_to_zero_rate": 0.2,
            "negative_phase_cluster_weights": [
                {"perturbation_id": 0, "total_weight": 0.5},
                {"perturbation_id": 1, "total_weight": 0.5},
            ],
            "sampler": {
                "evidence": "real-cim",
                "hardware_generated": True,
                "candidate_policy": "all_returned",
                "all_returned_samples_used": True,
                "post_cim_gibbs_sweeps": 0,
                "post_cim_local_moves": 0,
                "sudoku_oracle_filtering": False,
                "perturbations": 2,
                "hardware_repeats_per_perturbation": 1,
                "tasks": 2,
                "onehot_valid_rate": 0.75,
            },
        }
    ]
    checkpoint_config = {
        "steps": 3,
        "required_quantization_scale": 48.0,
        "minimum_onehot_valid_rate": 0.5,
        "minimum_negative_samples": 2,
        "learning_rate": 0.1,
        "l2": 0.001,
        "gradient_clip": 5.0,
    }
    checkpoint = {
        "K": torch.zeros((1, 9, 9), dtype=torch.float32),
        "B": torch.zeros((81, 9), dtype=torch.float32),
        "optimizer": {"state": {}, "param_groups": []},
        "config": checkpoint_config,
        "metadata": {
            "run_id": "synthetic-report-run",
            "manifest": str((training / "run_manifest.json").resolve()),
            "sampler": sampler,
        },
        "step": 0,
        "history": history,
        "rng_state": {"state": 7},
        "seconds": 12.5,
        "remote_tasks_used": 2,
    }
    torch.save(checkpoint, training / "checkpoints" / "step_0000.pt")
    torch.save(checkpoint, training / "checkpoints" / "latest.pt")

    rejected_names: list[str] = []
    for step in range(2):
        order = [0, 1] if step == 0 else [1, 0]
        planned: list[dict] = []
        for shard, perturbation in enumerate(order):
            matrix = np.asarray(
                [
                    [-96, step + perturbation + 1, 0],
                    [step + perturbation + 1, 0, 127],
                    [0, 127, -96],
                ],
                dtype=np.int64,
            )
            matrix_hash = _sha_raw_array(matrix)
            task_name = f"synthetic_s{step:04d}_r000_p{shard:04d}_{matrix_hash[:12]}"
            planned.append(
                {
                    "repeat_id": 0,
                    "round_shard": shard,
                    "schedule_start": shard,
                    "perturbation_ids": [perturbation],
                    "integer_matrix_sha256": [matrix_hash],
                    "packed_matrix_sha256": matrix_hash,
                    "task_name": task_name,
                }
            )
            raw = np.asarray([[1, -1, 1], [-1, 1, -1]], dtype=np.int64)
            raw_hash = _sha_raw_array(raw)
            stem = f"step_{step:04d}_repeat_000_task_{shard:04d}"
            np.save(training / "inputs" / f"{stem}.npy", matrix)
            np.savez_compressed(
                training / "raw_tasks" / f"{stem}.npz",
                raw=raw,
                packed_matrix=matrix,
            )
            record = {
                "step": step,
                "task_index": shard,
                "repeat_id": 0,
                "round_shard": shard,
                "schedule_start": shard,
                "perturbation_ids": [perturbation],
                "task_name": task_name,
                "packed_shape": [3, 3],
                "packed_matrix_sha256": matrix_hash,
                "raw_result_sha256": raw_hash,
                "returned_shape": [2, 3],
                "blocks": [
                    {
                        "block_index": perturbation,
                        "integer_matrix_sha256": matrix_hash,
                        "zero_preserving_scale": 48.0,
                        "common_step_scale": 48.0,
                        "configured_quantization_scale": 48.0,
                        "quantization_scale_policy": "fixed-across-training",
                        "expected_onehot_same_variable_integer_edge": -96,
                        "exact_zero_to_nonzero": 0,
                        "same_variable_onehot_edge_survival_rate": 1.0,
                        "reference_sync_coupling_survival_rate": 1.0,
                        "returned_rows": 2,
                        "task_name": task_name,
                    }
                ],
                "backend_record": {
                    "source": "kaiwu.cim.CIMOptimizer.solve",
                    "task_mode": "sampling",
                    "task_name": task_name,
                    "matrix_sha256": matrix_hash,
                    "result_sha256": raw_hash,
                    "returned_shape": [2, 3],
                },
            }
            _write_json(training / "task_records" / f"{stem}.json", record)
            if step == 1:
                rejected_names.append(task_name)
        _write_json(
            training / "submission_schedules" / f"step_{step:04d}.json",
            {
                "status": "pre_registered_before_any_remote_submission",
                "step": step,
                "perturbations": 2,
                "hardware_repeats_per_perturbation": 1,
                "randomized_complete_block_rounds": [
                    {"repeat_id": 0, "perturbation_order": order}
                ],
                "planned_tasks": planned,
            },
        )

    latest = training / "checkpoints" / "latest.pt"
    rejection = {
        "status": "quality_rejected_before_update",
        "step": 1,
        "reason_type": "RuntimeError",
        "reason": "whole-step one-hot valid rate fell below the training gate",
        "parameters_updated": False,
        "optimizer_updated": False,
        "latest_checkpoint_advanced": False,
        "quality_retry_allowed": False,
        "checkpoint_step": 0,
        "latest_checkpoint_sha256": _sha_file(latest),
        "model_parameter_sha256": _sha256_model_parameters(checkpoint),
        "remote_tasks_used_observed": 4,
        "candidate_policy": "all_returned",
        "all_returned_samples_used": True,
        "candidate_rows": 4,
        "retained_states": 1,
        "task_names": rejected_names,
    }
    rejection_path = training / "rejected_steps" / "step_0001.json"
    _write_json(rejection_path, rejection)
    _write_json(
        training / "progress.json",
        {
            "status": "quality_rejected_before_update",
            "completed_steps": 1,
            "configured_steps": 3,
            "rejected_step": 1,
            "rejection_record": str(rejection_path.resolve()),
            "parameters_updated": False,
            "remote_tasks_used_observed": 4,
        },
    )
    finalize_run(
        training,
        expected=ExpectedRun(
            planned_steps=3,
            accepted_steps=1,
            rejected_step=1,
            observed_remote_tasks=4,
            quantization_scale=48.0,
            onehot_integer_level=-96,
        ),
    )
    return training


def _make_inference(
    root: Path,
    training: Path,
    *,
    one_based_evaluation_data: bool = False,
) -> tuple[Path, Path]:
    output = root / "inference"
    output.mkdir()
    dry = root / "dry"
    dry.mkdir()
    solution = _valid_board()
    clue_mask = np.zeros((1, 81), dtype=np.int64)
    clue_mask[0, :33] = 1
    data_path = root / "evaluation.npz"
    np.savez_compressed(
        data_path,
        # The official dev.npz uses 1..9 even though inference records and
        # result NPZs use 0..8.  Keep both encodings covered by this fixture.
        solutions=(solution + 1 if one_based_evaluation_data else solution)[None, :],
        clue_mask=clue_mask,
        ratings=np.zeros(1, dtype=np.int64),
    )
    puzzle = np.where(clue_mask[0].astype(bool), solution, -1)
    sampler = {
        "onehot_penalty": 8.0,
        "reference_spins": 8,
        "synchronization_penalty": 127.0 / 24.0,
        "quantization_scale": 48.0,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "task_mode": "sampling",
        "canonicalize_gauge": True,
        "unary_scale": 0.0,
        "pairwise_scale": 0.0,
        "sample_number": 2,
        "candidate_policy": "blockwise_map",
    }
    preflight = {
        "passed": True,
        "perturbation_during_inference": False,
        "replicas": 2,
        "planned_remote_tasks": 1,
        "quantization_scale": 48.0,
        "quantization_scale_policy": "fixed-across-training",
        "expected_onehot_integer_edge": -96,
        "expected_reference_sync_integer_edge": 127,
        "exact_zero_to_nonzero": 0,
        "minimum_onehot_edge_survival_rate": 1.0,
        "minimum_reference_sync_survival_rate": 1.0,
        "minimum_learned_k_cross_variable_edge_survival_rate": 0.8,
        "required_minimum_learned_k_cross_variable_edge_survival_rate": 0.6,
        "maximum_nonzero_to_zero_rate": 0.2,
        "allowed_maximum_nonzero_to_zero_rate": 0.75,
        "max_physical_spins": 1000,
        "physical_spins_per_replica": 440,
        "integer_minimum": -96,
        "integer_maximum": 127,
        "integer_matrix_sha256": ["replica-a", "replica-b"],
        "packed_matrix_sha256": ["packed-a"],
        "packed_replica_counts": [2],
        "clue_reduction_energy_identity": {
            "passed": True,
            "maximum_absolute_error": 0.0,
            "tolerance": 1e-8,
            "tested_states": 8,
        },
    }
    puzzle_plan = {
        "order": 0,
        "dataset_index": 0,
        "clues": 33,
        "free_cells": 48,
        "planned_remote_tasks": 1,
        "puzzle": _compact(puzzle),
        "preflight": preflight,
    }
    contract = {
        "schema": "cram9x9-fixed-scale48-inference-preflight-v1",
        "selected_dataset_indices": [0],
        "replicas_per_puzzle": 2,
        "sampler": sampler,
        "puzzles": [puzzle_plan],
    }
    contract_sha = _sha_json(contract)
    reviewed_path = dry / "inference_plan.json"
    reviewed = {
        "status": "dry-run",
        "remote_submitted": False,
        "total_planned_remote_tasks": 1,
        "preflight_contract": contract,
        "preflight_contract_sha256": contract_sha,
    }
    _write_json(reviewed_path, reviewed)
    formal_plan = {
        "status": "planned",
        "remote_submitted": False,
        "total_planned_remote_tasks": 1,
        "preflight_contract": contract,
        "preflight_contract_sha256": contract_sha,
        "reviewed_preflight_plan": str(reviewed_path.resolve()),
        "reviewed_preflight_plan_sha256": _sha_file(reviewed_path),
    }
    _write_json(output / "inference_plan.json", formal_plan)

    model_path = training / "model.pt"
    manifest_path = training / "run_manifest.json"
    subset_path = training / "positive_subset.npz"
    finalization_path = training / "finalization.json"
    finalization = json.loads(finalization_path.read_text())
    model = torch.load(model_path, map_location="cpu", weights_only=True)
    with np.load(subset_path, allow_pickle=False) as archive:
        subset_solutions = np.asarray(archive["solutions"], dtype=np.int64)
        subset_indices = np.asarray(archive["indices"])

    task_record = {
        "packed_matrix_sha256": "packed-a",
        "blocks": [
            {"integer_matrix_sha256": "replica-a"},
            {"integer_matrix_sha256": "replica-b"},
        ],
        "backend_record": {
            "source": "kaiwu.cim.CIMOptimizer.solve",
            "task_mode": "sampling",
            "matrix_sha256": "packed-a",
        },
    }
    matrix_evidence = {
        "offline_preflight_match": True,
        "individual_replica_matrix_sha256": ["replica-a", "replica-b"],
        "submitted_packed_matrix_sha256": ["packed-a"],
        "backend_record_matrix_sha256": ["packed-a"],
        "submitted_tasks": 1,
        "preflight_contract_sha256": contract_sha,
    }
    record = {
        "order": 0,
        "dataset_index": 0,
        "clues": 33,
        "free_cells": 48,
        "puzzle": _compact(puzzle),
        "dataset_solution": _compact(solution),
        "prediction": _compact(solution),
        "prediction_energy": 0.0,
        "valid": True,
        "equals_dataset_solution": True,
        "dataset_solution_in_replica_winners_reporting_only": True,
        "seconds": 5.0,
        "remote_tasks": 1,
        "matrix_hash_evidence": matrix_evidence,
        "diagnostics": {
            "solution_oracle_used_for_selection": False,
            "selection_policy": "learned_float_energy_only",
            "requested_replicas": 2,
            "retained_replica_candidates": 2,
            "unique_candidate_count": 1,
            "candidate_boards": [solution.tolist()],
            "candidate_float_energies": [0.0],
            "candidate_multiplicities": [2],
            "candidate_valid_reporting_only": [True],
            "selected_unique_index": 0,
            "sampler": {"tasks": 1, "task_records": [task_record]},
        },
    }
    _write_json(output / "puzzle_00000_result.json", record)
    np.savez_compressed(
        output / "puzzle_00000_result.npz",
        puzzle=puzzle,
        dataset_solution=solution,
        prediction=solution,
        raw_candidate_boards=np.stack([solution, solution]),
        raw_candidate_float_energies=np.asarray([0.0, 0.0]),
        raw_candidate_to_unique_index=np.asarray([0, 0]),
        unique_candidate_boards=solution[None, :],
        unique_candidate_float_energies=np.asarray([0.0]),
        unique_candidate_multiplicities=np.asarray([2]),
        unique_candidate_valid_reporting_only=np.asarray([True]),
    )
    terminal_state = {
        "mode": "quality_gated_early_stop",
        "accepted_steps": 1,
        "configured_steps": 3,
        "rejected_step": 1,
        "parameters_updated_on_rejected_step": False,
        "formal_finalization_binding": {
            "finalization": str(finalization_path.resolve()),
            "finalization_sha256": _sha_file(finalization_path),
            "evidence_statement_sha256": finalization["evidence_statement_sha256"],
        },
    }
    results = {
        "experiment": "synthetic real-CIM conditional inference",
        "run_id": "synthetic-inference",
        "checkpoint": str(model_path.resolve()),
        "checkpoint_sha256": _sha_file(model_path),
        "checkpoint_parameter_sha256": _sha256_model_parameters(model),
        "checkpoint_step": 0,
        "training_terminal_state": terminal_state,
        "training_manifest": str(manifest_path.resolve()),
        "training_manifest_sha256": _sha_file(manifest_path),
        "data": str(data_path.resolve()),
        "data_sha256": _sha_file(data_path),
        "training_subset": str(subset_path.resolve()),
        "training_subset_sha256": _sha_file(subset_path),
        "training_subset_solutions_sha256": _sha_bound_array(subset_solutions),
        "training_subset_indices_sha256": _sha_bound_array(subset_indices),
        "training_evaluation_solution_overlap": 0,
        "selected_dataset_indices": [0],
        "sampler": sampler,
        "preflight_contract_sha256": contract_sha,
        "reviewed_preflight_plan": str(reviewed_path.resolve()),
        "reviewed_preflight_plan_sha256": _sha_file(reviewed_path),
        "formal_recompilation_matches_reviewed_preflight": True,
        "all_submitted_matrices_match_preflight": True,
        "candidate_generation_policy": "at most one strict integer-MAP winner per zero-perturbation replica",
        "selection_policy": "minimum learned float CRAM energy among replica winners",
        "solution_oracle_used_for_selection": False,
        "perturbation_during_inference": False,
        "replicas_per_puzzle": 2,
        "sample_number_per_task": 2,
        "planned_remote_tasks": 1,
        "actual_remote_tasks": 1,
        "puzzles": 1,
        "solved": 1,
        "accuracy": 1.0,
        "equals_dataset_solution": 1,
        "records": [record],
    }
    results_path = output / "results.json"
    _write_json(results_path, results)
    _write_json(
        output / "progress.json",
        {
            "status": "complete",
            "completed": 1,
            "configured": 1,
            "solved": 1,
            "accuracy": 1.0,
            "actual_remote_tasks": 1,
        },
    )

    gif_path = output / "demo.gif"
    png_path = output / "demo.png"
    gif_path.write_bytes(b"GIF89a-synthetic")
    png_path.write_bytes(b"PNG-synthetic")
    trace_path = output / "demo.json"
    _write_json(
        trace_path,
        {
            "dataset_index": 0,
            "record_order": 0,
            "candidate_frames_are_parallel_not_iterative": True,
            "prediction_is_valid": True,
            "results": str(results_path.resolve()),
            "results_sha256": _sha_file(results_path),
            "gif": str(gif_path.resolve()),
            "gif_sha256": _sha_file(gif_path),
            "final_png": str(png_path.resolve()),
            "final_png_sha256": _sha_file(png_path),
            "checkpoint_sha256": _sha_file(model_path),
            "model_parameter_sha256": _sha256_model_parameters(model),
            "training_manifest_sha256": _sha_file(manifest_path),
            "training_subset_sha256": _sha_file(subset_path),
            "preflight_contract_sha256": contract_sha,
            "reviewed_preflight_plan_sha256": _sha_file(reviewed_path),
        },
    )
    return results_path, trace_path


def _fixture(
    root: Path, *, one_based_evaluation_data: bool = False
) -> tuple[Path, Path, Path, Path]:
    training = _make_training(root)
    results, trace = _make_inference(
        root,
        training,
        one_based_evaluation_data=one_based_evaluation_data,
    )
    return training, results, trace, root / "REPORT.md"


class ReportBuilderTests(unittest.TestCase):
    def test_builds_quality_gated_report_from_complete_evidence(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            report = build_report(
                training,
                results,
                output,
                gif_trace=trace,
                expected_profile=SMALL_PROFILE,
            )
        self.assertIn("这不是完成了 3 步训练", report)
        self.assertIn("25.000%", report)
        self.assertIn("重新计算准确率为 `100.00%`", report)
        self.assertIn("固定保零量化", report)
        self.assertIn("失败归因与下一轮方案", report)
        self.assertIn("整数 MAP 保留为 `2/2`", report)
        self.assertIn("E_negative − E_positive = 1.000000", report)
        self.assertIn("一次性推理 GIF", report)

    def test_builds_report_from_official_one_based_evaluation_data(self) -> None:
        """Report auditing must use the same 1..9 -> 0..8 decode as inference."""

        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(
                Path(directory), one_based_evaluation_data=True
            )
            report = build_report(
                training,
                results,
                output,
                gif_trace=trace,
                expected_profile=SMALL_PROFILE,
            )
        self.assertIn("重新计算准确率为 `100.00%`", report)

    def test_rejects_tampered_metrics_hash(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            metrics = json.loads((training / "metrics.json").read_text())
            metrics["accepted_steps"] = 99
            _write_json(training / "metrics.json", metrics)
            with self.assertRaisesRegex(ValueError, "bind metrics"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_rejects_noncontiguous_accepted_history_even_when_hash_rebound(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            metrics = json.loads((training / "metrics.json").read_text())
            metrics["history"][0]["step"] = 7
            _write_json(training / "metrics.json", metrics)
            _rebind_finalization(training)
            with self.assertRaisesRegex(ValueError, "exactly 0"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_rejects_training_zero_leak(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            path = training / "task_records" / "step_0001_repeat_000_task_0000.json"
            record = json.loads(path.read_text())
            record["blocks"][0]["exact_zero_to_nonzero"] = 1
            _write_json(path, record)
            with self.assertRaisesRegex(ValueError, "zero-to-nonzero"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_recomputes_overlap_instead_of_trusting_summary(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            summary = json.loads(results.read_text())
            summary["training_evaluation_solution_overlap"] = 1
            _write_json(results, summary)
            with self.assertRaisesRegex(ValueError, "overlap disagrees"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_recomputes_accuracy_instead_of_trusting_summary(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            summary = json.loads(results.read_text())
            summary["accuracy"] = 0.0
            _write_json(results, summary)
            with self.assertRaisesRegex(ValueError, "accuracy disagrees"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_rejects_oracle_selection(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            summary = json.loads(results.read_text())
            summary["solution_oracle_used_for_selection"] = True
            _write_json(results, summary)
            with self.assertRaisesRegex(ValueError, "solution oracle"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_rejects_preflight_scale_tamper(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            summary = json.loads(results.read_text())
            reviewed_path = Path(summary["reviewed_preflight_plan"])
            reviewed = json.loads(reviewed_path.read_text())
            reviewed["preflight_contract"]["puzzles"][0]["preflight"][
                "quantization_scale"
            ] = 47.0
            contract_sha = _sha_json(reviewed["preflight_contract"])
            reviewed["preflight_contract_sha256"] = contract_sha
            _write_json(reviewed_path, reviewed)
            summary["preflight_contract_sha256"] = contract_sha
            summary["reviewed_preflight_plan_sha256"] = _sha_file(reviewed_path)
            summary["records"][0]["matrix_hash_evidence"][
                "preflight_contract_sha256"
            ] = contract_sha
            _write_json(results, summary)
            formal = json.loads((results.parent / "inference_plan.json").read_text())
            formal["preflight_contract"] = reviewed["preflight_contract"]
            formal["preflight_contract_sha256"] = contract_sha
            formal["reviewed_preflight_plan_sha256"] = _sha_file(reviewed_path)
            _write_json(results.parent / "inference_plan.json", formal)
            with self.assertRaisesRegex(ValueError, "scale mismatch"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_formal_profile_requires_gif(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, _trace, output = _fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "requires a GIF trace"):
                build_report(
                    training, results, output, expected_profile=SMALL_PROFILE
                )

    def test_rejects_gif_or_model_binding_tamper(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            payload = json.loads(trace.read_text())
            payload["checkpoint_sha256"] = "0" * 64
            _write_json(trace, payload)
            with self.assertRaisesRegex(ValueError, "GIF/model binding"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_rejects_gif_binary_hash_tamper(self) -> None:
        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            payload = json.loads(trace.read_text())
            Path(payload["gif"]).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "GIF artifact/hash"):
                build_report(
                    training, results, output, gif_trace=trace, expected_profile=SMALL_PROFILE
                )

    def test_rejects_tampered_candidate_energy_npz(self) -> None:
        """Attribution must evaluate candidates with model.pt, not trust the NPZ."""

        with TemporaryDirectory() as directory:
            training, results, trace, output = _fixture(Path(directory))
            candidate_path = results.parent / "puzzle_00000_result.npz"
            with np.load(candidate_path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in archive.files}
            arrays["raw_candidate_float_energies"] += 7.0
            arrays["unique_candidate_float_energies"] += 7.0
            np.savez_compressed(candidate_path, **arrays)
            with self.assertRaisesRegex(
                ValueError, "candidate energies disagree with frozen model"
            ):
                build_report(
                    training,
                    results,
                    output,
                    gif_trace=trace,
                    expected_profile=SMALL_PROFILE,
                )


if __name__ == "__main__":
    unittest.main()
