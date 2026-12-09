from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.finalize_quality_gated_training import (
    ExpectedRun,
    FinalizationError,
    finalize_run,
)


QUALITY_POLICY = (
    "execute every pre-registered repeat regardless of row quality, then "
    "reject the entire optimizer step before update if any perturbation "
    "cluster fails; never resubmit or selectively discard a repeat"
)


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _sha_parameters(payload: dict) -> str:
    digest = hashlib.sha256()
    for name in ("K", "B"):
        array = np.ascontiguousarray(payload[name].numpy())
        digest.update(name.encode())
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_fixture(root: Path) -> tuple[Path, ExpectedRun]:
    run = root / "run"
    for directory in (
        "checkpoints",
        "rejected_steps",
        "submission_schedules",
        "task_records",
        "inputs",
        "raw_tasks",
    ):
        (run / directory).mkdir(parents=True)
    source = root / "frozen_source.py"
    source.write_text("FROZEN = True\n", encoding="utf-8")
    expected = ExpectedRun(
        planned_steps=3,
        accepted_steps=1,
        rejected_step=1,
        observed_remote_tasks=4,
        quantization_scale=48.0,
        onehot_integer_level=-96,
    )
    manifest = {
        "run_id": "synthetic-quality-stop",
        "model": {"values": 2},
        "training_config": {
            "steps": 3,
            "perturbations_per_step": 2,
            "hardware_repeats_per_perturbation": 1,
            "quantization_scale": 48,
            "onehot_integer_level": -96,
            "onehot_penalty": 8.0,
        },
        "hardware": {
            "remote_tasks_per_step": 2,
            "planned_remote_tasks": 6,
            "sample_number_per_task": 2,
            "physical_spins_per_full_block": 3,
            "logical_spins_per_full_block": 2,
            "reference_spins_per_full_block": 1,
        },
        "negative_phase": {
            "quantization": "one fixed positive zero-preserving int8 scale across training",
            "quantization_scale": 48,
            "expected_onehot_same_variable_integer_edge": -96,
            "quality_retry_policy": QUALITY_POLICY,
        },
        "sampler": {
            "quantization_scale": 48,
            "requested_onehot_integer_level": -96,
            "onehot_penalty": 8.0,
        },
        "source_sha256": {str(source): _sha_file(source)},
    }
    _write_json(run / "run_manifest.json", manifest)

    checkpoint = {
        "K": torch.arange(4, dtype=torch.float32).reshape(1, 2, 2),
        "B": torch.arange(4, dtype=torch.float32).reshape(2, 2),
        "optimizer": {"state": {}, "param_groups": []},
        "config": {
            "steps": 3,
            "required_quantization_scale": 48.0,
        },
        "metadata": {"run_id": "synthetic-quality-stop"},
        "step": 0,
        "history": [{"step": 0, "negative_samples": 4}],
        "rng_state": {"state": 7},
        "seconds": 12.5,
        "remote_tasks_used": 2,
    }
    torch.save(checkpoint, run / "checkpoints" / "step_0000.pt")
    torch.save(checkpoint, run / "checkpoints" / "latest.pt")

    rejected_task_names: list[str] = []
    for step in range(2):
        planned = []
        order = [1, 0] if step else [0, 1]
        for shard, perturbation in enumerate(order):
            matrix = np.asarray(
                [
                    [0, -96, step + perturbation + 1],
                    [-96, 0, 0],
                    [step + perturbation + 1, 0, 0],
                ],
                dtype=np.int64,
            )
            matrix_hash = _sha_array(matrix)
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
            raw = np.asarray(
                [[1, -1, 1], [-1, 1, -1]], dtype=np.int64
            )
            raw_hash = _sha_array(raw)
            stem = f"step_{step:04d}_repeat_000_task_{shard:04d}"
            np.save(run / "inputs" / f"{stem}.npy", matrix)
            np.savez_compressed(
                run / "raw_tasks" / f"{stem}.npz",
                raw=raw,
                packed_matrix=matrix,
            )
            block = {
                "block_index": perturbation,
                "integer_matrix_sha256": matrix_hash,
                "zero_preserving_scale": 48,
                "common_step_scale": 48,
                "configured_quantization_scale": 48,
                "quantization_scale_policy": "fixed-across-training",
                "expected_onehot_same_variable_integer_edge": -96,
                "exact_zero_to_nonzero": 0,
                "same_variable_onehot_edge_survival_rate": 1,
                "reference_sync_coupling_survival_rate": 1,
                "returned_rows": 2,
                "task_name": task_name,
            }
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
                "blocks": [block],
                "backend_record": {
                    "source": "kaiwu.cim.CIMOptimizer.solve",
                    "task_mode": "sampling",
                    "task_name": task_name,
                    "matrix_sha256": matrix_hash,
                    "result_sha256": raw_hash,
                    "returned_shape": [2, 3],
                },
            }
            _write_json(run / "task_records" / f"{stem}.json", record)
            if step == 1:
                rejected_task_names.append(task_name)
        schedule = {
            "status": "pre_registered_before_any_remote_submission",
            "step": step,
            "perturbations": 2,
            "hardware_repeats_per_perturbation": 1,
            "randomized_complete_block_rounds": [
                {"repeat_id": 0, "perturbation_order": order}
            ],
            "planned_tasks": planned,
        }
        _write_json(
            run / "submission_schedules" / f"step_{step:04d}.json", schedule
        )

    latest = run / "checkpoints" / "latest.pt"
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
        "model_parameter_sha256": _sha_parameters(checkpoint),
        "remote_tasks_used_observed": 4,
        "task_names": rejected_task_names,
    }
    rejection_path = run / "rejected_steps" / "step_0001.json"
    _write_json(rejection_path, rejection)
    _write_json(
        run / "progress.json",
        {
            "status": "quality_rejected_before_update",
            "completed_steps": 1,
            "configured_steps": 3,
            "rejected_step": 1,
            "rejection_record": str(rejection_path),
            "parameters_updated": False,
            "remote_tasks_used_observed": 4,
        },
    )
    return run, expected


def _convert_fixture_to_blockwise(
    run: Path, expected: ExpectedRun
) -> ExpectedRun:
    """Bind the synthetic evidence to strict one-winner Perturb-and-MAP."""

    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["training_config"]["candidate_policy"] = "blockwise_map"
    manifest["sampler"]["candidate_policy"] = "blockwise_map"
    manifest["negative_phase"].update(
        {
            "candidate_policy": "blockwise_map",
            "one_integer_map_winner_per_perturbation": True,
            "all_onehot_valid_rows_retained_with_multiplicity": False,
        }
    )
    _write_json(manifest_path, manifest)

    for record_path in sorted((run / "task_records").glob("*.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        stem = record_path.stem
        matrix = np.load(run / "inputs" / f"{stem}.npy", allow_pickle=False)
        with np.load(run / "raw_tasks" / f"{stem}.npz", allow_pickle=False) as archive:
            raw = archive["raw"]
        energies = -np.einsum("bi,ij,bj->b", raw, matrix, raw)
        selected = int(np.flatnonzero(energies == energies.min())[0])
        block = record["blocks"][0]
        block.update(
            {
                "retained_states": 1,
                "integer_energy_minimum": float(energies.min()),
                "selected_row_index": selected,
                "selected_integer_energy": float(energies[selected]),
                "selected_reference_aligned": True,
                "selected_onehot_valid": True,
                "selected_categorical_state": [0],
            }
        )
        _write_json(record_path, record)

    rejection_path = run / "rejected_steps" / "step_0001.json"
    rejection = json.loads(rejection_path.read_text(encoding="utf-8"))
    rejection.update(
        {
            "candidate_policy": "blockwise_map",
            "all_returned_samples_used": False,
            "retained_states": 2,
        }
    )
    _write_json(rejection_path, rejection)
    return replace(expected, candidate_policy="blockwise_map")


def _attach_warm_start_lineage(run: Path) -> None:
    """Add a finalized parent and bind the synthetic child to its K/B only."""

    parent = run.parent / "parent"
    parent.mkdir()
    parent_manifest_path = parent / "run_manifest.json"
    _write_json(parent_manifest_path, {"run_id": "parent-run"})
    accepted_path = run / "checkpoints" / "step_0000.pt"
    child = torch.load(accepted_path, map_location="cpu", weights_only=True)
    parent_payload = {
        "K": child["K"].clone(),
        "B": child["B"].clone(),
        "metadata": {"run_id": "parent-run"},
        "status": "quality_gated_early_stop",
    }
    parent_checkpoint = parent / "model.pt"
    torch.save(parent_payload, parent_checkpoint)
    parent_parameter_sha = _sha_parameters(parent_payload)
    parent_manifest_sha = _sha_file(parent_manifest_path)
    parent_finalization = {
        "run_id": "parent-run",
        "status": "quality_gated_early_stop",
        "accepted_steps": 2,
        "last_accepted_step": 1,
        "evidence_statement_sha256": "a" * 64,
        "source_evidence_sha256": {
            "run_manifest.json": parent_manifest_sha,
            "accepted_model_parameter_sha256": parent_parameter_sha,
        },
        "artifacts": {"model.pt": {"sha256": _sha_file(parent_checkpoint)}},
    }
    parent_finalization_path = parent / "finalization.json"
    _write_json(parent_finalization_path, parent_finalization)
    parent_finalization_sha = _sha_file(parent_finalization_path)
    sidecar = parent / "finalization.sha256"
    sidecar.write_text(
        f"{parent_finalization_sha}  finalization.json\n", encoding="utf-8"
    )
    child_parameter_sha = _sha_parameters(child)
    initialization = {
        "mode": "finalized-parent-K-B-only",
        "parent_run_id": "parent-run",
        "parent_status": "quality_gated_early_stop",
        "parent_checkpoint_path": str(parent_checkpoint.resolve()),
        "parent_checkpoint_sha256": _sha_file(parent_checkpoint),
        "parent_model_parameter_sha256": parent_parameter_sha,
        "parent_manifest_path": str(parent_manifest_path.resolve()),
        "parent_manifest_sha256": parent_manifest_sha,
        "parent_finalization_path": str(parent_finalization_path.resolve()),
        "parent_finalization_sha256": parent_finalization_sha,
        "parent_finalization_sidecar_sha256": _sha_file(sidecar),
        "parent_evidence_statement_sha256": "a" * 64,
        "parent_accepted_steps": 2,
        "parent_last_accepted_step": 1,
        "loaded_tensors": ["K", "B"],
        "optimizer_state_loaded": False,
        "optimizer_reset": True,
        "rng_reset_to_child_seed": True,
        "history_reset": True,
        "step_reset_to": -1,
        "remote_tasks_reset_to": 0,
        "initial_nonpeer_soft_threshold": 0.0,
        "initial_nonpeer_proximal_mode": "elementwise",
        "child_initial_model_parameter_sha256": child_parameter_sha,
    }
    regularization = {
        "smooth_l2_on_K_and_B": 0.001,
        "nonpeer_l1": 2.0,
        "nonpeer_l1_mode": "elementwise",
        "nonpeer_l1_soft_threshold_per_accepted_update": 0.02,
        "warm_start_initial_nonpeer_soft_threshold": 0.0,
        "warm_start_initial_nonpeer_proximal_mode": "elementwise",
    }

    initial = {
        "K": child["K"].clone(),
        "B": child["B"].clone(),
        "optimizer": {"state": {}, "param_groups": []},
        "config": {},
        "metadata": {},
        "step": -1,
        "history": [],
        "remote_tasks_used": 0,
        "initialization": initialization,
    }
    torch.save(initial, run / "checkpoints" / "initial.pt")

    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["initialization"] = initialization
    manifest["regularization"] = regularization
    manifest["model"] = {
        "values": 2,
        "initialization": (
            "K/B-only from finalized parent; fresh optimizer and child state"
        )
    }
    manifest["training_config"].update(
        {
            "learning_rate": 0.01,
            "l2": 0.001,
            "nonpeer_l1": 2.0,
            "nonpeer_l1_mode": "elementwise",
        }
    )
    _write_json(manifest_path, manifest)

    child["config"].update(
        {"nonpeer_l1": 2.0, "nonpeer_l1_mode": "elementwise"}
    )
    child["initialization"] = initialization
    child["metadata"].update(
        {
            "initialization": initialization,
            "regularization": regularization,
            "provenance": (
                "real-Kaiwu-CIM-warm-start-finalized-parent-K-B-only"
            ),
        }
    )
    torch.save(child, accepted_path)
    torch.save(child, run / "checkpoints" / "latest.pt")
    rejection_path = run / "rejected_steps" / "step_0001.json"
    rejection = json.loads(rejection_path.read_text(encoding="utf-8"))
    rejection["latest_checkpoint_sha256"] = _sha_file(
        run / "checkpoints" / "latest.pt"
    )
    rejection["model_parameter_sha256"] = _sha_parameters(child)
    _write_json(rejection_path, rejection)


class QualityGatedFinalizerTests(unittest.TestCase):
    def test_blockwise_map_evidence_is_recomputed_and_bound(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            expected = _convert_fixture_to_blockwise(run, expected)

            result = finalize_run(run, expected=expected, dry_run=True)

            self.assertEqual(result["tasks"]["candidate_policy"], "blockwise_map")
            self.assertEqual(result["tasks"]["map_winners"], 4)
            self.assertEqual(result["tasks"]["map_invalid_minima"], 0)

    def test_blockwise_map_selected_row_tamper_fails_closed(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            expected = _convert_fixture_to_blockwise(run, expected)
            record_path = (
                run / "task_records" / "step_0001_repeat_000_task_0000.json"
            )
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["blocks"][0]["selected_row_index"] = 1
            _write_json(record_path, record)

            with self.assertRaisesRegex(
                FinalizationError, "first exact minimum"
            ):
                finalize_run(run, expected=expected, dry_run=True)

    def test_warm_child_finalization_preserves_and_audits_lineage(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            _attach_warm_start_lineage(run)
            result = finalize_run(run, expected=expected, dry_run=True)
            self.assertEqual(
                result["initialization"]["mode"],
                "finalized-parent-K-B-only",
            )
            self.assertEqual(result["regularization"]["nonpeer_l1"], 2.0)
            self.assertNotEqual(result["initialization"]["mode"], "exact-zero")

    def test_warm_child_finalization_rejects_lineage_or_regularizer_tamper(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            _attach_warm_start_lineage(run)
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["initialization"][
                "child_initial_model_parameter_sha256"
            ] = "0" * 64
            _write_json(manifest_path, manifest)
            with self.assertRaisesRegex(
                FinalizationError,
                "initialization mismatch|child initial parameter hash",
            ):
                finalize_run(run, expected=expected, dry_run=True)

        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            _attach_warm_start_lineage(run)
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["regularization"]["nonpeer_l1"] = 3.0
            _write_json(manifest_path, manifest)
            with self.assertRaisesRegex(FinalizationError, "nonpeer_l1"):
                finalize_run(run, expected=expected, dry_run=True)

    def test_dry_run_audits_without_writing(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            result = finalize_run(run, expected=expected, dry_run=True)
            self.assertEqual(result["status"], "quality_gated_early_stop")
            self.assertEqual(result["accepted_steps"], 1)
            self.assertEqual(result["rejected_step"], 1)
            self.assertEqual(result["tasks"]["accepted_task_records"], 2)
            self.assertEqual(result["tasks"]["rejected_step_task_records"], 2)
            self.assertFalse((run / "model.pt").exists())

    def test_none_requested_level_is_derived_from_penalty_and_scale(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["training_config"]["onehot_integer_level"] = None
            manifest["sampler"]["requested_onehot_integer_level"] = None
            _write_json(manifest_path, manifest)

            result = finalize_run(run, expected=expected, dry_run=True)
            self.assertEqual(
                result["quantization"]["training_onehot"]["resolution"],
                "penalty-and-scale",
            )
            self.assertEqual(
                result["quantization"]["sampler_onehot"][
                    "derived_onehot_integer_level"
                ],
                -96,
            )

            manifest["training_config"]["onehot_penalty"] = 7.9
            _write_json(manifest_path, manifest)
            with self.assertRaisesRegex(
                FinalizationError, "penalty/scale-derived"
            ):
                finalize_run(run, expected=expected, dry_run=True)

    def test_actual_task_matrix_onehot_edge_tamper_fails_closed(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            stem = "step_0001_repeat_000_task_0000"
            input_path = run / "inputs" / f"{stem}.npy"
            raw_path = run / "raw_tasks" / f"{stem}.npz"
            record_path = run / "task_records" / f"{stem}.json"
            schedule_path = run / "submission_schedules" / "step_0001.json"

            matrix = np.load(input_path, allow_pickle=False)
            matrix[0, 1] = -95
            matrix[1, 0] = -95
            matrix_hash = _sha_array(matrix)
            np.save(input_path, matrix)
            with np.load(raw_path, allow_pickle=False) as archive:
                raw = archive["raw"].copy()
            np.savez_compressed(raw_path, raw=raw, packed_matrix=matrix)

            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["packed_matrix_sha256"] = matrix_hash
            record["blocks"][0]["integer_matrix_sha256"] = matrix_hash
            record["backend_record"]["matrix_sha256"] = matrix_hash
            _write_json(record_path, record)

            schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
            planned = next(
                row
                for row in schedule["planned_tasks"]
                if row["repeat_id"] == 0 and row["round_shard"] == 0
            )
            planned["integer_matrix_sha256"] = [matrix_hash]
            planned["packed_matrix_sha256"] = matrix_hash
            _write_json(schedule_path, schedule)

            with self.assertRaisesRegex(
                FinalizationError, "actual one-hot integer edge"
            ):
                finalize_run(run, expected=expected, dry_run=True)

    def test_partial_explicit_spin_layout_fails_closed(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            del manifest["hardware"]["reference_spins_per_full_block"]
            _write_json(manifest_path, manifest)

            with self.assertRaisesRegex(
                FinalizationError, "incomplete logical/reference spin layout"
            ):
                finalize_run(run, expected=expected, dry_run=True)

    def test_finalize_binds_artifacts_and_never_claims_complete(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            result = finalize_run(run, expected=expected)
            model = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
            metrics = json.loads((run / "metrics.json").read_text())
            finalization = json.loads((run / "finalization.json").read_text())
            self.assertEqual(model["status"], "quality_gated_early_stop")
            self.assertEqual(metrics["status"], "quality_gated_early_stop")
            self.assertEqual(finalization["status"], "quality_gated_early_stop")
            self.assertNotEqual(metrics["status"], "complete")
            self.assertFalse(metrics["parameters_updated_on_rejected_step"])
            self.assertEqual(
                finalization["artifacts"]["model.pt"]["sha256"],
                _sha_file(run / "model.pt"),
            )
            self.assertEqual(
                finalization["artifacts"]["metrics.json"]["sha256"],
                _sha_file(run / "metrics.json"),
            )
            expected_sidecar = f"{_sha_file(run / 'finalization.json')}  finalization.json\n"
            self.assertEqual((run / "finalization.sha256").read_text(), expected_sidecar)
            self.assertEqual(result["finalization_json_sha256"], _sha_file(run / "finalization.json"))
            with self.assertRaisesRegex(FinalizationError, "overwrite"):
                finalize_run(run, expected=expected)

    def test_zero_leak_tamper_fails_closed_and_writes_nothing(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            record_path = run / "task_records" / "step_0001_repeat_000_task_0000.json"
            record = json.loads(record_path.read_text())
            record["blocks"][0]["exact_zero_to_nonzero"] = 1
            _write_json(record_path, record)
            with self.assertRaisesRegex(FinalizationError, "zero-to-nonzero"):
                finalize_run(run, expected=expected)
            for name in ("model.pt", "metrics.json", "finalization.json"):
                self.assertFalse((run / name).exists())

    def test_source_hash_tamper_fails_closed(self) -> None:
        with TemporaryDirectory() as directory:
            run, expected = _make_fixture(Path(directory))
            manifest = json.loads((run / "run_manifest.json").read_text())
            source = Path(next(iter(manifest["source_sha256"])))
            source.write_text("FROZEN = False\n", encoding="utf-8")
            with self.assertRaisesRegex(FinalizationError, "source hash mismatch"):
                finalize_run(run, expected=expected, dry_run=True)


if __name__ == "__main__":
    unittest.main()
