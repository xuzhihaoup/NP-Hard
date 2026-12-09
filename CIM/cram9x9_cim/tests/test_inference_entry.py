from __future__ import annotations

import json
import hashlib
import fcntl
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.inference import solve_with_real_cim
from cram9x9_cim.sampling import HardwareSampleBatch
from scripts.run_real_cim_inference import (
    _PreflightResumeGate,
    _acquire_formal_output_lock,
    _expected_task_names,
    _resolve_inference_quantization_gates,
    _resolve_sampler_configuration,
    _validate_checkpoint_and_training_provenance,
    _sha256_raw_array,
    _sha256_array,
    _sha256_file,
    _sha256_tree,
    _write_json,
    build_parser,
    main,
    select_held_out_indices,
    select_training_positive_indices,
)
from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuBackend


def _valid_board(offset: int = 0) -> np.ndarray:
    rows = np.asarray(
        [[(row * 3 + row // 3 + col) % 9 for col in range(9)] for row in range(9)],
        dtype=np.int64,
    )
    return ((rows + offset) % 9).reshape(-1)


def _sampler_manifest(
    *,
    onehot_penalty: float = 8.0,
    requested_onehot_integer_level: int | None = -96,
) -> dict:
    result = {
        "implementation": "synchronized-multi-reference",
        "onehot_penalty": onehot_penalty,
        "unary_scale": 0.2,
        "pairwise_scale": 0.9,
        "quantization_scale": 48.0,
        "sample_number": 100,
        "hardware_repeats_per_perturbation": 3,
        "reference_spins": 8,
        "synchronization_penalty": 5.291666666666667,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "task_mode": "sampling",
        "canonicalize_gauge": True,
        "kaiwu_project_no": None,
    }
    if requested_onehot_integer_level is not None:
        result["requested_onehot_integer_level"] = requested_onehot_integer_level
    return result


def _checkpoint_config() -> dict:
    return {
        "steps": 1,
        "perturbations_per_step": 8,
        "hardware_repeats_per_perturbation": 3,
        "temperature": 1.0,
        "learning_rate": 0.1,
        "l2": 0.001,
        "gradient_clip": 5.0,
        "parameter_clip": 4.0,
        "seed": 20261203,
        "digit_permutation_augmentation": True,
        "minimum_onehot_valid_rate": 0.5,
        "minimum_block_onehot_valid_rate": 0.1,
        "minimum_pair_perturbation_survival_rate": 0.25,
        "minimum_reference_perturbation_survival_rate": 0.7,
        "minimum_reference_alignment_rate": 0.9,
        "minimum_block_reference_alignment_rate": 0.7,
        "minimum_negative_samples": 1200,
        "minimum_valid_samples_per_perturbation_cluster": 30,
        "maximum_nonzero_to_zero_rate": 0.75,
        "minimum_cross_variable_logical_edge_survival_rate": 0.6,
        "minimum_cross_variable_logical_edge_survival_rate_warmup": 0.1,
        "quantization_warmup_steps": 4,
        "minimum_same_variable_onehot_edge_survival_rate": 1.0,
        "minimum_reference_sync_coupling_survival_rate": 1.0,
        "required_quantization_scale": 48.0,
    }


def _manifest_training_config() -> dict:
    config = _checkpoint_config()
    result = dict(config)
    result["minimum_pair_survival_rate"] = result.pop(
        "minimum_pair_perturbation_survival_rate"
    )
    result["minimum_reference_survival_rate"] = result.pop(
        "minimum_reference_perturbation_survival_rate"
    )
    result["minimum_cross_variable_edge_survival_rate"] = result.pop(
        "minimum_cross_variable_logical_edge_survival_rate"
    )
    result["minimum_cross_variable_edge_survival_rate_warmup"] = result.pop(
        "minimum_cross_variable_logical_edge_survival_rate_warmup"
    )
    result["minimum_onehot_edge_survival_rate"] = result.pop(
        "minimum_same_variable_onehot_edge_survival_rate"
    )
    result["minimum_reference_sync_survival_rate"] = result.pop(
        "minimum_reference_sync_coupling_survival_rate"
    )
    result["quantization_scale"] = result.pop("required_quantization_scale")
    return result


def _parameter_sha(payload: dict) -> str:
    digest = hashlib.sha256()
    for name in ("K", "B"):
        values = np.ascontiguousarray(payload[name].detach().cpu().numpy())
        digest.update(name.encode("utf-8"))
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _attach_warm_start_lineage(root: Path, checkpoint: Path) -> None:
    """Upgrade the standard fixture to an internally bound continuation run."""

    run = checkpoint.parent.parent
    parent = root / "parent"
    parent.mkdir()
    parent_manifest_path = parent / "run_manifest.json"
    parent_manifest_path.write_text(
        json.dumps({"run_id": "parent_run"}), encoding="utf-8"
    )
    parent_model = CRAM9x9()
    with torch.no_grad():
        parent_model.K[0, 0, 0] = 0.25
        parent_model.B[0, 0] = -0.125
    parent_payload = {
        "K": parent_model.K.detach(),
        "B": parent_model.B.detach(),
        "metadata": {"run_id": "parent_run"},
        "status": "quality_gated_early_stop",
    }
    parent_checkpoint = parent / "model.pt"
    torch.save(parent_payload, parent_checkpoint)
    parent_parameter_sha = _parameter_sha(parent_payload)
    parent_manifest_sha = _sha256_file(parent_manifest_path)
    parent_finalization = {
        "run_id": "parent_run",
        "status": "quality_gated_early_stop",
        "accepted_steps": 14,
        "last_accepted_step": 13,
        "evidence_statement_sha256": "e" * 64,
        "source_evidence_sha256": {
            "run_manifest.json": parent_manifest_sha,
            "accepted_model_parameter_sha256": parent_parameter_sha,
        },
        "artifacts": {
            "model.pt": {"sha256": _sha256_file(parent_checkpoint)}
        },
    }
    parent_finalization_path = parent / "finalization.json"
    parent_finalization_path.write_text(
        json.dumps(parent_finalization), encoding="utf-8"
    )
    parent_finalization_sha = _sha256_file(parent_finalization_path)
    sidecar = parent / "finalization.sha256"
    sidecar.write_text(
        f"{parent_finalization_sha}  finalization.json\n", encoding="utf-8"
    )

    child_initial = {
        "K": parent_model.K.detach(),
        "B": parent_model.B.detach(),
    }
    child_initial_sha = _parameter_sha(child_initial)
    initialization = {
        "mode": "finalized-parent-K-B-only",
        "parent_run_id": "parent_run",
        "parent_status": "quality_gated_early_stop",
        "parent_checkpoint_path": str(parent_checkpoint.resolve()),
        "parent_checkpoint_sha256": _sha256_file(parent_checkpoint),
        "parent_model_parameter_sha256": parent_parameter_sha,
        "parent_manifest_path": str(parent_manifest_path.resolve()),
        "parent_manifest_sha256": parent_manifest_sha,
        "parent_finalization_path": str(parent_finalization_path.resolve()),
        "parent_finalization_sha256": parent_finalization_sha,
        "parent_finalization_sidecar_sha256": _sha256_file(sidecar),
        "parent_evidence_statement_sha256": "e" * 64,
        "parent_accepted_steps": 14,
        "parent_last_accepted_step": 13,
        "loaded_tensors": ["K", "B"],
        "optimizer_state_loaded": False,
        "optimizer_reset": True,
        "rng_reset_to_child_seed": True,
        "history_reset": True,
        "step_reset_to": -1,
        "remote_tasks_reset_to": 0,
        "initial_nonpeer_soft_threshold": 0.0,
        "initial_nonpeer_proximal_mode": "elementwise",
        "child_initial_model_parameter_sha256": child_initial_sha,
    }
    regularization = {
        "smooth_l2_on_K_and_B": 0.001,
        "nonpeer_l1": 2.0,
        "nonpeer_l1_mode": "elementwise",
        "nonpeer_l1_soft_threshold_per_accepted_update": 0.2,
        "warm_start_initial_nonpeer_soft_threshold": 0.0,
        "warm_start_initial_nonpeer_proximal_mode": "elementwise",
    }
    initial_payload = {
        **child_initial,
        "optimizer": {"state": {}, "param_groups": []},
        "config": {**_checkpoint_config(), "nonpeer_l1": 2.0, "nonpeer_l1_mode": "elementwise"},
        "metadata": {},
        "step": -1,
        "history": [],
        "remote_tasks_used": 0,
        "initialization": initialization,
    }
    torch.save(initial_payload, run / "checkpoints" / "initial.pt")

    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["initialization"] = initialization
    manifest["regularization"] = regularization
    manifest["model"] = {
        "initialization": (
            "K/B-only from finalized parent; fresh optimizer and child state"
        )
    }
    manifest["training_config"].update(
        {"nonpeer_l1": 2.0, "nonpeer_l1_mode": "elementwise"}
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload["K"] = child_initial["K"]
    payload["B"] = child_initial["B"]
    payload["config"].update(
        {"nonpeer_l1": 2.0, "nonpeer_l1_mode": "elementwise"}
    )
    payload["initialization"] = initialization
    payload["metadata"].update(
        {
            "initialization": initialization,
            "regularization": regularization,
            "provenance": (
                "real-Kaiwu-CIM-warm-start-finalized-parent-K-B-only"
            ),
        }
    )
    torch.save(payload, checkpoint)


class InferenceEntryTests(unittest.TestCase):
    @staticmethod
    def _cached_task_fixture(
        root: Path,
        backend: KaiwuBackend,
        request: CIMRequest,
        raw: np.ndarray,
        *,
        step: int = 0,
        shard: int = 0,
        include_record: bool = True,
    ) -> None:
        evidence = root / "attempt"
        for name in ("inputs", "raw_tasks", "task_records"):
            (evidence / name).mkdir(parents=True, exist_ok=True)
        stem = f"step_{step:04d}_repeat_000_task_{shard:04d}"
        np.save(evidence / "inputs" / f"{stem}.npy", request.matrix)
        np.savez_compressed(
            evidence / "raw_tasks" / f"{stem}.npz",
            raw=raw,
            packed_matrix=request.matrix,
        )
        matrix_hash = _sha256_raw_array(request.matrix)
        result_hash = _sha256_raw_array(raw)
        checkpoint_name = f"{request.task_name}_matrix-md5_results.pkl"
        checkpoint_root = Path(backend.checkpoint_dir)
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        with (checkpoint_root / checkpoint_name).open("wb") as handle:
            pickle.dump(raw, handle)
        backend_record = {
            "source": "kaiwu.cim.CIMOptimizer.solve",
            "task_name": request.task_name,
            "task_mode": request.task_mode,
            "requested_device_profile": request.requested_device_profile,
            "max_spins": request.max_spins,
            "submitted_spins": int(request.matrix.shape[0]),
            "matrix_sha256": matrix_hash,
            "result_sha256": result_hash,
            "returned_shape": list(raw.shape),
            "checkpoint_result_files": [checkpoint_name],
        }
        if not include_record:
            return
        _write_json(
            evidence / "task_records" / f"{stem}.json",
            {
                "step": step,
                "task_index": shard,
                "repeat_id": 0,
                "round_shard": shard,
                "task_name": request.task_name,
                "packed_matrix_sha256": matrix_hash,
                "raw_result_sha256": result_hash,
                "returned_shape": list(raw.shape),
                "backend_record": backend_record,
                "blocks": [],
            },
        )

    @staticmethod
    def _entry_fixture(root: Path) -> tuple[Path, Path]:
        run = root / "training"
        checkpoints = run / "checkpoints"
        checkpoints.mkdir(parents=True)
        model = CRAM9x9()
        checkpoint = checkpoints / "latest.pt"
        manifest_path = run / "run_manifest.json"
        training_data = root / "training-data.bin"
        training_data.write_bytes(b"immutable training fixture")
        subset_solutions = np.stack([_valid_board(0)])
        subset_indices = np.asarray([0], dtype=np.int64)
        np.savez_compressed(
            run / "positive_subset.npz",
            solutions=subset_solutions,
            indices=subset_indices,
        )
        sampler_manifest = _sampler_manifest()
        manifest = {
            "run_id": "fixture_run",
            "data_path": str(training_data),
            "data_file_sha256": _sha256_file(training_data),
            "training_rows": 1,
            "positive_solutions_sha256": _sha256_array(subset_solutions),
            "subset_indices_sha256": _sha256_array(subset_indices),
            "sampler": sampler_manifest,
            "hardware": {"remote_tasks_per_step": 24},
            "training_config": _manifest_training_config(),
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        torch.save(
            {
                "K": model.K.detach(),
                "B": model.B.detach(),
                "step": 0,
                "history": [
                    {
                        "step": 0,
                        "common_quantization_scale": 48.0,
                        "sampler": {
                            "evidence": "real-cim",
                            "hardware_generated": True,
                            "candidate_policy": "all_returned",
                            "all_returned_samples_used": True,
                            "post_cim_gibbs_sweeps": 0,
                            "post_cim_local_moves": 0,
                            "sudoku_oracle_filtering": False,
                            "tasks": 24,
                            "configured_quantization_scale": 48.0,
                        },
                    }
                ],
                "config": _checkpoint_config(),
                "metadata": {
                    "run_id": "fixture_run",
                    "manifest": str(manifest_path.resolve()),
                    "sampler": sampler_manifest,
                },
                "remote_tasks_used": 24,
            },
            checkpoint,
        )
        data = root / "heldout.npz"
        solutions = np.stack([_valid_board(1), _valid_board(2)])
        clue_mask = np.zeros_like(solutions, dtype=bool)
        clue_mask[:, :40] = True
        np.savez_compressed(data, solutions=solutions, clue_mask=clue_mask)
        return checkpoint, data

    def test_resume_flag_is_explicit(self) -> None:
        args = build_parser().parse_args(
            [
                "--resume",
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
            ]
        )
        self.assertTrue(args.resume)

    def test_continuation_provenance_binds_initialization_parent_and_regularizer(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, _ = self._entry_fixture(root)
            _attach_warm_start_lineage(root, checkpoint)
            manifest_path = checkpoint.parent.parent / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            provenance = _validate_checkpoint_and_training_provenance(
                checkpoint=checkpoint,
                payload=payload,
                manifest_path=manifest_path.resolve(),
                manifest=manifest,
                training_subset_path=checkpoint.parent.parent
                / "positive_subset.npz",
            )
            self.assertEqual(
                provenance["training_initialization"]["mode"],
                "finalized-parent-K-B-only",
            )
            self.assertEqual(
                provenance["training_regularization"]["nonpeer_l1"], 2.0
            )
            self.assertEqual(
                provenance["training_initialization"][
                    "child_initial_model_parameter_sha256"
                ],
                _parameter_sha(
                    torch.load(
                        checkpoint.parent / "initial.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                ),
            )

    def test_provenance_accepts_bound_blockwise_map_training(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, _ = self._entry_fixture(root)
            run = checkpoint.parent.parent
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["training_config"]["candidate_policy"] = "blockwise_map"
            manifest["training_config"]["hardware_repeats_per_perturbation"] = 1
            manifest["sampler"]["candidate_policy"] = "blockwise_map"
            manifest["negative_phase"] = {
                "candidate_policy": "blockwise_map",
                "all_onehot_valid_rows_retained_with_multiplicity": False,
                "one_integer_map_winner_per_perturbation": True,
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            perturbations = int(payload["config"]["perturbations_per_step"])
            payload["config"]["candidate_policy"] = "blockwise_map"
            payload["config"]["hardware_repeats_per_perturbation"] = 1
            payload["metadata"]["sampler"] = manifest["sampler"]
            history = payload["history"][0]
            history["negative_samples"] = perturbations
            history["sampler"].update(
                {
                    "candidate_policy": "blockwise_map",
                    "all_returned_samples_used": False,
                    "retained_states": perturbations,
                    "negative_phase_estimator": {
                        "policy": "one-winner-perturb-and-map",
                        "one_integer_map_winner_per_perturbation": True,
                        "all_valid_rows_within_cluster_retained_with_multiplicity": False,
                    },
                }
            )
            torch.save(payload, checkpoint)

            provenance = _validate_checkpoint_and_training_provenance(
                checkpoint=checkpoint,
                payload=payload,
                manifest_path=manifest_path.resolve(),
                manifest=manifest,
                training_subset_path=run / "positive_subset.npz",
            )
            self.assertEqual(
                provenance["terminal_training_state"]["mode"],
                "configured_steps_complete",
            )

            payload["history"][0]["negative_samples"] = perturbations - 1
            with self.assertRaisesRegex(ValueError, "one winner per perturbation"):
                _validate_checkpoint_and_training_provenance(
                    checkpoint=checkpoint,
                    payload=payload,
                    manifest_path=manifest_path.resolve(),
                    manifest=manifest,
                    training_subset_path=run / "positive_subset.npz",
                )

    def test_provenance_accepts_effective_scale_below_ceiling(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, _ = self._entry_fixture(root)
            run = checkpoint.parent.parent
            manifest_path = run / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["sampler"]["quantization_scale_semantics"] = (
                "adaptive-under-fixed-ceiling"
            )
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["metadata"]["sampler"] = manifest["sampler"]
            payload["history"][0]["common_quantization_scale"] = 47.75
            payload["history"][0]["quantization_scale_policy"] = (
                "adaptive-under-fixed-ceiling"
            )
            payload["history"][0]["sampler"]["quantization_scale_policy"] = (
                "adaptive-under-fixed-ceiling"
            )
            torch.save(payload, checkpoint)

            provenance = _validate_checkpoint_and_training_provenance(
                checkpoint=checkpoint,
                payload=payload,
                manifest_path=manifest_path.resolve(),
                manifest=manifest,
                training_subset_path=run / "positive_subset.npz",
            )
            self.assertEqual(
                provenance["terminal_training_state"]["mode"],
                "configured_steps_complete",
            )

            payload["history"][0]["common_quantization_scale"] = 48.01
            with self.assertRaisesRegex(ValueError, r"\(0,48\]"):
                _validate_checkpoint_and_training_provenance(
                    checkpoint=checkpoint,
                    payload=payload,
                    manifest_path=manifest_path.resolve(),
                    manifest=manifest,
                    training_subset_path=run / "positive_subset.npz",
                )

    def test_continuation_provenance_rejects_nonpeer_config_mismatch(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, _ = self._entry_fixture(root)
            _attach_warm_start_lineage(root, checkpoint)
            manifest_path = checkpoint.parent.parent / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["config"]["nonpeer_l1"] = 3.0
            with self.assertRaisesRegex(ValueError, "nonpeer_l1"):
                _validate_checkpoint_and_training_provenance(
                    checkpoint=checkpoint,
                    payload=payload,
                    manifest_path=manifest_path.resolve(),
                    manifest=manifest,
                    training_subset_path=checkpoint.parent.parent
                    / "positive_subset.npz",
                )

    def test_continuation_provenance_rejects_child_or_parent_hash_tamper(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, _ = self._entry_fixture(root)
            _attach_warm_start_lineage(root, checkpoint)
            manifest_path = checkpoint.parent.parent / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            bad_initialization = dict(manifest["initialization"])
            bad_initialization["child_initial_model_parameter_sha256"] = "0" * 64
            manifest["initialization"] = bad_initialization
            payload["initialization"] = bad_initialization
            payload["metadata"]["initialization"] = bad_initialization
            initial = torch.load(
                checkpoint.parent / "initial.pt",
                map_location="cpu",
                weights_only=True,
            )
            initial["initialization"] = bad_initialization
            torch.save(initial, checkpoint.parent / "initial.pt")
            with self.assertRaisesRegex(ValueError, "child initial K/B parameter hash"):
                _validate_checkpoint_and_training_provenance(
                    checkpoint=checkpoint,
                    payload=payload,
                    manifest_path=manifest_path.resolve(),
                    manifest=manifest,
                    training_subset_path=checkpoint.parent.parent
                    / "positive_subset.npz",
                )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, _ = self._entry_fixture(root)
            _attach_warm_start_lineage(root, checkpoint)
            manifest_path = checkpoint.parent.parent / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            Path(manifest["initialization"]["parent_manifest_path"]).write_text(
                '{"run_id":"tampered"}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "parent hash mismatch"):
                _validate_checkpoint_and_training_provenance(
                    checkpoint=checkpoint,
                    payload=payload,
                    manifest_path=manifest_path.resolve(),
                    manifest=manifest,
                    training_subset_path=checkpoint.parent.parent
                    / "positive_subset.npz",
                )

    def test_pre_submit_gate_rejects_mismatch_without_sdk_call(self) -> None:
        with TemporaryDirectory() as directory:
            backend = KaiwuBackend(checkpoint_dir=Path(directory) / "checkpoints")
            matrix = np.asarray([[0, 1], [1, 0]], dtype=np.int16)
            matrix_hash = _sha256_raw_array(matrix)
            name = _expected_task_names("formal", 0, [matrix_hash])[0]
            gate = _PreflightResumeGate(
                backend,
                expected_task_names=[name],
                expected_packed_hashes=[matrix_hash],
                prior_evidence_dirs=[],
                submission_journal_dir=Path(directory) / "journal",
            )
            calls = 0

            def forbidden(_: CIMRequest) -> np.ndarray:
                nonlocal calls
                calls += 1
                raise AssertionError("pre-submit mismatch reached SDK")

            gate._real_solve = forbidden
            wrong = CIMRequest(
                np.asarray([[0, 2], [2, 0]], dtype=np.int16),
                name,
                sample_number=10,
                max_spins=1000,
                requested_device_profile="spqc-1000",
                task_mode="sampling",
            )
            with self.assertRaisesRegex(RuntimeError, "before submission"):
                gate.solve(wrong)
            self.assertEqual(calls, 0)
            self.assertEqual(gate.cursor, 0)

    def test_complete_task_cache_avoids_duplicate_sdk_call(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            backend = KaiwuBackend(checkpoint_dir=root / "checkpoints")
            matrix = np.asarray([[0, -3], [-3, 0]], dtype=np.int16)
            matrix_hash = _sha256_raw_array(matrix)
            name = _expected_task_names("formal", 0, [matrix_hash])[0]
            request = CIMRequest(
                matrix,
                name,
                sample_number=10,
                max_spins=1000,
                requested_device_profile="spqc-1000",
                task_mode="sampling",
            )
            raw = np.asarray([[1, -1], [-1, 1]], dtype=np.int8)
            self._cached_task_fixture(root, backend, request, raw)
            record_path = next((root / "attempt" / "task_records").glob("*.json"))
            raw_path = next((root / "attempt" / "raw_tasks").glob("*.npz"))
            hashes_before = (_sha256_file(record_path), _sha256_file(raw_path))
            gate = _PreflightResumeGate(
                backend,
                expected_task_names=[name],
                expected_packed_hashes=[matrix_hash],
                prior_evidence_dirs=[root / "attempt"],
                submission_journal_dir=root / "journal",
            )
            gate._real_solve = lambda _: self.fail("complete cache called SDK")
            np.testing.assert_array_equal(gate.solve(request), raw)
            self.assertEqual(gate.finish()["artifact_cache_hits"], 1)
            self.assertEqual(gate.sdk_calls, 0)
            self.assertEqual(
                hashes_before, (_sha256_file(record_path), _sha256_file(raw_path))
            )

    def test_torn_input_and_raw_are_repaired_only_from_sdk_checkpoint(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            backend = KaiwuBackend(checkpoint_dir=root / "checkpoints")
            matrix = np.asarray([[0, 4], [4, 0]], dtype=np.int16)
            matrix_hash = _sha256_raw_array(matrix)
            name = _expected_task_names("formal", 0, [matrix_hash])[0]
            request = CIMRequest(
                matrix,
                name,
                sample_number=10,
                max_spins=1000,
                requested_device_profile="spqc-1000",
                task_mode="sampling",
            )
            raw = np.asarray([[1, 1]], dtype=np.int8)
            self._cached_task_fixture(
                root, backend, request, raw, include_record=False
            )
            input_path = next((root / "attempt" / "inputs").glob("*.npy"))
            raw_path = next((root / "attempt" / "raw_tasks").glob("*.npz"))
            input_path.write_bytes(b"torn input")
            raw_path.write_bytes(b"torn raw")
            gate = _PreflightResumeGate(
                backend,
                expected_task_names=[name],
                expected_packed_hashes=[matrix_hash],
                prior_evidence_dirs=[root / "attempt"],
                submission_journal_dir=root / "journal",
            )
            gate._real_solve = lambda _: self.fail("checkpoint recovery called SDK")
            np.testing.assert_array_equal(gate.solve(request), raw)
            stats = gate.finish()
            self.assertEqual(stats["sdk_calls"], 0)
            self.assertEqual(stats["sdk_checkpoint_recoveries"], 1)
            self.assertEqual(stats["repaired_input_artifacts"], 1)
            self.assertEqual(stats["repaired_raw_artifacts"], 1)
            np.testing.assert_array_equal(
                np.load(input_path, allow_pickle=False), request.matrix
            )
            with np.load(raw_path, allow_pickle=False) as repaired:
                np.testing.assert_array_equal(repaired["raw"], raw)
                np.testing.assert_array_equal(
                    repaired["packed_matrix"], request.matrix
                )
            repeated = _PreflightResumeGate(
                backend,
                expected_task_names=[name],
                expected_packed_hashes=[matrix_hash],
                prior_evidence_dirs=[root / "attempt"],
                submission_journal_dir=root / "journal",
            )
            repeated._real_solve = lambda _: self.fail(
                "repeated adopted recovery called SDK"
            )
            np.testing.assert_array_equal(repeated.solve(request), raw)

    def test_submit_intent_without_checkpoint_fails_closed_without_retry(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            backend = KaiwuBackend(checkpoint_dir=root / "checkpoints")
            matrix = np.asarray([[0, 5], [5, 0]], dtype=np.int16)
            matrix_hash = _sha256_raw_array(matrix)
            name = _expected_task_names("formal", 0, [matrix_hash])[0]
            request = CIMRequest(
                matrix,
                name,
                sample_number=10,
                max_spins=1000,
                requested_device_profile="spqc-1000",
                task_mode="sampling",
            )
            calls = 0
            first = _PreflightResumeGate(
                backend,
                expected_task_names=[name],
                expected_packed_hashes=[matrix_hash],
                prior_evidence_dirs=[],
                submission_journal_dir=root / "journal",
            )
            def interrupted(_: CIMRequest) -> np.ndarray:
                nonlocal calls
                calls += 1
                raise ConnectionError("lost after possible remote submission")

            first._real_solve = interrupted
            with self.assertRaises(ConnectionError):
                first.solve(request)
            second = _PreflightResumeGate(
                backend,
                expected_task_names=[name],
                expected_packed_hashes=[matrix_hash],
                prior_evidence_dirs=[],
                submission_journal_dir=root / "journal",
            )
            second._real_solve = lambda _: self.fail("ambiguous task was resubmitted")
            with self.assertRaisesRegex(RuntimeError, "ambiguous prior submission"):
                second.solve(request)
            self.assertEqual(calls, 1)

    def test_formal_output_lock_rejects_second_writer(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "formal"
            first = _acquire_formal_output_lock(output)
            try:
                with self.assertRaisesRegex(RuntimeError, "another formal inference"):
                    _acquire_formal_output_lock(output)
                project = Path(__file__).resolve().parents[1]
                environment = os.environ.copy()
                environment["PYTHONPATH"] = os.pathsep.join(
                    [
                        str(project / "src"),
                        str(project.parent / "cram4x4_cim" / "src"),
                        str(project),
                    ]
                )
                second_process = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "from pathlib import Path; "
                            "from scripts.run_real_cim_inference import "
                            "_acquire_formal_output_lock; "
                            "_acquire_formal_output_lock(Path(__import__('sys').argv[1]))"
                        ),
                        str(output),
                    ],
                    capture_output=True,
                    text=True,
                    env=environment,
                    check=False,
                )
                self.assertNotEqual(second_process.returncode, 0)
                self.assertIn("another formal inference", second_process.stderr)
            finally:
                fcntl.flock(first.fileno(), fcntl.LOCK_UN)
                first.close()

    def test_process_interruption_resume_skips_committed_puzzle_and_reuses_task_cache(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, data = self._entry_fixture(root)
            dry_output = root / "dry"
            dry_argv = [
                "run_real_cim_inference.py",
                "--dry-run",
                "--checkpoint",
                str(checkpoint),
                "--data",
                str(data),
                "--output",
                str(dry_output),
                "--count",
                "2",
                "--replicas",
                "3",
                "--run-id",
                "dry_resume_fixture",
            ]
            with patch("sys.argv", dry_argv):
                self.assertEqual(main(), 0)

            formal_output = root / "formal"
            formal_argv = [
                "run_real_cim_inference.py",
                "--confirm-remote",
                "--preflight-plan",
                str(dry_output / "inference_plan.json"),
                "--checkpoint",
                str(checkpoint),
                "--data",
                str(data),
                "--output",
                str(formal_output),
                "--count",
                "2",
                "--replicas",
                "3",
                "--run-id",
                "formal_resume_fixture",
            ]
            calls: list[str] = []

            def fake_solve(backend: KaiwuBackend, request: CIMRequest) -> np.ndarray:
                calls.append(request.task_name)
                # Both fixture puzzles have 41 free cells: 41*9 + 8 = 377.
                block_width = 377
                self.assertEqual(request.matrix.shape[0] % block_width, 0)
                block = np.full(block_width, -1, dtype=np.int8)
                block[np.arange(41) * 9] = 1
                block[-8:] = 1
                row = np.concatenate(
                    [block] * (request.matrix.shape[0] // block_width)
                )
                raw = np.broadcast_to(row, (10, len(row))).copy()
                matrix_hash = _sha256_raw_array(request.matrix)
                result_hash = _sha256_raw_array(raw)
                checkpoint_root = Path(backend.checkpoint_dir)
                checkpoint_root.mkdir(parents=True, exist_ok=True)
                filename = f"{request.task_name}_fixturemd5_results.pkl"
                with (checkpoint_root / filename).open("wb") as handle:
                    pickle.dump(raw, handle)
                if "_q001_" in request.task_name and "_p0001_" in request.task_name:
                    raise ConnectionError(
                        "simulated process interruption after SDK checkpoint"
                    )
                backend.solve_records.append(
                    {
                        "source": "kaiwu.cim.CIMOptimizer.solve",
                        "task_name": request.task_name,
                        "task_mode": request.task_mode,
                        "project_no": None,
                        "requested_device_profile": request.requested_device_profile,
                        "max_spins": request.max_spins,
                        "submitted_spins": int(request.matrix.shape[0]),
                        "matrix_sha256": matrix_hash,
                        "matrix_minimum": int(request.matrix.min()),
                        "matrix_maximum": int(request.matrix.max()),
                        "returned_shape": list(raw.shape),
                        "result_sha256": result_hash,
                        "checkpoint_preexisting": False,
                        "checkpoint_result_files": [filename],
                        "checkpoint_matrix_hashes": ["fixturemd5"],
                        "platform_task_ids_from_checkpoint": ["fixturemd5"],
                        "elapsed_seconds": 0.01,
                        "capacity_over_550_verified_by_result": bool(
                            request.matrix.shape[0] > 550
                        ),
                    }
                )
                return raw

            with patch("sys.argv", formal_argv), patch.dict(
                "os.environ",
                {"LICENSE_USER_ID": "fixture", "LICENSE_SDK_CODE": "fixture"},
            ), patch.object(KaiwuBackend, "solve", fake_solve), self.assertRaises(
                ConnectionError
            ):
                main()

            dry_plan = json.loads(
                (dry_output / "inference_plan.json").read_text(encoding="utf-8")
            )
            first_index = int(dry_plan["puzzles"][0]["dataset_index"])
            result_json = formal_output / f"puzzle_{first_index:05d}_result.json"
            self.assertTrue(result_json.is_file())
            result_npz = formal_output / f"puzzle_{first_index:05d}_result.npz"
            first_evidence = formal_output / f"puzzle_{first_index:05d}"
            preserved_hashes = (
                _sha256_file(result_json),
                _sha256_file(result_npz),
                _sha256_tree(first_evidence),
            )
            calls_after_failure = list(calls)

            # A committed-artifact mutation must fail before any SDK call.
            original_json = result_json.read_bytes()
            tampered = json.loads(original_json)
            tampered["prediction_energy"] = 123.0
            result_json.write_text(json.dumps(tampered), encoding="utf-8")
            resume_argv = formal_argv + ["--resume"]
            with patch("sys.argv", resume_argv), patch.dict(
                "os.environ",
                {"LICENSE_USER_ID": "fixture", "LICENSE_SDK_CODE": "fixture"},
            ), patch.object(KaiwuBackend, "solve", fake_solve), self.assertRaises(
                SystemExit
            ):
                main()
            self.assertEqual(calls, calls_after_failure)
            result_json.write_bytes(original_json)

            with patch("sys.argv", resume_argv), patch.dict(
                "os.environ",
                {"LICENSE_USER_ID": "fixture", "LICENSE_SDK_CODE": "fixture"},
            ), patch.object(KaiwuBackend, "solve", fake_solve):
                self.assertEqual(main(), 0)

            self.assertEqual(
                preserved_hashes,
                (
                    _sha256_file(result_json),
                    _sha256_file(result_npz),
                    _sha256_tree(first_evidence),
                ),
            )
            q0_calls = [name for name in calls if "_q000_" in name]
            q1_p0_calls = [
                name for name in calls if "_q001_" in name and "_p0000_" in name
            ]
            q1_p1_calls = [
                name for name in calls if "_q001_" in name and "_p0001_" in name
            ]
            self.assertEqual(len(q0_calls), 2)
            self.assertEqual(len(q1_p0_calls), 1)
            self.assertEqual(len(q1_p1_calls), 1)

            # Simulate a crash after atomic results.json replace but before the
            # final progress transition.  Resume must validate and adopt it
            # without constructing/submitting through the backend.
            results_path = formal_output / "results.json"
            results_hash = _sha256_file(results_path)
            progress_path = formal_output / "progress.json"
            interrupted_progress = json.loads(
                progress_path.read_text(encoding="utf-8")
            )
            interrupted_progress["status"] = "running"
            for key in (
                "solved",
                "accuracy",
                "actual_remote_tasks",
                "results",
                "results_sha256",
            ):
                interrupted_progress.pop(key, None)
            _write_json(progress_path, interrupted_progress)

            def forbidden_resume(*args, **kwargs):
                self.fail("completed results takeover reached SDK")

            original_results = results_path.read_bytes()
            tampered_results = json.loads(original_results)
            tampered_results["solved"] = 999
            _write_json(results_path, tampered_results)
            with patch("sys.argv", resume_argv), patch.dict(
                "os.environ",
                {"LICENSE_USER_ID": "", "LICENSE_SDK_CODE": ""},
            ), patch.object(
                KaiwuBackend, "solve", forbidden_resume
            ), self.assertRaises(SystemExit):
                main()
            results_path.write_bytes(original_results)

            with patch("sys.argv", resume_argv), patch.dict(
                "os.environ",
                {"LICENSE_USER_ID": "", "LICENSE_SDK_CODE": ""},
            ), patch.object(KaiwuBackend, "solve", forbidden_resume):
                self.assertEqual(main(), 0)
            self.assertEqual(_sha256_file(results_path), results_hash)
            self.assertEqual(
                json.loads(progress_path.read_text(encoding="utf-8"))["status"],
                "complete",
            )

    def test_selection_excludes_training_solutions_and_is_reproducible(self) -> None:
        solutions = np.stack([_valid_board(index) for index in range(4)])
        clues = np.ones_like(solutions, dtype=bool)
        training = solutions[[1]]
        first = select_held_out_indices(
            solutions,
            clues,
            training,
            count=2,
            minimum_clues=33,
            selection_seed=17,
        )
        second = select_held_out_indices(
            solutions,
            clues,
            training,
            count=2,
            minimum_clues=33,
            selection_seed=17,
        )
        np.testing.assert_array_equal(first, second)
        self.assertNotIn(1, first.tolist())
        with self.assertRaisesRegex(ValueError, "overlaps"):
            select_held_out_indices(
                solutions,
                clues,
                training,
                count=1,
                minimum_clues=33,
                selection_seed=0,
                requested_indices=[1],
            )

    def test_training_positive_selection_requires_exact_explicit_source_rows(self) -> None:
        solutions = np.stack([_valid_board(index) for index in range(4)])
        clues = np.ones_like(solutions, dtype=bool)
        training_indices = np.asarray([3, 1], dtype=np.int64)
        training = solutions[training_indices]
        selected = select_training_positive_indices(
            solutions,
            clues,
            training,
            training_indices,
            minimum_clues=33,
            requested_indices=[1, 3],
        )
        np.testing.assert_array_equal(selected, np.asarray([1, 3]))
        with self.assertRaisesRegex(ValueError, "requires explicit"):
            select_training_positive_indices(
                solutions,
                clues,
                training,
                training_indices,
                minimum_clues=33,
                requested_indices=None,
            )
        with self.assertRaisesRegex(ValueError, "not a training positive"):
            select_training_positive_indices(
                solutions,
                clues,
                training,
                training_indices,
                minimum_clues=33,
                requested_indices=[0],
            )
        mismatched = training.copy()
        mismatched[0] = _valid_board(0)
        with self.assertRaisesRegex(ValueError, "differs from its source"):
            select_training_positive_indices(
                solutions,
                clues,
                mismatched,
                training_indices,
                minimum_clues=33,
                requested_indices=[3],
            )

    def test_training_positive_scope_is_explicit(self) -> None:
        default = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
            ]
        )
        self.assertEqual(default.evaluation_scope, "held-out")
        diagnostic = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
                "--evaluation-scope",
                "training-positive-in-sample-diagnostic",
            ]
        )
        self.assertEqual(
            diagnostic.evaluation_scope,
            "training-positive-in-sample-diagnostic",
        )

    def test_manifest_drives_multi_reference_inference_defaults(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
            ]
        )
        config = _resolve_sampler_configuration(
            args,
            {"sampler": _sampler_manifest()},
        )
        self.assertEqual(config["implementation"], "synchronized-multi-reference")
        self.assertEqual(config["onehot_penalty"], 8.0)
        self.assertEqual(config["reference_spins"], 8)
        self.assertEqual(config["synchronization_penalty"], 5.291666666666667)
        self.assertEqual(config["quantization_scale"], 48.0)
        self.assertEqual(config["max_physical_spins"], 1000)
        self.assertEqual(config["unary_scale"], 0.0)
        self.assertEqual(config["pairwise_scale"], 0.0)

    def test_manifest_drives_nondefault_int8_onehot_penalty(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
            ]
        )
        manifest = _sampler_manifest(
            onehot_penalty=10.5,
            requested_onehot_integer_level=-126,
        )
        config = _resolve_sampler_configuration(args, {"sampler": manifest})
        self.assertEqual(config["onehot_penalty"], 10.5)
        self.assertEqual(config["requested_onehot_integer_level"], -126)

        manifest_without_request = _sampler_manifest(
            onehot_penalty=10.5,
            requested_onehot_integer_level=None,
        )
        config = _resolve_sampler_configuration(
            args, {"sampler": manifest_without_request}
        )
        self.assertEqual(config["requested_onehot_integer_level"], -126)

        manifest_with_null_request = dict(manifest_without_request)
        manifest_with_null_request["requested_onehot_integer_level"] = None
        config = _resolve_sampler_configuration(
            args, {"sampler": manifest_with_null_request}
        )
        self.assertEqual(config["requested_onehot_integer_level"], -126)

        manifest_with_null_request = dict(manifest_without_request)
        manifest_with_null_request["requested_onehot_integer_level"] = None
        config = _resolve_sampler_configuration(
            args, {"sampler": manifest_with_null_request}
        )
        self.assertEqual(config["requested_onehot_integer_level"], -126)

    def test_manifest_rejects_inconsistent_or_out_of_range_onehot_level(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
            ]
        )
        mismatch = _sampler_manifest(
            onehot_penalty=10.5,
            requested_onehot_integer_level=-96,
        )
        with self.assertRaisesRegex(ValueError, "differs"):
            _resolve_sampler_configuration(args, {"sampler": mismatch})

        out_of_range = _sampler_manifest(
            onehot_penalty=11.0,
            requested_onehot_integer_level=-132,
        )
        with self.assertRaisesRegex(ValueError, r"\[-128,-1\]"):
            _resolve_sampler_configuration(args, {"sampler": out_of_range})

    def test_manifest_requires_integer_sync_edge_127(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
            ]
        )
        manifest = _sampler_manifest()
        manifest["synchronization_penalty"] = 5.0
        with self.assertRaisesRegex(ValueError, "not 127"):
            _resolve_sampler_configuration(args, {"sampler": manifest})

    def test_training_positive_diagnostic_can_relax_quantization_gates(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
                "--evaluation-scope",
                "training-positive-in-sample-diagnostic",
                "--maximum-nonzero-to-zero-rate",
                "1",
                "--minimum-learned-k-survival-rate",
                "0",
            ]
        )
        gates = _resolve_inference_quantization_gates(args, _checkpoint_config())
        self.assertEqual(gates["manifest_maximum_nonzero_to_zero_rate"], 0.75)
        self.assertEqual(gates["manifest_minimum_learned_k_survival_rate"], 0.6)
        self.assertEqual(gates["actual_maximum_nonzero_to_zero_rate"], 1.0)
        self.assertEqual(gates["actual_minimum_learned_k_survival_rate"], 0.0)
        self.assertTrue(gates["cli_override_requested"])
        self.assertTrue(gates["relaxed"])

    def test_quantization_gate_defaults_preserve_checkpoint_thresholds(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
            ]
        )
        gates = _resolve_inference_quantization_gates(args, _checkpoint_config())
        self.assertEqual(gates["actual_maximum_nonzero_to_zero_rate"], 0.75)
        self.assertEqual(gates["actual_minimum_learned_k_survival_rate"], 0.6)
        self.assertFalse(gates["cli_override_requested"])
        self.assertFalse(gates["relaxed"])

    def test_held_out_scope_rejects_quantization_gate_override(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
                "--maximum-nonzero-to-zero-rate",
                "1",
            ]
        )
        with self.assertRaisesRegex(ValueError, "only.*training-positive"):
            _resolve_inference_quantization_gates(args, _checkpoint_config())

    def test_diagnostic_gate_override_must_be_a_bounded_relaxation(self) -> None:
        base = [
            "--checkpoint",
            "model.pt",
            "--data",
            "data.npz",
            "--output",
            "out",
            "--evaluation-scope",
            "training-positive-in-sample-diagnostic",
        ]
        too_large = build_parser().parse_args(
            [*base, "--maximum-nonzero-to-zero-rate", "1.01"]
        )
        with self.assertRaisesRegex(ValueError, r"\[0,1\]"):
            _resolve_inference_quantization_gates(too_large, _checkpoint_config())

        stricter = build_parser().parse_args(
            [*base, "--minimum-learned-k-survival-rate", "0.7"]
        )
        with self.assertRaisesRegex(ValueError, "relax downward"):
            _resolve_inference_quantization_gates(stricter, _checkpoint_config())

    def test_cli_cannot_override_frozen_sampler(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint",
                "model.pt",
                "--data",
                "data.npz",
                "--output",
                "out",
                "--quantization-scale",
                "47",
            ]
        )
        with self.assertRaisesRegex(ValueError, "conflicts"):
            _resolve_sampler_configuration(args, {"sampler": _sampler_manifest()})

    def test_strictly_rejected_replica_does_not_abort_surviving_candidate(self) -> None:
        state = np.zeros((1, 81), dtype=np.int64)

        class StubSampler:
            reference_spins = 8

            def sample(self, *args, **kwargs):
                return HardwareSampleBatch(
                    states=state,
                    diagnostics={
                        "physical_spins_per_block": 737,
                        "task_records": [
                            {
                                "blocks": [
                                    {"selected_categorical_state": state[0].tolist()},
                                    {"selected_categorical_state": None},
                                ]
                            }
                        ],
                    },
                )

        result = solve_with_real_cim(
            CRAM9x9().to_categorical(),
            np.full(81, -1, dtype=np.int64),
            StubSampler(),
            replicas=2,
            seed=0,
            task_step=0,
        )
        self.assertEqual(result.diagnostics["requested_replicas"], 2)
        self.assertEqual(result.diagnostics["retained_replica_candidates"], 1)
        self.assertEqual(result.diagnostics["rejected_replica_candidates"], 1)
        self.assertFalse(result.diagnostics["all_replicas_retained"])
        self.assertEqual(result.diagnostics["reference_spins"], 8)
        self.assertEqual(len(result.diagnostics["raw_candidate_boards"]), 1)

    def test_dry_run_writes_auditable_plan_without_credentials(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "training"
            checkpoints = run / "checkpoints"
            checkpoints.mkdir(parents=True)
            model = CRAM9x9()
            checkpoint = checkpoints / "latest.pt"
            manifest_path = run / "run_manifest.json"
            training_data = root / "training-data.bin"
            training_data.write_bytes(b"immutable training fixture")
            subset_solutions = np.stack([_valid_board(0)])
            subset_indices = np.asarray([0], dtype=np.int64)
            np.savez_compressed(
                run / "positive_subset.npz",
                solutions=subset_solutions,
                indices=subset_indices,
            )
            sampler_manifest = _sampler_manifest()
            manifest = {
                "run_id": "fixture_run",
                "data_path": str(training_data),
                "data_file_sha256": _sha256_file(training_data),
                "training_rows": 1,
                "positive_solutions_sha256": _sha256_array(subset_solutions),
                "subset_indices_sha256": _sha256_array(subset_indices),
                "sampler": sampler_manifest,
                "hardware": {"remote_tasks_per_step": 24},
                "training_config": _manifest_training_config(),
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            torch.save(
                {
                    "K": model.K.detach(),
                    "B": model.B.detach(),
                    "step": 0,
                    "history": [
                        {
                            "step": 0,
                            "common_quantization_scale": 48.0,
                            "sampler": {
                                "evidence": "real-cim",
                                "hardware_generated": True,
                                "candidate_policy": "all_returned",
                                "all_returned_samples_used": True,
                                "post_cim_gibbs_sweeps": 0,
                                "post_cim_local_moves": 0,
                                "sudoku_oracle_filtering": False,
                                "tasks": 24,
                                "configured_quantization_scale": 48.0,
                            },
                        }
                    ],
                    "config": _checkpoint_config(),
                    "metadata": {
                        "run_id": "fixture_run",
                        "manifest": str(manifest_path.resolve()),
                        "sampler": sampler_manifest,
                    },
                    "remote_tasks_used": 24,
                },
                checkpoint,
            )
            data = root / "heldout.npz"
            solutions = np.stack([_valid_board(1), _valid_board(2)])
            clue_mask = np.zeros_like(solutions, dtype=bool)
            clue_mask[:, :40] = True
            np.savez_compressed(data, solutions=solutions, clue_mask=clue_mask)
            output = root / "plan"
            argv = [
                "run_real_cim_inference.py",
                "--dry-run",
                "--checkpoint",
                str(checkpoint),
                "--data",
                str(data),
                "--output",
                str(output),
                "--count",
                "1",
                "--replicas",
                "2",
            ]
            with patch("sys.argv", argv), patch(
                "scripts.run_real_cim_inference.KaiwuBackend",
                side_effect=AssertionError("dry run must not construct backend"),
            ):
                self.assertEqual(main(), 0)
            plan = json.loads(
                (output / "inference_plan.json").read_text(encoding="utf-8")
            )
            formal_output = root / "formal"
            formal_argv = [
                "run_real_cim_inference.py",
                "--confirm-remote",
                "--preflight-plan",
                str(output / "inference_plan.json"),
                "--checkpoint",
                str(checkpoint),
                "--data",
                str(data),
                "--output",
                str(formal_output),
                "--count",
                "1",
                "--replicas",
                "2",
            ]
            # The exact reviewed plan is successfully recompiled, but missing
            # credentials stop the run before backend construction.
            with patch("sys.argv", formal_argv), patch.dict(
                "os.environ",
                {"LICENSE_USER_ID": "", "LICENSE_SDK_CODE": ""},
            ), patch(
                "scripts.run_real_cim_inference.KaiwuBackend",
                side_effect=AssertionError("credentials must precede backend"),
            ), self.assertRaises(SystemExit):
                main()
            tampered = json.loads(json.dumps(plan))
            tampered["preflight_contract"]["puzzles"][0]["preflight"][
                "integer_matrix_sha256"
            ][0] = "0" * 64
            tampered_path = root / "tampered-plan.json"
            tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
            tampered_argv = formal_argv.copy()
            tampered_argv[tampered_argv.index(str(output / "inference_plan.json"))] = str(
                tampered_path
            )
            with patch("sys.argv", tampered_argv), patch.dict(
                "os.environ",
                {"LICENSE_USER_ID": "present", "LICENSE_SDK_CODE": "present"},
            ), patch(
                "scripts.run_real_cim_inference.KaiwuBackend",
                side_effect=AssertionError("tampered preflight reached backend"),
            ), self.assertRaises(SystemExit):
                main()

        self.assertEqual(plan["status"], "dry-run")
        self.assertFalse(plan["remote_submitted"])
        self.assertEqual(plan["checkpoint_step"], 0)
        self.assertEqual(plan["sampler"]["reference_spins"], 8)
        self.assertEqual(plan["sampler"]["quantization_scale"], 48.0)
        quantization_gates = plan["evaluation_semantics"][
            "inference_quantization_gates"
        ]
        self.assertEqual(
            quantization_gates["manifest_maximum_nonzero_to_zero_rate"], 0.75
        )
        self.assertEqual(
            quantization_gates["actual_minimum_learned_k_survival_rate"], 0.6
        )
        self.assertFalse(quantization_gates["relaxed"])
        self.assertEqual(
            plan["preflight_contract"]["evaluation_semantics"][
                "inference_quantization_gates"
            ],
            quantization_gates,
        )
        self.assertEqual(plan["puzzles"][0]["physical_spins_per_replica"], 377)
        self.assertEqual(plan["puzzles"][0]["replicas_per_task"], 2)
        self.assertEqual(plan["total_planned_remote_tasks"], 1)
        self.assertEqual(
            plan["puzzles"][0]["preflight"]["expected_onehot_integer_edge"],
            -96,
        )
        self.assertEqual(
            plan["puzzles"][0]["preflight"][
                "expected_reference_sync_integer_edge"
            ],
            127,
        )
        self.assertEqual(
            plan["puzzles"][0]["preflight"]["exact_zero_to_nonzero"], 0
        )
        self.assertTrue(plan["puzzles"][0]["preflight"]["passed"])
        self.assertEqual(len(plan["preflight_contract_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
