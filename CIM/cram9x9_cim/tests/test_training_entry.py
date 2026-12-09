from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

import json
import numpy as np
import torch

from cram4x4_cim.kaiwu_backend import FakeCIMBackend

from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler
from cram9x9_cim.sampling import RealCIMFactorSampler
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.sampling import HardwareSampleBatch
from cram9x9_cim.sudoku import peer_mask
from cram9x9_cim.training import (
    TrainingConfig,
    _sha256_model_parameters,
    _validate_training_evidence,
    equal_perturbation_sample_weights,
    proximal_nonpeer_l1_,
    sufficient_statistics_chunked,
    train_from_zero,
)
from scripts.run_real_cim_training import (
    _apply_warm_start_initial_nonpeer_threshold,
    _build_sampler,
    _build_training_config,
    _load_finalized_warm_start,
    _run_preflight,
    _sampler_configuration,
    _sha256_file,
    _validate_resume_sampler_configuration,
    build_parser,
    main,
)


def _write_finalized_parent(
    directory: Path,
    *,
    dtype: torch.dtype = torch.float64,
    parameter_hash_override: str | None = None,
) -> tuple[Path, CRAM9x9]:
    """Create a minimal internally bound finalized parent for unit tests."""

    directory.mkdir(parents=True)
    parent = CRAM9x9(dtype=dtype)
    with torch.no_grad():
        parent.K.copy_(
            torch.linspace(-0.4, 0.4, parent.K.numel(), dtype=dtype).reshape_as(
                parent.K
            )
        )
        parent.B.copy_(
            torch.linspace(-0.2, 0.2, parent.B.numel(), dtype=dtype).reshape_as(
                parent.B
            )
        )
    manifest = {"run_id": "parent-run", "model": {"initialization": "zero"}}
    manifest_path = directory / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    parameter_hash = parameter_hash_override or _sha256_model_parameters(parent)
    source_hashes = {
        "run_manifest.json": _sha256_file(manifest_path),
        "accepted_model_parameter_sha256": parameter_hash,
    }
    embedded = {
        "status": "quality_gated_early_stop",
        "planned_steps": 30,
        "accepted_steps": 14,
        "last_accepted_step": 13,
        "rejected_step": 14,
        "source_evidence_sha256": source_hashes,
    }
    checkpoint = directory / "model.pt"
    torch.save(
        {
            "K": parent.K.detach().cpu(),
            "B": parent.B.detach().cpu(),
            "optimizer": {"state": {"must_not_be_loaded": torch.tensor(1)}},
            "step": 13,
            "status": "quality_gated_early_stop",
            "finalization": embedded,
        },
        checkpoint,
    )
    finalization = {
        "schema_version": 1,
        "run_id": "parent-run",
        **embedded,
        "evidence_statement_sha256": "evidence-statement",
        "parameters_updated_on_rejected_step": False,
        "optimizer_updated_on_rejected_step": False,
        "quality_retry_allowed": False,
        "artifacts": {
            "model.pt": {
                "sha256": _sha256_file(checkpoint),
                "role": "last accepted parameter state",
            }
        },
    }
    finalization_path = directory / "finalization.json"
    finalization_path.write_text(
        json.dumps(finalization, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "finalization.sha256").write_text(
        f"{_sha256_file(finalization_path)}  finalization.json\n",
        encoding="utf-8",
    )
    return checkpoint, parent


def _evidence(*, multi_reference: bool, alignment: float = 1.0) -> dict:
    block = {
        "block_index": 0,
        "perturbation_id": 0,
        "repeat_id": 0,
        "integer_matrix_sha256": "fixed-matrix-hash",
        "hardware_repeats_planned": 1,
        "hardware_repeats_completed": 1,
        "repeat_matrix_hash_consistent": True,
        "returned_rows": 10,
        "onehot_valid_rows": 10,
        "onehot_invalid_rows": 0,
        "retained_states": 10,
        "onehot_valid_rate": 1.0,
        "logical_pair_perturbation_survival_rate": 1.0,
        "reference_field_perturbation_survival_rate": 1.0,
        "common_step_scale": 16.0,
        "exact_zero_to_nonzero": 0,
        "integer_minimum": -128,
        "integer_maximum": 127,
        "nonzero_to_zero_rate": 0.0,
        "maximum_absolute_reconstruction_error": 0.0,
        "root_mean_square_reconstruction_error": 0.0,
        "learned_k_cross_variable_logical_edges_float_nonzero": 1,
        "learned_k_cross_variable_logical_edges_integer_nonzero": 1,
        "learned_k_cross_variable_logical_edges_nonzero_to_zero": 0,
        "learned_k_cross_variable_logical_edge_survival_rate": 1.0,
        "cross_variable_logical_edge_survival_rate": 1.0,
        "cross_variable_logical_edges_float_nonzero": 1,
        "cross_variable_logical_edges_integer_nonzero": 1,
        "cross_variable_logical_edges_nonzero_to_zero": 0,
        "same_variable_onehot_edge_survival_rate": 1.0,
    }
    payload = {
        "sampler": "real-kaiwu-factor-perturbed-zero-preserving-int8",
        "evidence": "real-cim",
        "hardware_generated": True,
        "candidate_policy": "all_returned",
        "all_returned_samples_used": True,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "sudoku_oracle_filtering": False,
        "perturbations": 1,
        "hardware_repeats_per_perturbation": 1,
        "pre_registered_randomized_complete_block_schedule": [
            {"repeat_id": 0, "perturbation_order": [0]}
        ],
        "onehot_valid_rate": 1.0,
        "candidate_rows": 10,
        "onehot_valid_rows": 10,
        "onehot_invalid_rows": 0,
        "retained_states": 10,
        "perturbation_clusters": [block],
        "task_records": [
            {
                "task_name": "mock-task-0",
                "packed_matrix_sha256": "mock-packed-hash-0",
                "blocks": [block],
            }
        ],
    }
    if multi_reference:
        block["reference_alignment_rate"] = alignment
        block["reference_sync_coupling_survival_rate"] = 1.0
        block["same_variable_onehot_float_delta_nonzero"] = 0
        block["same_variable_onehot_integer_delta_nonzero"] = 0
        block["reference_sync_float_delta_nonzero"] = 0
        block["reference_sync_integer_delta_nonzero"] = 0
        payload.update(
            {
                "sampler": (
                    "real-kaiwu-multi-reference-factor-perturbed-"
                    "zero-preserving-int8"
                ),
                "reference_spins_per_block": 8,
                "reference_alignment_rate": alignment,
                "reference_aligned_rows": 10,
                "reference_misaligned_rows": 0,
                "pre_registered_planned_tasks": [
                    {
                        "task_name": "mock-task-0",
                        "packed_matrix_sha256": "mock-packed-hash-0",
                    }
                ],
            }
        )
    return payload


class TrainingEntryTests(unittest.TestCase):
    def _args(self, directory: str, *extra: str):
        return build_parser().parse_args(
            [
                "--data",
                str(Path(directory) / "data.npz"),
                "--output",
                directory,
                *extra,
            ]
        )

    def test_digit_permutation_augmentation_cli_defaults_on_and_can_be_disabled(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            default_args = self._args(directory)
            self.assertTrue(default_args.digit_permutation_augmentation)
            self.assertTrue(
                _build_training_config(default_args).digit_permutation_augmentation
            )

            exact_overfit_args = self._args(
                directory, "--no-digit-permutation-augmentation"
            )
            self.assertFalse(exact_overfit_args.digit_permutation_augmentation)
            self.assertFalse(
                _build_training_config(
                    exact_overfit_args
                ).digit_permutation_augmentation
            )

    def test_candidate_policy_cli_defaults_to_all_rows_and_binds_map_mode(self) -> None:
        with TemporaryDirectory() as directory:
            default_args = self._args(directory)
            self.assertEqual(default_args.candidate_policy, "all_returned")
            self.assertEqual(
                _build_training_config(default_args).candidate_policy,
                "all_returned",
            )
            map_args = self._args(directory, "--candidate-policy", "blockwise_map")
            self.assertEqual(
                _build_training_config(map_args).candidate_policy,
                "blockwise_map",
            )
            self.assertEqual(
                _sampler_configuration(map_args)["candidate_policy"],
                "blockwise_map",
            )

    def test_nonpeer_l1_proximal_map_only_changes_nonpeer_k(self) -> None:
        model = CRAM9x9()
        pairs = model.pairs.T.detach().cpu().numpy()
        is_peer = peer_mask()[pairs[:, 0], pairs[:, 1]]
        peer = torch.as_tensor(is_peer, dtype=torch.bool)
        nonpeer = ~peer
        with torch.no_grad():
            model.K[peer] = 0.75
            model.K[nonpeer] = 0.20
            # Exercise positive, negative, below-threshold, and exact-threshold
            # values in one nonpeer table.  Threshold is 0.5 * 0.2 = 0.1.
            model.K[nonpeer.nonzero()[0, 0], 0, :6] = torch.tensor(
                [0.05, 0.10, 0.20, -0.05, -0.10, -0.20],
                dtype=model.K.dtype,
            )
            model.B.fill_(0.33)
        peer_before = model.K[peer].clone()
        b_before = model.B.clone()
        diagnostics = proximal_nonpeer_l1_(
            model, strength=0.5, step_size=0.2
        )
        expected = torch.tensor(
            [0.0, 0.0, 0.10, 0.0, 0.0, -0.10], dtype=model.K.dtype
        )
        torch.testing.assert_close(
            model.K[nonpeer.nonzero()[0, 0], 0, :6], expected
        )
        torch.testing.assert_close(model.K[peer], peer_before, rtol=0, atol=0)
        torch.testing.assert_close(model.B, b_before, rtol=0, atol=0)
        self.assertEqual(diagnostics["penalized_pair_tables"], 2430)
        self.assertEqual(diagnostics["penalized_parameters"], 196_830)
        self.assertAlmostEqual(diagnostics["soft_threshold"], 0.1)
        self.assertLess(
            diagnostics["l1_norm_after"], diagnostics["l1_norm_before"]
        )
        self.assertLess(
            diagnostics["nonzero_after"], diagnostics["nonzero_before"]
        )

        unchanged = model.K.clone()
        zero_diagnostics = proximal_nonpeer_l1_(
            model, strength=0.0, step_size=0.2
        )
        torch.testing.assert_close(model.K, unchanged, rtol=0, atol=0)
        self.assertEqual(zero_diagnostics["soft_threshold"], 0.0)

    def test_nonpeer_l1_rejects_invalid_hyperparameters(self) -> None:
        model = CRAM9x9()
        for strength in (-1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "strength"):
                proximal_nonpeer_l1_(model, strength=strength, step_size=0.1)
        for step_size in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "step size"):
                proximal_nonpeer_l1_(
                    model, strength=0.1, step_size=step_size
                )
        with self.assertRaisesRegex(ValueError, "mode"):
            proximal_nonpeer_l1_(
                model, strength=0.1, step_size=0.1, mode="not-a-mode"
            )

    def test_nonpeer_table_group_prox_zeros_whole_tables(self) -> None:
        model = CRAM9x9()
        pairs = model.pairs.T.detach().cpu().numpy()
        is_peer = peer_mask()[pairs[:, 0], pairs[:, 1]]
        peer = torch.as_tensor(is_peer, dtype=torch.bool)
        nonpeer_ids = torch.as_tensor(np.flatnonzero(~is_peer)[:2])
        with torch.no_grad():
            model.K[peer] = 0.7
            model.K[nonpeer_ids[0]] = 0.05  # Frobenius norm 0.45 < 1
            model.K[nonpeer_ids[1]] = 2.0   # Frobenius norm 18 > 1
            model.B.fill_(-0.4)
        peer_before = model.K[peer].clone()
        b_before = model.B.clone()
        diagnostics = proximal_nonpeer_l1_(
            model,
            strength=1.0,
            step_size=1.0,
            mode="table-group",
        )
        self.assertEqual(int(torch.count_nonzero(model.K[nonpeer_ids[0]])), 0)
        expected_second = torch.full_like(
            model.K[nonpeer_ids[1]], 2.0 * (1.0 - 1.0 / 18.0)
        )
        torch.testing.assert_close(model.K[nonpeer_ids[1]], expected_second)
        torch.testing.assert_close(model.K[peer], peer_before, rtol=0, atol=0)
        torch.testing.assert_close(model.B, b_before, rtol=0, atol=0)
        self.assertEqual(diagnostics["mode"], "table-group")
        self.assertGreaterEqual(diagnostics["newly_zeroed_tables"], 1)

    def test_finalized_warm_start_loads_only_k_b_and_binds_hashes(self) -> None:
        with TemporaryDirectory() as directory:
            parent_path = Path(directory) / "parent"
            checkpoint, parent = _write_finalized_parent(parent_path)
            before_hashes = {
                path.name: _sha256_file(path)
                for path in parent_path.iterdir()
                if path.is_file()
            }
            child = CRAM9x9()
            provenance = _load_finalized_warm_start(child, checkpoint)
            torch.testing.assert_close(child.K, parent.K, rtol=0, atol=0)
            torch.testing.assert_close(child.B, parent.B, rtol=0, atol=0)
            self.assertEqual(provenance["loaded_tensors"], ["K", "B"])
            self.assertTrue(provenance["optimizer_reset"])
            self.assertFalse(provenance["optimizer_state_loaded"])
            self.assertEqual(provenance["step_reset_to"], -1)
            self.assertEqual(provenance["remote_tasks_reset_to"], 0)
            self.assertEqual(
                provenance["parent_model_parameter_sha256"],
                _sha256_model_parameters(parent),
            )
            self.assertEqual(
                provenance["parent_checkpoint_sha256"],
                _sha256_file(checkpoint),
            )
            after_hashes = {
                path.name: _sha256_file(path)
                for path in parent_path.iterdir()
                if path.is_file()
            }
            self.assertEqual(after_hashes, before_hashes)

    def test_initial_nonpeer_threshold_is_one_time_and_fully_provenanced(self) -> None:
        with TemporaryDirectory() as directory:
            checkpoint, parent = _write_finalized_parent(Path(directory) / "parent")
            child = CRAM9x9()
            provenance = _load_finalized_warm_start(child, checkpoint)
            pairs = child.pairs.T.detach().cpu().numpy()
            peer = torch.as_tensor(
                peer_mask()[pairs[:, 0], pairs[:, 1]], dtype=torch.bool
            )
            parent_peer = child.K[peer].clone()
            parent_b = child.B.clone()
            transformed = _apply_warm_start_initial_nonpeer_threshold(
                child, provenance, 0.5, mode="table-group"
            )
            torch.testing.assert_close(child.K[peer], parent_peer, rtol=0, atol=0)
            torch.testing.assert_close(child.B, parent_b, rtol=0, atol=0)
            self.assertEqual(
                transformed["parent_model_parameter_sha256"],
                _sha256_model_parameters(parent),
            )
            self.assertEqual(
                transformed["child_initial_model_parameter_sha256"],
                _sha256_model_parameters(child),
            )
            self.assertNotEqual(
                transformed["parent_model_parameter_sha256"],
                transformed["child_initial_model_parameter_sha256"],
            )
            self.assertEqual(
                transformed["initial_nonpeer_soft_threshold"], 0.5
            )
            self.assertEqual(
                transformed["initial_nonpeer_proximal_mode"], "table-group"
            )
            diagnostics = transformed["initial_nonpeer_transform_diagnostics"]
            self.assertEqual(diagnostics["penalized_pair_tables"], 2430)
            self.assertLess(
                diagnostics["l1_norm_after"], diagnostics["l1_norm_before"]
            )
            self.assertGreater(diagnostics["newly_zeroed"], 0)

            # Reapplication is rejected because the model no longer equals the
            # raw parent parameter digest.
            with self.assertRaisesRegex(ValueError, "no longer equals"):
                _apply_warm_start_initial_nonpeer_threshold(
                    child, transformed, 0.5, mode="table-group"
                )

    def test_warm_start_fails_closed_on_tampered_parent_chain(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, _ = _write_finalized_parent(root / "model-tamper")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["K"] = payload["K"].clone()
            payload["K"][0, 0, 0] += 1.0
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(RuntimeError, "model.pt hash"):
                _load_finalized_warm_start(CRAM9x9(), checkpoint)

            checkpoint, _ = _write_finalized_parent(root / "sidecar-tamper")
            (checkpoint.parent / "finalization.sha256").write_text(
                "0" * 64 + "  finalization.json\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "finalization.sha256"):
                _load_finalized_warm_start(CRAM9x9(), checkpoint)

            checkpoint, _ = _write_finalized_parent(
                root / "parameter-tamper", parameter_hash_override="f" * 64
            )
            with self.assertRaisesRegex(RuntimeError, "parameter hash"):
                _load_finalized_warm_start(CRAM9x9(), checkpoint)

            checkpoint, _ = _write_finalized_parent(
                root / "dtype-tamper", dtype=torch.float32
            )
            with self.assertRaisesRegex(RuntimeError, "wrong dtype"):
                _load_finalized_warm_start(CRAM9x9(), checkpoint)

    def test_warm_start_and_resume_are_cli_mutually_exclusive(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit):
                self._args(
                    directory,
                    "--resume",
                    "--warm-start-checkpoint",
                    str(Path(directory) / "parent" / "model.pt"),
                )

    def test_initial_threshold_requires_new_warm_start_before_any_io(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            argv = [
                "run_real_cim_training.py",
                "--preflight-only",
                "--data",
                str(root / "missing-data.npz"),
                "--output",
                str(root / "child"),
                "--warm-start-nonpeer-threshold",
                "0.1",
            ]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(SystemExit, "requires --warm-start"):
                    main()
            self.assertFalse((root / "child").exists())

    def test_finalized_parent_run_cannot_be_resumed_or_modified(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, parent_model = _write_finalized_parent(root / "parent")
            parent_hashes = {
                path.name: _sha256_file(path)
                for path in checkpoint.parent.iterdir()
                if path.is_file()
            }
            argv = [
                "run_real_cim_training.py",
                "--preflight-only",
                "--resume",
                "--data",
                str(root / "missing-data.npz"),
                "--output",
                str(checkpoint.parent),
            ]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(SystemExit, "immutable"):
                    main()
            self.assertEqual(
                {
                    path.name: _sha256_file(path)
                    for path in checkpoint.parent.iterdir()
                    if path.is_file()
                },
                parent_hashes,
            )

    def test_formal_warm_child_manifest_and_call_bind_full_lineage(self) -> None:
        valid = np.asarray(
            [(row * 3 + row // 3 + col) % 9 for row in range(9) for col in range(9)],
            dtype=np.int64,
        )

        class DummyBackend:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, parent_model = _write_finalized_parent(root / "parent")
            data = root / "data.npz"
            np.savez_compressed(
                data,
                solutions=valid[None, :],
                clue_mask=np.ones((1, 81), dtype=bool),
            )
            child = root / "child"
            argv = [
                "run_real_cim_training.py",
                "--confirm-remote",
                "--data",
                str(data),
                "--output",
                str(child),
                "--run-id",
                "warm_manifest_test",
                "--n-train",
                "1",
                "--steps",
                "2",
                "--sample-number",
                "10",
                "--learning-rate",
                "0.02",
                "--nonpeer-l1",
                "2.0",
                "--nonpeer-l1-mode",
                "elementwise",
                "--no-digit-permutation-augmentation",
                "--warm-start-checkpoint",
                str(checkpoint),
                "--warm-start-nonpeer-threshold",
                "1.5",
                "--warm-start-nonpeer-prox-type",
                "elementwise",
            ]
            captured: dict[str, object] = {}

            def fake_train(*args, **kwargs):
                captured["model"] = args[0]
                captured["config"] = args[4]
                captured.update(kwargs)
                return []

            sampler = SimpleNamespace(remote_tasks_used=0)
            with (
                patch.object(sys, "argv", argv),
                patch.dict(
                    "os.environ",
                    {"LICENSE_USER_ID": "test", "LICENSE_SDK_CODE": "test"},
                    clear=False,
                ),
                patch(
                    "scripts.run_real_cim_training.KaiwuBackend", DummyBackend
                ),
                patch(
                    "scripts.run_real_cim_training._build_sampler",
                    return_value=sampler,
                ),
                patch(
                    "scripts.run_real_cim_training.train_from_zero",
                    side_effect=fake_train,
                ),
                patch(
                    "scripts.run_real_cim_training.metadata.version",
                    return_value="test-version",
                ),
                patch("builtins.print"),
            ):
                self.assertEqual(main(), 0)
            manifest = json.loads((child / "run_manifest.json").read_text())
            initialization = manifest["initialization"]
            self.assertEqual(
                initialization["parent_checkpoint_sha256"],
                _sha256_file(checkpoint),
            )
            self.assertEqual(
                initialization["parent_model_parameter_sha256"],
                _sha256_model_parameters(parent_model),
            )
            self.assertTrue(initialization["optimizer_reset"])
            self.assertFalse(initialization["optimizer_state_loaded"])
            self.assertEqual(initialization["initial_nonpeer_soft_threshold"], 1.5)
            self.assertNotEqual(
                initialization["parent_model_parameter_sha256"],
                initialization["child_initial_model_parameter_sha256"],
            )
            self.assertEqual(manifest["regularization"]["nonpeer_l1"], 2.0)
            self.assertEqual(
                manifest["regularization"]
                ["nonpeer_l1_soft_threshold_per_accepted_update"],
                0.04,
            )
            self.assertEqual(
                manifest["regularization"]["nonpeer_l1_mode"], "elementwise"
            )
            self.assertFalse(
                manifest["training_config"]["digit_permutation_augmentation"]
            )
            self.assertFalse(
                captured["config"].digit_permutation_augmentation
            )
            self.assertEqual(
                captured["warm_start_provenance"], manifest["initialization"]
            )
            self.assertFalse(captured["resume"])
            self.assertTrue((child / "positive_subset.npz").is_file())

    def test_nonzero_new_run_requires_matching_warm_start_provenance(self) -> None:
        positive = np.asarray(
            [[(row * 3 + row // 3 + col) % 9 for row in range(9) for col in range(9)]],
            dtype=np.int64,
        )
        model = CRAM9x9()
        with torch.no_grad():
            model.K[0, 0, 0] = 0.25
        sampler = SimpleNamespace(backend=FakeCIMBackend(lambda request: None))
        config = TrainingConfig(steps=1, perturbations_per_step=1)
        with patch("cram9x9_cim.training.KaiwuBackend", FakeCIMBackend):
            with TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "verified warm-start"):
                    train_from_zero(model, positive, sampler, directory, config)
            with TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "parameter hash"):
                    train_from_zero(
                        model,
                        positive,
                        sampler,
                        directory,
                        config,
                        warm_start_provenance={
                            "optimizer_reset": True,
                            "optimizer_state_loaded": False,
                            "loaded_tensors": ["K", "B"],
                            "parent_model_parameter_sha256": "parent",
                            "child_initial_model_parameter_sha256": "bad",
                        },
                    )

    def test_warm_child_initial_checkpoint_resets_optimizer_and_rejected_step_noops(self) -> None:
        positive = np.asarray(
            [[(row * 3 + row // 3 + col) % 9 for row in range(9) for col in range(9)]],
            dtype=np.int64,
        )
        evidence = _evidence(multi_reference=False)
        evidence.update(
            {
                "onehot_valid_rate": 0.0,
                "onehot_valid_rows": 0,
                "onehot_invalid_rows": 10,
                "retained_states": 0,
            }
        )
        block = evidence["task_records"][0]["blocks"][0]
        block.update(
            {
                "onehot_valid_rate": 0.0,
                "onehot_valid_rows": 0,
                "onehot_invalid_rows": 10,
                "retained_states": 0,
            }
        )

        class RejectingSampler:
            def __init__(self) -> None:
                self.backend = FakeCIMBackend(lambda request: None)
                self.remote_tasks_used = 0

            def sample(self, *args, **kwargs):
                self.remote_tasks_used = 1
                return HardwareSampleBatch(
                    states=np.empty((0, 81), dtype=np.int64),
                    diagnostics=evidence,
                )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent_dir = root / "parent"
            checkpoint, _ = _write_finalized_parent(parent_dir)
            parent_hashes = {
                path.name: _sha256_file(path)
                for path in parent_dir.iterdir()
                if path.is_file()
            }
            model = CRAM9x9()
            provenance = _load_finalized_warm_start(model, checkpoint)
            provenance = _apply_warm_start_initial_nonpeer_threshold(
                model, provenance, 0.01
            )
            child_initial_k = model.K.detach().clone()
            child_initial_b = model.B.detach().clone()
            child_dir = root / "child"
            config = TrainingConfig(
                steps=1,
                perturbations_per_step=1,
                learning_rate=0.02,
                nonpeer_l1=0.3,
                minimum_onehot_valid_rate=0.1,
                minimum_negative_samples=1,
            )
            with patch("cram9x9_cim.training.KaiwuBackend", FakeCIMBackend):
                with self.assertRaisesRegex(RuntimeError, "one-hot valid rate"):
                    train_from_zero(
                        model,
                        positive,
                        RejectingSampler(),
                        child_dir,
                        config,
                        warm_start_provenance=provenance,
                    )
            initial = torch.load(
                child_dir / "checkpoints" / "initial.pt",
                map_location="cpu",
                weights_only=True,
            )
            torch.testing.assert_close(initial["K"], child_initial_k, rtol=0, atol=0)
            torch.testing.assert_close(initial["B"], child_initial_b, rtol=0, atol=0)
            self.assertEqual(initial["optimizer"]["state"], {})
            self.assertEqual(initial["step"], -1)
            self.assertEqual(initial["history"], [])
            self.assertEqual(initial["remote_tasks_used"], 0)
            self.assertEqual(initial["initialization"]["optimizer_reset"], True)
            # The quality gate fires before Adam and before either proximal map.
            torch.testing.assert_close(model.K, child_initial_k, rtol=0, atol=0)
            torch.testing.assert_close(model.B, child_initial_b, rtol=0, atol=0)
            self.assertEqual(
                {
                    path.name: _sha256_file(path)
                    for path in parent_dir.iterdir()
                    if path.is_file()
                },
                parent_hashes,
            )

    def test_accepted_update_applies_configured_nonpeer_prox_and_records_metrics(self) -> None:
        positive = np.asarray(
            [[(row * 3 + row // 3 + col) % 9 for row in range(9) for col in range(9)]],
            dtype=np.int64,
        )
        evidence = _evidence(multi_reference=False)
        evidence["tasks"] = 1
        evidence.update(
            {
                "candidate_rows": 1,
                "onehot_valid_rows": 1,
                "onehot_invalid_rows": 0,
                "retained_states": 1,
            }
        )
        evidence["task_records"][0]["blocks"][0].update(
            {
                "returned_rows": 1,
                "onehot_valid_rows": 1,
                "onehot_invalid_rows": 0,
                "retained_states": 1,
            }
        )
        evidence["perturbation_clusters"][0].update(
            {
                "returned_rows": 1,
                "onehot_valid_rows": 1,
                "onehot_invalid_rows": 0,
                "retained_states": 1,
            }
        )
        negatives = positive.copy()

        class AcceptedSampler:
            def __init__(self) -> None:
                self.backend = FakeCIMBackend(lambda request: None)
                self.remote_tasks_used = 0

            def sample(self, *args, **kwargs):
                self.remote_tasks_used = 1
                return HardwareSampleBatch(
                    states=negatives,
                    diagnostics=evidence,
                    source_perturbation_ids=np.zeros(1, dtype=np.int64),
                )

        model = CRAM9x9()
        pairs = model.pairs.T.detach().cpu().numpy()
        peers = torch.as_tensor(
            peer_mask()[pairs[:, 0], pairs[:, 1]], dtype=torch.bool
        )
        with torch.no_grad():
            model.K[peers] = 0.30
            model.K[~peers] = 0.20
            model.B.fill_(0.10)
        provenance = {
            "optimizer_reset": True,
            "optimizer_state_loaded": False,
            "loaded_tensors": ["K", "B"],
            "parent_model_parameter_sha256": "synthetic-parent",
            "child_initial_model_parameter_sha256": _sha256_model_parameters(model),
        }
        config = TrainingConfig(
            steps=1,
            perturbations_per_step=1,
            digit_permutation_augmentation=False,
            learning_rate=0.10,
            l2=0.0,
            nonpeer_l1=0.50,
            nonpeer_l1_mode="elementwise",
            minimum_negative_samples=1,
        )
        with TemporaryDirectory() as directory:
            with patch("cram9x9_cim.training.KaiwuBackend", FakeCIMBackend):
                history = train_from_zero(
                    model,
                    positive,
                    AcceptedSampler(),
                    directory,
                    config,
                    warm_start_provenance=provenance,
                )
            self.assertEqual(len(history), 1)
            torch.testing.assert_close(
                model.K[peers],
                torch.full_like(model.K[peers], 0.30),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                model.K[~peers],
                torch.full_like(model.K[~peers], 0.15),
                rtol=0,
                atol=1e-15,
            )
            torch.testing.assert_close(
                model.B, torch.full_like(model.B, 0.10), rtol=0, atol=0
            )
            proximal = history[0]["nonpeer_l1_proximal_after_optimizer"]
            self.assertEqual(proximal["mode"], "elementwise")
            self.assertAlmostEqual(proximal["soft_threshold"], 0.05)
            final = torch.load(
                Path(directory) / "model.pt", map_location="cpu", weights_only=True
            )
            torch.testing.assert_close(final["K"], model.K, rtol=0, atol=0)
            self.assertEqual(final["config"]["nonpeer_l1"], 0.5)
            self.assertEqual(final["config"]["nonpeer_l1_mode"], "elementwise")
            self.assertFalse(final["config"]["digit_permutation_augmentation"])

    def test_reference_alignment_gate_applies_only_to_multi_reference(self) -> None:
        config = TrainingConfig(
            perturbations_per_step=1, minimum_reference_alignment_rate=0.90
        )
        blocks, alignment = _validate_training_evidence(
            _evidence(multi_reference=False), config
        )
        self.assertEqual(len(blocks), 1)
        self.assertIsNone(alignment)

        with self.assertRaisesRegex(RuntimeError, "reference alignment"):
            _validate_training_evidence(
                _evidence(multi_reference=True, alignment=0.899), config
            )
        _, alignment = _validate_training_evidence(
            _evidence(multi_reference=True, alignment=0.90), config
        )
        self.assertEqual(alignment, 0.90)

    def test_block_reference_alignment_gate_is_multi_reference_only(self) -> None:
        config = TrainingConfig(
            perturbations_per_step=1,
            minimum_reference_alignment_rate=0.0,
            minimum_block_reference_alignment_rate=0.50,
        )
        # Single-reference evidence has no block reference-alignment field.
        _validate_training_evidence(_evidence(multi_reference=False), config)

        evidence = _evidence(multi_reference=True, alignment=0.90)
        evidence["task_records"][0]["blocks"][0][
            "reference_alignment_rate"
        ] = 0.49
        with self.assertRaisesRegex(RuntimeError, "perturbation cluster"):
            _validate_training_evidence(evidence, config)

        evidence["task_records"][0]["blocks"][0][
            "reference_alignment_rate"
        ] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "finite probability"):
            _validate_training_evidence(evidence, config)

    def test_entry_selects_sampler_from_reference_spin_count(self) -> None:
        backend = FakeCIMBackend(lambda request: None)
        with TemporaryDirectory() as directory:
            single_args = self._args(directory, "--reference-spins", "1")
            single = _build_sampler(single_args, backend, "single")
            self.assertIs(type(single), RealCIMFactorSampler)

            multi_args = self._args(
                directory,
                "--reference-spins",
                "8",
                "--synchronization-penalty",
                "2.5",
                "--hardware-repeats-per-perturbation",
                "3",
            )
            multi = _build_sampler(multi_args, backend, "multi")
            self.assertIs(type(multi), MultiReferenceCIMFactorSampler)
            self.assertEqual(multi.reference_spins, 8)
            self.assertEqual(multi.synchronization_penalty, 2.5)
            self.assertEqual(multi.hardware_repeats_per_perturbation, 3)
            self.assertEqual(
                _build_training_config(multi_args).hardware_repeats_per_perturbation,
                3,
            )

    def test_resume_rejects_changed_sampler_parameters(self) -> None:
        with TemporaryDirectory() as directory:
            original = self._args(
                directory,
                "--reference-spins",
                "8",
                "--sample-number",
                "1000",
            )
            manifest = {"sampler": _sampler_configuration(original)}
            _validate_resume_sampler_configuration(manifest, original)

            changed = self._args(
                directory,
                "--reference-spins",
                "8",
                "--sample-number",
                "2000",
            )
            with self.assertRaisesRegex(RuntimeError, "sample_number"):
                _validate_resume_sampler_configuration(manifest, changed)

            changed_reference = self._args(
                directory,
                "--reference-spins",
                "4",
                "--sample-number",
                "1000",
            )
            with self.assertRaisesRegex(RuntimeError, "reference_spins"):
                _validate_resume_sampler_configuration(
                    manifest, changed_reference
                )

            repeated = self._args(
                directory,
                "--reference-spins",
                "8",
                "--hardware-repeats-per-perturbation",
                "3",
            )
            repeated_manifest = {"sampler": _sampler_configuration(repeated)}
            _validate_resume_sampler_configuration(repeated_manifest, repeated)
            changed_repeats = self._args(
                directory,
                "--reference-spins",
                "8",
                "--hardware-repeats-per-perturbation",
                "2",
            )
            with self.assertRaisesRegex(
                RuntimeError, "hardware_repeats_per_perturbation"
            ):
                _validate_resume_sampler_configuration(
                    repeated_manifest, changed_repeats
                )

    def test_fixed_scale_preflight_submits_nothing_and_audits_penalty(self) -> None:
        positive = np.asarray(
            [[(row * 3 + row // 3 + col) % 9 for row in range(9) for col in range(9)]],
            dtype=np.int64,
        )
        with TemporaryDirectory() as directory:
            args = self._args(
                directory,
                "--preflight-only",
                "--preflight-output",
                str(Path(directory) / "preflight"),
                "--reference-spins",
                "8",
                "--synchronization-penalty",
                "6",
                "--onehot-integer-level",
                "-64",
                "--quantization-scale",
                "16",
                "--unary-scale",
                "0",
                "--pairwise-scale",
                "0",
                "--perturbations-per-step",
                "1",
                "--minimum-pair-survival-rate",
                "0",
            )
            result = _run_preflight(
                args,
                model=CRAM9x9(),
                positives=positive,
                run_id="preflight_test",
                config=_build_training_config(args),
            )
            self.assertEqual(result, 0)
            report = json.loads(
                (Path(directory) / "preflight" / "preflight.json").read_text()
            )
        self.assertEqual(
            report["status"], "quantization-preflight-passed-no-remote-submission"
        )
        self.assertEqual(report["remote_tasks_submitted"], 0)
        self.assertEqual(report["quantization_summary"]["common_step_scale"], 16.0)
        self.assertEqual(
            report["quantization_summary"][
                "minimum_learned_k_cross_variable_logical_edge_survival_rate"
            ],
            1.0,
        )
        self.assertEqual(
            report["quantization_summary"][
                "learned_k_cross_variable_logical_edges_float_nonzero"
            ],
            0,
        )
        self.assertEqual(
            report["block_metadata"][0][
                "expected_onehot_same_variable_integer_edge"
            ],
            -64,
        )

    def test_scale_ceiling_preflight_falls_back_without_remote_submission(self) -> None:
        positive = np.asarray(
            [[(row * 3 + row // 3 + col) % 9 for row in range(9) for col in range(9)]],
            dtype=np.int64,
        )
        with TemporaryDirectory() as directory:
            args = self._args(
                directory,
                "--preflight-only",
                "--preflight-output",
                str(Path(directory) / "overflow"),
                "--reference-spins",
                "8",
                "--synchronization-penalty",
                "6",
                "--onehot-integer-level",
                "-64",
                "--quantization-scale",
                "1000",
                "--unary-scale",
                "0",
                "--pairwise-scale",
                "0",
                "--perturbations-per-step",
                "1",
                "--minimum-pair-survival-rate",
                "0",
            )
            self.assertEqual(
                _run_preflight(
                    args,
                    model=CRAM9x9(),
                    positives=positive,
                    run_id="overflow_test",
                    config=_build_training_config(args),
                ),
                0,
            )
            report = json.loads(
                (Path(directory) / "overflow" / "preflight.json").read_text()
            )
        self.assertEqual(
            report["status"], "quantization-preflight-passed-no-remote-submission"
        )
        self.assertEqual(report["remote_tasks_submitted"], 0)
        self.assertIsNone(report["reason"])
        self.assertAlmostEqual(
            report["quantization_summary"]["common_step_scale"],
            127.0 / 3.0,
        )
        self.assertEqual(
            report["block_metadata"][0]["quantization_scale_policy"],
            "adaptive-under-fixed-ceiling",
        )
        self.assertIsNotNone(report["integer_blocks_path"])

    def test_quantization_and_all_returned_row_gates(self) -> None:
        evidence = _evidence(multi_reference=True)
        config = TrainingConfig(
            perturbations_per_step=1,
            minimum_cross_variable_logical_edge_survival_rate=0.90,
            minimum_same_variable_onehot_edge_survival_rate=1.0,
            minimum_reference_sync_coupling_survival_rate=1.0,
            maximum_nonzero_to_zero_rate=0.10,
        )
        _validate_training_evidence(evidence, config)

        # The historical metric describes K plus the submitted pair noise and
        # must no longer control the learned-K gate.
        evidence["task_records"][0]["blocks"][0][
            "cross_variable_logical_edge_survival_rate"
        ] = 0.0
        _validate_training_evidence(evidence, config)

        evidence["task_records"][0]["blocks"][0][
            "learned_k_cross_variable_logical_edge_survival_rate"
        ] = 0.89
        with self.assertRaisesRegex(RuntimeError, "learned-edge survival"):
            _validate_training_evidence(evidence, config)

        warmup = _evidence(multi_reference=True)
        warmup["task_records"][0]["blocks"][0][
            "learned_k_cross_variable_logical_edge_survival_rate"
        ] = 0.85
        scheduled = TrainingConfig(
            perturbations_per_step=1,
            minimum_cross_variable_logical_edge_survival_rate=0.90,
            minimum_cross_variable_logical_edge_survival_rate_warmup=0.80,
            quantization_warmup_steps=2,
        )
        _validate_training_evidence(warmup, scheduled, step=1)
        with self.assertRaisesRegex(RuntimeError, "learned-edge survival"):
            _validate_training_evidence(warmup, scheduled, step=2)

        evidence = _evidence(multi_reference=True)
        evidence["task_records"][0]["blocks"][0]["retained_states"] = 9
        with self.assertRaisesRegex(RuntimeError, "per-block evidence"):
            _validate_training_evidence(evidence, config)

    def test_blockwise_map_evidence_retains_only_the_raw_integer_minimum(self) -> None:
        evidence = _evidence(multi_reference=True)
        block = evidence["task_records"][0]["blocks"][0]
        self.assertIs(block, evidence["perturbation_clusters"][0])
        evidence["candidate_policy"] = "blockwise_map"
        evidence["all_returned_samples_used"] = False
        evidence["retained_states"] = 1
        block.update(
            {
                "retained_states": 1,
                "selected_row_index": 7,
                "selected_integer_energy": -123.0,
                "integer_energy_minimum": -123.0,
                "selected_reference_aligned": True,
                "selected_onehot_valid": True,
            }
        )
        config = TrainingConfig(
            perturbations_per_step=1,
            hardware_repeats_per_perturbation=1,
            candidate_policy="blockwise_map",
            minimum_negative_samples=1,
        )
        blocks, _ = _validate_training_evidence(evidence, config)
        self.assertEqual(blocks[0]["retained_states"], 1)

        block["selected_integer_energy"] = -122.0
        with self.assertRaisesRegex(RuntimeError, "energy minimum"):
            _validate_training_evidence(evidence, config)

        block["selected_integer_energy"] = -123.0
        block["selected_onehot_valid"] = False
        with self.assertRaisesRegex(RuntimeError, "validity"):
            _validate_training_evidence(evidence, config)

    def test_equal_cluster_nested_mc_differs_from_pooled_rows(self) -> None:
        # Cluster 0 contributes one all-zero board; cluster 1 contributes nine
        # identical all-one boards.  Nested MC gives clusters 1/2 each, while
        # naive row pooling gives 1/10 versus 9/10.
        samples = np.concatenate(
            [
                np.zeros((1, 81), dtype=np.int64),
                np.ones((9, 81), dtype=np.int64),
            ],
            axis=0,
        )
        source = np.asarray([0] + [1] * 9, dtype=np.int64)
        weights = equal_perturbation_sample_weights(source, 2)
        _, equal_unary = sufficient_statistics_chunked(
            samples,
            np.empty((0, 2), dtype=np.int64),
            sample_weights=weights,
        )
        _, pooled_unary = sufficient_statistics_chunked(
            samples, np.empty((0, 2), dtype=np.int64)
        )
        self.assertAlmostEqual(equal_unary[0, 0], 0.5)
        self.assertAlmostEqual(equal_unary[0, 1], 0.5)
        self.assertAlmostEqual(pooled_unary[0, 0], 0.1)
        self.assertAlmostEqual(pooled_unary[0, 1], 0.9)
        self.assertEqual(len(samples), 10)  # all nine duplicate rows remain

        # Replicating every row inside only cluster 0 changes pooled frequency,
        # but cannot change an equal-cluster moment.
        replicated = np.concatenate(
            [np.zeros((7, 81), dtype=np.int64), np.ones((9, 81), dtype=np.int64)]
        )
        replicated_source = np.asarray([0] * 7 + [1] * 9, dtype=np.int64)
        replicated_weights = equal_perturbation_sample_weights(
            replicated_source, 2
        )
        _, replicated_unary = sufficient_statistics_chunked(
            replicated,
            np.empty((0, 2), dtype=np.int64),
            sample_weights=replicated_weights,
        )
        np.testing.assert_allclose(replicated_unary, equal_unary, atol=1e-15)

    def test_zero_valid_perturbation_cluster_rejects_complete_step(self) -> None:
        evidence = _evidence(multi_reference=True)
        block = evidence["task_records"][0]["blocks"][0]
        evidence["onehot_valid_rows"] = 0
        evidence["onehot_invalid_rows"] = 10
        evidence["retained_states"] = 0
        evidence["onehot_valid_rate"] = 0.0
        block["onehot_valid_rows"] = 0
        block["onehot_invalid_rows"] = 10
        block["retained_states"] = 0
        block["onehot_valid_rate"] = 0.0
        config = TrainingConfig(
            perturbations_per_step=1,
            minimum_onehot_valid_rate=0.0,
            minimum_block_onehot_valid_rate=0.0,
            minimum_valid_samples_per_perturbation_cluster=1,
        )
        with self.assertRaisesRegex(RuntimeError, "too few valid retained"):
            _validate_training_evidence(evidence, config)

    def test_survival_gates_use_worst_cluster_not_mean(self) -> None:
        first = _evidence(multi_reference=True)
        good = dict(first["perturbation_clusters"][0])
        bad = dict(good)
        good.update(
            {
                "perturbation_id": 0,
                "block_index": 0,
                "logical_pair_perturbation_survival_rate": 1.0,
                "reference_field_perturbation_survival_rate": 1.0,
                "integer_matrix_sha256": "hash-0",
            }
        )
        bad.update(
            {
                "perturbation_id": 1,
                "block_index": 1,
                "logical_pair_perturbation_survival_rate": 0.1,
                "reference_field_perturbation_survival_rate": 0.1,
                "integer_matrix_sha256": "hash-1",
            }
        )
        task_good = dict(good)
        task_bad = dict(bad)
        first.update(
            {
                "perturbations": 2,
                "candidate_rows": 20,
                "reference_aligned_rows": 20,
                "onehot_valid_rows": 20,
                "retained_states": 20,
                "pre_registered_randomized_complete_block_schedule": [
                    {"repeat_id": 0, "perturbation_order": [1, 0]}
                ],
                "perturbation_clusters": [good, bad],
                "task_records": [
                    {
                        "task_name": "task-bad",
                        "packed_matrix_sha256": "packed-bad",
                        "blocks": [task_bad],
                    },
                    {
                        "task_name": "task-good",
                        "packed_matrix_sha256": "packed-good",
                        "blocks": [task_good],
                    },
                ],
                "pre_registered_planned_tasks": [
                    {
                        "task_name": "task-bad",
                        "packed_matrix_sha256": "packed-bad",
                    },
                    {
                        "task_name": "task-good",
                        "packed_matrix_sha256": "packed-good",
                    },
                ],
            }
        )
        config = TrainingConfig(
            perturbations_per_step=2,
            minimum_pair_perturbation_survival_rate=0.5,
            minimum_reference_perturbation_survival_rate=0.0,
        )
        with self.assertRaisesRegex(RuntimeError, "pair perturbation survival"):
            _validate_training_evidence(first, config)

    def test_quality_rejection_keeps_initial_checkpoint_and_forbids_retry(self) -> None:
        # A standard pattern-valid 9x9 Sudoku completion.
        positive = np.asarray(
            [[(row * 3 + row // 3 + col) % 9 for row in range(9) for col in range(9)]],
            dtype=np.int64,
        )
        evidence = _evidence(multi_reference=False)
        evidence["onehot_valid_rate"] = 0.01
        evidence["onehot_valid_rows"] = 1
        evidence["onehot_invalid_rows"] = 9
        evidence["retained_states"] = 1
        block = evidence["task_records"][0]["blocks"][0]
        block["onehot_valid_rate"] = 0.01
        block["onehot_valid_rows"] = 1
        block["onehot_invalid_rows"] = 9
        block["retained_states"] = 1

        class DummySampler:
            def __init__(self) -> None:
                self.backend = FakeCIMBackend(lambda request: None)
                self.remote_tasks_used = 1
                self.calls = 0

            def sample(self, *args, **kwargs):
                self.calls += 1
                return HardwareSampleBatch(
                    states=np.zeros((1, 81), dtype=np.int64),
                    diagnostics=evidence,
                )

        config = TrainingConfig(
            steps=1,
            perturbations_per_step=1,
            minimum_onehot_valid_rate=0.10,
            minimum_block_onehot_valid_rate=0.05,
            minimum_negative_samples=1,
        )
        with TemporaryDirectory() as directory:
            sampler = DummySampler()
            model = CRAM9x9()
            with patch("cram9x9_cim.training.KaiwuBackend", FakeCIMBackend):
                with self.assertRaisesRegex(RuntimeError, "one-hot valid rate"):
                    train_from_zero(model, positive, sampler, directory, config)
            self.assertEqual(sampler.calls, 1)
            self.assertEqual(int(torch.count_nonzero(model.K)), 0)
            self.assertEqual(int(torch.count_nonzero(model.B)), 0)
            latest = torch.load(
                Path(directory) / "checkpoints" / "latest.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(latest["step"], -1)
            rejected = json.loads(
                (Path(directory) / "rejected_steps" / "step_0000.json").read_text()
            )
            self.assertFalse(rejected["parameters_updated"])
            self.assertFalse(rejected["quality_retry_allowed"])
            self.assertEqual(rejected["candidate_policy"], "all_returned")

            resumed_sampler = DummySampler()
            with patch("cram9x9_cim.training.KaiwuBackend", FakeCIMBackend):
                with self.assertRaisesRegex(RuntimeError, "selectively retrying"):
                    train_from_zero(
                        CRAM9x9(),
                        positive,
                        resumed_sampler,
                        directory,
                        config,
                        resume=True,
                    )
            self.assertEqual(resumed_sampler.calls, 0)


if __name__ == "__main__":
    unittest.main()
