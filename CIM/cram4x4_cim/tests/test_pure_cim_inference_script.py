import argparse
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cram4x4_cim.energy import make_rule_model
from cram4x4_cim.sudoku import enumerate_solutions, is_valid_solution


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_pure_cim_inference.py"
SPEC = importlib.util.spec_from_file_location("run_pure_cim_inference", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def _sha(character: str) -> str:
    return character * 64


def _task_diagnostics(
    *,
    step: int = 0,
    matrix_hash: str | None = None,
    result_hash: str | None = None,
    platform_id: str = "platform-0",
    physical_spins: int = 65,
    max_spins: int = 1000,
    block_count: int = 9,
    requested_samples: int = 2,
    inner_sample_number: int = 10,
    returned_rows: int | None = None,
    cumulative_tasks: int = 1,
    candidate_policy: str = "blockwise_map",
) -> dict:
    matrix_hash = matrix_hash or _sha("a")
    result_hash = result_hash or _sha("b")
    submitted_spins = block_count * physical_spins
    profile = f"spqc-{max_spins}"
    actual_returned_rows = (
        inner_sample_number if returned_rows is None else returned_rows
    )
    task_name = (
        f"fixture_sampling_m{max_spins}_s{step:04d}_p0000_n{inner_sample_number}_"
        f"{matrix_hash[:12]}"
    )
    record = {
        "source": "kaiwu.cim.CIMOptimizer.solve",
        "task_name": task_name,
        "task_mode": "sampling",
        "project_no": None,
        "requested_device_profile": profile,
        "max_spins": max_spins,
        "submitted_spins": submitted_spins,
        "matrix_sha256": matrix_hash,
        "matrix_minimum": -4,
        "matrix_maximum": 5,
        "returned_shape": [actual_returned_rows, submitted_spins],
        "result_sha256": result_hash,
        "checkpoint_preexisting": False,
        "checkpoint_result_files": [f"{task_name}_{platform_id}_results.pkl"],
        "platform_task_ids_from_checkpoint": [platform_id],
        "elapsed_seconds": 1.25,
        "capacity_over_550_verified_by_result": submitted_spins > 550,
    }
    diagnostics = {
        "sampler": (
            "kaiwu_factor_perturbed_sampling"
            if candidate_policy == "all_returned"
            else "kaiwu_factor_perturb_and_map"
        ),
        "evidence": "real-cim",
        "hardware_generated": True,
        "approximate_boltzmann": True,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "invalid_encoding_policy": "reject_and_resubmit",
        "requested_samples": requested_samples,
        "submitted_perturbations": block_count,
        "returned_samples": requested_samples,
        "returned_sample_task_indices": (
            [] if candidate_policy == "all_returned" else [0] * requested_samples
        ),
        "onehot_valid_rate": 1.0,
        "tasks": 1,
        "cumulative_remote_tasks": cumulative_tasks,
        "task_names": [task_name],
        "submitted_blocks_per_task": [block_count],
        "packed_matrix_sha256": [matrix_hash],
        "raw_result_sha256": [result_hash],
        "backend_task_records": [record],
        "task_mode": "sampling",
        "fill_device_capacity": True,
        "requested_device_profile": profile,
        "device_resource_verified": False,
        "logical_spins_per_block": physical_spins - 1,
        "physical_spins_per_block": physical_spins,
        "blocks_per_task": max_spins // physical_spins,
        "matrix_scale": 16.0,
        "gauge_canonicalized": True,
        "quantization_resamples": 0,
        "maximum_quantization_error": 0.01,
        "unique_states": requested_samples,
    }
    if candidate_policy == "all_returned":
        candidate_count = actual_returned_rows * block_count
        valid_count = candidate_count - 2
        diagnostics.update(
            {
                "candidate_policy": "all_returned",
                "all_returned_samples_used": True,
                "returned_rows_per_task": [actual_returned_rows],
                "candidate_states_before_onehot": candidate_count,
                "onehot_valid_candidates": valid_count,
                "onehot_invalid_candidates": 2,
                "discarded_valid_candidates": 0,
                "returned_samples": valid_count,
                "onehot_valid_rate": valid_count / candidate_count,
                "unique_states": valid_count - 1,
            }
        )
    return diagnostics


def _training_payload(
    *, steps: int = 1, over_550: bool = True, all_returned: bool = False
) -> dict:
    history = []
    for step in range(steps):
        block_count = 9 if over_550 else 8
        sampler = _task_diagnostics(
            step=step,
            matrix_hash=f"{step + 1:064x}",
            result_hash=f"{10_000 + step:064x}",
            platform_id=f"platform-{step}",
            block_count=block_count,
            cumulative_tasks=step + 1,
            candidate_policy="all_returned" if all_returned else "blockwise_map",
        )
        samples_used = int(sampler.get("returned_samples", 2))
        history.append(
            {
                "step": step,
                "negative_unique_states": min(samples_used, sampler["unique_states"]),
                **(
                    {
                        "negative_samples_requested_minimum": 2,
                        "negative_samples_used": samples_used,
                    }
                    if all_returned
                    else {}
                ),
                "sampler": sampler,
            }
        )
    return {
        "config": {
            "steps": steps,
            "negative_samples": 2,
            "temperature": 1.0,
        },
        "sampler": "kaiwu-real-cim-only-from-zero",
        "history": history,
        "run_metadata": {
            "provenance": "real-cim-from-zero",
            "initialization": "all-zero-K-B-and-Adam",
            "positive_dataset": "all-288-valid-4x4-solutions",
            "negative_phase": (
                "kaiwu-real-cim-factor-perturbed-all-returned-rows"
                if all_returned
                else "kaiwu-real-cim-factor-perturb-and-map-only"
            ),
            **(
                {"candidate_policy": "all_returned", "cim_sample_number": 10}
                if all_returned
                else {}
            ),
            "software_negative_samples": 0,
            "post_cim_gibbs_sweeps": 0,
            "post_cim_local_moves": 0,
            "fallback_backend": None,
            "sudoku_filter_on_negative_states": False,
            "cim_max_spins": 1000,
            "physical_spins_per_block": 65,
            "blocks_per_task": 15,
            "requested_device_profile": "spqc-1000",
            "task_mode": "sampling",
            "run_id": "training-fixture",
        },
    }


def _write_bound_all_returned_fixture(
    root: Path,
    *,
    snapshot: bool = False,
    steps: int = 1,
    write_final_step: bool = True,
) -> tuple[Path, Path, dict, dict]:
    """Write a compact fixture and its exact final resumable checkpoint."""

    payload = _training_payload(steps=steps, all_returned=True)
    model = make_rule_model()
    payload.update(
        {
            "K": model.K.detach().clone(),
            "B": model.B.detach().clone(),
        }
    )
    compact_path = (
        root / "snapshots" / f"model-step{steps}.pt"
        if snapshot
        else root / "model.pt"
    )
    compact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, compact_path)

    final_step = steps - 1
    step_path = root / "checkpoints" / f"step_{final_step:04d}.pt"
    step_payload = {
        "K": payload["K"].clone(),
        "B": payload["B"].clone(),
        "config": copy.deepcopy(payload["config"]),
        "run_metadata": copy.deepcopy(payload["run_metadata"]),
        "history": copy.deepcopy(payload["history"]),
        "step": final_step,
        "required_negative_evidence": "real-cim-all-returned",
        "remote_tasks_used": steps,
        "sampler_signature": {
            "type": "KaiwuPerturbAndMapSampler",
            "backend_type": "KaiwuBackend",
            "onehot_penalty": 8.0,
            "matrix_scale": 16.0,
            "unary_scale": 0.2,
            "pairwise_scale": 0.9,
            "inner_sample_number": 10,
            "max_physical_spins": 1000,
            "requested_device_profile": "spqc-1000",
            "task_mode": "sampling",
            "candidate_policy": "all_returned",
            "fill_device_capacity": True,
            "maximum_submission_factor": 1,
            "maximum_quantization_resamples": 20,
            "canonicalize_gauge": True,
            "task_prefix": "cram4x4_training-fixture",
            "project_no": None,
        },
    }
    if write_final_step:
        step_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(step_payload, step_path)
    return compact_path, step_path, payload, step_payload


def _candidate_fixture():
    energy = make_rule_model().to_categorical()
    target = enumerate_solutions()[0]
    puzzle = target.copy()
    puzzle[0] = -1
    invalid = target.copy()
    invalid[0] = (invalid[0] + 1) % 4
    boards = np.stack((target, invalid))
    energies = np.asarray(energy.evaluate(boards), dtype=np.float64)
    valid = [is_valid_solution(board, puzzle) for board in boards]
    selected = int(np.argmin(energies))
    diagnostics = {
        "free_variables": 1,
        "free_cells": [0],
        "requested_samples": 2,
        "returned_samples": 2,
        "valid_solution_rate": float(np.mean(valid)),
        "selected_index": selected,
        "selection_policy": "energy_only",
        "selected_without_sudoku_oracle": True,
        "solution_oracle_used_for_selection": False,
        "candidate_valid_mask": valid,
        "candidate_energies": energies.tolist(),
        "candidate_boards": boards.tolist(),
    }
    return energy, puzzle, target, boards[selected], float(energies[selected]), diagnostics


class PureCIMInferenceScriptTests(unittest.TestCase):
    def test_all_returned_training_audit_proves_no_valid_row_was_discarded(self):
        payload = _training_payload(steps=2, all_returned=True)
        audit = SCRIPT._validate_training_payload(payload)
        self.assertEqual(audit["candidate_policy"], "all_returned")
        self.assertTrue(audit["all_valid_returned_rows_used"])
        self.assertEqual(audit["negative_samples_used"], 176)
        self.assertEqual(audit["candidate_states_before_onehot"], 180)
        self.assertTrue(
            all(step["discarded_valid_candidates"] == 0 for step in audit["step_audit"])
        )
        report = {
            "configuration": {
                "cim_max_spins": 1000,
                "onehot_penalty": 4.0,
                "matrix_scale": 16.0,
                "unary_scale": 0.2,
                "pairwise_scale": 0.9,
                "cim_sample_number": 10,
                "temperature": 1.0,
                "selection_policy": "energy_only",
            },
            "training_audit": audit,
            "summary": {
                "puzzles": 0,
                "exact_accuracy": 0.0,
                "valid_rate": 0.0,
                "candidate_hit_rate": 0.0,
                "real_cim_tasks": 0,
                "total_wall_seconds": 0.0,
                "total_remote_task_seconds": 0.0,
            },
            "results": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            markdown = Path(temporary) / "REPORT.md"
            SCRIPT._write_markdown(markdown, report)
            text = markdown.read_text(encoding="utf-8")
            self.assertIn("`all_returned`", text)
            self.assertIn("所有合法返回行保留审计：`PASS`", text)

        for field, value in (
            ("discarded_valid_candidates", 1),
            ("returned_samples", 87),
            ("candidate_states_before_onehot", 89),
            ("all_returned_samples_used", False),
        ):
            bad = copy.deepcopy(payload)
            bad["history"][0]["sampler"][field] = value
            with self.subTest(field=field):
                with self.assertRaises(RuntimeError):
                    SCRIPT._validate_training_payload(bad)

    def test_all_returned_lineage_separates_requested_from_actual_rows(self):
        payload = _training_payload(all_returned=True)
        payload["run_metadata"]["cim_sample_number"] = 2000
        metric = payload["history"][0]
        sampler = metric["sampler"]
        requested_name = sampler["task_names"][0].replace("_n10_", "_n2000_")
        sampler["task_names"][0] = requested_name
        sampler["backend_task_records"][0]["task_name"] = requested_name
        sampler["backend_task_records"][0]["returned_shape"][0] = 2001
        sampler["returned_rows_per_task"] = [2001]
        sampler["candidate_states_before_onehot"] = 18_009
        sampler["onehot_valid_candidates"] = 18_007
        sampler["onehot_invalid_candidates"] = 2
        sampler["returned_samples"] = 18_007
        sampler["onehot_valid_rate"] = 18_007 / 18_009
        sampler["unique_states"] = 18_006
        metric["negative_samples_used"] = 18_007
        metric["negative_unique_states"] = 18_006

        audit = SCRIPT._validate_training_payload(payload)
        self.assertEqual(audit["candidate_states_before_onehot"], 18_009)
        self.assertEqual(audit["negative_samples_used"], 18_007)
        self.assertTrue(audit["all_valid_returned_rows_used"])

        wrong_request = copy.deepcopy(payload)
        wrong_sampler = wrong_request["history"][0]["sampler"]
        wrong_name = wrong_sampler["task_names"][0].replace(
            "_n2000_", "_n1999_"
        )
        wrong_sampler["task_names"][0] = wrong_name
        wrong_sampler["backend_task_records"][0]["task_name"] = wrong_name
        with self.assertRaisesRegex(RuntimeError, "reviewed configuration"):
            SCRIPT._validate_training_payload(wrong_request)

    def test_training_history_strict_audit_and_absent_legacy_fallback_field(self):
        payload = _training_payload(steps=2)
        audit = SCRIPT._validate_training_payload(payload)
        self.assertEqual(audit["steps"], 2)
        self.assertEqual(audit["real_cim_tasks"], 2)
        self.assertTrue(audit["verified_submission_above_550_spins"])
        self.assertEqual(audit["unique_checkpoint_matrix_hashes"], 2)
        self.assertEqual(audit["unique_platform_task_ids"], 2)

        repeated_matrix_hash = copy.deepcopy(payload)
        repeated_matrix_hash["history"][1]["sampler"][
            "backend_task_records"
        ][0]["platform_task_ids_from_checkpoint"] = ["platform-0"]
        repeated_audit = SCRIPT._validate_training_payload(repeated_matrix_hash)
        self.assertEqual(repeated_audit["unique_task_names"], 2)
        self.assertEqual(repeated_audit["unique_checkpoint_matrix_hashes"], 1)

        mutations = []
        bad = copy.deepcopy(payload)
        bad["config"]["steps"] = 3
        mutations.append(bad)
        bad = copy.deepcopy(payload)
        bad["history"][0]["sampler"]["requested_samples"] = 3
        mutations.append(bad)
        bad = copy.deepcopy(payload)
        bad["history"][1]["sampler"]["cumulative_remote_tasks"] = 99
        mutations.append(bad)
        bad = copy.deepcopy(payload)
        bad["history"][0]["sampler"]["submitted_blocks_per_task"] = [8]
        mutations.append(bad)
        bad = copy.deepcopy(payload)
        bad["history"][0]["sampler"]["packed_matrix_sha256"][0] = "not-a-hash"
        mutations.append(bad)
        bad = copy.deepcopy(payload)
        bad["history"][1]["sampler"]["backend_task_records"][0][
            "platform_task_ids_from_checkpoint"
        ] = []
        mutations.append(bad)
        for mutated in mutations:
            with self.subTest(mutated=mutations.index(mutated)):
                with self.assertRaises(RuntimeError):
                    SCRIPT._validate_training_payload(mutated)

        with self.assertRaisesRegex(RuntimeError, "above 550"):
            SCRIPT._validate_training_payload(_training_payload(over_550=False))

    def test_task_audit_checks_spin_math_and_global_uniqueness(self):
        diagnostics = _task_diagnostics(
            physical_spins=33,
            block_count=30,
            requested_samples=30,
        )
        registry = SCRIPT._new_evidence_registry()
        audit = SCRIPT._validate_task_diagnostics(
            diagnostics,
            expected_profile="spqc-1000",
            expected_max_spins=1000,
            expected_step=0,
            expected_requested_samples=30,
            expected_inner_sample_number=10,
            expected_physical_spins=33,
            expected_blocks_per_task=30,
            previous_cumulative_tasks=0,
            registry=registry,
        )
        self.assertEqual(audit["tasks"], 1)
        self.assertTrue(audit["capacity_over_550"])

        duplicate_registry = copy.deepcopy(registry)
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            SCRIPT._validate_task_diagnostics(
                diagnostics,
                expected_profile="spqc-1000",
                expected_max_spins=1000,
                expected_step=0,
                expected_requested_samples=30,
                expected_inner_sample_number=10,
                expected_physical_spins=33,
                expected_blocks_per_task=30,
                previous_cumulative_tasks=0,
                registry=duplicate_registry,
            )

        bad = copy.deepcopy(diagnostics)
        bad["backend_task_records"][0]["submitted_spins"] -= 1
        with self.assertRaisesRegex(RuntimeError, r"blocks \* physical"):
            SCRIPT._validate_task_diagnostics(
                bad,
                expected_profile="spqc-1000",
                expected_max_spins=1000,
                expected_step=0,
                expected_requested_samples=30,
                expected_inner_sample_number=10,
                expected_physical_spins=33,
                expected_blocks_per_task=30,
                previous_cumulative_tasks=0,
                registry=SCRIPT._new_evidence_registry(),
            )

    def test_inference_task_checks_request_but_allows_extra_returned_row(self):
        diagnostics = _task_diagnostics(
            physical_spins=33,
            block_count=30,
            requested_samples=30,
            inner_sample_number=100,
            returned_rows=101,
        )
        audit = SCRIPT._validate_task_diagnostics(
            diagnostics,
            expected_profile="spqc-1000",
            expected_max_spins=1000,
            expected_step=0,
            expected_requested_samples=30,
            expected_inner_sample_number=100,
            expected_physical_spins=33,
            expected_blocks_per_task=30,
            previous_cumulative_tasks=0,
            registry=SCRIPT._new_evidence_registry(),
        )
        self.assertEqual(audit["returned_rows_per_task"], [101])

        with self.assertRaisesRegex(RuntimeError, "reviewed configuration"):
            SCRIPT._validate_task_diagnostics(
                diagnostics,
                expected_profile="spqc-1000",
                expected_max_spins=1000,
                expected_step=0,
                expected_requested_samples=30,
                expected_inner_sample_number=99,
                expected_physical_spins=33,
                expected_blocks_per_task=30,
                previous_cumulative_tasks=0,
                registry=SCRIPT._new_evidence_registry(),
            )

    def test_complete_model_requires_explicit_all_returned_lineage(self):
        model = make_rule_model()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            historical = _training_payload(all_returned=False)
            historical.update({"K": model.K.detach(), "B": model.B.detach()})
            historical_path = root / "historical.pt"
            torch.save(historical, historical_path)
            with self.assertRaisesRegex(RuntimeError, "explicit all_returned"):
                SCRIPT._load_complete_model(historical_path)

            all_returned_path, _, _, _ = _write_bound_all_returned_fixture(
                root / "bound"
            )
            _, _, audit = SCRIPT._load_complete_model(all_returned_path)
            self.assertEqual(audit["candidate_policy"], "all_returned")
            self.assertTrue(audit["final_training_checkpoint_binding"]["passed"])

    def test_snapshot_model_step20_binds_to_training_step_0019(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compact, final_step, payload, _ = _write_bound_all_returned_fixture(
                root,
                snapshot=True,
                steps=20,
            )
            _, _, audit = SCRIPT._load_complete_model(compact)
            binding = audit["final_training_checkpoint_binding"]
            self.assertEqual(Path(binding["training_root"]), root.resolve())
            self.assertEqual(
                Path(binding["final_step_checkpoint"]), final_step.resolve()
            )
            self.assertEqual(binding["final_step"], 19)
            self.assertEqual(binding["required_negative_evidence"], "real-cim-all-returned")
            self.assertEqual(
                binding["sampler_signature"]["candidate_policy"], "all_returned"
            )

            singular_snapshot = root / "snapshot" / "model-step20.pt"
            singular_snapshot.parent.mkdir(parents=True)
            torch.save(payload, singular_snapshot)
            _, _, singular_audit = SCRIPT._load_complete_model(singular_snapshot)
            self.assertEqual(
                singular_audit["final_training_checkpoint_binding"]["final_step"],
                19,
            )

    def test_final_checkpoint_binding_rejects_every_mutable_contract_field(self):
        def mutate_K(step_payload):
            step_payload["K"] = step_payload["K"].clone()
            step_payload["K"][0, 0, 0] += 1.0

        def mutate_B(step_payload):
            step_payload["B"] = step_payload["B"].clone()
            step_payload["B"][0, 0] += 1.0

        mutations = {
            "K": mutate_K,
            "B": mutate_B,
            "config": lambda value: value["config"].update({"temperature": 2.0}),
            "config_numeric_type": lambda value: value["config"].update(
                {"negative_samples": 2.0}
            ),
            "run_metadata": lambda value: value["run_metadata"].update(
                {"run_id": "different-training-run"}
            ),
            "history": lambda value: value["history"][0].update(
                {"negative_unique_states": 1}
            ),
            "required_negative_evidence": lambda value: value.update(
                {"required_negative_evidence": "real-cim"}
            ),
            "signature_policy": lambda value: value["sampler_signature"].update(
                {"candidate_policy": "blockwise_map"}
            ),
            "signature_backend": lambda value: value["sampler_signature"].update(
                {"backend_type": "FakeCIMBackend"}
            ),
            "signature_inner_rows": lambda value: value["sampler_signature"].update(
                {"inner_sample_number": 11}
            ),
            "signature_inner_rows_type": lambda value: value[
                "sampler_signature"
            ].update({"inner_sample_number": 10.0}),
            "remote_tasks_used": lambda value: value.update(
                {"remote_tasks_used": 2}
            ),
            "remote_tasks_used_type": lambda value: value.update(
                {"remote_tasks_used": 1.0}
            ),
            "step": lambda value: value.update({"step": 99}),
            "step_type": lambda value: value.update({"step": 0.0}),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                compact, step_path, _, step_payload = (
                    _write_bound_all_returned_fixture(root)
                )
                mutate(step_payload)
                torch.save(step_payload, step_path)
                with self.assertRaises(RuntimeError):
                    SCRIPT._load_complete_model(compact)

    def test_final_checkpoint_binding_rejects_missing_final_step(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compact, expected_step, _, _ = _write_bound_all_returned_fixture(
                root,
                write_final_step=False,
            )
            self.assertFalse(expected_step.exists())
            with self.assertRaisesRegex(RuntimeError, "does not exist"):
                SCRIPT._load_complete_model(compact)

    def test_candidate_audit_is_energy_only_and_recomputes_clues_energy_counts(self):
        energy, puzzle, target, selected, selected_energy, diagnostics = (
            _candidate_fixture()
        )
        audit = SCRIPT._candidate_audit(
            diagnostics,
            energy=energy,
            target=target,
            puzzle=puzzle,
            selected_board=selected,
            selected_energy=selected_energy,
            expected_samples=2,
            result_samples=2,
            result_valid_samples=1,
        )
        self.assertTrue(audit["target_candidate_hit"])

        mutations = []
        bad = copy.deepcopy(diagnostics)
        bad["selection_policy"] = "valid_then_energy"
        mutations.append(bad)
        bad = copy.deepcopy(diagnostics)
        bad["selected_without_sudoku_oracle"] = False
        mutations.append(bad)
        bad = copy.deepcopy(diagnostics)
        bad["candidate_boards"][0][1] = (bad["candidate_boards"][0][1] + 1) % 4
        mutations.append(bad)
        bad = copy.deepcopy(diagnostics)
        bad["candidate_energies"][0] += 1.0
        mutations.append(bad)
        bad = copy.deepcopy(diagnostics)
        bad["returned_samples"] = 3
        mutations.append(bad)
        for index, mutated in enumerate(mutations):
            with self.subTest(index=index):
                with self.assertRaises(RuntimeError):
                    SCRIPT._candidate_audit(
                        mutated,
                        energy=energy,
                        target=target,
                        puzzle=puzzle,
                        selected_board=selected,
                        selected_energy=selected_energy,
                        expected_samples=2,
                        result_samples=2,
                        result_valid_samples=1,
                    )

    def test_argument_run_id_and_empty_directory_boundaries(self):
        parser = SCRIPT.build_parser()
        base = parser.parse_args([])
        for name, value in (
            ("cim_sample_number", 9),
            ("cim_sample_number", 2001),
            ("poll_seconds", 0.0),
            ("timeout_seconds", float("nan")),
            ("suite_seed", -1),
            ("puzzles", 289),
        ):
            args = copy.copy(base)
            setattr(args, name, value)
            with self.subTest(name=name, value=value):
                with self.assertRaises(ValueError):
                    SCRIPT._validate_arguments(args)
        SCRIPT._validate_run_id("pureinfer550_ok", "training")
        with self.assertRaises(ValueError):
            SCRIPT._validate_run_id("bad id", "training")
        with self.assertRaisesRegex(ValueError, "differ"):
            SCRIPT._validate_run_id("training", "training")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "already-empty"
            output.mkdir()
            SCRIPT._prepare_new_output(output)
            self.assertTrue(output.is_dir())

    def test_resume_reaudits_manifest_progress_and_restores_task_count(self):
        energy = make_rule_model().to_categorical()
        suite = SCRIPT._build_unique_suite(1, 8, 77)
        case = suite[0]
        target = case["target"]
        boards = np.stack((target, target))
        energies = np.asarray(energy.evaluate(boards), dtype=np.float64)
        conditional = {
            "free_variables": 8,
            "free_cells": np.flatnonzero(case["puzzle"] < 0).tolist(),
            "requested_samples": 2,
            "returned_samples": 2,
            "valid_solution_rate": 1.0,
            "selected_index": 0,
            "selection_policy": "energy_only",
            "selected_without_sudoku_oracle": True,
            "solution_oracle_used_for_selection": False,
            "candidate_valid_mask": [True, True],
            "candidate_energies": energies.tolist(),
            "candidate_boards": boards.tolist(),
        }
        evidence = _task_diagnostics(
            physical_spins=33,
            block_count=2,
            requested_samples=2,
        )
        conditional["sampler"] = evidence
        candidate_audit = SCRIPT._candidate_audit(
            conditional,
            energy=energy,
            target=target,
            puzzle=case["puzzle"],
            selected_board=target,
            selected_energy=float(energies[0]),
            expected_samples=2,
            result_samples=2,
            result_valid_samples=2,
        )
        result = {
            "case_index": 0,
            "puzzle": SCRIPT._compact_board(case["puzzle"]),
            "puzzle_internal": case["puzzle"].tolist(),
            "target": SCRIPT._compact_board(target),
            "target_internal": target.tolist(),
            "output": SCRIPT._compact_board(target),
            "output_internal": target.tolist(),
            "matching_solution_count": 1,
            "exact": True,
            "valid": True,
            "selected_energy": float(energies[0]),
            "samples": 2,
            "valid_samples": 2,
            "wall_seconds": 3.0,
            "remote_task_seconds": 1.25,
            "candidate_audit": candidate_audit,
            "conditional_diagnostics": conditional,
            "real_cim_evidence": evidence,
        }
        configuration = {
            "requested_device_profile": "spqc-1000",
            "cim_max_spins": 1000,
            "cim_sample_number": 10,
            "samples_per_puzzle": 2,
            "physical_spins_per_block": 33,
            "blocks_per_task": 30,
            "checkpoint_sha256": _sha("c"),
        }
        training_audit = {"passed": True}
        manifest = {
            "status": "configured",
            "configuration": configuration,
            "training_audit": training_audit,
            "suite": SCRIPT._suite_manifest(suite),
        }
        progress = {
            "status": "running",
            "completed_cases": 1,
            "completed_case_wall_seconds": 3.0,
            "remote_tasks_used": 1,
            "configuration": configuration,
            "results": [result],
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "run_manifest.json").write_text(json.dumps(manifest))
            (output / "progress.json").write_text(json.dumps(progress))
            restored, tasks = SCRIPT._load_resume_state(
                output,
                configuration=configuration,
                training_audit=training_audit,
                suite=suite,
                energy=energy,
                registry=SCRIPT._new_evidence_registry(),
            )
            self.assertEqual(len(restored), 1)
            self.assertEqual(tasks, 1)

            bad_manifest = copy.deepcopy(manifest)
            bad_manifest["configuration"]["checkpoint_sha256"] = _sha("d")
            (output / "run_manifest.json").write_text(json.dumps(bad_manifest))
            with self.assertRaisesRegex(ValueError, "configuration/checkpoint"):
                SCRIPT._load_resume_state(
                    output,
                    configuration=configuration,
                    training_audit=training_audit,
                    suite=suite,
                    energy=energy,
                    registry=SCRIPT._new_evidence_registry(),
                )

            bad_manifest = copy.deepcopy(manifest)
            bad_manifest["suite"][0]["target"] = "1111111111111111"
            (output / "run_manifest.json").write_text(json.dumps(bad_manifest))
            with self.assertRaisesRegex(ValueError, "suite"):
                SCRIPT._load_resume_state(
                    output,
                    configuration=configuration,
                    training_audit=training_audit,
                    suite=suite,
                    energy=energy,
                    registry=SCRIPT._new_evidence_registry(),
                )

            (output / "run_manifest.json").write_text(json.dumps(manifest))

            bad_progress = copy.deepcopy(progress)
            bad_progress["completed_cases"] = 0
            (output / "progress.json").write_text(json.dumps(bad_progress))
            with self.assertRaisesRegex(ValueError, "completed_cases"):
                SCRIPT._load_resume_state(
                    output,
                    configuration=configuration,
                    training_audit=training_audit,
                    suite=suite,
                    energy=energy,
                    registry=SCRIPT._new_evidence_registry(),
                )

            (output / "results.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "already complete"):
                SCRIPT._require_resume_output(output)


if __name__ == "__main__":
    unittest.main()
