import argparse
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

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
    cumulative_tasks: int = 1,
    candidate_policy: str = "blockwise_map",
) -> dict:
    matrix_hash = matrix_hash or _sha("a")
    result_hash = result_hash or _sha("b")
    submitted_spins = block_count * physical_spins
    profile = f"spqc-{max_spins}"
    task_name = (
        f"fixture_sampling_m{max_spins}_s{step:04d}_p0000_n10_"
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
        "returned_shape": [10, submitted_spins],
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
        candidate_count = 10 * block_count
        valid_count = candidate_count - 2
        diagnostics.update(
            {
                "candidate_policy": "all_returned",
                "all_returned_samples_used": True,
                "returned_rows_per_task": [10],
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
    hexadecimal = "0123456789abcdef"
    for step in range(steps):
        block_count = 9 if over_550 else 8
        sampler = _task_diagnostics(
            step=step,
            matrix_hash=_sha(hexadecimal[(10 + step) % 16]),
            result_hash=_sha(hexadecimal[(12 + step) % 16]),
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

    def test_training_history_strict_audit_and_absent_legacy_fallback_field(self):
        payload = _training_payload(steps=2)
        audit = SCRIPT._validate_training_payload(payload)
        self.assertEqual(audit["steps"], 2)
        self.assertEqual(audit["real_cim_tasks"], 2)
        self.assertTrue(audit["verified_submission_above_550_spins"])
        self.assertEqual(audit["unique_platform_task_ids"], 2)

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
        ] = ["platform-0"]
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
                expected_physical_spins=33,
                expected_blocks_per_task=30,
                previous_cumulative_tasks=0,
                registry=SCRIPT._new_evidence_registry(),
            )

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
