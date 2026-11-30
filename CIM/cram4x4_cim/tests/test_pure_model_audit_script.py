import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.sudoku import enumerate_solutions


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_pure_cim_model.py"
SPEC = importlib.util.spec_from_file_location("audit_pure_cim_model", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def _payload(
    *,
    all_returned: bool,
    requested_rows: int = 10,
    actual_rows: int | None = None,
) -> dict:
    run_id = "audit-fixture"
    matrix_hash = "a" * 64
    result_hash = "b" * 64
    returned_rows = requested_rows if actual_rows is None else actual_rows
    blocks = 15
    submitted_spins = 975
    task_name = (
        f"cram4x4_{run_id}_sampling_m1000_s0000_p0000_n{requested_rows}_"
        f"{matrix_hash[:12]}"
    )
    record = {
        "source": "kaiwu.cim.CIMOptimizer.solve",
        "task_name": task_name,
        "task_mode": "sampling",
        "requested_device_profile": "spqc-1000",
        "max_spins": 1000,
        "submitted_spins": submitted_spins,
        "matrix_sha256": matrix_hash,
        "matrix_minimum": -8,
        "matrix_maximum": 9,
        "returned_shape": [returned_rows, submitted_spins],
        "result_sha256": result_hash,
        "platform_task_ids_from_checkpoint": ["platform-fixture"],
        "elapsed_seconds": 1.0,
        "capacity_over_550_verified_by_result": True,
    }
    requested = 64 if all_returned else blocks
    candidate_count = returned_rows * blocks if all_returned else blocks
    valid_count = candidate_count - (2 if all_returned else 0)
    sampler = {
        "sampler": (
            "kaiwu_factor_perturbed_sampling"
            if all_returned
            else "kaiwu_factor_perturb_and_map"
        ),
        "evidence": "real-cim",
        "hardware_generated": True,
        "approximate_boltzmann": True,
        "fallback_backend": None,
        "software_negative_samples": 0,
        "sudoku_filter_on_negative_states": False,
        "post_cim_gibbs_sweeps": 0,
        "post_cim_local_moves": 0,
        "invalid_encoding_policy": "reject_and_resubmit",
        "requested_samples": requested,
        "submitted_perturbations": blocks,
        "onehot_valid_rate": valid_count / candidate_count,
        "tasks": 1,
        "cumulative_remote_tasks": 1,
        "task_names": [task_name],
        "submitted_blocks_per_task": [blocks],
        "packed_matrix_sha256": [matrix_hash],
        "raw_result_sha256": [result_hash],
        "backend_task_records": [record],
        "task_mode": "sampling",
        "fill_device_capacity": True,
        "requested_device_profile": "spqc-1000",
        "logical_spins_per_block": 64,
        "physical_spins_per_block": 65,
        "blocks_per_task": 15,
        "matrix_scale": 16.0,
        "gauge_canonicalized": True,
        "maximum_quantization_error": 0.01,
    }
    samples_used = requested
    if all_returned:
        samples_used = valid_count
        per_block = []
        for block_index in range(blocks):
            invalid = 2 if block_index == 0 else 0
            valid = returned_rows - invalid
            per_block.append(
                {
                    "task_index": 0,
                    "block_in_task": block_index,
                    "returned_rows": returned_rows,
                    "onehot_valid": valid,
                    "onehot_invalid": invalid,
                    "onehot_valid_rate": valid / returned_rows,
                    "unique_valid_states": valid,
                    "duplicate_rate": 0.0,
                    "maximum_state_frequency": 1.0 / valid,
                    "frequency_effective_states": float(valid),
                    "integer_energy_minimum": -1.0,
                    "integer_energy_mean": -1.0,
                    "integer_energy_standard_deviation": 0.0,
                    "minimum_energy_hit_rate": 1.0,
                    "unique_integer_energies": 1,
                }
            )
        sampler.update(
            {
                "candidate_policy": "all_returned",
                "all_returned_samples_used": True,
                "returned_rows_per_task": [returned_rows],
                "candidate_states_before_onehot": candidate_count,
                "independent_factor_perturbations": blocks,
                "onehot_valid_candidates": valid_count,
                "onehot_invalid_candidates": 2,
                "discarded_valid_candidates": 0,
                "returned_samples": valid_count,
                "per_block_sampling": per_block,
            }
        )
    metric = {
        "step": 0,
        "positive_mean_energy": 0.0,
        "negative_mean_energy": 0.0,
        "energy_gap_positive_minus_negative": 0.0,
        "pair_moment_mae": 0.0,
        "unary_moment_mae": 0.0,
        "gradient_norm_before_clip": 0.0,
        "parameter_norm": 0.0,
        "negative_unique_states": min(100, samples_used),
        "negative_sudoku_valid_rate": 0.0,
        "sampler": sampler,
    }
    if all_returned:
        metric.update(
            {
                "negative_samples_requested_minimum": requested,
                "negative_samples_used": samples_used,
            }
        )
    zero = CRAM4x4()
    metadata = {
        "provenance": "real-cim-from-zero",
        "initialization": "all-zero-K-B-and-Adam",
        "initial_parameter_sha256": SCRIPT._sha256_arrays(
            zero.K.detach().numpy(), zero.B.detach().numpy()
        ),
        "positive_dataset": "all-288-valid-4x4-solutions",
        "positive_dataset_sha256": SCRIPT._sha256_arrays(enumerate_solutions()),
        "negative_phase": (
            "kaiwu-real-cim-factor-perturbed-all-returned-rows"
            if all_returned
            else "kaiwu-real-cim-factor-perturb-and-map-only"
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
        "device_resource_verified_from_platform": False,
        "task_mode": "sampling",
        "run_id": run_id,
    }
    if all_returned:
        metadata.update(
            {
                "candidate_policy": "all_returned",
                "cim_sample_number": requested_rows,
            }
        )
    return {
        "sampler": "kaiwu-real-cim-only-from-zero",
        "config": {
            "steps": 1,
            "negative_samples": requested,
            "temperature": 1.0,
            "learning_rate": 0.01,
            "l2": 0.001,
            "gradient_clip": 5.0,
            "parameter_clip": 8.0,
        },
        "history": [metric],
        "run_metadata": metadata,
        "seconds": 2.0,
    }


def _binding_fixture(*, all_returned: bool = True) -> tuple[dict, dict]:
    compact = _payload(all_returned=all_returned)
    model = CRAM4x4()
    compact["K"] = model.K.detach().clone()
    compact["B"] = model.B.detach().clone()
    task_name = compact["history"][0]["sampler"]["task_names"][0]
    requested_rows = int(SCRIPT.TASK_SUFFIX_PATTERN.search(task_name).group("samples"))
    metadata = compact["run_metadata"]
    signature = {
        "type": "KaiwuPerturbAndMapSampler",
        "onehot_penalty": 8.0,
        "matrix_scale": 16.0,
        "unary_scale": 0.2,
        "pairwise_scale": 0.9,
        "inner_sample_number": requested_rows,
        "max_physical_spins": 1000,
        "requested_device_profile": "spqc-1000",
        "task_mode": "sampling",
        "fill_device_capacity": True,
        "maximum_submission_factor": 1,
        "maximum_quantization_resamples": 20,
        "canonicalize_gauge": True,
        "task_prefix": f"cram4x4_{metadata['run_id']}",
        "backend_type": "KaiwuBackend",
        "project_no": None,
    }
    if all_returned:
        signature["candidate_policy"] = "all_returned"
    step = {
        "K": compact["K"].clone(),
        "B": compact["B"].clone(),
        "config": copy.deepcopy(compact["config"]),
        "run_metadata": copy.deepcopy(compact["run_metadata"]),
        "history": copy.deepcopy(compact["history"]),
        "step": 0,
        "required_negative_evidence": (
            "real-cim-all-returned" if all_returned else "real-cim"
        ),
        "sampler_signature": signature,
        "remote_tasks_used": 1,
    }
    return compact, step


def _coherent_per_block_record() -> dict:
    state_multiplicities = np.asarray([5, 3, 2], dtype=np.int64)
    integer_energies = np.asarray(
        [-3, -3, -2, -2, -2, -1, 0, 0, 1, 2], dtype=np.float64
    )
    returned = int(state_multiplicities.sum())
    return {
        "task_index": 0,
        "block_in_task": 0,
        "returned_rows": returned,
        "onehot_valid": returned,
        "onehot_invalid": 0,
        "onehot_valid_rate": 1.0,
        "unique_valid_states": int(len(state_multiplicities)),
        "duplicate_rate": 1.0 - len(state_multiplicities) / returned,
        "maximum_state_frequency": float(state_multiplicities.max() / returned),
        "frequency_effective_states": float(
            returned**2 / np.square(state_multiplicities).sum()
        ),
        "integer_energy_minimum": float(integer_energies.min()),
        "integer_energy_mean": float(integer_energies.mean()),
        "integer_energy_standard_deviation": float(integer_energies.std()),
        "minimum_energy_hit_rate": float(
            np.mean(integer_energies == integer_energies.min())
        ),
        "unique_integer_energies": int(len(np.unique(integer_energies))),
    }


def _run_binding_validation(
    compact: dict,
    step: dict,
    *,
    write_final_step: bool = True,
) -> dict:
    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        model_path = directory / "model.pt"
        torch.save(compact, model_path)
        if write_final_step:
            checkpoints = directory / "checkpoints"
            checkpoints.mkdir()
            torch.save(step, checkpoints / "step_0000.pt")
        return SCRIPT._validate_final_training_checkpoint(
            model_path,
            compact,
            expected_steps=1,
            onehot_penalty=8.0,
        )


class PureModelAuditScriptTests(unittest.TestCase):
    def test_historical_blockwise_map_remains_auditable(self):
        lineage, training = SCRIPT._validate_lineage_and_training(
            _payload(all_returned=False), expected_steps=1
        )
        self.assertEqual(lineage["candidate_policy"], "blockwise_map")
        self.assertEqual(training["accepted_negative_states"], 15)
        self.assertFalse(training["all_valid_returned_rows_used"])

    def test_all_returned_audit_proves_complete_valid_row_retention(self):
        payload = _payload(all_returned=True)
        lineage, training = SCRIPT._validate_lineage_and_training(
            payload, expected_steps=1
        )
        self.assertEqual(lineage["candidate_policy"], "all_returned")
        self.assertTrue(lineage["all_valid_returned_rows_used"])
        self.assertEqual(training["candidate_states_before_onehot"], 150)
        self.assertEqual(training["onehot_valid_candidates"], 148)
        self.assertEqual(training["accepted_negative_states"], 148)
        self.assertEqual(training["discarded_valid_candidates"], 0)

        for field, value in (
            ("discarded_valid_candidates", 1),
            ("returned_samples", 147),
            ("candidate_states_before_onehot", 149),
            ("all_returned_samples_used", False),
        ):
            bad = copy.deepcopy(payload)
            bad["history"][0]["sampler"][field] = value
            with self.subTest(field=field):
                with self.assertRaises(RuntimeError):
                    SCRIPT._validate_lineage_and_training(bad, expected_steps=1)

    def test_all_returned_accepts_requested_2000_and_actual_2001_rows(self):
        payload = _payload(
            all_returned=True,
            requested_rows=2000,
            actual_rows=2001,
        )
        _, training = SCRIPT._validate_lineage_and_training(
            payload, expected_steps=1
        )
        self.assertEqual(training["returned_cim_spin_rows"], 2001)
        self.assertEqual(training["candidate_states_before_onehot"], 30_015)
        self.assertEqual(training["onehot_valid_candidates"], 30_013)
        self.assertEqual(training["accepted_negative_states"], 30_013)

    def test_per_block_sampling_accepts_coherent_nontrivial_statistics(self):
        audit = SCRIPT._validate_per_block_sampling(
            [_coherent_per_block_record()],
            returned_rows_per_task=[10],
            blocks_per_task=[1],
        )
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["returned_rows"], 10)
        self.assertEqual(audit["onehot_valid"], 10)

    def test_per_block_sampling_rejects_mathematically_impossible_statistics(self):
        mutations = {
            "positive_rows_need_a_unique_state": {"unique_valid_states": 0},
            "count_fields_cannot_be_fractionally_coerced": {
                "unique_valid_states": 3.5
            },
            "maximum_multiplicity_must_be_feasible": {
                "maximum_state_frequency": 0.2
            },
            "effective_state_denominator_must_be_integral": {
                "frequency_effective_states": 100.0 / 37.0
            },
            "effective_state_sum_squares_must_match_maximum": {
                "frequency_effective_states": 100.0 / 36.0
            },
            "integer_energy_minimum_must_be_integral": {
                "integer_energy_minimum": -3.5
            },
            "integer_energy_sum_must_be_integral": {"integer_energy_mean": -0.95},
            "multiple_energies_need_positive_variance": {
                "integer_energy_standard_deviation": 0.0
            },
            "minimum_hit_count_must_leave_other_unique_energies": {
                "minimum_energy_hit_rate": 0.6
            },
            "one_unique_energy_requires_constant_moments": {
                "unique_integer_energies": 1
            },
            "distinct_integer_energies_need_enough_total_energy": {
                "unique_integer_energies": 9
            },
        }
        for label, replacement in mutations.items():
            block = _coherent_per_block_record()
            block.update(replacement)
            with self.subTest(label=label):
                with self.assertRaises(RuntimeError):
                    SCRIPT._validate_per_block_sampling(
                        [block],
                        returned_rows_per_task=[10],
                        blocks_per_task=[1],
                    )

    def test_final_checkpoint_binding_passes_and_reports_evidence(self):
        compact, step = _binding_fixture()
        audit = _run_binding_validation(compact, step)
        self.assertTrue(audit["passed"])
        self.assertTrue(audit["exact_parameter_match"])
        self.assertTrue(audit["exact_required_negative_evidence"])
        self.assertTrue(audit["sampler_signature_validated"])
        self.assertEqual(audit["required_negative_evidence"], "real-cim-all-returned")
        self.assertRegex(audit["sampler_signature_sha256"], r"^[0-9a-f]{64}$")

    def test_final_checkpoint_binding_rejects_tensor_and_journal_mismatches(self):
        mutations = (
            "K",
            "B",
            "config",
            "config_numeric_type",
            "run_metadata",
            "history",
            "step",
            "step_numeric_type",
            "remote_tasks_used",
            "remote_tasks_numeric_type",
        )
        for name in mutations:
            compact, step = _binding_fixture()
            if name in {"K", "B"}:
                step[name] = step[name].clone()
                step[name].reshape(-1)[0] = 1.0
            elif name == "config":
                step[name]["learning_rate"] = 0.5
            elif name == "config_numeric_type":
                step["config"]["negative_samples"] = 64.0
            elif name == "run_metadata":
                step[name]["run_id"] = "different-run"
            elif name == "history":
                step[name][0]["pair_moment_mae"] = 0.5
            elif name == "step":
                step["step"] = 2
            elif name == "step_numeric_type":
                step["step"] = 0.0
            elif name == "remote_tasks_used":
                step["remote_tasks_used"] = 2
            else:
                step["remote_tasks_used"] = 1.0
            with self.subTest(name=name):
                with self.assertRaises(RuntimeError):
                    _run_binding_validation(compact, step)

    def test_final_checkpoint_binding_rejects_missing_final_checkpoint(self):
        compact, step = _binding_fixture()
        with self.assertRaises(RuntimeError):
            _run_binding_validation(compact, step, write_final_step=False)

    def test_final_checkpoint_binding_rejects_required_evidence_tampering(self):
        for value in ("real-cim", None):
            compact, step = _binding_fixture()
            if value is None:
                step.pop("required_negative_evidence")
            else:
                step["required_negative_evidence"] = value
            with self.subTest(value=value):
                with self.assertRaises(RuntimeError):
                    _run_binding_validation(compact, step)

    def test_final_checkpoint_binding_rejects_sampler_signature_tampering(self):
        mutations = {
            "missing": None,
            "backend": {"backend_type": "FakeBackend"},
            "row_request": {"inner_sample_number": 11},
            "row_request_numeric_type": {"inner_sample_number": 10.0},
            "onehot_penalty": {"onehot_penalty": 9.0},
            "perturbation": {"unary_scale": float("nan")},
        }
        for label, replacement in mutations.items():
            compact, step = _binding_fixture()
            if replacement is None:
                step.pop("sampler_signature")
            else:
                step["sampler_signature"].update(replacement)
            with self.subTest(label=label):
                with self.assertRaises(RuntimeError):
                    _run_binding_validation(compact, step)


if __name__ == "__main__":
    unittest.main()
