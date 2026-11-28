import copy
import importlib.util
from pathlib import Path
import unittest

from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.sudoku import enumerate_solutions


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_pure_cim_model.py"
SPEC = importlib.util.spec_from_file_location("audit_pure_cim_model", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


def _payload(*, all_returned: bool) -> dict:
    run_id = "audit-fixture"
    matrix_hash = "a" * 64
    result_hash = "b" * 64
    samples = 10
    blocks = 15
    submitted_spins = 975
    task_name = (
        f"cram4x4_{run_id}_sampling_m1000_s0000_p0000_n{samples}_"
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
        "returned_shape": [samples, submitted_spins],
        "result_sha256": result_hash,
        "platform_task_ids_from_checkpoint": ["platform-fixture"],
        "elapsed_seconds": 1.0,
        "capacity_over_550_verified_by_result": True,
    }
    requested = 64 if all_returned else blocks
    candidate_count = samples * blocks if all_returned else blocks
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
        sampler.update(
            {
                "candidate_policy": "all_returned",
                "all_returned_samples_used": True,
                "returned_rows_per_task": [samples],
                "candidate_states_before_onehot": candidate_count,
                "onehot_valid_candidates": valid_count,
                "onehot_invalid_candidates": 2,
                "discarded_valid_candidates": 0,
                "returned_samples": valid_count,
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
        metadata.update({"candidate_policy": "all_returned", "cim_sample_number": 10})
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


if __name__ == "__main__":
    unittest.main()
