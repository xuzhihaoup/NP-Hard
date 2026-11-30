import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cram4x4_cim.energy import CRAM4x4


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_allrows_runs.py"
SPEC = importlib.util.spec_from_file_location("analyze_allrows_runs", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SCRIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT)


class AnalyzeAllRowsRunsTests(unittest.TestCase):
    def test_zero_model_reports_ties_without_calling_them_strict_predictions(self):
        random_boards = np.zeros((8, 16), dtype=np.int64)
        metrics = SCRIPT._model_metrics(
            CRAM4x4(),
            random_boards,
            temperature=2.0,
            parameter_clip=8.0,
        )
        self.assertAlmostEqual(metrics["pseudolikelihood_nll"], np.log(4.0))
        self.assertEqual(metrics["conditional_top1_accuracy"], 0.25)
        self.assertEqual(metrics["conditional_strict_minimum_rate"], 0.0)
        self.assertEqual(metrics["conditional_tied_minimum_rate"], 1.0)
        self.assertEqual(metrics["parameter_clip_hits"], 0)
        self.assertEqual(metrics["temperature"], 2.0)

    def test_step_sampling_requires_full_count_conservation(self):
        block = {
            "task_index": 0,
            "block_in_task": 0,
            "returned_rows": 2,
            "onehot_valid": 1,
            "onehot_invalid": 1,
            "onehot_valid_rate": 0.5,
            "unique_valid_states": 1,
            "duplicate_rate": 0.0,
            "maximum_state_frequency": 1.0,
            "frequency_effective_states": 1.0,
            "integer_energy_minimum": -1.0,
            "integer_energy_mean": -0.5,
            "integer_energy_standard_deviation": 0.5,
            "minimum_energy_hit_rate": 0.5,
            "unique_integer_energies": 2,
        }
        metric = {
            "step": 0,
            "pair_moment_mae": 0.1,
            "unary_moment_mae": 0.2,
            "gradient_norm_before_clip": 0.3,
            "parameter_norm": 0.4,
            "negative_samples_used": 1,
            "negative_unique_states": 1,
            "negative_sudoku_valid_rate": 0.0,
            "sampler": {
                "candidate_policy": "all_returned",
                "all_returned_samples_used": True,
                "discarded_valid_candidates": 0,
                "independent_factor_perturbations": 1,
                "returned_rows_per_task": [2],
                "submitted_blocks_per_task": [1],
                "candidate_states_before_onehot": 2,
                "onehot_valid_candidates": 1,
                "onehot_invalid_candidates": 1,
                "onehot_valid_rate": 0.5,
                "tasks": 1,
                "per_block_sampling": [block],
            },
        }
        result = SCRIPT._step_sampling_metrics(metric)
        self.assertEqual(result["onehot_valid_candidates"], 1)
        bad = json.loads(json.dumps(metric))
        bad["sampler"]["onehot_invalid_candidates"] = 0
        with self.assertRaises(ValueError):
            SCRIPT._step_sampling_metrics(bad)

        for field, value in (
            ("onehot_valid_rate", 2.0),
            ("duplicate_rate", 2.0),
            ("maximum_state_frequency", 0.5),
            ("frequency_effective_states", 99.0),
            ("minimum_energy_hit_rate", 0.3),
            ("unique_integer_energies", 1),
        ):
            bad = json.loads(json.dumps(metric))
            bad["sampler"]["per_block_sampling"][0][field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    SCRIPT._step_sampling_metrics(bad)

    def test_step_sampling_uses_actual_2001_returned_rows(self):
        returned = 2001
        block = {
            "task_index": 0,
            "block_in_task": 0,
            "returned_rows": returned,
            "onehot_valid": returned,
            "onehot_invalid": 0,
            "onehot_valid_rate": 1.0,
            "unique_valid_states": 1,
            "duplicate_rate": 1.0 - 1.0 / returned,
            "maximum_state_frequency": 1.0,
            "frequency_effective_states": 1.0,
            "integer_energy_minimum": -3.0,
            "integer_energy_mean": -3.0,
            "integer_energy_standard_deviation": 0.0,
            "minimum_energy_hit_rate": 1.0,
            "unique_integer_energies": 1,
        }
        metric = {
            "step": 0,
            "pair_moment_mae": 0.1,
            "unary_moment_mae": 0.2,
            "gradient_norm_before_clip": 0.3,
            "parameter_norm": 0.4,
            "negative_samples_used": returned,
            "negative_unique_states": 1,
            "negative_sudoku_valid_rate": 0.0,
            "sampler": {
                "candidate_policy": "all_returned",
                "all_returned_samples_used": True,
                "discarded_valid_candidates": 0,
                "independent_factor_perturbations": 1,
                "returned_rows_per_task": [returned],
                "submitted_blocks_per_task": [1],
                "candidate_states_before_onehot": returned,
                "onehot_valid_candidates": returned,
                "onehot_invalid_candidates": 0,
                "onehot_valid_rate": 1.0,
                "tasks": 1,
                "per_block_sampling": [block],
            },
        }
        result = SCRIPT._step_sampling_metrics(metric)
        self.assertEqual(result["block_row_candidates"], 2001)
        self.assertEqual(result["negative_samples_used"], 2001)
        self.assertTrue(result["per_block_journal_structure_validated"])
        self.assertFalse(result["raw_result_rows_replayed"])

    def test_analyze_run_rejects_non_cim_lineage_before_using_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metrics.json").write_text(
                json.dumps(
                    {
                        "sampler": "software",
                        "config": {"steps": 1},
                        "history": [{}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "fail-closed real-CIM"):
                SCRIPT.analyze_run(root, np.zeros((1, 16), dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
