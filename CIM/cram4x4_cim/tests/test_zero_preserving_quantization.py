import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

from cram4x4_cim.encoding import binary_to_spins, encode_onehot, matrix_energy
from cram4x4_cim.energy import CategoricalEnergy
from cram4x4_cim.sudoku import parse_puzzle


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "analyze_zero_preserving_quantization.py"
)
SPEC = importlib.util.spec_from_file_location(
    "analyze_zero_preserving_quantization", SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None
SCRIPT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SCRIPT
SPEC.loader.exec_module(SCRIPT)


class ZeroPreservingQuantizationTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.asarray(
            [
                [0.0, -2.0, 0.25],
                [-2.0, 0.0, 0.0],
                [0.25, 0.0, 0.0],
            ],
            dtype=np.float64,
        )

    def test_adaptive_single_scale_preserves_zero_and_coefficient_ratios(self):
        self.assertEqual(SCRIPT._global_scale(self.matrix), 64.0)
        mappings = {
            mapping.name: mapping
            for mapping in SCRIPT._make_mappings(self.matrix, fixed_scale=16.0)
        }
        adaptive = mappings["adaptive_global_zero_preserving"]
        np.testing.assert_array_equal(
            adaptive.integer,
            np.asarray(
                [
                    [0, -128, 16],
                    [-128, 0, 0],
                    [16, 0, 0],
                ],
                dtype=np.int16,
            ),
        )
        self.assertTrue(np.all(adaptive.integer[self.matrix == 0] == 0))
        self.assertEqual(adaptive.nominal_scale, 64.0)

        split = mappings["split_range_zero_preserving"]
        self.assertEqual(split.negative_scale, 64.0)
        self.assertEqual(split.positive_scale, 508.0)
        self.assertTrue(np.all(split.integer[self.matrix == 0] == 0))

        affine = mappings["affine_minmax_zero_moved"]
        self.assertTrue(np.any(affine.integer[self.matrix == 0] != 0))
        self.assertTrue(np.any(np.diag(affine.integer) != 0))

    def test_integer_temperature_must_scale_with_the_matrix(self):
        binary = SCRIPT._enumerate_binary(2)
        logical = binary_to_spins(binary)
        raw = np.concatenate(
            (logical, np.ones((len(logical), 1), dtype=np.int8)), axis=1
        )
        float_energy = np.asarray(matrix_energy(raw, self.matrix))
        target = SCRIPT._softmax_negative_energy(float_energy, temperature=1.0)
        adaptive = next(
            mapping
            for mapping in SCRIPT._make_mappings(self.matrix, fixed_scale=16.0)
            if mapping.name == "adaptive_global_zero_preserving"
        )
        integer_energy = np.asarray(matrix_energy(raw, adaptive.integer))
        correctly_scaled = SCRIPT._softmax_negative_energy(
            integer_energy, temperature=adaptive.nominal_scale
        )
        wrongly_unscaled = SCRIPT._softmax_negative_energy(
            integer_energy, temperature=1.0
        )
        np.testing.assert_allclose(correctly_scaled, target, atol=1e-15)
        self.assertGreater(
            0.5 * np.abs(wrongly_unscaled - target).sum(), 0.1
        )

    def test_d9_penalty_overflows_fixed_16_but_adaptive_fits(self):
        energy = SCRIPT._make_nine_value_stress_energy()
        _, _, matrix = SCRIPT._compile(energy, penalty=8.0)
        self.assertLess(np.rint(matrix * 16.0).min(), -128)
        mappings = {
            mapping.name: mapping
            for mapping in SCRIPT._make_mappings(matrix, fixed_scale=16.0)
        }
        self.assertNotIn("fixed_global_scale_16", mappings)
        adaptive = mappings["adaptive_global_zero_preserving"]
        self.assertGreaterEqual(adaptive.integer.min(), -128)
        self.assertLessEqual(adaptive.integer.max(), 127)
        self.assertTrue(np.all(adaptive.integer[matrix == 0] == 0))
        self.assertTrue(np.all(np.diag(adaptive.integer) == 0))

    def test_fixture_validation_fails_closed_on_checkpoint_mismatch(self):
        puzzle_text = "2....1.21.3.43.1"
        target_text = "2413314212344321"
        payload = {
            "status": "complete",
            "configuration": {
                "checkpoint_sha256": "a" * 64,
                "puzzles": 1,
                "clues": 8,
            },
            "training_audit": {"passed": True},
            "results": [
                {
                    "case_index": 0,
                    "puzzle": puzzle_text,
                    "puzzle_internal": parse_puzzle(puzzle_text).tolist(),
                    "target": target_text,
                    "target_internal": parse_puzzle(target_text).tolist(),
                    "matching_solution_count": 1,
                }
            ],
        }
        validated = SCRIPT._validate_result_fixture(
            payload,
            label="fixture",
            expected_cases=1,
            checkpoint_sha256="a" * 64,
        )
        self.assertEqual(len(validated), 1)
        with self.assertRaises(ValueError):
            SCRIPT._validate_result_fixture(
                payload,
                label="fixture",
                expected_cases=1,
                checkpoint_sha256="b" * 64,
            )
        payload["results"][0]["puzzle_internal"][0] = 0
        with self.assertRaises(ValueError):
            SCRIPT._validate_result_fixture(
                payload,
                label="fixture",
                expected_cases=1,
                checkpoint_sha256="a" * 64,
            )

    def test_small_end_to_end_state_space_has_exact_encoding_identity(self):
        energy = CategoricalEnergy(
            pair_costs=np.asarray(
                [[[0.0, 0.2], [-0.1, 0.05]]], dtype=np.float64
            ),
            unary=np.asarray([[0.1, -0.2], [0.05, 0.3]], dtype=np.float64),
            pairs=np.asarray([[0, 1]], dtype=np.int64),
        )
        states = SCRIPT._enumerate_categorical(2, 2)
        result = SCRIPT._run_state_space(
            name="unit-test",
            energy=energy,
            states=states,
            binary=encode_onehot(states, 2),
            state_features=states,
            penalty=2.0,
            fixed_scale=16.0,
            temperature=1.0,
            onehot_mask=None,
            mapping_names=("adaptive_global_zero_preserving",),
        )
        self.assertEqual(result["state_count"], 4)
        self.assertLess(
            result["reference_matrix"][
                "qubo_reference_identity_maximum_error"
            ],
            1e-12,
        )
        mapping = result["mappings"][0]
        self.assertEqual(
            mapping["oracle_temperature_distribution"][
                "temperature_selection_objective"
            ],
            "minimize_kl_target_to_candidate",
        )
        self.assertTrue(
            np.isfinite(
                mapping["nominal_temperature_distribution"]["metrics"][
                    "total_variation"
                ]
            )
        )


if __name__ == "__main__":
    unittest.main()
