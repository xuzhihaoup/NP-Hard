import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_real_perturbed_distribution.py"


def _load_script():
    name = "run_real_perturbed_distribution"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script()


class RealPerturbedDistributionOfflineTests(unittest.TestCase):
    def test_state_enumeration_is_big_endian_and_complete(self):
        state_ids, binary, raw = SCRIPT._enumerate_states()
        self.assertEqual(binary.shape, (4096, 12))
        self.assertEqual(raw.shape, (4096, 13))
        np.testing.assert_array_equal(state_ids, np.arange(4096))
        np.testing.assert_array_equal(binary[0], 0)
        np.testing.assert_array_equal(binary[-1], 1)
        self.assertEqual(binary[1, -1], 1)
        self.assertEqual(binary[2048, 0], 1)
        np.testing.assert_array_equal(raw[:, -1], 1)

    def test_common_mapping_preserves_zeros_and_signed_int8_range(self):
        bank = np.zeros((3, 13, 13), dtype=np.float64)
        bank[0, 0, 1] = bank[0, 1, 0] = -4.0
        bank[1, 2, 3] = bank[1, 3, 2] = 2.0
        bank[2, 5, 12] = bank[2, 12, 5] = 0.01
        bank[2, 0, 1] = bank[2, 1, 0] = -1.0
        scale = SCRIPT._common_zero_preserving_scale(bank)
        integer = SCRIPT._quantize_bank(bank, scale)

        self.assertAlmostEqual(scale, 32.0)
        self.assertEqual(int(integer.min()), -128)
        self.assertLessEqual(int(integer.max()), 127)
        np.testing.assert_array_equal(integer[bank == 0], 0)
        for matrix in integer:
            np.testing.assert_array_equal(matrix, matrix.T)
            np.testing.assert_array_equal(np.diag(matrix), 0)

    def test_independent_factor_perturbations_are_reproducible(self):
        from cram4x4_cim.encoding import IsingEnergy

        base = IsingEnergy(np.zeros(12), np.zeros((12, 12)))
        first, fingerprints_first = SCRIPT._generate_float_bank(
            base,
            perturbations=8,
            seed=17,
            unary_scale=0.225,
            pairwise_scale=0.725,
        )
        second, fingerprints_second = SCRIPT._generate_float_bank(
            base,
            perturbations=8,
            seed=17,
            unary_scale=0.225,
            pairwise_scale=0.725,
        )

        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(fingerprints_first, fingerprints_second)
        self.assertEqual(len({_hash.tobytes() for _hash in fingerprints_first}), 8)
        self.assertFalse(np.array_equal(first[0], first[1]))
        # Reference spin is encoded only through the last row/column and is
        # never itself included in the factor perturbation loop.
        np.testing.assert_array_equal(np.diagonal(first, axis1=1, axis2=2), 0)

    def test_5000_blocks_make_66_tasks_without_cross_block_edges(self):
        bank = np.zeros((5000, 13, 13), dtype=np.int16)
        bank[:, 0, 1] = 1
        bank[:, 1, 0] = 1
        with tempfile.TemporaryDirectory() as temporary:
            tasks = SCRIPT._build_tasks(
                bank,
                inputs=Path(temporary),
                run_id="unit_test",
            )
            self.assertEqual(len(tasks), 66)
            self.assertEqual(tasks[0]["blocks"], 76)
            self.assertEqual(tasks[0]["packed_spins"], 988)
            self.assertEqual(tasks[-1]["blocks"], 60)
            self.assertEqual(tasks[-1]["packed_spins"], 780)
            self.assertEqual(tasks[-1]["perturbation_stop"], 5000)
            packed = np.load(tasks[0]["packed_path"], allow_pickle=False)
            self.assertEqual(np.count_nonzero(packed), 76 * 2)

    def test_hardware_selection_casts_exactly_one_vote_per_block(self):
        _, binary, raw_states = SCRIPT._enumerate_states()
        left, right, features = SCRIPT._upper_features(raw_states)
        targets = np.asarray([0, 4095], dtype=np.int32)
        integer_bank = np.zeros((2, 13, 13), dtype=np.int16)
        for block, target in enumerate(targets):
            desired = raw_states[target, :12]
            integer_bank[block, :12, 12] = desired
            integer_bank[block, 12, :12] = desired
        float_bank = integer_bank.astype(np.float64)
        exact = SCRIPT._exact_winners(
            float_bank,
            integer_bank,
            features,
            left,
            right,
        )
        np.testing.assert_array_equal(exact["integer_winner"], targets)

        # Two packed returned rows.  Each block sees its target and one bad
        # state.  These rows are candidate search only; the output has 2 votes,
        # not 4 raw rows-as-votes.
        raw = np.empty((2, 26), dtype=np.int8)
        raw[:, :13] = raw_states[[0, 4095]]
        raw[:, 13:] = raw_states[[0, 4095]]
        task = {
            "task_index": 0,
            "perturbation_start": 0,
            "perturbation_stop": 2,
            "packed_spins": 26,
            "slices": [[0, 13], [13, 26]],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "raw.npz"
            np.savez_compressed(
                path,
                raw_spins=raw,
                perturbation_ids=np.asarray([0, 1], dtype=np.int32),
            )
            selected, audits = SCRIPT._select_hardware_winners(
                [path],
                [task],
                float_bank,
                integer_bank,
                exact["integer_winner"],
                exact["integer_ground_energy"],
                features,
                left,
                right,
            )

        np.testing.assert_array_equal(selected["winner"], targets)
        np.testing.assert_array_equal(selected["objective_hit"], True)
        self.assertEqual(int(SCRIPT._histogram(selected["winner"]).sum()), 1)
        self.assertEqual(audits[0]["blocks"], 2)
        self.assertEqual(audits[0]["returned_rows"], 2)


if __name__ == "__main__":
    unittest.main()
