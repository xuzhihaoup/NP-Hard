"""Offline tests for the 1000-spin readout. No SDK requests, data or weights."""

import unittest
from unittest.mock import patch
import numpy as np
from hardware import sha
from hardware_review import encode, decode, costs, summarize, onehot_neighborhood


class TestReadout(unittest.TestCase):
    def test_onehot_neighborhood(self):
        x = np.array([8, 0, 2])
        fixed = np.array([-1, -1, 2])
        k = np.zeros((22, 22), dtype=np.int16)
        k[0, 18] = k[18, 0] = 1
        result = onehot_neighborhood(x, fixed, k)
        self.assertEqual(result["digit_changes"], 16)
        self.assertEqual(result["lower"], 1)
        self.assertEqual(result["tied"], 15)
        self.assertEqual(result["min_digit_delta"], -4)
        self.assertEqual(result["min_single_spin_delta"], -4)

    def test_onehot_full_alphabet_and_faults(self):
        x = np.arange(9)
        fixed = np.full(9, -1)
        s = encode(x, fixed, 9, onehot=True)
        self.assertEqual(s.shape, (85,))
        missing = s.copy()
        missing[0] = -1
        multiple = s.copy()
        multiple[1] = 1
        defect = s.copy()
        defect[-2] = -1
        y, aligned, invalid, good = decode(
            np.stack([s, -s, missing, multiple, defect]), fixed, 9, onehot=True
        )
        np.testing.assert_array_equal(y[:2], [x, x])
        np.testing.assert_array_equal(good, [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(invalid[:4], [0, 0, 1, 1])
        np.testing.assert_array_equal(aligned, [1, 1, 1, 1, 0])
        self.assertTrue(np.all(y[2:] == -1))

    def test_compact_codes_and_global_flip(self):
        for d in (3, 9):
            x = np.arange(d)
            fixed = np.full(d, -1)
            fixed[-1] = d - 1
            s = encode(x, fixed, d)
            defect = s.copy()
            defect[-1] = -1
            bad_code = s.copy()
            bad_code[:2] = 1
            y, aligned, invalid, good = decode(
                np.stack([s, -s, bad_code, defect]), fixed, d
            )
            np.testing.assert_array_equal(y[:2], [x, x])
            np.testing.assert_array_equal(aligned, [1, 1, 1, 0])
            np.testing.assert_array_equal(invalid, [0, 0, 1, 0])
            np.testing.assert_array_equal(good, [1, 1, 0, 0])
            self.assertTrue(np.all(y[2:, :-1] == -1))

    def test_wide_accumulator(self):
        m = np.full((1000, 1000), -128, dtype=np.int16)
        np.fill_diagonal(m, 0)
        self.assertEqual(costs(np.ones((1, 1000), dtype=np.int8), m)[0], 127872000)

    def test_do_not_select_by_legality(self):
        # Synthetic Ising matrix deliberately prefers the illegal assignment.
        m = np.zeros((8, 8), dtype=np.int16)
        m[0, 2] = m[2, 0] = 1
        fixed = np.array([-1, -1])
        rows = np.stack(
            [encode(np.array(x), fixed, 3) for x in ([0, 0], [0, 1], [0, 2])]
        )
        problem = ("tiny", np.array([[0, 1]]), np.zeros((1, 3, 3)), fixed, "ck")
        info = dict(name="tiny", matrix_sha256=sha(m), checkpoint_sha256="ck")
        with (
            patch("hardware_review.compile_check", return_value=({}, m)),
            patch("hardware_review.reference", return_value=None),
        ):
            result = summarize("color", info, m, rows, problem)
        self.assertEqual(result["ties"], 2)
        self.assertEqual(result["selected_row"], 0)
        self.assertEqual(result["legal"], 2)
        self.assertFalse(result["selected_valid"])


if __name__ == "__main__":
    unittest.main()
