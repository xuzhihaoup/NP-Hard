"""Offline unit tests for one-reference gauge decoding and submission isolation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from bit_device_review import decode
from hardware import submit_matrix


class ReadoutTests(unittest.TestCase):
    def test_unknown_held_and_multiselect(self):
        given = np.array([-1, 8, -1, -1])
        bits = np.zeros((3, 9), dtype=int)
        bits[0, 0] = 1
        bits[2, [4, 6]] = 1
        s = np.r_[2 * bits.ravel() - 1, 1]
        rows = np.array([s, -s])
        y, x, n = decode(rows, given)
        np.testing.assert_array_equal(x, [[0, 8, -1, -1], [0, 8, -1, -1]])
        np.testing.assert_array_equal(n, [[1, 1, 0, 2], [1, 1, 0, 2]])
        np.testing.assert_array_equal(y[0], y[1])
        np.testing.assert_array_equal(y[0].reshape(4, 9)[[0, 2, 3]], bits)
        with self.assertRaises(ValueError):
            decode(rows[:, :-1], given)

    def test_repeat_call_uses_saved_result(self):
        with TemporaryDirectory() as tmp, patch("hardware.KaiwuBackend") as sdk:
            instance = sdk.return_value
            instance.solve.return_value = np.array([[1, -1]], dtype=np.int8)
            instance.solve_records = [{}]
            dest = Path(tmp) / "sampling"
            for _ in range(2):
                submit_matrix(
                    dest,
                    "offline",
                    "sampling",
                    np.array([[0, -1], [-1, 0]], dtype=np.int16),
                    500,
                )
            instance.solve.assert_called_once()
            self.assertEqual(instance.solve.call_args.args[0].sample_number, 500)
            self.assertTrue((dest / "raw.npz").exists())


if __name__ == "__main__":
    unittest.main()
