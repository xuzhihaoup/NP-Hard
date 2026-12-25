"""Small end-to-end encoding checks using synthetic rows only, without SDK calls."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real_cim import BITS, Graph, analyze, compile_int8, extend, to_qubo


class RealResultTests(unittest.TestCase):
    def setUp(self):
        self.g = Graph(3, [[0, 1, 0], [1, 2, 0], [0, 2, 0]])
        k = np.eye(3)[None, :, :]
        b = np.zeros(3)
        self.f, self.ext, p = extend(self.g, b, k)
        enc, self.matrix, scale = compile_int8(to_qubo(self.g, b, k, p))
        self.plan = dict(task="standard", offset=enc.offset, scale=scale)

    def decode(self, rows):
        return analyze(
            self.plan,
            self.g,
            self.matrix,
            np.array(rows, dtype=np.int8),
            self.f,
            self.ext,
        )

    def test_full_batch_order_and_global_flip(self):
        valid = np.r_[BITS[[2, 1, 0]].ravel() * 2 - 1, np.ones(4)]
        invalid = np.r_[BITS[[3, 1, 1]].ravel() * 2 - 1, np.ones(4)]
        defect = valid.copy()
        defect[-1] = -1
        a = self.decode([invalid, -valid, valid, defect])
        self.assertEqual(
            [
                a[k]
                for k in (
                    "returned",
                    "aligned",
                    "decoded",
                    "valid_rows",
                    "unique_valid",
                )
            ],
            [4, 3, 2, 2, 1],
        )
        self.assertEqual(a["selected_row"], 1)
        self.assertEqual(a["colors"], [2, 1, 0])
        self.assertTrue(a["solved"])

    def test_failure_not_repaired(self):
        conflict = np.r_[BITS[[1, 1, 0]].ravel() * 2 - 1, np.ones(4)]
        a = self.decode([conflict])
        self.assertEqual(a["violations"], 1)
        self.assertEqual(a["energy"], 1)
        self.assertFalse(a["solved"])
        conflict[-1] = -1
        defect = self.decode([conflict])
        self.assertIsNone(defect["colors"])
        self.assertFalse(defect["solved"])
        illegal = self.decode([np.ones(10)])
        self.assertEqual(illegal["invalid_codes"], 3)
        self.assertIsNone(illegal["violations"])
        self.assertFalse(illegal["solved"])
