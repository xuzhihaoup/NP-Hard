"""Regression tests for continuous energy, Gibbs scores and the physical matrix."""

from itertools import product
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import torch

from bit_bm import BitBM, Polynomial
from continuous_eval import compile_int8, from_int8, best_of_chains, describe


class ContinuousTest(TestCase):
    def test_checkpoint_paths_do_not_alias(self):
        from continuous_device import paths

        early, early_run = paths(400)
        late, late_run = paths(1000)
        self.assertEqual(early.name, "float4-400-sudoku-17")
        self.assertEqual(late.name, "float4-1000-sudoku-17")
        self.assertNotEqual(early_run, late_run)
        with self.assertRaises(ValueError):
            paths(17)

    def test_integer_ground_energy_against_enumeration(self):
        from continuous_optimum import minimize_block

        rng = np.random.default_rng(400)
        states = np.array(list(product((-1, 1), repeat=7)))
        for _ in range(5):
            m = np.triu(rng.integers(-7, 1, size=(7, 7)), 1)
            m[:-1, -1] = rng.integers(-23, 10, size=6)
            m += m.T.copy()
            _, energy, bound = minimize_block(m)
            self.assertEqual(energy, (-((states @ m) * states).sum(1)).min())
            self.assertAlmostEqual(energy, bound)

    def test_only_rounding_is_removed(self):
        float_net = BitBM(4, "continuous", 4)
        with torch.no_grad():
            float_net.logits.copy_(torch.tensor([-0.22, 0.0, 0.025, 0.61]))
            float_net.unary.fill_(-0.32)
        discrete = BitBM(4, "multilevel", 4)
        discrete.load_state_dict(float_net.state_dict())
        b, w = float_net()
        unit = torch.nn.functional.softplus(float_net.log_unit)
        torch.testing.assert_close(b / unit, 4 * float_net.unary.tanh())
        torch.testing.assert_close(w / unit, (8 * float_net.logits.tanh()).clamp_min(0))
        self.assertGreater(w[2].item(), 0)
        self.assertLess(w[2].item(), 0.5 * unit.item())
        db, dw = discrete()
        torch.testing.assert_close((w / unit).round(), dw / unit)
        torch.testing.assert_close((b / unit).round(), db / unit)
        (b + w.sum()).backward()
        (db + dw.sum()).backward()
        torch.testing.assert_close(float_net.logits.grad, discrete.logits.grad)
        torch.testing.assert_close(float_net.unary.grad, discrete.unary.grad)

    def test_quantized_conditioning_and_both_gauges(self):
        f = Polynomial(
            np.array([-1.3, -1.3, -1.3, -1.3, -1.3]),
            np.array([[0, 1], [0, 2], [1, 4], [2, 3], [3, 4]]),
            np.array([0.4, 2.8, 1.9, 2.56, 0.003]),
            1.345,
        )
        evidence = np.array([-1, 1, -1, -1, -1])
        g, free = f.condition(evidence)
        unit = 0.418
        mat, scale, offset = compile_int8(g, unit)
        self.assertTrue(-128 <= mat.min() and mat.max() <= 127)
        self.assertEqual(mat[0, 2], 0)
        self.assertEqual(mat[2, 3], 0)
        rev = from_int8(mat)
        y = np.array(list(product((0, 1), repeat=len(free))))
        full = np.tile(evidence, (len(y), 1))
        full[:, free] = y
        np.testing.assert_allclose(f.score(full), g.score(y))
        for sign in (1, -1):
            s = sign * np.column_stack((2 * y - 1, np.ones(len(y), int)))
            physical = -((s @ mat) * s).sum(1)
            np.testing.assert_array_equal(rev.score(y), physical)
        self.assertGreater(
            np.abs(offset + rev.score(y) / scale - g.score(y) / unit).max(), 0
        )
        self.assertEqual(len(rev.pairs), 2)

    def test_argmin_preserves_fractional_scores(self):
        f = Polynomial(np.array([-0.043]), np.empty((0, 2), int), np.empty(0))
        init = np.array([[0], [1]], np.uint8)
        with patch.object(f, "sample", return_value=(init, init)):
            np.testing.assert_array_equal(best_of_chains(f, init, 1.0, 3, 1), [1])

    def test_invalid_is_not_repaired(self):
        bits = np.zeros(729, dtype=int)
        bits[:2] = 1
        row = describe(bits, np.full(81, -1))
        self.assertFalse(row["valid"])
        self.assertEqual((row["multi"], row["missing"]), (1, 80))
        self.assertEqual(row["active"], [0, 1])
