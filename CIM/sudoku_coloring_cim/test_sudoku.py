"""Standalone non-hardware checks. Run via bash run.sh -m unittest."""

import unittest
import numpy as np
from compact import compile_board, decode
from train import PAIRS, graph_of, moments, params, given_edges
from evaluate import conditional
from graph_coloring_cim.sampling import Sampler, energy
from graph_coloring_cim.graph import Graph
from graph_coloring_cim.encoding import compile_int8


class SudokuTests(unittest.TestCase):
    def test_moments(self):
        rng = np.random.default_rng(73)
        x = rng.integers(9, size=(20, 81))
        for mode in ("shared", "blind", "nonnegative"):
            stats = moments(x, PAIRS, mode)
            theta = rng.normal(size=len(stats))
            if mode == "shared":
                k = theta[9:].reshape(9, 9)
                k[:] = (k + k.T) / 2
            b, K = params(theta, mode)
            self.assertAlmostEqual(
                theta @ stats, energy(graph_of(PAIRS, mode), b, K, x).mean()
            )

    def test_nine_state_sampler(self):
        g = Graph(2, [[1, 0, 0]])
        rng = np.random.default_rng(5)
        b = rng.normal(0, 0.2, (2, 9))
        k = rng.normal(0, 0.4, (1, 9, 9))
        x = np.indices((9, 9)).reshape(2, -1).T
        prob = np.exp(-energy(g, b, k, x))
        _, _, samples = Sampler(g).run(
            b, k, rng.integers(9, size=(64, 2)), np.ones(2100), 4, 2000
        )
        counts = np.bincount(samples.reshape(-1, 2) @ np.array([9, 1]), minlength=81)
        np.testing.assert_allclose(counts / counts.sum(), prob / prob.sum(), atol=0.003)

    def test_clamping(self):
        rng = np.random.default_rng(11)
        g = graph_of(PAIRS, "blind")
        k = rng.normal(size=(len(PAIRS), 9, 9))
        b = rng.normal(size=(81, 9))
        given = rng.integers(-1, 9, size=81)
        free, h, cond, const = conditional(g, b, k, given)
        full = np.tile(given, (16, 1))
        full[:, free] = rng.integers(9, size=(16, len(free)))
        np.testing.assert_allclose(
            energy(g, b, k, full), energy(h, cond, k, full[:, free]) + const
        )

    def test_compression(self):
        # 任意对立的两个自由格，其余位置固定。完整枚举每种二进制模式。
        pairs = np.array([[0, 1]] + [[i, j] for i in [0, 1] for j in range(2, 8)])
        given = np.zeros(81, dtype=int)
        given[:2] = -1
        given[2:8] = np.arange(6)
        q, base, cell, digit = compile_board(given, pairs, np.eye(9))
        self.assertEqual(len(cell), 4)
        enc, m, scale = compile_int8(q)
        for code in range(16):
            bits = (code >> np.arange(4)) & 1
            x = decode(bits, base, cell, digit)
            e = q.energy(bits)
            if x is None:
                self.assertGreater(e, 0)
            else:
                self.assertEqual(e, int(x[0] == x[1]))
            spin = np.r_[bits * 2 - 1, np.ones(4)]
            self.assertEqual(e, enc.offset - spin @ m @ spin / scale)
        # 无线索的 81 格都保留 9 个数字。
        q, _, cell, _ = compile_board(np.full(81, -1), given_edges(), np.eye(9))
        self.assertEqual(len(cell), 648)
