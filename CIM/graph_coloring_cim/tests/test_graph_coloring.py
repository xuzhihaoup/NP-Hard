"""Local tests, no checkpoint or remote services required."""
# ruff: noqa: E402
# 项目间共享编码模块，先将仓库内的 src 目录加入路径，再导入本地包。

import sys
from pathlib import Path
import unittest

import numpy as np

root = Path(__file__).resolve().parents[1]
for p in (root, root.parent / "cram4x4_cim", root.parent / "cram9x9_cim"):
    sys.path.insert(0, str(p / "src"))

from graph_coloring_cim.graph import Graph, planted, merge, violations
from graph_coloring_cim.model import project, unpack, moments
from graph_coloring_cim.sampling import energy, Sampler
from graph_coloring_cim.audit import states, boltzmann, gradient_check
from graph_coloring_cim.encoding import BITS, extend, to_qubo, compile_int8


class GraphTests(unittest.TestCase):
    def test_graph_generation(self):
        for task in ("standard", "typed"):
            g, x = planted(task, 10, 5, 44)
            h, y = merge([(g, x), (g, x)])
            self.assertEqual(violations(task, h, y), 0)
            self.assertEqual(len(h.edges), 50)
            self.assertEqual(h.n, 20)
        with self.assertRaises(ValueError):
            Graph(3, [[0, 1, 1], [1, 0, 0]])

    def test_exact_gradient(self):
        g, y = planted("typed", 6, 3, 93)
        theta = np.random.default_rng(33).normal(0, 0.3, size=30)
        x = states(6, 3)
        error = gradient_check(g, x, theta, (x == y).all(1))
        self.assertLess(error, 1e-6)
        b, tables = unpack(theta)
        value = energy(g, np.tile(b, (6, 1)), tables, x)
        self.assertAlmostEqual(moments(g, x, 3) @ theta, value.mean())

    def test_qubo_with_asymmetric_tables(self):
        rng = np.random.default_rng(35)
        for rep in range(5):
            g, _ = planted("typed", 5, 2, rep)
            b, K = unpack(rng.normal(size=30))
            f, ext, penalty = extend(g, b, K)
            q = to_qubo(g, b, K, penalty)
            x = states(5, 4)
            e = energy(g, f, ext, x)
            np.testing.assert_allclose(
                q.energy(BITS[x].reshape(len(x), -1)), e, atol=1e-10
            )
            # 将所有 11 同时改为 00 后至少下降非法码个数。
            fixed = energy(g, f, ext, np.where(x == 3, 0, x))
            self.assertTrue(np.all(e - fixed + 1e-10 >= (x == 3).sum(1)))

    def test_int8_and_reference(self):
        g, _ = planted("typed", 6, 3, 45)
        b, K = project(np.random.default_rng(12).normal(size=30))
        f, ext, pen = extend(g, b, K)
        q = to_qubo(g, b, K, pen)
        enc, M, scale = compile_int8(q)
        self.assertEqual(M.shape, (16, 16))
        x = states(6, 4)
        s = np.column_stack((2 * BITS[x].reshape(len(x), -1) - 1, np.ones((len(x), 4))))
        e = energy(g, f, ext, x)
        np.testing.assert_allclose(enc.offset - ((s @ M) * s).sum(1) / scale, e)
        np.testing.assert_allclose(enc.energy(-s), e)

    def test_sampler_both_directions(self):
        g = Graph(2, [[1, 0, 0]])
        rng = np.random.default_rng(5)
        for q in (3, 4):
            f = rng.normal(0, 0.2, (2, q))
            K = rng.normal(0, 0.5, (1, q, q))
            init = rng.integers(q, size=(64, 2))
            tail, best, hist = Sampler(g).run(f, K, init, np.ones(1020), 45, 1000)
            counts = np.bincount(
                hist[:, :, 0].ravel() + q * hist[:, :, 1].ravel(), minlength=q * q
            )
            ref = boltzmann(energy(g, f, K, states(2, q)))
            np.testing.assert_allclose(counts / counts.sum(), ref, atol=0.007)
            np.testing.assert_array_equal(hist[-1], tail)
            self.assertTrue(
                (energy(g, f, K, best) <= energy(g, f, K, init) + 1e-8).all()
            )

    def test_one_type_no_predefined_gate(self):
        theta = np.zeros(12)
        self.assertFalse(project(theta)[1].any())
        theta[4] = 1
        self.assertEqual(project(theta)[1][0, 0, 1], 1)
        self.assertEqual(project(theta)[1].sum(), 1)
