"""Training, conditional energy, exact labels, symmetry and local search."""

import unittest

import numpy as np
from scipy.special import logsumexp
from band import optima
from inference import sample
from instances import states, exact_labels, er, grade, TASKS, planted
from model import statistics, binary_energy, FullBM, codebook, validate
from export_cim import compile_graph


class GraphTests(unittest.TestCase):
    def test_gradient_and_batch_normalizers(self):
        rng = np.random.default_rng(77)
        bank = [statistics(er(n, 0.3, rng), states(n)) for n in (4, 7, 8)]
        pos = np.stack([f[2] for f in bank])
        bm = FullBM(bank, pos)
        theta = rng.normal(0, 0.6, 5)

        def loss(w):
            return np.mean([p @ w + logsumexp(-f @ w) for f, p in zip(bank, pos)])

        actual, grad = bm.phase(theta)
        self.assertAlmostEqual(actual, loss(theta))
        dx = 1e-5
        ref = [(loss(theta + d) - loss(theta - d)) / (2 * dx) for d in dx * np.eye(5)]
        np.testing.assert_allclose(grad, ref, atol=1e-8)
        q = codebook()[::641]
        np.testing.assert_allclose(
            bm.normalizers(q) + q @ bm.pos, [loss(w) for w in q], atol=1e-12
        )

    def test_arbitrary_pair_tables_and_permutation(self):
        rng = np.random.default_rng(285)
        x = states(7).astype(int)
        a = er(7, 0.55, rng)
        theta = rng.integers(-5, 5, size=5)
        c, b, k = binary_energy(a, theta)
        e = statistics(a, x) @ theta
        np.testing.assert_array_equal(e, c + x @ b + 0.5 * ((x @ k) * x).sum(1))
        order = rng.permutation(7)
        np.testing.assert_array_equal(
            e, statistics(a[order][:, order], x[:, order]) @ theta
        )

    def test_signed_free_energy_to_spins(self):
        rng = np.random.default_rng(285)
        x = states(6).astype(int)
        a = er(6, 0.55, rng)
        for theta in [
            np.zeros(5),
            [0, 0, 0, -3, -3],
            *rng.integers(-8, 9, size=(8, 5)),
        ]:
            m, scale, offset, r = compile_graph(a, theta)
            spins = np.column_stack((2 * x - 1, np.ones((len(x), r), int)))
            expected = statistics(a, x) @ theta
            for sign in (-1, 1):
                y = sign * spins
                np.testing.assert_allclose(
                    offset - ((y @ m) * y).sum(1) / scale, expected, atol=1e-9
                )

    def test_split_field_export(self):
        n = 192
        a = 1 - np.eye(n, dtype=int)
        m, _, _, r = compile_graph(a, [-4, 0, 0, 0, 8])
        self.assertGreater(r, 1)
        self.assertEqual(len(m), n + r)
        with self.assertRaises(OverflowError):
            compile_graph(a, [-4, 0, 0, 0, 8], capacity=n)

    def test_centering_preserves_sampler(self):
        rng = np.random.default_rng(687)
        a = er(18, 0.17, rng)
        init = rng.integers(2, size=(8, 18))
        for t in [[-4, 0, 8, 0, 0], [1, -2, 1, 3, 4], [0, 0, 0, 8, 8]]:
            _, b, k = binary_energy(a, t)
            temp = np.geomspace(10, 0.2, 50)
            a1 = sample(b, k, init, temp, 27, common=0.0)
            a2 = sample(b, k, init, temp, 27, common=8.0)
            for y, z in zip(a1, a2):
                np.testing.assert_array_equal(y, z)

    def test_temperature_one_conditional(self):
        rng = np.random.default_rng(70)
        a = er(4, 0.5, rng)
        theta = np.array([0.2, 0.1, 0.2, -0.1, 0.3])
        x = states(4).astype(int)
        _, b, k = binary_energy(a, theta)
        y, _, _ = sample(b, k, np.zeros((20000, 4), int), np.ones(16), 31)
        counts = np.bincount(y @ (2 ** np.arange(4)), minlength=16)
        prob = np.exp(-statistics(a, x) @ theta)
        self.assertLess(0.5 * abs(counts / len(y) - prob / prob.sum()).sum(), 0.035)

    def test_all_task_labels(self):
        rng = np.random.default_rng(2026)
        for a in (np.zeros((5, 5), int), 1 - np.eye(5, dtype=int), er(7, 0.51, rng)):
            y, values = exact_labels(a, rng)
            for t in TASKS:
                feasible = [
                    v for ok, v in (grade(a, x, t) for x in states(len(a))) if ok
                ]
                self.assertEqual(values[t], (min if t == "cover" else max)(feasible))
                self.assertEqual(grade(a, y[t], t), (True, values[t]))

    def test_distinct_graph_certificates(self):
        rng = np.random.default_rng(59)
        for n in (8, 12):
            a, v = planted(n, 4, 3, rng)
            self.assertEqual(exact_labels(a, rng)[1], v)
            for w in (1, 4, 7):
                a = np.tril(np.triu(er(n, 0.5, rng), -w), w)
                self.assertEqual(optima(a, w, 0), exact_labels(a, rng)[1])
                self.assertEqual(
                    optima(a, w, 1), exact_labels(1 - a - np.eye(n, dtype=int), rng)[1]
                )

    def test_invalid_graph(self):
        for a in (np.eye(3), np.ones((2, 4)), np.array([[0, 1], [0, 0]])):
            with self.assertRaises(ValueError):
                validate(a)


if __name__ == "__main__":
    unittest.main()
