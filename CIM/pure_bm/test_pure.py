"""Fast CPU checks, no downloaded boards or saved weights required."""

import unittest
import sys
from itertools import product
import numpy as np
import torch

from train import CIM, PairBM, Graph, Sampler, moments, smoothstep
from search import minimize, beam, low_energy
from cases import synthetic, judge

sys.path.insert(0, str(CIM))
from bm_cim_core import phase_surrogate, energy


class Tests(unittest.TestCase):
    def test_moment_gradient(self):
        # Non-symmetric pair tables, a shared edge type and repeated samples.
        graph = Graph(4, [[0, 1, 0], [2, 1, 1], [3, 2, 0]])
        pos = np.array([[1, 2, 0, 1], [0, 0, 2, 1]])
        neg = np.array([[0, 1, 2, 2], [0, 1, 2, 2], [1, 1, 1, 0]])
        ij = torch.from_numpy(graph.edges[:, :2])
        k = torch.randn(2, 3, 3, dtype=torch.double, requires_grad=True)
        u = torch.zeros(4, 3, dtype=torch.double)
        a = phase_surrogate(
            torch.from_numpy(pos), torch.from_numpy(neg), u, ij, k[graph.edges[:, 2]]
        )
        b = ((moments(graph, pos, 3, 2) - moments(graph, neg, 3, 2)) * k).sum()
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(
            torch.autograd.grad(a, k)[0], torch.autograd.grad(b, k)[0]
        )

    def test_true_gradient_and_native_sampling(self):
        torch.manual_seed(42)
        graph = Graph(3, [[0, 1, 0], [2, 1, 1], [0, 2, 2]])
        model = PairBM("graph")
        with torch.no_grad():
            model.colors.normal_(0, 0.2)
        all_x = torch.tensor(list(product(range(3), repeat=3)))
        fixed = all_x[[2, 5, 7]]
        b = torch.zeros((3, 3), dtype=torch.double)
        pairs = torch.from_numpy(graph.edges[:, :2])
        k = model(3)
        e = energy(all_x, b, pairs, k)
        nll = e[[2, 5, 7]].mean() + torch.logsumexp(-e, 0)
        p = torch.softmax(-e.detach(), dim=0)
        proxy = phase_surrogate(fixed, all_x, b, pairs, k, weights=p)
        g = torch.autograd.grad(nll, model.colors, retain_graph=True)[0]
        torch.testing.assert_close(g, torch.autograd.grad(proxy, model.colors)[0])
        _, _, history = Sampler(graph).run(
            b.numpy(),
            k.detach().numpy(),
            np.zeros((128, 3)),
            np.ones(1050),
            seed=17,
            keep=1000,
        )
        counts = np.bincount(history.reshape(-1, 3) @ [9, 3, 1], minlength=27)
        tv = 0.5 * np.abs(counts / counts.sum() - p.numpy()).sum()
        self.assertLess(tv, 0.02)
        print(f"3-node exact vs empirical TV={tv:.6f}")

    def test_smooth_link(self):
        z = torch.tensor(
            [-5.0, -1.0, 0.5, 2.0, 5.0], dtype=torch.double, requires_grad=True
        )
        self.assertTrue(torch.autograd.gradcheck(smoothstep, (z,)))
        torch.manual_seed(17)
        model = PairBM("smooth")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 66)
        self.assertTrue(torch.all(model(4) == model(4)[0, 0, 0]))
        k = model(16)
        self.assertEqual(k.shape, (32640, 16, 16))

    def test_variable_domain(self):
        g = Graph(2, [[0, 1, 0]])
        for d in (3, 4, 9, 16):
            tails, _, _ = Sampler(g).run(
                np.zeros((2, d)),
                np.zeros((1, d, d)),
                np.zeros((128, 2)),
                np.ones(3),
                seed=42,
            )
            self.assertEqual(set(np.unique(tails)), set(range(d)))

    def test_search_against_enumeration(self):
        rng = np.random.default_rng(3)
        n = 5
        i, j = np.triu_indices(n, 1)
        w = rng.random(len(i))
        v = rng.normal(size=(3, 3))
        v = v + v.T
        given = np.array([-1, 2, -1, 0, -1])
        candidates = np.array(
            [[a, 2, b, 0, c] for a, b, c in product(range(3), repeat=3)]
        )
        exact = (v[candidates[:, i], candidates[:, j]] @ w).min()
        x, cost = beam(w, v, given, 128)
        self.assertAlmostEqual(exact, cost)
        self.assertEqual(x[1], 2)
        g = Graph(n, np.column_stack((i, j, np.arange(len(i)))))
        k = rng.random((len(i), 3, 3))
        for seed in range(6):
            x, cost = minimize(g, w, k, given, seed, chains=4, moves=1000)
            self.assertAlmostEqual(cost, float(w @ k[np.arange(len(i)), x[i], x[j]]))
        # Deliberately use a non-Sudoku binary energy to test cutoffs.
        a = np.array([[1.0, 0.0], [0.0, 1.0]])
        x, cost, _ = low_energy([1, 1, 1], a, [-1, -1, -1])
        self.assertIsNone(x)
        x, cost, _ = low_energy([1, 0, 1], a, [0, -1, -1])
        np.testing.assert_array_equal(x, [0, 1, 0])
        self.assertEqual(cost, 0.0)

    def test_judge(self):
        for d in (4, 16):
            given, x = synthetic(d, 2)
            self.assertTrue(judge(x, given, d))
            self.assertFalse(judge(np.zeros_like(x), given, d))


if __name__ == "__main__":
    unittest.main()
