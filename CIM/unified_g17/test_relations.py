"""Unit checks for the independent relationship experiments."""

import itertools
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from data import board, network
from graph_coloring_cim.graph import Graph
from relations import RelationGate, layout, load, predict
from relation_train import Problem, train
from support_fit import pool, contrast_inputs, frequency_loss
from solve import condition
import exchange


class RelationTests(unittest.TestCase):
    def test_order_and_relabeling(self):
        e = np.array([[0, 1, 1], [2, 0, 0], [1, 2, 2]])
        perm = np.array([2, 1, 0])
        other = e.copy()
        other[:, :2] = perm[other[:, :2]]
        net = RelationGate()
        torch.nn.init.normal_(net.net[-1].weight)

        def scores(edges, directed):
            geo = layout(network(Graph(3, edges), directed))
            s = np.zeros((9, 9))
            s[geo.ij] = net(*geo.tensors("cpu")).detach().numpy()
            return s + s.T

        ids = (3 * perm[:, None] + np.arange(3)).ravel()
        for flag in (False, True):
            np.testing.assert_allclose(
                scores(e, flag), scores(other, flag)[np.ix_(ids, ids)], atol=1e-5
            )
        flip = e.copy()
        flip[0, :2] = [1, 0]
        np.testing.assert_allclose(scores(e, False), scores(flip, False))
        self.assertFalse(np.allclose(scores(e, True), scores(flip, True)))

    def test_analytic_shuffle(self):
        rng = np.random.default_rng(6)
        p = Problem(board(2), np.array([[1, 0, 1, 0], [0, 1, 1, 1]]), rng, 2)
        ctx, t = pool([[p]], True)
        self.assertEqual(t[:, 0].sum(), 6)
        np.testing.assert_allclose(t[:, 1].sum(), 2)
        vals = np.concatenate(
            [
                np.asarray(list(itertools.permutations(row)))
                for row in [[1, 0, 1, 0], [0, 1, 1, 1]]
            ]
        )
        expected = (vals.T @ vals / len(vals))[p.geom.ij]
        np.testing.assert_allclose(
            t[t[:, 0] > 0, 2] / t[t[:, 0] > 0, 0], expected.mean(), atol=1e-7
        )
        model = RelationGate()
        contrast = contrast_inputs([[p]], "cpu")
        loss = frequency_loss(model, contrast)
        loss.backward()
        self.assertGreater(model.net[-1].weight.grad.norm().item(), 0.0)
        self.assertIsNone(model.alpha.grad)
        self.assertIsNone(model.beta.grad)

    def test_full_pairs_and_position(self):
        x = board(9, 9)
        a = layout(x)
        self.assertEqual(len(a.index), 265356)

        def labels(geo):
            return [
                int(geo.index[(geo.ij[0] == u) & (geo.ij[1] == v)].item())
                for u, v in ((0, 90), (180, 270))
            ]

        self.assertEqual(len(set(labels(a))), 2)
        self.assertEqual(len(set(labels(layout(x, False)))), 1)
        self.assertFalse(predict(RelationGate(), x).any())

    def test_exchange_moves(self):
        rng = np.random.default_rng(91)
        for size in (1, 6, 20, 48):
            for p in (0.0, 0.15, 0.6, 1.0):
                w = np.triu((rng.random((size, size)) < p).astype(np.uint8), 1)
                w += w.T
                fixed = np.full(size, -1)
                fixed[: size // 6] = 0
                if size > 1:
                    fixed[-1] = 1
                sites = np.arange(size) // 3
                x, n, upper, _ = exchange.solve(
                    w, fixed, sites, 2, attempts=3, moves=2000
                )
                self.assertLessEqual(n, upper)
                self.assertTrue(np.array_equal(x[fixed >= 0], fixed[fixed >= 0]))
                free, h, b = condition(w, fixed)
                self.assertEqual(x[free] @ h @ x[free], 0)
                self.assertEqual(x[free] @ b, 0)
                self.assertEqual(x[free].sum(), n)
                if size == 6:
                    states = np.array(list(itertools.product((0, 1), repeat=len(free))))
                    feasible = ((states @ h * states).sum(1) + states @ b) == 0
                    self.assertLessEqual(states[feasible].sum(1).max(), upper)

    def test_checkpoint_without_count_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            train("color", 17, 2, "balanced_bm", Path(tmp), "cpu", chains=2, keep=1)
            net, cfg = load(Path(tmp) / "color-balanced_bm-17/final.pt")
            self.assertEqual(cfg["params"], 4378)
            self.assertFalse(hasattr(net, "counts"))
            self.assertEqual(predict(net, board(3, 3)).size, 351)


if __name__ == "__main__":
    unittest.main()
