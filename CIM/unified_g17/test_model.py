import unittest
import torch
import numpy as np
from graph_coloring_cim.graph import Graph
from data import board, network
from model import Gate, describe, predict, upper_to_matrix
from sampler import sample
from solve import condition, compile_matrix, integer_unit
from audit import fixtures, tiny_check
from evaluation import target
from train import moments


class Checks(unittest.TestCase):
    def test_training_isolation(self):
        from unittest.mock import patch
        from train import groups_for
        import data

        for name in data.FAMILIES:
            with patch("train.positives", wraps=data.positives) as loader:
                groups = groups_for(name, "full", 17, 2, "cpu")
                loader.assert_called_once_with(name)
                self.assertEqual({item[0] for item in groups}, {name})
                self.assertAlmostEqual(sum(item[2] for item in groups), 1.0)
        with self.assertRaises(ValueError):
            groups_for("mixed", "full", 17, 2, "cpu")

    def test_statistics_are_frozen(self):
        from model import fit_counts, save_counts, load_counts
        from data import positives
        from tempfile import TemporaryDirectory
        from pathlib import Path

        counts = fit_counts(positives("queens"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.npz"
            save_counts(path, counts)
            stored = load_counts(path)
        self.assertEqual(counts, stored)
        x, _ = describe(board(12), "evidence", stored)
        self.assertEqual(x.shape, (10296, 34))
        np.testing.assert_array_equal(x[:, 32], np.full(len(x), 0.5))
        self.assertEqual(counts, stored)

    def test_symmetric_gate(self):
        torch.manual_seed(4)
        net = Gate()
        torch.nn.init.normal_(net.net[-1].weight)
        x, y = map(torch.from_numpy, describe(board(5, 3), "full"))
        torch.testing.assert_close(net(x, y), net(y, x))
        self.assertEqual(sum(t.numel() for t in net.parameters()), 2147)
        self.assertTrue(torch.all((net(x, y) == 0) | (net(x, y) == 1)))

    def test_relabeling_graph_nodes(self):
        g = Graph(4, [[0, 1, 1], [3, 1, 2], [2, 0, 0]])
        perm = np.array([3, 0, 1, 2])
        h = Graph(4, np.column_stack((perm[g.edges[:, :2]], g.edges[:, 2])))
        model = Gate()
        torch.nn.init.normal_(model.net[-1].weight)
        for directed in (True, False):

            def logits(graph):
                a, b = map(torch.from_numpy, describe(network(graph, directed), "full"))
                scores = model.logits(a, b).detach().numpy()
                res = np.zeros((12, 12))
                res[np.triu_indices(12, 1)] = scores
                return res + res.T

            ids = (perm[:, None] * 3 + np.arange(3)).ravel()
            np.testing.assert_allclose(
                logits(g), logits(h)[np.ix_(ids, ids)], atol=1e-6
            )

    def test_no_rule_labels(self):
        # A raw graph with no edges still creates every unordered pair of bits.
        inst = network(Graph(4, []), False)
        x, y = describe(inst, "full")
        self.assertEqual(x.shape, (66, 32))
        self.assertFalse(predict(Gate(), inst, "full").any())
        a, _ = describe(board(9, 9), "direction")
        u, v = np.triu_indices(729, 1)
        # Same offset, but on different sides of a subgrid boundary.
        np.testing.assert_array_equal(
            a[(u == 0) & (v == 90)], a[(u == 180) & (v == 270)]
        )

    def test_gibbs_and_moments(self):
        rng = np.random.default_rng(8)
        w = upper_to_matrix(4, np.array([1, 0, 1, 1, 0, 1]))
        b = np.array([-0.4, 0.3, -0.6, 0.2])
        x = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
        e = x @ b + (x @ w * x).sum(1) / 2
        prob = np.exp(-e)
        prob /= prob.sum()
        _, _, obs = sample(
            w, 1, b, rng.integers(2, size=(256, 4)), np.ones(500), 480, rng
        )
        ij = np.triu_indices(4, 1)
        est, c = moments(obs, ij)
        np.testing.assert_allclose(est, ((x.T * prob) @ x)[ij], atol=0.006)
        self.assertAlmostEqual(c, float(prob @ x.sum(1)), delta=0.015)

    def test_compilation(self):
        w = upper_to_matrix(5, np.array([1, 1, 1, 0, 1, 1, 0, 1, 0, 0]))
        free, h, c = condition(w, np.array([1, -1, -1, -1, 0]))
        self.assertEqual(len(free), 3)
        unit = integer_unit(h, c, 0.75, 0.497)
        M = compile_matrix(h, c, 0.75, 0.497, unit)
        x = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(float)
        s = np.column_stack((2 * x - 1, np.ones((8, 4))))
        e = -((s @ M) * s).sum(1)
        ref = (x @ h * x).sum(1) / 2 + x @ (c - 0.5)
        np.testing.assert_allclose((e - e[0]) / (8 * unit), ref - ref[0])
        np.testing.assert_allclose(e, -((-s @ M) * (-s)).sum(1))

    def test_all_binary_states(self):
        for ex in fixtures():
            r = tiny_check(ex, target(ex), 0.5)
            self.assertEqual(r["legal"], r["legal_minima"])
            self.assertEqual(r["legal"], r["minima"])
            self.assertGreater(r["gap"], 0)


if __name__ == "__main__":
    unittest.main()
