"""Task-independent tests for the lower bound and candidate-only search."""

from itertools import product
import unittest
import numpy as np

from bit_bm import Polynomial
from bit_dynamics import paired, plateau
from bit_search import RepulsiveSearch, maximal_cliques


def graph(n, pairs):
    return Polynomial(
        np.full(n, -2.0), np.array(pairs).reshape(-1, 2), np.full(len(pairs), 8.0), 3.0
    )


class SearchTests(unittest.TestCase):
    def test_plateau_closed_and_exit(self):
        search = RepulsiveSearch(graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)]))
        fixed = np.full(4, -1)
        self.assertEqual(plateau(search, fixed, [1, 0, 0, 0])["status"], "exit")
        self.assertEqual(plateau(search, fixed, [1, 0, 1, 0])["status"], "closed")
        # Two active nodes on the smaller available side block every single swap
        # to the other side, where three could be activated together.
        six = graph(6, [(i, j) for i in range(3) for j in range(3, 6)])
        constrained = RepulsiveSearch(six)
        r = plateau(constrained, np.array([-1, -1, 0, -1, -1, -1]), [1, 1, 0, 0, 0, 0])
        self.assertEqual((r["status"], r["states"]), ("closed", 1))

    def test_pair_conditional_against_enumeration(self):
        f = Polynomial([-1.0, -0.5], [[0, 1]], [2.0])
        states = np.array(list(product(range(2), repeat=2)))
        p = np.exp(-f.score(states))
        p /= p.sum()
        for linked in (True, False):
            x, best = paired(f, np.zeros((50000, 2)), np.ones(1), 1975, linked)
            observed = np.bincount(x @ [2, 1], minlength=4) / len(x)
            np.testing.assert_allclose(p, observed, atol=0.012)
            self.assertTrue(np.all(f.score(best) <= 0))

    def test_exact_matches_enumeration_with_arbitrary_evidence(self):
        poly = graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
        solver = RepulsiveSearch(poly)
        x = np.array(list(product([0, 1], repeat=4)))
        energies = poly.score(x)
        for fixed in product([-1, 0, 1], repeat=4):
            fixed = np.array(fixed)
            compatible = ((x == fixed) | (fixed < 0)).all(1)
            attainable = energies[compatible].min() == solver.lower_bound
            r = solver.exact(fixed)
            self.assertEqual(r.status == "optimal", attainable)
            if attainable:
                self.assertEqual(poly.score(r.state)[0], energies[compatible].min())
                self.assertTrue(np.all((r.state == fixed) | (fixed < 0)))
            else:
                self.assertIsNone(r.state)

    def test_exchange_and_bounds(self):
        poly = graph(6, [(0, 1), (0, 2), (2, 1), (3, 4), (3, 5), (4, 5)])
        s = RepulsiveSearch(poly)
        self.assertEqual(s.limit, 2)
        fixed = np.array([1, -1, -1, 0, -1, -1])
        for r in (s.exact(fixed), s.exchange(fixed, 17)):
            self.assertEqual(r.status, "optimal")
            self.assertEqual(r.state[0], 1)
            self.assertEqual(r.state[3], 0)
            self.assertEqual(poly.score(r.state)[0], -1.0)
        self.assertEqual(s.exact(fixed, 0).status, "budget")

    def test_unsupported_does_not_claim_solution(self):
        with self.assertRaises(ValueError):
            RepulsiveSearch(graph(3, [(0, 1), (1, 2)]))
        with self.assertRaises(ValueError):
            RepulsiveSearch(Polynomial([-2.0, -2.0], [(0, 1)], [1.0]))
        with self.assertRaises(ValueError):
            maximal_cliques([2, 1], limit=0)

    def test_generic_graph_with_no_tight_cover(self):
        # Two disconnected 5-cycles have ten maximal cliques of size 2.
        # The integral bound 5 cannot be reached (independence number 4).
        s = RepulsiveSearch(
            graph(10, [(j + i, j + (i + 1) % 5) for i in range(5) for j in (0, 5)])
        )
        r = s.exact(np.full(10, -1))
        self.assertEqual(s.limit, 5)
        self.assertEqual(r.status, "unattainable_bound")
        self.assertIsNone(r.state)


if __name__ == "__main__":
    unittest.main()
