import unittest

import numpy as np

from cram_sudoku.counting import fit_never_equal
from cram_sudoku.data import DEFAULT_PUZZLE, parse_puzzle, sudoku_peer_mask, synthetic_training_set
from cram_sudoku.search import DiscreteEnergy, SearchConfig, focused_gibbs


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        labels, _ = synthetic_training_set(100, 30)
        cls.count_fit = fit_never_equal(labels)

    def test_count_fit_recovers_exact_sudoku_peer_graph(self):
        np.testing.assert_array_equal(self.count_fit.adjacency, sudoku_peer_mask())
        self.assertEqual(self.count_fit.edge_count, 810)

    def test_focused_gibbs_solves_example_and_preserves_clues(self):
        puzzle = parse_puzzle(DEFAULT_PUZZLE)
        trace = []
        result = focused_gibbs(
            DiscreteEnergy.from_count_fit(self.count_fit),
            puzzle,
            SearchConfig(chains=4, max_moves=10_000, seed=0),
            trace_callback=lambda step, boards, energies: trace.append(
                (step, boards.copy(), energies.copy())
            ),
        )
        self.assertTrue(result.stopped)
        self.assertTrue(result.valid)
        self.assertFalse(result.wrong_stop)
        np.testing.assert_array_equal(result.board[puzzle >= 0], puzzle[puzzle >= 0])
        self.assertEqual(result.energy, 0.0)
        self.assertEqual(trace[0][0], 0)
        self.assertEqual(trace[-1][0], result.moves_per_chain[0])
        np.testing.assert_array_equal(trace[-1][1][result.selected_chain], result.board)


if __name__ == "__main__":
    unittest.main()

