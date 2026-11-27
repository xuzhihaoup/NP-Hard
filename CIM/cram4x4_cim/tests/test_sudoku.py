import tempfile
import unittest
from pathlib import Path

import numpy as np

from cram4x4_cim.sudoku import (
    enumerate_solutions,
    is_consistent_partial,
    is_valid_solution,
    parse_puzzle,
    save_solutions,
    solutions_matching,
    sudoku_peer_mask,
)


class Sudoku4x4Tests(unittest.TestCase):
    def test_enumerates_exactly_288_unique_valid_solutions(self):
        solutions = enumerate_solutions()
        self.assertEqual(solutions.shape, (288, 16))
        self.assertEqual(len(np.unique(solutions, axis=0)), 288)
        self.assertTrue(all(is_valid_solution(board) for board in solutions))

    def test_peer_graph_has_56_edges_and_degree_seven(self):
        peers = sudoku_peer_mask()
        self.assertEqual(peers.shape, (16, 16))
        self.assertFalse(np.diag(peers).any())
        self.assertEqual(int(peers.sum() // 2), 56)
        np.testing.assert_array_equal(peers.sum(axis=1), np.full(16, 7))

    def test_row_column_and_box_conflicts_are_rejected(self):
        base = enumerate_solutions()[0]
        for first, second in ((0, 1), (0, 4), (0, 5)):
            broken = base.copy()
            broken[second] = broken[first]
            self.assertFalse(is_valid_solution(broken))
            partial = np.full(16, -1)
            partial[first] = partial[second] = base[first]
            self.assertFalse(is_consistent_partial(partial))

    def test_parse_and_match_known_puzzle(self):
        puzzle = parse_puzzle("1..4.4.22.4.4..1")
        matches = solutions_matching(puzzle)
        self.assertEqual(len(matches), 1)
        self.assertTrue(all(is_valid_solution(board, puzzle) for board in matches))

    def test_save_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = save_solutions(Path(directory) / "solutions")
            self.assertEqual(path.suffix, ".npy")
            self.assertTrue(path.exists())
            loaded = np.load(path)
        np.testing.assert_array_equal(loaded, enumerate_solutions())


if __name__ == "__main__":
    unittest.main()
