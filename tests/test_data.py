import tempfile
import unittest
from pathlib import Path

import numpy as np

from cram_sudoku.data import (
    DEFAULT_PUZZLE,
    generate_completed_board,
    is_valid_solution,
    load_npz,
    parse_puzzle,
    sudoku_peer_mask,
)


class DataTests(unittest.TestCase):
    def test_generated_completed_boards_are_valid(self):
        for seed in range(20):
            self.assertTrue(is_valid_solution(generate_completed_board(seed)))

    def test_peer_graph_has_twenty_neighbors_per_cell(self):
        peers = sudoku_peer_mask()
        self.assertEqual(int(peers.sum() // 2), 810)
        np.testing.assert_array_equal(peers.sum(1), np.full(81, 20))
        self.assertFalse(np.diag(peers).any())

    def test_parse_default_and_reject_conflicting_givens(self):
        puzzle = parse_puzzle(DEFAULT_PUZZLE)
        self.assertEqual(puzzle.shape, (81,))
        self.assertEqual(int((puzzle >= 0).sum()), 30)
        with self.assertRaisesRegex(ValueError, "violate"):
            parse_puzzle("11" + "." * 79)

    def test_npz_loader_accepts_one_based_digits(self):
        solution = generate_completed_board(7)
        clue = np.zeros((1, 81), dtype=np.uint8)
        clue[:, :30] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            np.savez(path, solutions=solution[None] + 1, clue_mask=clue)
            labels, free = load_npz(path)
        np.testing.assert_array_equal(labels[0], solution)
        np.testing.assert_array_equal(free, ~clue.astype(bool))


if __name__ == "__main__":
    unittest.main()

