import unittest

import numpy as np
import torch

from cram4x4_cim.energy import CRAM4x4, make_rule_model, sufficient_statistics
from cram4x4_cim.sudoku import conflict_count, enumerate_solutions


class Energy4x4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_parameter_layout(self):
        model = CRAM4x4()
        self.assertEqual(tuple(model.pairs.shape), (2, 120))
        self.assertEqual(tuple(model.K.shape), (120, 4, 4))
        self.assertEqual(tuple(model.B.shape), (16, 4))
        self.assertEqual(model.parameter_count, 1984)

    def test_rule_model_matches_conflict_count(self):
        model = make_rule_model(gamma=2.5)
        solutions = enumerate_solutions()
        energies = model.board_energy(torch.as_tensor(solutions))
        torch.testing.assert_close(energies, torch.zeros_like(energies))
        invalid = np.zeros(16, dtype=np.int64)
        expected = 2.5 * conflict_count(invalid)
        actual = float(
            model.board_energy(torch.as_tensor(invalid[None, :]))[0].detach()
        )
        self.assertAlmostEqual(actual, expected)
        self.assertEqual(int(torch.count_nonzero(model.K)), 56 * 4)

    def test_field_difference_is_exact_energy_difference(self):
        model = CRAM4x4()
        with torch.no_grad():
            model.K.normal_(0, 0.2)
            model.B.normal_(0, 0.2)
        board = torch.randint(4, (3, 16))
        field = model.fields(model.one_hot(board))
        before = model.board_energy(board)
        for batch, cell, value in ((0, 0, 3), (1, 9, 1), (2, 15, 2)):
            changed = board.clone()
            old = int(board[batch, cell])
            changed[batch, cell] = value
            delta = model.board_energy(changed)[batch] - before[batch]
            torch.testing.assert_close(delta, field[batch, cell, value] - field[batch, cell, old])

    def test_numpy_energy_and_clue_reduction(self):
        model = CRAM4x4()
        with torch.no_grad():
            model.K.normal_(0, 0.1)
            model.B.normal_(0, 0.1)
        energy = model.to_categorical()
        board = enumerate_solutions()[5]
        pytorch_value = float(
            model.board_energy(torch.as_tensor(board[None, :]))[0].detach()
        )
        self.assertAlmostEqual(energy.evaluate(board), pytorch_value, places=12)
        clues = np.full(16, -1, dtype=np.int64)
        clues[[0, 3, 5, 10, 15]] = board[[0, 3, 5, 10, 15]]
        reduced, free = energy.reduce_clues(clues)
        self.assertAlmostEqual(energy.evaluate(board), reduced.evaluate(board[free]), places=12)

        rng = np.random.default_rng(12)
        free_states = rng.integers(0, 4, size=(100, len(free)))
        full_states = np.broadcast_to(clues, (len(free_states), 16)).copy()
        full_states[:, free] = free_states
        np.testing.assert_allclose(
            energy.evaluate(full_states), reduced.evaluate(free_states), atol=1e-12
        )

        snapshot = energy.evaluate(board)
        with torch.no_grad():
            model.K.add_(1.0)
            model.B.add_(1.0)
        self.assertEqual(energy.evaluate(board), snapshot)

    def test_sufficient_statistics_are_normalized(self):
        pair, unary = sufficient_statistics(enumerate_solutions())
        np.testing.assert_allclose(unary.sum(axis=1), 1.0)
        np.testing.assert_allclose(pair.sum(axis=(1, 2)), 1.0)

    def test_canonical_gauge_preserves_every_categorical_energy(self):
        model = CRAM4x4()
        with torch.no_grad():
            model.K.normal_(1.5, 0.4)
            model.B.normal_(-2.0, 0.3)
        original = model.to_categorical()
        canonical = original.canonicalized()
        states = np.random.default_rng(3).integers(0, 4, size=(200, 16))
        np.testing.assert_allclose(original.evaluate(states), canonical.evaluate(states), atol=1e-11)
        np.testing.assert_allclose(canonical.pair_costs.mean(axis=1), 0.0, atol=1e-14)
        np.testing.assert_allclose(canonical.pair_costs.mean(axis=2), 0.0, atol=1e-14)
        np.testing.assert_allclose(canonical.unary.mean(axis=1), 0.0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
