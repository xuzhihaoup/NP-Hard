import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cram_sudoku.counting import fit_never_equal
from cram_sudoku.data import synthetic_training_set
from cram_sudoku.energy import SudokuCRAM
from cram_sudoku.search import DiscreteEnergy
from cram_sudoku.training import (
    FitConfig,
    FitResult,
    TrainingStatistics,
    load_checkpoint,
    pseudolikelihood,
    save_checkpoint,
)


class EnergyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)

    def test_parameter_count_zero_initialization_and_initial_pl(self):
        labels_np, free_np = synthetic_training_set(8, 30)
        labels = torch.as_tensor(labels_np)
        free = torch.as_tensor(free_np)
        model = SudokuCRAM()
        self.assertEqual(model.parameter_count, 263_169)
        self.assertTrue(all(torch.count_nonzero(p) == 0 for p in model.parameters()))
        self.assertAlmostEqual(float(pseudolikelihood(model, labels, free).detach()), math.log(9), places=6)

    def test_field_difference_matches_exact_energy_change(self):
        model = SudokuCRAM().double()
        with torch.no_grad():
            model.W.normal_(0, 0.01)
            model.B.normal_(0, 0.01)
        board = torch.randint(9, (2, 81))
        fields = model.fields(model.one_hot(board))
        before = model.board_energy(board)
        for batch, cell, value in ((0, 17, 3), (1, 80, 6)):
            changed = board.clone()
            old = int(board[batch, cell])
            changed[batch, cell] = value
            delta = model.board_energy(changed)[batch] - before[batch]
            expected = fields[batch, cell, value] - fields[batch, cell, old]
            torch.testing.assert_close(delta, expected)

    def test_incremental_count_move_matches_full_recompute(self):
        labels, _ = synthetic_training_set(100, 30)
        compiled = DiscreteEnergy.from_count_fit(fit_never_equal(labels))
        rng = np.random.default_rng(9)
        board = rng.integers(0, 9, 81)
        fields = compiled.fields(board)
        energy = compiled.evaluate(board)
        energy = compiled.apply_move(board, fields, energy, 43, 7)
        self.assertAlmostEqual(energy, compiled.evaluate(board), places=10)
        np.testing.assert_allclose(fields, compiled.fields(board), atol=0, rtol=0)

    def test_checkpoint_round_trip_is_safe_for_weights_only_loading(self):
        model = SudokuCRAM()
        statistics = TrainingStatistics(0.0, 0.0, 1.0, 0.5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(
                path,
                model,
                FitConfig(),
                FitResult([math.log(9)], 0.1),
                statistics,
                metadata={"torch": str(torch.__version__)},
            )
            loaded, loaded_statistics, payload = load_checkpoint(path)
        torch.testing.assert_close(loaded.W, model.W)
        torch.testing.assert_close(loaded.B, model.B)
        self.assertEqual(loaded_statistics, statistics)
        self.assertIsInstance(payload["metadata"]["torch"], str)


if __name__ == "__main__":
    unittest.main()

