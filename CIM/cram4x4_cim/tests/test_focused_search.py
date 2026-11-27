import unittest

import numpy as np
import torch

from cram4x4_cim.energy import CRAM4x4, make_rule_model
from cram4x4_cim.focused_search import (
    FocusedGibbsCalibration,
    FocusedGibbsConfig,
    IncrementalCategoricalEnergy,
    calibrate_focused_gibbs,
    focused_gibbs_solve,
)
from cram4x4_cim.sudoku import (
    enumerate_solutions,
    is_valid_solution,
    parse_puzzle,
)


class FocusedSearchTests(unittest.TestCase):
    def test_incremental_move_matches_full_energy_and_fields(self):
        torch.manual_seed(12)
        model = CRAM4x4()
        with torch.no_grad():
            model.K.normal_(0.0, 0.4)
            model.B.normal_(0.0, 0.2)
        energy = model.to_categorical()
        incremental = IncrementalCategoricalEnergy(energy)
        rng = np.random.default_rng(7)
        state = rng.integers(0, 4, 16, dtype=np.int64)
        fields = incremental.fields(state)
        value = incremental.evaluate(state)

        for _ in range(200):
            cell = int(rng.integers(0, 16))
            new_value = int(rng.integers(0, 4))
            value = incremental.apply_move(state, fields, value, cell, new_value)
            self.assertAlmostEqual(value, incremental.evaluate(state), places=11)
            np.testing.assert_allclose(fields, incremental.fields(state), atol=1e-12)

    def test_oracle_calibration_recovers_rule_scale(self):
        energy = make_rule_model(gamma=2.5).to_categorical()
        calibration = calibrate_focused_gibbs(energy, enumerate_solutions())
        self.assertEqual(calibration.energy_threshold, 0.0)
        self.assertEqual(calibration.mean_own_field, 0.0)
        self.assertEqual(calibration.mean_positive_cost, 2.5)
        self.assertGreater(calibration.minimum_margin, 0.0)

    def test_focused_gibbs_solves_and_never_changes_clues(self):
        puzzle = parse_puzzle("1..4.4.22.4.4..1")
        energy = make_rule_model(gamma=3.0).to_categorical()
        calibration = calibrate_focused_gibbs(energy, enumerate_solutions())
        traces: list[np.ndarray] = []

        def capture(_step, boards, _energies):
            traces.append(boards)

        result = focused_gibbs_solve(
            energy,
            puzzle,
            calibration,
            FocusedGibbsConfig(chains=4, max_moves=1_000, seed=2),
            capture,
        )
        self.assertTrue(result.stopped)
        self.assertTrue(result.valid)
        self.assertFalse(result.wrong_stop)
        self.assertEqual(result.stop_reason, "valid_solution")
        self.assertTrue(result.energy_certified)
        self.assertTrue(is_valid_solution(result.board, puzzle))
        self.assertEqual(result.energy, 0.0)
        self.assertLessEqual(result.iterations, 1_000)
        self.assertEqual(
            result.moves_per_chain,
            [focused + fallback for focused, fallback in zip(
                result.focused_moves_per_chain, result.fallback_moves_per_chain
            )],
        )
        fixed = puzzle >= 0
        for boards in traces:
            np.testing.assert_array_equal(
                boards[:, fixed], np.broadcast_to(puzzle[fixed], boards[:, fixed].shape)
            )

    def test_complete_board_bypasses_search(self):
        board = enumerate_solutions()[11]
        energy = make_rule_model().to_categorical()
        result = focused_gibbs_solve(
            energy,
            board,
            calibrate_focused_gibbs(energy, enumerate_solutions()),
            FocusedGibbsConfig(chains=7, max_moves=10),
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.moves_per_chain, [0])
        np.testing.assert_array_equal(result.board, board)

    def test_budget_exhaustion_and_validation(self):
        zero = CRAM4x4().to_categorical()
        calibration = FocusedGibbsCalibration(-1.0, 0.0, 1.0, 0.0)
        result = focused_gibbs_solve(
            zero,
            np.full(16, -1, dtype=np.int64),
            calibration,
            FocusedGibbsConfig(chains=1, max_moves=0, seed=0),
        )
        self.assertFalse(result.stopped)
        self.assertFalse(result.valid)
        self.assertEqual(result.stop_reason, "budget_exhausted")
        self.assertEqual(result.moves_per_chain, [0])

        inconsistent = np.full(16, -1, dtype=np.int64)
        inconsistent[:2] = 0
        with self.assertRaisesRegex(ValueError, "consistent"):
            focused_gibbs_solve(zero, inconsistent, calibration)
        with self.assertRaisesRegex(ValueError, "temperature"):
            focused_gibbs_solve(
                zero,
                np.full(16, -1, dtype=np.int64),
                calibration,
                FocusedGibbsConfig(low_temperature_scale=0.5, high_temperature_scale=0.4),
            )


if __name__ == "__main__":
    unittest.main()
