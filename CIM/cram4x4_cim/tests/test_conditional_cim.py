import unittest

import numpy as np

from cram4x4_cim.encoding import binary_to_spins, encode_onehot
from cram4x4_cim.cli import build_parser, command_solve
from cram4x4_cim.energy import make_rule_model
from cram4x4_cim.inference import solve_conditionally
from cram4x4_cim.kaiwu_backend import FakeCIMBackend, KaiwuPerturbAndMapSampler
from cram4x4_cim.sampling import SampleBatch
from cram4x4_cim.sudoku import (
    enumerate_solutions,
    is_valid_solution,
    parse_puzzle,
    solutions_matching,
)


class ConditionalCIMTests(unittest.TestCase):
    def test_cim_cli_requires_explicit_remote_confirmation(self):
        args = build_parser().parse_args(
            ["solve", "--method", "cim", "--samples", "1"]
        )
        with self.assertRaisesRegex(ValueError, "confirm-remote"):
            command_solve(args)

    def test_fully_clued_cim_cli_needs_no_remote_confirmation(self):
        complete = "".join(str(int(value) + 1) for value in enumerate_solutions()[0])
        args = build_parser().parse_args(
            [
                "solve",
                "--method",
                "cim",
                "--puzzle",
                complete,
                "--samples",
                "10000",
                "--max-remote-tasks",
                "1",
            ]
        )
        self.assertEqual(command_solve(args), 0)

    def test_fake_cim_samples_only_free_cells_and_reconstructs_full_board(self):
        puzzle = parse_puzzle("1..4.4.22.4.4..1")
        expected = solutions_matching(puzzle)
        self.assertEqual(expected.shape, (1, 16))
        expected = expected[0]
        free_cells = np.flatnonzero(puzzle < 0)
        self.assertEqual(len(free_cells), 8)

        # The backend receives one 33-spin block per perturbation:
        # 8 free categorical variables * 4 one-hot bits + 1 reference spin.
        logical = binary_to_spins(encode_onehot(expected[free_cells], 4))
        raw_block = np.concatenate((logical, np.ones(1, dtype=np.int8)))
        self.assertEqual(len(raw_block), 33)

        def callback(request):
            self.assertEqual(request.matrix.shape[0] % len(raw_block), 0)
            blocks = request.matrix.shape[0] // len(raw_block)
            packed_state = np.tile(raw_block, blocks)
            # A real request asks for at least 10 rows; identical fake rows make
            # the blockwise MAP choice deterministic without touching a network.
            return np.tile(packed_state, (10, 1))

        backend = FakeCIMBackend(callback)
        sampler = KaiwuPerturbAndMapSampler(
            backend=backend,
            onehot_penalty=4.0,
            matrix_scale=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            maximum_remote_tasks=1,
            task_prefix="conditional_test",
        )
        result = solve_conditionally(
            make_rule_model(gamma=1.0).to_categorical(),
            puzzle,
            sampler,
            n_samples=7,
            temperature=1.0,
            seed=9,
        )

        np.testing.assert_array_equal(result.board, expected)
        self.assertTrue(result.valid)
        self.assertTrue(is_valid_solution(result.board, puzzle))
        self.assertEqual(result.samples, 7)
        self.assertEqual(result.valid_samples, 7)
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(backend.requests[0].matrix.shape, (7 * 33, 7 * 33))
        self.assertEqual(result.diagnostics["free_variables"], 8)
        self.assertEqual(result.diagnostics["free_cells"], free_cells.tolist())
        self.assertEqual(result.diagnostics["valid_solution_rate"], 1.0)
        sampler_diagnostics = result.diagnostics["sampler"]
        self.assertEqual(sampler_diagnostics["logical_spins_per_block"], 32)
        self.assertEqual(sampler_diagnostics["physical_spins_per_block"], 33)
        self.assertEqual(sampler_diagnostics["blocks_per_task"], 16)

    def test_conditional_solver_rejects_wrong_free_state_width(self):
        class WrongWidthSampler:
            def sample(self, energy, n_samples, temperature, rng, *, step=0):
                del energy, n_samples, temperature, rng, step
                return SampleBatch(np.zeros((2, 1), dtype=np.int64))

        puzzle = parse_puzzle("1..4.4.22.4.4..1")
        with self.assertRaisesRegex(ValueError, "expected 8 free variables"):
            solve_conditionally(
                make_rule_model().to_categorical(),
                puzzle,
                WrongWidthSampler(),
                n_samples=2,
                temperature=1.0,
            )


if __name__ == "__main__":
    unittest.main()
