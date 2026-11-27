import unittest

import numpy as np

from cram4x4_cim.encoding import matrix_energy
from cram4x4_cim.energy import make_rule_model
from cram4x4_cim.inference import solve_conditionally
from cram4x4_cim.kaiwu_backend import CIMRequest, KaiwuPerturbAndMapSampler
from cram4x4_cim.simulator import SimulatedAnnealingCIMBackend
from cram4x4_cim.sudoku import enumerate_solutions, is_valid_solution


class SimulatedAnnealingCIMBackendTests(unittest.TestCase):
    def test_shape_spin_domain_reproducibility_and_energy_improvement(self):
        # Two independent blocks exercise the packed block-diagonal use case.
        first = np.array(
            [[0, 3, -1], [3, 0, 2], [-1, 2, 0]], dtype=np.int16
        )
        second = np.array([[0, -4], [-4, 0]], dtype=np.int16)
        matrix = np.zeros((5, 5), dtype=np.int16)
        matrix[:3, :3] = first
        matrix[3:, 3:] = second
        request = CIMRequest(matrix, "local_sa_reproducible", sample_number=16)

        backend = SimulatedAnnealingCIMBackend(seed=17, sweeps=80)
        states = backend.solve(request)
        repeated = backend.solve(request)

        self.assertEqual(states.shape, (16, 5))
        self.assertEqual(states.dtype, np.int8)
        self.assertEqual(set(np.unique(states).tolist()), {-1, 1})
        np.testing.assert_array_equal(states, repeated)
        np.testing.assert_array_equal(
            matrix_energy(states, matrix), backend.last_final_energies
        )
        self.assertTrue(
            np.all(backend.last_final_energies <= backend.last_initial_energies)
        )
        self.assertTrue(
            np.any(backend.last_final_energies < backend.last_initial_energies)
        )

    def test_integrates_with_conditional_perturb_and_map_inference(self):
        expected = enumerate_solutions()[0]
        puzzle = expected.copy()
        puzzle[0] = -1
        backend = SimulatedAnnealingCIMBackend(seed=5, sweeps=120)
        sampler = KaiwuPerturbAndMapSampler(
            backend=backend,
            onehot_penalty=8.0,
            matrix_scale=8.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            maximum_remote_tasks=1,
            task_prefix="local_sa_conditional",
        )

        result = solve_conditionally(
            make_rule_model(gamma=1.0).to_categorical(),
            puzzle,
            sampler,
            n_samples=4,
            temperature=1.0,
            seed=23,
        )

        self.assertTrue(result.valid)
        self.assertTrue(is_valid_solution(result.board, puzzle))
        np.testing.assert_array_equal(result.board, expected)
        self.assertEqual(result.samples, 4)
        self.assertGreaterEqual(result.valid_samples, 1)
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(result.diagnostics["sampler"]["tasks"], 1)


if __name__ == "__main__":
    unittest.main()
