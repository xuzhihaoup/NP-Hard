import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

from cram4x4_cim.encoding import IsingEnergy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "calibrate_factor_gumbel_scales.py"


def _load_script():
    module_name = "calibrate_factor_gumbel_scales"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


SCRIPT = _load_script()


def _small_problem() -> tuple[object, IsingEnergy]:
    bias = np.asarray([0.23, -0.17, 0.08], dtype=np.float64)
    coupling = np.asarray(
        [
            [0.0, 0.12, -0.05],
            [0.12, 0.0, 0.19],
            [-0.05, 0.19, 0.0],
        ],
        dtype=np.float64,
    )
    ising = IsingEnergy(bias, coupling, offset=0.31)
    spins = SCRIPT._enumerate_spins(ising.n_spins)
    left, right = np.triu_indices(ising.n_spins, 1)
    energies = np.asarray(ising.energy(spins), dtype=np.float64)
    probabilities = SCRIPT._softmax_negative_energy(energies, 1.0)
    problem = SCRIPT.ExactProblem(
        spins=spins,
        pair_features=spins[:, left] * spins[:, right],
        pair_left=left,
        pair_right=right,
        base_energies=energies,
        target_probabilities=probabilities,
        onehot_valid=np.ones(len(spins), dtype=bool),
        temperature=1.0,
        free_cells=np.asarray([0], dtype=np.int64),
        target_board=np.zeros(16, dtype=np.int64),
    )
    return problem, ising


class FactorGumbelScaleCalibrationTests(unittest.TestCase):
    def test_vectorized_rewards_equal_direct_ising_coefficient_update(self):
        problem, base = _small_problem()
        rng = np.random.default_rng(321)
        coefficients = SCRIPT.draw_unit_factor_coefficients(
            problem.n_spins,
            5,
            rng,
        )
        unary_reward, pair_reward = SCRIPT.factor_reward_tables(
            problem,
            coefficients,
        )
        unary_scale = 0.225
        pairwise_scale = 0.725

        for row in range(5):
            bias = (
                base.bias
                + unary_scale * coefficients.unary_bias[row]
                + pairwise_scale * coefficients.pair_bias[row]
            )
            coupling = base.coupling.copy()
            delta = pairwise_scale * coefficients.pair_coupling[row]
            coupling[problem.pair_left, problem.pair_right] += delta
            coupling[problem.pair_right, problem.pair_left] += delta
            direct = IsingEnergy(bias, coupling, base.offset).energy(problem.spins)
            vectorized = (
                problem.base_energies
                - unary_scale * unary_reward[row]
                - pairwise_scale * pair_reward[row]
            )
            np.testing.assert_allclose(direct, vectorized, rtol=0.0, atol=1e-12)

    def test_trials_are_reproducible_and_cast_one_vote_per_perturbation(self):
        problem, _ = _small_problem()
        scales = [SCRIPT.ScalePair(0.2, 0.9), SCRIPT.ScalePair(0.225, 0.725)]
        first = SCRIPT.run_scale_trials(
            problem,
            scales,
            n_perturbations=257,
            seed=91,
            batch_size=23,
        )
        second = SCRIPT.run_scale_trials(
            problem,
            scales,
            n_perturbations=257,
            seed=91,
            batch_size=23,
        )

        self.assertEqual(first, second)
        self.assertEqual([row["votes"] for row in first], [257, 257])
        self.assertTrue(all(0.0 <= row["total_variation"] <= 1.0 for row in first))
        self.assertTrue(all(row["observed_state_count"] <= 8 for row in first))

    def test_recommended_scale_beats_legacy_on_frozen_three_free_fixture(self):
        checkpoint = (
            PROJECT_ROOT
            / "outputs"
            / "train-cim-allrows-lr030-sweep-20261129a"
            / "model.pt"
        )
        fixture = (
            PROJECT_ROOT
            / "outputs"
            / "pure-cim-allrows-pertprob-val1-r3000-20261201a"
            / "results.json"
        )
        if not checkpoint.exists() or not fixture.exists():
            self.skipTest("frozen ignored training artifacts are not present")

        problem = SCRIPT.load_exact_problem(checkpoint, fixture)
        self.assertEqual(problem.state_count, 4096)
        self.assertEqual(problem.n_spins, 12)
        np.testing.assert_array_equal(problem.free_cells, [1, 2, 3])
        self.assertEqual(int(problem.onehot_valid.sum()), 64)

        legacy = SCRIPT.ScalePair(*SCRIPT.LEGACY_SCALE)
        recommended = SCRIPT.ScalePair(*SCRIPT.RECOMMENDED_SCALE)
        results = SCRIPT.run_scale_trials(
            problem,
            [legacy, recommended],
            n_perturbations=1_000,
            seed=20261202,
            batch_size=128,
        )
        self.assertLess(
            results[1]["total_variation"],
            results[0]["total_variation"],
        )
        self.assertGreater(
            results[0]["total_variation"] - results[1]["total_variation"],
            0.04,
        )


if __name__ == "__main__":
    unittest.main()
