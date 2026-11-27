import json
import unittest

import numpy as np

from cram4x4_cim.sampling import ExactCategoricalSampler, SampleBatch
from cram4x4_cim.toy_calibration import (
    calibrate_toy_sampler,
    exact_boltzmann_distribution,
    make_toy_energy,
)


class ToyCalibrationTests(unittest.TestCase):
    def test_exact_distribution_is_normalized_and_matches_boltzmann_ratios(self):
        energy = make_toy_energy()
        exact = exact_boltzmann_distribution(energy, temperature=0.7)
        self.assertEqual(exact.states.shape, (64, 3))
        self.assertEqual(exact.probabilities.shape, (64,))
        self.assertAlmostEqual(float(exact.probabilities.sum()), 1.0)
        first, second = 7, 41
        expected_ratio = np.exp(
            -(exact.energies[first] - exact.energies[second]) / 0.7
        )
        self.assertAlmostEqual(
            float(exact.probabilities[first] / exact.probabilities[second]),
            float(expected_ratio),
        )

    def test_exact_sampler_converges_to_enumerated_target(self):
        result = calibrate_toy_sampler(
            ExactCategoricalSampler(),
            n_samples=100_000,
            temperature=0.8,
            seed=17309,
        )
        self.assertEqual(result.state_count, 64)
        self.assertEqual(result.unique_states, 64)
        self.assertLess(result.tvd, 0.02)
        self.assertLess(result.kl_target_to_empirical_smoothed, 0.002)
        self.assertLess(result.max_unary_marginal_error, 0.01)
        self.assertLess(result.max_pair_marginal_error, 0.01)
        self.assertTrue(result.ground_state_hit)
        self.assertAlmostEqual(
            result.ground_state_hit_rate,
            result.target_ground_state_probability,
            delta=0.005,
        )
        # Strict JSON encoding also rejects NaN and infinity.
        json.dumps(result.to_dict(), allow_nan=False)

    def test_zero_support_is_finite_because_kl_uses_pseudocounts(self):
        class ConstantSampler:
            def sample(self, energy, n_samples, temperature, rng, *, step=0):
                del temperature, rng, step
                return SampleBatch(
                    np.zeros((n_samples, energy.n_variables), dtype=np.int64),
                    {"numpy_integer": np.int64(3), "array": np.array([1, 2])},
                )

        result = calibrate_toy_sampler(ConstantSampler(), n_samples=10, seed=2)
        self.assertEqual(result.unique_states, 1)
        self.assertTrue(np.isfinite(result.kl_target_to_empirical_smoothed))
        self.assertEqual(result.sampler_diagnostics["numpy_integer"], 3)
        self.assertEqual(result.sampler_diagnostics["array"], [1, 2])
        json.dumps(result.to_dict(), allow_nan=False)

    def test_invalid_arguments_and_sampler_shape_are_rejected(self):
        with self.assertRaises(ValueError):
            exact_boltzmann_distribution(make_toy_energy(), temperature=0.0)
        with self.assertRaises(ValueError):
            calibrate_toy_sampler(ExactCategoricalSampler(), n_samples=0)
        with self.assertRaises(ValueError):
            calibrate_toy_sampler(
                ExactCategoricalSampler(), n_samples=2, kl_pseudocount=0.0
            )

        class WrongShapeSampler:
            def sample(self, energy, n_samples, temperature, rng, *, step=0):
                del energy, temperature, rng, step
                return SampleBatch(np.zeros((n_samples, 2), dtype=np.int64))

        with self.assertRaisesRegex(ValueError, "expected"):
            calibrate_toy_sampler(WrongShapeSampler(), n_samples=3)


if __name__ == "__main__":
    unittest.main()
