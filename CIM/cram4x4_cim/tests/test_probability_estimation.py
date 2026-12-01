import json
import unittest

import numpy as np

from cram4x4_cim.energy import CategoricalEnergy, all_pairs
from cram4x4_cim.probability_estimation import analyze_perturbed_probability


def _two_bit_energy() -> CategoricalEnergy:
    return CategoricalEnergy(
        pair_costs=np.zeros((1, 2, 2), dtype=np.float64),
        unary=np.zeros((2, 2), dtype=np.float64),
        pairs=all_pairs(2),
    )


class PerturbedProbabilityEstimationTests(unittest.TestCase):
    def test_each_observed_block_winner_contributes_exactly_one_vote(self):
        energy = _two_bit_energy()
        exact = np.full(4, 0.25, dtype=np.float64)
        observed = np.asarray(
            [
                [0, 0],
                [0, 0],
                [0, 1],
                [1, 0],
            ],
            dtype=np.int64,
        )
        valid = np.asarray([True, False, False, True])
        # Unequal task membership must not reweight the four block votes.
        tasks = np.asarray([7, 7, 7, 9])
        result = analyze_perturbed_probability(
            energy,
            exact,
            observed,
            target_state=np.asarray([0, 0]),
            valid_state_mask=valid,
            task_indices=tasks,
            seed=13,
            baseline_replicates=20,
            cluster_bootstrap_replicates=200,
        )

        np.testing.assert_array_equal(
            result.histogram.dense_counts(4), np.asarray([2, 1, 1, 0])
        )
        self.assertEqual(result.sample_count, 4)
        self.assertEqual(result.unique_states, 3)
        self.assertAlmostEqual(result.inverse_simpson, 8.0 / 3.0)
        self.assertAlmostEqual(
            result.entropy_nats, -(0.5 * np.log(0.5) + 0.5 * np.log(0.25))
        )
        self.assertAlmostEqual(result.total_variation, 0.25)
        self.assertAlmostEqual(result.target_probability, 0.5)
        self.assertAlmostEqual(result.target_exact_probability, 0.25)
        self.assertEqual(result.target_count, 2)
        self.assertEqual(result.valid_count, 2)
        self.assertAlmostEqual(result.valid_probability, 0.5)
        self.assertAlmostEqual(result.valid_exact_probability, 0.5)
        self.assertEqual(result.empirical_mode.state, (0, 0))
        self.assertEqual(result.empirical_mode.count, 2)
        self.assertAlmostEqual(result.unary_marginal_mae, 0.25)
        self.assertAlmostEqual(result.pair_marginal_mae, 0.125)
        self.assertEqual(result.target_task_cluster_bootstrap.task_count, 2)

        payload = result.to_dict()
        self.assertEqual(payload["histogram"][0]["count"], 2)
        self.assertEqual(payload["histogram"][0]["state"], [0, 0])
        json.dumps(payload, allow_nan=False)

    def test_exact_match_has_zero_distribution_and_marginal_errors(self):
        energy = _two_bit_energy()
        exact = np.full(4, 0.25, dtype=np.float64)
        observed = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]])
        result = analyze_perturbed_probability(
            energy,
            exact,
            observed,
            baseline_replicates=0,
            cluster_bootstrap_replicates=0,
        )
        self.assertEqual(result.unique_states, 4)
        self.assertAlmostEqual(result.total_variation, 0.0)
        self.assertAlmostEqual(result.jensen_shannon_nats, 0.0)
        self.assertAlmostEqual(result.unary_marginal_mae, 0.0)
        self.assertAlmostEqual(result.pair_marginal_mae, 0.0)
        self.assertAlmostEqual(result.energy_mean_error, 0.0)
        self.assertIsNone(result.target_probability)
        self.assertIsNone(result.valid_probability)
        self.assertIsNone(result.finite_sample_baseline)
        self.assertIsNone(result.target_task_cluster_bootstrap)

    def test_exact_multinomial_baseline_is_deterministic_and_uses_same_r(self):
        energy = _two_bit_energy()
        exact = np.asarray([1.0, 0.0, 0.0, 0.0])
        observed = np.repeat(np.asarray([[0, 0]]), 7, axis=0)
        first = analyze_perturbed_probability(
            energy,
            exact,
            observed,
            target_state=np.asarray([0, 0]),
            seed=123,
            baseline_replicates=10,
            cluster_bootstrap_replicates=0,
        )
        second = analyze_perturbed_probability(
            energy,
            exact,
            observed,
            target_state=np.asarray([0, 0]),
            seed=123,
            baseline_replicates=10,
            cluster_bootstrap_replicates=0,
        )
        self.assertEqual(first.finite_sample_baseline, second.finite_sample_baseline)
        baseline = first.finite_sample_baseline
        self.assertEqual(baseline.sample_count, 7)
        self.assertEqual(baseline.replicates, 10)
        self.assertEqual(baseline.metrics["unique_states"].mean, 1.0)
        self.assertEqual(baseline.metrics["total_variation"].upper, 0.0)
        self.assertEqual(baseline.metrics["jensen_shannon_nats"].upper, 0.0)
        self.assertEqual(baseline.metrics["target_probability"].lower, 1.0)

    def test_task_cluster_bootstrap_preserves_within_task_dependence(self):
        energy = _two_bit_energy()
        exact = np.full(4, 0.25, dtype=np.float64)
        observed = np.asarray([[0, 0], [0, 0], [1, 1], [1, 1]])
        tasks = np.asarray([0, 0, 1, 1])
        result = analyze_perturbed_probability(
            energy,
            exact,
            observed,
            target_state=np.asarray([0, 0]),
            task_indices=tasks,
            seed=5,
            baseline_replicates=0,
            cluster_bootstrap_replicates=2_000,
        )
        interval = result.target_task_cluster_bootstrap
        self.assertEqual(interval.task_count, 2)
        # Resampling the two perfectly correlated clusters can yield 0, 1/2, 1.
        self.assertEqual(interval.lower, 0.0)
        self.assertEqual(interval.median, 0.5)
        self.assertEqual(interval.upper, 1.0)

    def test_invalid_inputs_are_rejected(self):
        energy = _two_bit_energy()
        exact = np.full(4, 0.25, dtype=np.float64)
        observed = np.asarray([[0, 0], [1, 1]])
        with self.assertRaisesRegex(ValueError, "sum to one"):
            analyze_perturbed_probability(energy, exact * 0.5, observed)
        with self.assertRaisesRegex(ValueError, "observed_states"):
            analyze_perturbed_probability(energy, exact, np.asarray([0, 0]))
        with self.assertRaisesRegex(ValueError, "valid_state_mask"):
            analyze_perturbed_probability(
                energy, exact, observed, valid_state_mask=np.ones(3, dtype=bool)
            )
        with self.assertRaisesRegex(ValueError, "task_indices"):
            analyze_perturbed_probability(
                energy,
                exact,
                observed,
                target_state=np.asarray([0, 0]),
                task_indices=np.asarray([1]),
            )
        with self.assertRaisesRegex(ValueError, "baseline_replicates"):
            analyze_perturbed_probability(
                energy, exact, observed, baseline_replicates=-1
            )


if __name__ == "__main__":
    unittest.main()
