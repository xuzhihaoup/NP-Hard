from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from nqueens_cim.energy import BinaryBM
from nqueens_cim.problem import enumerate_solutions
from nqueens_cim.training import (
    TrainingConfig,
    binary_pseudolikelihood_nll,
    train,
)


@dataclass
class FixedSampler:
    states_by_step: dict[int, np.ndarray]
    remote_tasks_used: int = 0
    calls: list[int] = field(default_factory=list)
    task_prefix: str = "fake"

    def sample(self, energy, *, perturbations, temperature, rng, step):
        del energy, temperature, rng
        self.calls.append(step)
        states = np.asarray(self.states_by_step[step], dtype=np.int8)
        if len(states) != perturbations:
            raise AssertionError("fixture perturbation count mismatch")
        self.remote_tasks_used += 1
        return type(
            "Batch",
            (),
            {
                "states": states,
                "diagnostics": {
                    "evidence": "fake",
                    "step": step,
                    "rules_used_for_selection": False,
                },
            },
        )()


@dataclass
class AllReturnedFixedSampler:
    states: np.ndarray
    remote_tasks_used: int = 0
    task_prefix: str = "all_returned_fake"
    candidate_policy: str = "all_returned"

    def sample(self, energy, *, perturbations, temperature, rng, step):
        del energy, temperature, rng, step
        self.remote_tasks_used += 1
        values = np.asarray(self.states, dtype=np.int8)
        return type(
            "Batch",
            (),
            {
                "states": values,
                "diagnostics": {
                    "evidence": "fake",
                    "candidate_policy": "all_returned",
                    "perturbations": perturbations,
                    "retained_states": len(values),
                },
            },
        )()


@dataclass
class WeightedFixedSampler:
    states: np.ndarray
    weights: np.ndarray
    remote_tasks_used: int = 0
    task_prefix: str = "weighted_fake"

    def sample(self, energy, *, perturbations, temperature, rng, step):
        del energy, perturbations, temperature, rng, step
        return type(
            "Batch",
            (),
            {
                "states": np.asarray(self.states, dtype=np.int8),
                "sample_weights": np.asarray(self.weights, dtype=np.float64),
                "diagnostics": {"evidence": "weighted-fake"},
            },
        )()


@dataclass
class CheckpointAssertingLogger:
    output: Path
    calls: list[tuple[int, dict[str, float | int]]] = field(default_factory=list)

    def log(self, metrics, *, step):
        latest = torch.load(
            self.output / "checkpoints" / "latest.pt",
            map_location="cpu",
            weights_only=True,
        )
        if int(latest["step"]) != step:
            raise AssertionError("logger ran before the checkpoint commit")
        self.calls.append((step, dict(metrics)))


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.positives = enumerate_solutions(4)

    def test_overrepresented_negative_features_gain_positive_cost(self) -> None:
        negatives = np.ones((2, 16), dtype=np.int8)
        sampler = FixedSampler({0: negatives})
        model = BinaryBM(4)
        config = TrainingConfig(
            steps=1,
            perturbations_per_step=2,
            learning_rate=0.03,
            l2=0.0,
            seed=4,
        )
        with TemporaryDirectory() as directory:
            result = train(model, self.positives, sampler, directory, config)
        self.assertTrue(result.complete)
        self.assertTrue(bool(torch.all(model.B.detach() > 0)))
        self.assertTrue(bool(torch.all(model.K.detach() > 0)))

    def test_illegal_negative_states_are_not_filtered(self) -> None:
        negatives = np.zeros((3, 16), dtype=np.int8)
        sampler = FixedSampler({0: negatives})
        model = BinaryBM(4)
        config = TrainingConfig(steps=1, perturbations_per_step=3, seed=5)
        with TemporaryDirectory() as directory:
            result = train(model, self.positives, sampler, directory, config)
        metric = result.history[0]
        self.assertEqual(metric["negative_samples"], 3)
        self.assertEqual(metric["negative_valid_count_reporting_only"], 0)
        self.assertEqual(metric["negative_valid_rate_reporting_only"], 0.0)
        self.assertEqual(metric["sampler"]["rules_used_for_selection"], False)

    def test_all_returned_negative_count_may_exceed_perturbations(self) -> None:
        negatives = np.stack(
            [
                np.zeros(16, dtype=np.int8),
                np.zeros(16, dtype=np.int8),
                np.ones(16, dtype=np.int8),
                self.positives[0],
                self.positives[0],
            ]
        )
        sampler = AllReturnedFixedSampler(negatives)
        model = BinaryBM(4)
        config = TrainingConfig(
            steps=1,
            perturbations_per_step=2,
            learning_rate=0.03,
            seed=52,
        )
        with TemporaryDirectory() as directory:
            result = train(model, self.positives, sampler, directory, config)
        metric = result.history[0]
        self.assertEqual(metric["negative_samples"], 5)
        self.assertEqual(metric["sampler"]["candidate_policy"], "all_returned")
        self.assertEqual(metric["sampler"]["perturbations"], 2)
        self.assertEqual(metric["sampler"]["retained_states"], 5)

    def test_sampler_weights_control_negative_moments(self) -> None:
        state_a = np.zeros(16, dtype=np.int8)
        state_b = np.ones(16, dtype=np.int8)
        state_c = self.positives[0]
        weighted = WeightedFixedSampler(
            np.stack([state_a, state_b, state_c]),
            np.asarray([0.5, 0.25, 0.25]),
        )
        repeated = AllReturnedFixedSampler(
            np.stack([state_a, state_a, state_b, state_c])
        )
        config = TrainingConfig(
            steps=1,
            perturbations_per_step=2,
            learning_rate=0.03,
            seed=1214,
        )
        weighted_model = BinaryBM(4)
        repeated_model = BinaryBM(4)
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            weighted_result = train(
                weighted_model, self.positives, weighted, first, config
            )
            repeated_result = train(
                repeated_model, self.positives, repeated, second, config
            )
        torch.testing.assert_close(weighted_model.K, repeated_model.K)
        torch.testing.assert_close(weighted_model.B, repeated_model.B)
        self.assertAlmostEqual(
            weighted_result.history[0]["negative_weight_effective_rows"],
            8.0 / 3.0,
        )
        self.assertAlmostEqual(
            repeated_result.history[0]["negative_weight_effective_rows"],
            4.0,
        )

    def test_round_metrics_cover_conflicts_diversity_and_modes(self) -> None:
        negatives = np.stack(
            [
                self.positives[0],
                self.positives[0],
                self.positives[1],
                np.ones(16, dtype=np.int8),
            ]
        )
        sampler = FixedSampler({0: negatives})
        model = BinaryBM(4)
        config = TrainingConfig(steps=1, perturbations_per_step=4, seed=51)
        with TemporaryDirectory() as directory:
            result = train(model, self.positives, sampler, directory, config)
        metric = result.history[0]

        self.assertEqual(metric["negative_unique_states"], 3)
        self.assertAlmostEqual(metric["negative_duplicate_rate"], 0.25)
        self.assertAlmostEqual(
            metric["negative_entropy_nats"],
            float(-(0.5 * np.log(0.5) + 2 * 0.25 * np.log(0.25))),
        )
        self.assertAlmostEqual(metric["negative_inverse_simpson"], 8.0 / 3.0)
        self.assertAlmostEqual(metric["negative_maximum_state_frequency"], 0.5)
        self.assertAlmostEqual(metric["negative_mean_row_attack_pairs"], 6.0)
        self.assertAlmostEqual(metric["negative_mean_column_attack_pairs"], 6.0)
        self.assertAlmostEqual(
            metric["negative_mean_descending_diagonal_attack_pairs"], 3.5
        )
        self.assertAlmostEqual(
            metric["negative_mean_ascending_diagonal_attack_pairs"], 3.5
        )
        self.assertAlmostEqual(metric["negative_mean_attack_pairs"], 19.0)
        self.assertEqual(metric["negative_maximum_attack_pairs"], 76)
        self.assertEqual(metric["negative_covered_labelled_modes"], 2)
        self.assertAlmostEqual(metric["negative_labelled_mode_coverage_rate"], 1.0)
        self.assertEqual(metric["negative_covered_fundamental_classes"], 1)
        self.assertAlmostEqual(
            metric["negative_fundamental_class_coverage_rate"], 1.0
        )
        self.assertEqual(metric["negative_other_count_reporting_only"], 1)
        self.assertGreater(metric["K_norm_after_update"], 0.0)
        self.assertGreater(metric["B_norm_after_update"], 0.0)

    def test_resume_starts_at_next_step_without_repeating_work(self) -> None:
        zero = np.zeros((2, 16), dtype=np.int8)
        one = np.ones((2, 16), dtype=np.int8)
        config = TrainingConfig(
            steps=2,
            perturbations_per_step=2,
            learning_rate=0.03,
            seed=6,
        )
        with TemporaryDirectory() as directory:
            first_model = BinaryBM(4)
            first_sampler = FixedSampler({0: zero, 1: one})
            first_logger = CheckpointAssertingLogger(Path(directory))
            first = train(
                first_model,
                self.positives,
                first_sampler,
                directory,
                config,
                max_steps_this_invocation=1,
                metric_logger=first_logger,
            )
            self.assertFalse(first.complete)
            self.assertEqual(first_sampler.calls, [0])
            self.assertEqual([step for step, _ in first_logger.calls], [0])

            resumed_model = BinaryBM(4)
            resumed_sampler = FixedSampler({0: zero, 1: one})
            resumed_logger = CheckpointAssertingLogger(Path(directory))
            resumed = train(
                resumed_model,
                self.positives,
                resumed_sampler,
                directory,
                config,
                resume=True,
                metric_logger=resumed_logger,
            )
            self.assertTrue(resumed.complete)
            self.assertEqual(resumed_sampler.calls, [1])
            self.assertEqual([step for step, _ in resumed_logger.calls], [1])
            self.assertEqual([row["step"] for row in resumed.history], [0, 1])
            self.assertEqual(
                torch.load(
                    Path(directory) / "checkpoints" / "latest.pt",
                    map_location="cpu",
                    weights_only=True,
                )["step"],
                1,
            )

    def test_zero_energy_pseudolikelihood_is_log_two(self) -> None:
        model = BinaryBM(4)
        value = binary_pseudolikelihood_nll(
            model.to_binary_energy(), self.positives
        )
        self.assertAlmostEqual(value, float(np.log(2.0)), places=12)

    def test_logger_receives_flat_metrics_once_after_each_checkpoint(self) -> None:
        zero = np.zeros((2, 16), dtype=np.int8)
        one = np.ones((2, 16), dtype=np.int8)
        sampler = FixedSampler({0: zero, 1: one})
        model = BinaryBM(4)
        config = TrainingConfig(
            steps=2,
            perturbations_per_step=2,
            learning_rate=0.03,
            seed=7,
        )
        with TemporaryDirectory() as directory:
            logger = CheckpointAssertingLogger(Path(directory))
            result = train(
                model,
                self.positives,
                sampler,
                directory,
                config,
                metric_logger=logger,
            )
        self.assertTrue(result.complete)
        self.assertEqual([step for step, _ in logger.calls], [0, 1])
        for _, metrics in logger.calls:
            self.assertTrue(
                all(isinstance(value, (int, float)) for value in metrics.values())
            )
            self.assertIn(
                "positive_pseudolikelihood_nll_after_update", metrics
            )
            self.assertIn(
                "energy_gap_positive_minus_negative_before_update", metrics
            )
            self.assertIn("negative_unique_ratio", metrics)
            self.assertIn("negative_duplicate_rate", metrics)
            self.assertIn("negative_entropy_nats", metrics)
            self.assertIn("negative_inverse_simpson", metrics)
            self.assertIn("negative_mean_row_attack_pairs", metrics)
            self.assertIn("negative_mean_column_attack_pairs", metrics)
            self.assertIn(
                "negative_mean_descending_diagonal_attack_pairs", metrics
            )
            self.assertIn(
                "negative_mean_ascending_diagonal_attack_pairs", metrics
            )
            self.assertIn("negative_covered_labelled_modes", metrics)
            self.assertIn("negative_covered_fundamental_classes", metrics)
            self.assertIn("K_norm_after_update", metrics)
            self.assertIn("B_norm_after_update", metrics)
            self.assertIn("sampler/step", metrics)


if __name__ == "__main__":
    unittest.main()
