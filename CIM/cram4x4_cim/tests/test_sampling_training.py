import unittest
from unittest.mock import patch
import tempfile
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cram4x4_cim.energy import CRAM4x4, CategoricalEnergy, sufficient_statistics
from cram4x4_cim.kaiwu_backend import (
    CIMRequest,
    FakeCIMBackend,
    KaiwuBackend,
    KaiwuCredentialsError,
    KaiwuPerturbAndMapSampler,
    checkpoint_matrix_hashes,
    collect_blockwise_samples,
    normalize_spin_result,
    pack_blocks,
    select_blockwise_map,
)
from cram4x4_cim.inference import solve_conditionally
from cram4x4_cim.sampling import ExactCategoricalSampler, SampleBatch
from cram4x4_cim.sudoku import enumerate_solutions
from cram4x4_cim.training import MLTrainingConfig, fit_maximum_likelihood


class FixedNegativeSampler:
    def sample(self, energy, n_samples, temperature, rng, *, step=0):
        del energy, temperature, rng, step
        return SampleBatch(np.zeros((n_samples, 16), dtype=np.int64), {"sampler": "fixed"})


class RandomNegativeSampler:
    def sample(self, energy, n_samples, temperature, rng, *, step=0):
        del temperature, step
        states = rng.integers(
            0,
            energy.n_values,
            size=(n_samples, energy.n_variables),
            dtype=np.int64,
        )
        return SampleBatch(states, {"sampler": "random"})


class SamplingAndTrainingTests(unittest.TestCase):
    def test_exact_sampler_toy_distribution_and_nll_gradient_sign(self):
        pairs = np.array([[0, 1]], dtype=np.int64)
        pair = np.array([[[0.2, -0.3], [0.5, 0.1]]], dtype=np.float64)
        unary = np.array([[0.1, -0.2], [0.0, 0.4]], dtype=np.float64)
        energy = CategoricalEnergy(pair, unary, pairs)
        exact = ExactCategoricalSampler(maximum_states=16)
        states, probabilities = exact.distribution(energy, 1.0)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)

        positive = np.array([[0, 0]], dtype=np.int64)
        pos_pair, _ = sufficient_statistics(positive, pairs, n_values=2)
        model_pair = np.zeros_like(pos_pair)
        for state, probability in zip(states, probabilities):
            model_pair[0, state[0], state[1]] += probability
        analytic = pos_pair[0, 0, 0] - model_pair[0, 0, 0]

        epsilon = 1e-6
        def nll(value):
            changed = pair.copy()
            changed[0, 0, 0] = value
            candidate = CategoricalEnergy(changed, unary, pairs)
            all_energy = np.asarray(candidate.evaluate(states))
            return float(candidate.evaluate(positive[0]) + np.log(np.exp(-all_energy).sum()))

        finite = (nll(pair[0, 0, 0] + epsilon) - nll(pair[0, 0, 0] - epsilon)) / (2 * epsilon)
        self.assertAlmostEqual(finite, analytic, places=6)

    def test_one_training_step_uses_positive_minus_negative_nll_gradient(self):
        model = CRAM4x4()
        result = fit_maximum_likelihood(
            model,
            enumerate_solutions(),
            FixedNegativeSampler(),
            MLTrainingConfig(steps=1, negative_samples=16, learning_rate=0.05, l2=0.0),
        )
        self.assertEqual(len(result.history), 1)
        self.assertGreater(float(model.K[0, 0, 0].detach()), 0.0)
        self.assertEqual(result.history[0]["negative_sudoku_valid_rate"], 0.0)

    def test_pack_normalize_and_blockwise_selection(self):
        block_a = np.array([[0, 1], [1, 0]], dtype=np.int16)
        block_b = np.array([[0, -1], [-1, 0]], dtype=np.int16)
        packed, slices = pack_blocks([block_a, block_b], max_spins=10)
        self.assertEqual(packed.shape, (4, 4))
        raw = np.array([[1, 1, 1, 1], [1, -1, 1, -1]], dtype=np.int8)
        selected = select_blockwise_map(raw, [block_a, block_b], slices)
        self.assertEqual(selected.shape, (2, 2))
        np.testing.assert_array_equal(selected[0], raw[0, :2])
        np.testing.assert_array_equal(selected[1], raw[1, 2:])
        self.assertEqual(normalize_spin_result(np.ones((11, 4)), 4).shape, (11, 4))

    def test_collect_blockwise_samples_keeps_every_row_and_duplicate(self):
        raw = np.array(
            [
                [1, -1, -1, 1],
                [-1, 1, 1, -1],
                [-1, 1, 1, -1],
            ],
            dtype=np.int8,
        )
        collected = collect_blockwise_samples(raw, [slice(0, 2), slice(2, 4)])
        expected = np.concatenate((raw[:, :2], raw[:, 2:]), axis=0)
        np.testing.assert_array_equal(collected, expected)
        self.assertEqual(collected.shape, (6, 2))

    def test_all_returned_policy_preserves_sampling_frequencies(self):
        def callback(request):
            blocks = request.matrix.shape[0] // 65
            rows = []
            for digit in (0, 1, 1):
                onehot_spin = np.full((16, 4), -1, dtype=np.int8)
                onehot_spin[:, digit] = 1
                block = np.concatenate((onehot_spin.reshape(-1), np.ones(1, dtype=np.int8)))
                rows.append(np.tile(block, blocks))
            return np.stack(rows)

        backend = FakeCIMBackend(callback)
        sampler = KaiwuPerturbAndMapSampler(
            backend,
            matrix_scale=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            candidate_policy="all_returned",
        )
        batch = sampler.sample(
            CRAM4x4().to_categorical(),
            2,
            1.0,
            np.random.default_rng(17),
        )

        self.assertEqual(batch.states.shape, (3, 16))
        np.testing.assert_array_equal(batch.states[0], np.zeros(16, dtype=np.int64))
        np.testing.assert_array_equal(batch.states[1:], np.ones((2, 16), dtype=np.int64))
        self.assertEqual(batch.diagnostics["returned_rows_per_task"], [3])
        self.assertEqual(batch.diagnostics["candidate_states_before_onehot"], 3)
        self.assertEqual(batch.diagnostics["onehot_valid_candidates"], 3)
        self.assertEqual(batch.diagnostics["onehot_invalid_candidates"], 0)
        self.assertEqual(batch.diagnostics["discarded_valid_candidates"], 0)
        self.assertEqual(batch.diagnostics["returned_samples"], 3)
        self.assertTrue(batch.diagnostics["all_returned_samples_used"])
        self.assertEqual(batch.diagnostics["independent_factor_perturbations"], 1)
        block = batch.diagnostics["per_block_sampling"]
        self.assertEqual(len(block), 1)
        self.assertEqual(block[0]["returned_rows"], 3)
        self.assertEqual(block[0]["onehot_valid"], 3)
        self.assertEqual(block[0]["unique_valid_states"], 2)
        self.assertAlmostEqual(block[0]["duplicate_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(block[0]["maximum_state_frequency"], 2.0 / 3.0)

    def test_training_uses_an_oversized_negative_batch_without_truncation(self):
        class FrequencySampler:
            def sample(self, energy, n_samples, temperature, rng, *, step=0):
                del energy, temperature, rng, step
                zeros = np.zeros((n_samples, 16), dtype=np.int64)
                ones = np.ones((n_samples, 16), dtype=np.int64)
                return SampleBatch(
                    np.concatenate((zeros, ones), axis=0),
                    {"sampler": "frequency"},
                )

        result = fit_maximum_likelihood(
            CRAM4x4(),
            enumerate_solutions(),
            FrequencySampler(),
            MLTrainingConfig(
                steps=1,
                negative_samples=4,
                learning_rate=0.01,
                l2=0.0,
            ),
        )
        metric = result.history[0]
        self.assertEqual(metric["negative_samples_requested_minimum"], 4)
        self.assertEqual(metric["negative_samples_used"], 8)
        self.assertAlmostEqual(metric["unary_moment_mae"], 0.25)

    def test_kaiwu_backend_is_lazy_and_missing_credentials_are_clear(self):
        backend = KaiwuBackend()
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(KaiwuCredentialsError):
                backend._connect()

    def test_checkpoint_matrix_hashes_reads_new_and_legacy_evidence(self):
        expected = ["matrix-md5"]
        self.assertEqual(
            checkpoint_matrix_hashes({"checkpoint_matrix_hashes": expected}),
            expected,
        )
        self.assertEqual(
            checkpoint_matrix_hashes(
                {"platform_task_ids_from_checkpoint": expected}
            ),
            expected,
        )
        self.assertEqual(
            checkpoint_matrix_hashes(
                {
                    "checkpoint_matrix_hashes": expected,
                    "platform_task_ids_from_checkpoint": expected,
                }
            ),
            expected,
        )
        with self.assertRaisesRegex(ValueError, "disagrees"):
            checkpoint_matrix_hashes(
                {
                    "checkpoint_matrix_hashes": ["new"],
                    "platform_task_ids_from_checkpoint": ["legacy"],
                }
            )

    def test_backend_records_checkpoint_suffix_as_matrix_hash_not_task_id(self):
        matrix = np.array([[0, 3], [3, 0]], dtype=np.int16)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_dir = Path(directory)

            class FakeOptimizer:
                def __init__(self, **kwargs):
                    self.task_name = kwargs["task_name"]

                def solve(self, submitted, **kwargs):
                    del submitted, kwargs
                    suffix = "deterministic-matrix-hash"
                    (checkpoint_dir / f"{self.task_name}_{suffix}_results.pkl").touch()
                    return np.ones((10, 2), dtype=np.int8)

            backend = KaiwuBackend(checkpoint_dir=checkpoint_dir)
            backend._kw = SimpleNamespace(
                cim=SimpleNamespace(CIMOptimizer=FakeOptimizer)
            )
            backend._task_mode = SimpleNamespace(SAMPLING="sampling")
            backend.solve(CIMRequest(matrix, "independent-task", sample_number=10))

            record = backend.solve_records[-1]
            expected = ["deterministic-matrix-hash"]
            self.assertEqual(record["checkpoint_matrix_hashes"], expected)
            self.assertEqual(
                record["platform_task_ids_from_checkpoint"], expected
            )
            self.assertTrue(
                record["platform_task_ids_from_checkpoint_deprecated"]
            )
            self.assertIn("not a platform task ID", record["checkpoint_suffix_semantics"])

    def test_65_spin_blocks_pack_eight_per_550_spin_task(self):
        block = np.zeros((65, 65), dtype=np.int16)
        block[0, 1] = block[1, 0] = 1
        packed, slices = pack_blocks([block.copy() for _ in range(8)], max_spins=550)
        self.assertEqual(packed.shape, (520, 520))
        self.assertEqual(len(slices), 8)
        with self.assertRaises(ValueError):
            pack_blocks([block.copy() for _ in range(9)], max_spins=550)

    def test_1000_spin_request_accepts_fifteen_65_spin_blocks_but_not_sixteen(self):
        """The 1000-bit profile must be explicit and enforce its own hard limit."""

        block = np.zeros((65, 65), dtype=np.int16)
        block[0, 1] = block[1, 0] = 1
        packed, slices = pack_blocks([block.copy() for _ in range(15)], max_spins=1000)
        self.assertEqual(packed.shape, (975, 975))
        self.assertEqual(len(slices), 15)

        request = CIMRequest(
            packed,
            "cram4x4_1000bit_contract",
            max_spins=1000,
            requested_device_profile="spqc-1000",
        )
        self.assertEqual(request.matrix.shape, (975, 975))
        self.assertEqual(request.max_spins, 1000)
        self.assertEqual(request.requested_device_profile, "spqc-1000")

        with self.assertRaises(ValueError):
            pack_blocks([block.copy() for _ in range(16)], max_spins=1000)

    def test_kaiwu_perturb_sampler_rejects_only_onehot_invalid(self):
        def callback(request):
            blocks = request.matrix.shape[0] // 65
            categorical_zero = np.tile(np.array([1, -1, -1, -1], dtype=np.int8), 16)
            raw_block = np.concatenate((categorical_zero, np.array([1], dtype=np.int8)))
            row = np.tile(raw_block, blocks)
            return np.tile(row, (11, 1))

        backend = FakeCIMBackend(callback)
        sampler = KaiwuPerturbAndMapSampler(
            backend,
            matrix_scale=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
        )
        batch = sampler.sample(
            CRAM4x4().to_categorical(),
            9,
            1.0,
            np.random.default_rng(5),
        )
        self.assertEqual(batch.states.shape, (9, 16))
        np.testing.assert_array_equal(batch.states, np.zeros((9, 16), dtype=np.int64))
        self.assertEqual(batch.diagnostics["onehot_valid_rate"], 1.0)
        self.assertEqual(batch.diagnostics["sudoku_valid_rate"], 0.0)
        self.assertEqual(len(backend.requests), 2)

    def test_blockwise_map_can_span_multiple_full_tasks(self):
        def callback(request):
            blocks = request.matrix.shape[0] // 65
            categorical_zero = np.tile(
                np.array([1, -1, -1, -1], dtype=np.int8), 16
            )
            raw_block = np.concatenate(
                (categorical_zero, np.array([1], dtype=np.int8))
            )
            return np.tile(np.tile(raw_block, blocks), (10, 1))

        backend = FakeCIMBackend(callback)
        sampler = KaiwuPerturbAndMapSampler(
            backend,
            matrix_scale=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            max_physical_spins=1000,
            requested_device_profile="spqc-1000",
            fill_device_capacity=True,
            maximum_submission_factor=1,
            maximum_remote_tasks=2,
        )
        batch = sampler.sample(
            CRAM4x4().to_categorical(),
            20,
            1.0,
            np.random.default_rng(23),
        )

        self.assertEqual(batch.states.shape, (20, 16))
        self.assertEqual(len(backend.requests), 2)
        self.assertEqual(
            [request.matrix.shape for request in backend.requests],
            [(975, 975), (975, 975)],
        )
        self.assertEqual(batch.diagnostics["submitted_perturbations"], 30)
        self.assertEqual(batch.diagnostics["discarded_valid_candidates"], 10)
        self.assertEqual(batch.diagnostics["tasks"], 2)
        self.assertEqual(
            batch.diagnostics["returned_sample_task_indices"],
            [0] * 15 + [1] * 5,
        )

    def test_blockwise_task_indices_stay_aligned_after_rejection_and_truncation(self):
        calls = 0

        def callback(request):
            nonlocal calls
            blocks = request.matrix.shape[0] // 65
            if calls == 0:
                # All-zero binary groups violate one-hot, so every winner from
                # the first remote task must be rejected and replaced.
                raw_block = np.concatenate(
                    (np.full(64, -1, dtype=np.int8), np.array([1], dtype=np.int8))
                )
            else:
                categorical_zero = np.tile(
                    np.array([1, -1, -1, -1], dtype=np.int8), 16
                )
                raw_block = np.concatenate(
                    (categorical_zero, np.array([1], dtype=np.int8))
                )
            calls += 1
            return np.tile(np.tile(raw_block, blocks), (10, 1))

        backend = FakeCIMBackend(callback)
        sampler = KaiwuPerturbAndMapSampler(
            backend,
            matrix_scale=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            max_physical_spins=1000,
            requested_device_profile="spqc-1000",
            fill_device_capacity=True,
            maximum_submission_factor=3,
            maximum_remote_tasks=3,
        )
        batch = sampler.sample(
            CRAM4x4().to_categorical(),
            20,
            1.0,
            np.random.default_rng(24),
        )

        self.assertEqual(batch.states.shape, (20, 16))
        self.assertEqual(len(backend.requests), 3)
        self.assertEqual(batch.diagnostics["submitted_perturbations"], 45)
        self.assertEqual(batch.diagnostics["onehot_invalid_candidates"], 15)
        self.assertEqual(batch.diagnostics["discarded_valid_candidates"], 10)
        self.assertEqual(
            batch.diagnostics["returned_sample_task_indices"],
            [1] * 15 + [2] * 5,
        )

    def test_fake_cim_diagnostics_cannot_claim_hardware_evidence_or_postprocessing(self):
        """A fake backend must be auditable and must never masquerade as pure real CIM."""

        def callback(request):
            blocks = request.matrix.shape[0] // 65
            categorical_zero = np.tile(np.array([1, -1, -1, -1], dtype=np.int8), 16)
            raw_block = np.concatenate((categorical_zero, np.array([1], dtype=np.int8)))
            return np.tile(np.tile(raw_block, blocks), (10, 1))

        backend = FakeCIMBackend(callback)
        sampler = KaiwuPerturbAndMapSampler(
            backend,
            matrix_scale=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
        )
        batch = sampler.sample(
            CRAM4x4().to_categorical(),
            1,
            1.0,
            np.random.default_rng(13),
        )

        self.assertNotEqual(batch.diagnostics["evidence"], "real-cim")
        self.assertIs(batch.diagnostics["hardware_generated"], False)
        self.assertIsNone(batch.diagnostics["fallback_backend"])
        self.assertIs(type(batch.diagnostics["software_negative_samples"]), int)
        self.assertEqual(batch.diagnostics["software_negative_samples"], 0)
        self.assertIs(batch.diagnostics["sudoku_filter_on_negative_states"], False)
        self.assertEqual(batch.diagnostics["post_cim_gibbs_sweeps"], 0)
        self.assertEqual(batch.diagnostics["post_cim_local_moves"], 0)
        self.assertEqual(len(backend.requests), 1)
        expected_hash = hashlib.sha256(
            backend.requests[0].matrix.tobytes(order="C")
        ).hexdigest()
        reported_hashes = batch.diagnostics["packed_matrix_sha256"]
        self.assertIsInstance(reported_hashes, list)
        self.assertEqual(len(reported_hashes), len(backend.requests))
        self.assertGreaterEqual(len(reported_hashes[0]), 12)
        self.assertTrue(expected_hash.startswith(reported_hashes[0]))

    def test_remote_task_budget_is_cumulative(self):
        def callback(request):
            blocks = request.matrix.shape[0] // 65
            logical = np.tile(np.array([1, -1, -1, -1], dtype=np.int8), 16)
            block = np.concatenate((logical, np.array([1], dtype=np.int8)))
            return np.tile(np.tile(block, blocks), (10, 1))

        sampler = KaiwuPerturbAndMapSampler(
            FakeCIMBackend(callback),
            matrix_scale=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            maximum_remote_tasks=1,
        )
        with self.assertRaisesRegex(RuntimeError, "task budget"):
            sampler.sample(
                CRAM4x4().to_categorical(),
                9,
                1.0,
                np.random.default_rng(1),
            )

    def test_fully_clued_board_needs_no_sampler_call(self):
        class FailingSampler:
            def sample(self, *args, **kwargs):
                raise AssertionError("sampler should not run for a complete board")

        board = enumerate_solutions()[0]
        result = solve_conditionally(
            CRAM4x4().to_categorical(),
            board,
            FailingSampler(),
            n_samples=4,
            temperature=1.0,
        )
        self.assertTrue(result.valid)
        np.testing.assert_array_equal(result.board, board)
        with self.assertRaises(ValueError):
            solve_conditionally(
                CRAM4x4().to_categorical(),
                board,
                FailingSampler(),
                n_samples=0,
                temperature=1.0,
            )
        contradictory = np.full(16, -1, dtype=np.int64)
        contradictory[0] = contradictory[1] = 0
        with self.assertRaisesRegex(ValueError, "violate"):
            solve_conditionally(
                CRAM4x4().to_categorical(),
                contradictory,
                FailingSampler(),
                n_samples=4,
                temperature=1.0,
            )

    def test_training_rejects_nonfinite_hyperparameters(self):
        with self.assertRaises(ValueError):
            fit_maximum_likelihood(
                CRAM4x4(),
                enumerate_solutions(),
                FixedNegativeSampler(),
                MLTrainingConfig(steps=1, negative_samples=4, l2=float("nan")),
            )

    def test_required_real_cim_evidence_rejects_before_parameter_update(self):
        """Strict CIM training must fail closed before Adam can mutate K or B."""

        class NonHardwareSampler:
            def sample(self, energy, n_samples, temperature, rng, *, step=0):
                del energy, temperature, rng, step
                return SampleBatch(
                    np.zeros((n_samples, 16), dtype=np.int64),
                    {
                        "sampler": "fake-cim",
                        "evidence": "fake-cim",
                        "hardware_generated": False,
                        "post_cim_gibbs_sweeps": 0,
                        "post_cim_local_moves": 0,
                    },
                )

        model = CRAM4x4()
        before_k = model.K.detach().cpu().numpy().copy()
        before_b = model.B.detach().cpu().numpy().copy()
        with self.assertRaises((RuntimeError, ValueError)):
            fit_maximum_likelihood(
                model,
                enumerate_solutions(),
                NonHardwareSampler(),
                MLTrainingConfig(
                    steps=1,
                    negative_samples=8,
                    learning_rate=0.05,
                    l2=0.0,
                ),
                required_negative_evidence="real-cim",
            )
        np.testing.assert_array_equal(model.K.detach().cpu().numpy(), before_k)
        np.testing.assert_array_equal(model.B.detach().cpu().numpy(), before_b)

    def test_step_checkpoint_can_resume_optimizer_and_rng(self):
        positives = enumerate_solutions()
        config_one = MLTrainingConfig(
            steps=1,
            negative_samples=8,
            learning_rate=0.01,
            l2=0.0,
            seed=4,
        )
        with tempfile.TemporaryDirectory() as directory:
            first = CRAM4x4()
            result_one = fit_maximum_likelihood(
                first,
                positives,
                RandomNegativeSampler(),
                config_one,
                checkpoint_dir=directory,
            )
            latest = Path(directory) / "latest.pt"
            self.assertTrue(latest.exists())
            second = CRAM4x4()
            result_two = fit_maximum_likelihood(
                second,
                positives,
                RandomNegativeSampler(),
                MLTrainingConfig(
                    steps=2,
                    negative_samples=8,
                    learning_rate=0.01,
                    l2=0.0,
                    seed=4,
                ),
                checkpoint_dir=directory,
                resume_checkpoint=latest,
            )
            continuous = CRAM4x4()
            continuous_result = fit_maximum_likelihood(
                continuous,
                positives,
                RandomNegativeSampler(),
                MLTrainingConfig(
                    steps=2,
                    negative_samples=8,
                    learning_rate=0.01,
                    l2=0.0,
                    seed=4,
                ),
            )
        self.assertEqual(len(result_one.history), 1)
        self.assertEqual(len(result_two.history), 2)
        self.assertEqual(result_two.history, continuous_result.history)
        np.testing.assert_allclose(second.K.detach().numpy(), continuous.K.detach().numpy())
        np.testing.assert_allclose(second.B.detach().numpy(), continuous.B.detach().numpy())


if __name__ == "__main__":
    unittest.main()
