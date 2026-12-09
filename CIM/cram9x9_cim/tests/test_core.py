from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cram4x4_cim.energy import sufficient_statistics
from cram4x4_cim.kaiwu_backend import FakeCIMBackend

from cram9x9_cim.encoding import (
    IsingEnergy,
    binary_to_spins,
    compile_multi_reference_encoding,
    decode_multi_reference_spins,
    multi_reference_alignment_mask,
    quantize_zero_preserving,
)
from cram9x9_cim.energy import CRAM9x9
from cram9x9_cim.inference import evaluate_states_chunked
from cram9x9_cim.inference import compile_fixed_scale_preflight
from cram9x9_cim.inference import solve_with_real_cim
from cram9x9_cim.inference import validate_runtime_matrix_hashes
from cram9x9_cim.inference import verify_clue_reduction_identity
from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler
from cram9x9_cim.sampling import HardwareSampleBatch, RealCIMFactorSampler
from cram9x9_cim.sudoku import N_CELLS, N_VALUES
from cram9x9_cim.training import sufficient_statistics_chunked


class CoreTests(unittest.TestCase):
    def test_dense_model_dimensions_and_snapshot(self) -> None:
        model = CRAM9x9()
        self.assertEqual(tuple(model.K.shape), (3240, 9, 9))
        self.assertEqual(tuple(model.B.shape), (81, 9))
        self.assertEqual(model.parameter_count, 263_169)
        labels = torch.arange(81, dtype=torch.long).reshape(1, 81) % 9
        self.assertEqual(tuple(model.one_hot(labels).shape), (1, 81, 9))
        self.assertEqual(float(model.board_energy(labels)), 0.0)
        self.assertEqual(model.to_categorical().n_variables, 81)

    def test_chunked_statistics_match_reference(self) -> None:
        rng = np.random.default_rng(4)
        samples = rng.integers(0, 9, size=(17, 81), dtype=np.int64)
        model = CRAM9x9()
        pairs = model.pairs.T.numpy()
        expected_pair, expected_unary = sufficient_statistics(
            samples, pairs, n_values=9
        )
        actual_pair, actual_unary = sufficient_statistics_chunked(
            samples, pairs, edge_chunk=37
        )
        np.testing.assert_allclose(actual_pair, expected_pair, atol=0, rtol=0)
        np.testing.assert_allclose(actual_unary, expected_unary, atol=0, rtol=0)

    def test_zero_preserving_mapping(self) -> None:
        matrix = np.asarray(
            [[0.0, -14.0, 0.0], [-14.0, 0.0, 2.0], [0.0, 2.0, 0.0]]
        )
        quantized = quantize_zero_preserving(matrix)
        self.assertEqual(quantized.integer[0, 2], 0)
        self.assertEqual(quantized.integer[2, 0], 0)
        self.assertGreaterEqual(int(quantized.integer.min()), -128)
        self.assertLessEqual(int(quantized.integer.max()), 127)
        self.assertAlmostEqual(quantized.scale, 128.0 / 14.0)

    def test_multi_reference_aligned_energy_identity_and_gauge(self) -> None:
        rng = np.random.default_rng(20261204)
        coupling = rng.normal(size=(5, 5))
        coupling = np.triu(coupling, 1)
        coupling += coupling.T
        ising = IsingEnergy(
            bias=rng.normal(size=5),
            coupling=coupling,
            offset=1.25,
        )
        encoded = compile_multi_reference_encoding(
            ising,
            reference_spins=4,
            synchronization_penalty=0.75,
        )
        logical = rng.choice([-1, 1], size=(23, 5)).astype(np.int8)
        gauges = rng.choice([-1, 1], size=(23, 1)).astype(np.int8)
        physical = np.concatenate(
            [logical * gauges, np.repeat(gauges, 4, axis=1)], axis=1
        )
        np.testing.assert_allclose(
            encoded.energy(physical), ising.energy(logical), atol=1e-12, rtol=1e-12
        )
        np.testing.assert_array_equal(
            decode_multi_reference_spins(physical, 4), logical
        )
        np.testing.assert_allclose(
            encoded.energy(-physical), encoded.energy(physical), atol=1e-12, rtol=0
        )

    def test_multi_reference_alignment_is_strict(self) -> None:
        raw = np.asarray(
            [
                [1, -1, 1, 1, 1],
                [-1, 1, -1, -1, -1],
                [1, 1, 1, -1, 1],
            ],
            dtype=np.int8,
        )
        np.testing.assert_array_equal(
            multi_reference_alignment_mask(raw, 3), [True, True, False]
        )
        np.testing.assert_array_equal(
            decode_multi_reference_spins(raw[:2], 3), [[1, -1], [1, -1]]
        )
        with self.assertRaisesRegex(ValueError, "batch rows \\[2\\]"):
            decode_multi_reference_spins(raw, 3)

    def test_multi_reference_global_minima_are_aligned(self) -> None:
        ising = IsingEnergy(
            bias=np.asarray([0.7, -0.2]),
            coupling=np.asarray([[0.0, 0.4], [0.4, 0.0]]),
            offset=-0.3,
        )
        encoded = compile_multi_reference_encoding(
            ising,
            reference_spins=3,
            synchronization_penalty=0.6,
        )
        width = encoded.logical_spins + encoded.reference_spins
        integers = np.arange(1 << width, dtype=np.uint16)[:, None]
        shifts = np.arange(width, dtype=np.uint16)[None, :]
        physical = (2 * ((integers >> shifts) & 1) - 1).astype(np.int8)
        energies = np.asarray(encoded.energy(physical))
        minima = physical[np.isclose(energies, energies.min(), atol=1e-12, rtol=0)]
        self.assertTrue(np.asarray(multi_reference_alignment_mask(minima, 3)).all())

        logical_integers = np.arange(1 << 2, dtype=np.uint8)[:, None]
        logical = (
            2
            * (
                (logical_integers >> np.arange(2, dtype=np.uint8)[None, :])
                & 1
            )
            - 1
        ).astype(np.int8)
        decoded = decode_multi_reference_spins(minima, 3)
        self.assertTrue(
            np.allclose(
                ising.energy(decoded),
                np.min(ising.energy(logical)),
                atol=1e-12,
            )
        )

    def test_chunked_energy_matches_generic_evaluator(self) -> None:
        rng = np.random.default_rng(12)
        model = CRAM9x9()
        with torch.no_grad():
            model.K.normal_(generator=torch.Generator().manual_seed(2))
            model.B.normal_(generator=torch.Generator().manual_seed(3))
        energy = model.to_categorical()
        states = rng.integers(0, 9, size=(13, 81), dtype=np.int64)
        expected = energy.evaluate(states)
        actual = evaluate_states_chunked(energy, states, edge_chunk=61)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-12)

    def test_clue_reduction_changes_spin_width(self) -> None:
        energy = CRAM9x9().to_categorical()
        clues = np.full(81, -1, dtype=np.int64)
        clues[:30] = np.arange(30) % 9
        reduced, free = energy.reduce_clues(clues)
        self.assertEqual(reduced.n_variables, 51)
        self.assertEqual(len(free), 51)
        self.assertEqual(reduced.n_variables * 9 + 1, 460)

    def test_clue_reduction_energy_identity_on_nontrivial_states(self) -> None:
        model = CRAM9x9()
        with torch.no_grad():
            model.K.normal_(generator=torch.Generator().manual_seed(40), std=0.02)
            model.B.normal_(generator=torch.Generator().manual_seed(41), std=0.02)
        clues = np.full(81, -1, dtype=np.int64)
        valid = np.asarray(
            [
                (row * 3 + row // 3 + col) % 9
                for row in range(9)
                for col in range(9)
            ],
            dtype=np.int64,
        )
        clues[:34] = valid[:34]
        evidence = verify_clue_reduction_identity(
            model.to_categorical(), clues, seed=29, random_states=10
        )
        self.assertTrue(evidence["passed"])
        self.assertLessEqual(evidence["maximum_absolute_error"], 1e-8)
        self.assertEqual(evidence["tested_states"], 10)

    def test_fixed_scale_preflight_compiles_hashes_and_gates(self) -> None:
        clues = np.full(81, -1, dtype=np.int64)
        valid = np.asarray(
            [
                (row * 3 + row // 3 + col) % 9
                for row in range(9)
                for col in range(9)
            ],
            dtype=np.int64,
        )
        clues[:34] = valid[:34]
        sampler = MultiReferenceCIMFactorSampler(
            backend=object(),
            evidence_dir="unused",
            task_prefix="preflight",
            reference_spins=8,
            synchronization_penalty=127.0 / 24.0,
            onehot_penalty=8.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            quantization_scale=48.0,
            sample_number=100,
            max_physical_spins=1000,
        )
        evidence = compile_fixed_scale_preflight(
            CRAM9x9().to_categorical(),
            clues,
            sampler,
            replicas=5,
            seed=7,
            minimum_learned_k_survival_rate=0.6,
            maximum_nonzero_to_zero_rate=0.75,
        )
        self.assertEqual(evidence["quantization_scale"], 48.0)
        self.assertEqual(evidence["expected_onehot_integer_edge"], -96)
        self.assertEqual(evidence["expected_reference_sync_integer_edge"], 127)
        self.assertEqual(evidence["exact_zero_to_nonzero"], 0)
        self.assertEqual(evidence["minimum_onehot_edge_survival_rate"], 1.0)
        self.assertEqual(evidence["minimum_reference_sync_survival_rate"], 1.0)
        self.assertEqual(len(evidence["integer_matrix_sha256"]), 5)
        self.assertEqual(evidence["planned_remote_tasks"], 3)
        self.assertEqual(evidence["packed_replica_counts"], [2, 2, 1])
        self.assertTrue(evidence["passed"])

    def test_fixed_scale_preflight_accepts_manifest_bound_onehot_level(self) -> None:
        clues = np.full(81, -1, dtype=np.int64)
        valid = np.asarray(
            [
                (row * 3 + row // 3 + col) % 9
                for row in range(9)
                for col in range(9)
            ],
            dtype=np.int64,
        )
        clues[:34] = valid[:34]
        sampler = MultiReferenceCIMFactorSampler(
            backend=object(),
            evidence_dir="unused",
            task_prefix="preflight-p105",
            reference_spins=8,
            synchronization_penalty=127.0 / 24.0,
            onehot_penalty=10.5,
            unary_scale=0.0,
            pairwise_scale=0.0,
            quantization_scale=48.0,
            sample_number=100,
            max_physical_spins=1000,
        )
        evidence = compile_fixed_scale_preflight(
            CRAM9x9().to_categorical(),
            clues,
            sampler,
            replicas=2,
            seed=17,
            minimum_learned_k_survival_rate=0.6,
            maximum_nonzero_to_zero_rate=0.75,
        )
        self.assertEqual(evidence["expected_onehot_integer_edge"], -126)
        self.assertEqual(evidence["observed_onehot_integer_values"], [-126])
        self.assertEqual(evidence["expected_reference_sync_integer_edge"], 127)
        self.assertTrue(evidence["passed"])

    def test_fixed_scale_preflight_rejects_onehot_level_outside_int8(self) -> None:
        clues = np.full(81, -1, dtype=np.int64)
        valid = np.asarray(
            [
                (row * 3 + row // 3 + col) % 9
                for row in range(9)
                for col in range(9)
            ],
            dtype=np.int64,
        )
        clues[:34] = valid[:34]
        sampler = MultiReferenceCIMFactorSampler(
            backend=object(),
            evidence_dir="unused",
            task_prefix="preflight-overflow",
            reference_spins=8,
            synchronization_penalty=127.0 / 24.0,
            onehot_penalty=11.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            quantization_scale=48.0,
            sample_number=100,
            max_physical_spins=1000,
        )
        with self.assertRaisesRegex(RuntimeError, r"\[-128,-1\]"):
            compile_fixed_scale_preflight(
                CRAM9x9().to_categorical(),
                clues,
                sampler,
                replicas=1,
                seed=19,
                minimum_learned_k_survival_rate=0.6,
                maximum_nonzero_to_zero_rate=0.75,
            )

    def test_runtime_matrix_hash_validation_binds_backend_records(self) -> None:
        preflight = {
            "integer_matrix_sha256": ["a", "a", "a"],
            "packed_matrix_sha256": ["b", "c"],
        }
        diagnostics = {
            "task_records": [
                {
                    "packed_matrix_sha256": "b",
                    "blocks": [
                        {"integer_matrix_sha256": "a"},
                        {"integer_matrix_sha256": "a"},
                    ],
                    "backend_record": {"matrix_sha256": "b"},
                },
                {
                    "packed_matrix_sha256": "c",
                    "blocks": [{"integer_matrix_sha256": "a"}],
                    "backend_record": {"matrix_sha256": "c"},
                },
            ]
        }
        evidence = validate_runtime_matrix_hashes(preflight, diagnostics)
        self.assertTrue(evidence["offline_preflight_match"])
        self.assertEqual(evidence["submitted_tasks"], 2)
        diagnostics["task_records"][1]["backend_record"]["matrix_sha256"] = "x"
        with self.assertRaisesRegex(RuntimeError, "backend matrix hash"):
            validate_runtime_matrix_hashes(preflight, diagnostics)

    def test_sampler_uses_one_common_scale_per_step(self) -> None:
        binary = np.zeros(N_CELLS * N_VALUES, dtype=np.int8)
        binary[np.arange(N_CELLS) * N_VALUES] = 1
        logical = binary_to_spins(binary)
        physical = np.concatenate([logical, np.ones(1, dtype=np.int8)])

        def callback(request):
            self.assertEqual(request.matrix.shape, (730, 730))
            return np.repeat(physical[None, :], 10, axis=0)

        with TemporaryDirectory() as directory:
            sampler = RealCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="test9x9",
                sample_number=10,
                onehot_penalty=8.0,
                unary_scale=0.2,
                pairwise_scale=2.0,
            )
            batch = sampler.sample(
                CRAM9x9().to_categorical(),
                perturbations=2,
                temperature=1.0,
                rng=np.random.default_rng(9),
                step=0,
            )
        self.assertEqual(batch.states.shape, (20, 81))
        scales = [
            block["common_step_scale"]
            for task in batch.diagnostics["task_records"]
            for block in task["blocks"]
        ]
        self.assertEqual(len(scales), 2)
        self.assertEqual(scales[0], scales[1])
        self.assertEqual(batch.diagnostics["tasks"], 2)
        self.assertEqual(batch.diagnostics["blocks_per_task"], 1)

    def test_blockwise_map_retains_one_state_per_replica(self) -> None:
        binary = np.zeros(N_CELLS * N_VALUES, dtype=np.int8)
        binary[np.arange(N_CELLS) * N_VALUES] = 1
        physical = np.concatenate([binary_to_spins(binary), [1]]).astype(np.int8)

        def callback(request):
            return np.repeat(physical[None, :], 10, axis=0)

        with TemporaryDirectory() as directory:
            sampler = RealCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="map9x9",
                sample_number=10,
                unary_scale=0.0,
                pairwise_scale=0.0,
            )
            batch = sampler.sample(
                CRAM9x9().to_categorical(),
                perturbations=2,
                temperature=1.0,
                rng=np.random.default_rng(3),
                step=0,
                candidate_policy="blockwise_map",
            )
        self.assertEqual(batch.states.shape, (2, 81))
        self.assertEqual(batch.diagnostics["candidate_rows"], 20)

    def test_inference_does_not_use_sudoku_oracle_for_selection(self) -> None:
        model = CRAM9x9()
        with torch.no_grad():
            model.B[:, 0] = -2.0
            model.B[:, 1] = -1.0
        states = np.stack(
            [np.zeros(81, dtype=np.int64), np.ones(81, dtype=np.int64)]
        )

        class StubSampler:
            def sample(self, *args, **kwargs):
                return HardwareSampleBatch(
                    states=states,
                    diagnostics={
                        "task_records": [
                            {"blocks": [{"selected_categorical_state": row.tolist()} for row in states]}
                        ]
                    },
                )

        result = solve_with_real_cim(
            model.to_categorical(),
            np.full(81, -1, dtype=np.int64),
            StubSampler(),
            replicas=2,
            seed=0,
            task_step=0,
        )
        np.testing.assert_array_equal(result.board, states[0])
        self.assertFalse(result.valid)
        self.assertFalse(result.diagnostics["solution_oracle_used_for_selection"])


if __name__ == "__main__":
    unittest.main()
