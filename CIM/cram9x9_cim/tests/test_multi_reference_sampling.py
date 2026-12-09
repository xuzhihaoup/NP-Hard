from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cram4x4_cim.kaiwu_backend import FakeCIMBackend

from cram9x9_cim.encoding import binary_to_spins, matrix_energy
from cram9x9_cim.energy import CRAM9x9, CategoricalEnergy
from cram9x9_cim.multi_reference_sampling import MultiReferenceCIMFactorSampler
from cram9x9_cim.sudoku import N_CELLS, N_VALUES
from cram9x9_cim.training import TrainingConfig, _validate_training_evidence


def _logical_onehot_board(value: int = 0) -> np.ndarray:
    binary = np.zeros(N_CELLS * N_VALUES, dtype=np.int8)
    binary[np.arange(N_CELLS) * N_VALUES + value] = 1
    return binary_to_spins(binary)


def _physical(logical: np.ndarray, references: list[int]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(logical, dtype=np.int8), np.asarray(references, dtype=np.int8)]
    )


class MultiReferenceSamplingTests(unittest.TestCase):
    def test_strictly_rejects_misaligned_references_before_onehot(self) -> None:
        logical = _logical_onehot_board(0)
        aligned = _physical(logical, [1, 1, 1])
        misaligned = _physical(logical, [1, -1, 1])

        def callback(request):
            self.assertEqual(request.matrix.shape, (732, 732))
            return np.stack([aligned] * 5 + [misaligned] * 5)

        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="strict_refs",
                reference_spins=3,
                synchronization_penalty=8.0,
                onehot_penalty=8.0,
                unary_scale=0.0,
                pairwise_scale=0.0,
                sample_number=10,
            )
            batch = sampler.sample(
                CRAM9x9().to_categorical(),
                perturbations=1,
                temperature=1.0,
                rng=np.random.default_rng(1),
                step=0,
                candidate_policy="all_returned",
            )

        self.assertEqual(batch.states.shape, (5, 81))
        np.testing.assert_array_equal(batch.states, 0)
        diagnostics = batch.diagnostics
        self.assertEqual(diagnostics["candidate_rows"], 10)
        self.assertEqual(diagnostics["reference_aligned_rows"], 5)
        self.assertEqual(diagnostics["reference_misaligned_rows"], 5)
        self.assertEqual(diagnostics["onehot_valid_rows"], 5)
        self.assertEqual(diagnostics["onehot_invalid_rows"], 0)
        self.assertEqual(diagnostics["strict_rejected_rows"], 5)
        self.assertEqual(diagnostics["reference_alignment_rate"], 0.5)
        self.assertEqual(diagnostics["onehot_valid_rate"], 0.5)
        self.assertEqual(
            diagnostics["onehot_valid_rate_given_reference_alignment"], 1.0
        )
        block = diagnostics["task_records"][0]["blocks"][0]
        self.assertEqual(block["reference_minority_count_histogram"], [5, 5])
        self.assertEqual(block["reference_sync_coupling_survival_rate"], 1.0)

    def test_common_scale_and_field_evidence_span_all_perturbations(self) -> None:
        logical = _logical_onehot_board(2)
        aligned = _physical(logical, [1, 1, 1, 1])
        matrix_shapes: list[tuple[int, int]] = []

        def callback(request):
            matrix_shapes.append(request.matrix.shape)
            return np.repeat(aligned[None, :], 10, axis=0)

        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="common_scale",
                reference_spins=4,
                synchronization_penalty=4.0,
                onehot_penalty=8.0,
                unary_scale=1.0,
                pairwise_scale=0.0,
                sample_number=10,
            )
            batch = sampler.sample(
                CRAM9x9().to_categorical(),
                perturbations=2,
                temperature=1.0,
                rng=np.random.default_rng(20261204),
                step=3,
            )

        self.assertEqual(matrix_shapes, [(733, 733), (733, 733)])
        self.assertEqual(batch.states.shape, (20, 81))
        blocks = [
            block
            for task in batch.diagnostics["task_records"]
            for block in task["blocks"]
        ]
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0]["common_step_scale"], blocks[1]["common_step_scale"])
        for block in blocks:
            self.assertEqual(block["reference_spins"], 4)
            self.assertEqual(block["synchronization_penalty"], 4.0)
            self.assertGreater(
                block["reference_field_perturbations_nonzero_before_quantization"],
                0,
            )
            self.assertIn(
                "logical_field_all_references_survival_rate", block
            )
            self.assertEqual(block["reference_sync_coupling_survival_rate"], 1.0)
        self.assertEqual(batch.diagnostics["physical_spins_per_block"], 733)
        self.assertEqual(batch.diagnostics["blocks_per_task"], 1)

    def test_scale_ceiling_maps_penalty_to_audited_integer_level(self) -> None:
        sampler = MultiReferenceCIMFactorSampler(
            backend=FakeCIMBackend(lambda request: None),
            evidence_dir="unused",
            task_prefix="fixed_scale",
            reference_spins=8,
            synchronization_penalty=6.0,
            onehot_penalty=16.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            quantization_scale=16.0,
            sample_number=10,
        )
        blocks, metadata, logical_spins = sampler._compile_blocks(
            CRAM9x9().to_categorical(),
            perturbations=2,
            temperature=1.0,
            rng=np.random.default_rng(17),
        )
        self.assertEqual(logical_spins, 729)
        self.assertEqual([block.shape for block in blocks], [(737, 737)] * 2)
        for block in metadata:
            self.assertEqual(block["common_step_scale"], 16.0)
            self.assertEqual(
                block["quantization_scale_policy"],
                "adaptive-under-fixed-ceiling",
            )
            self.assertEqual(block["maximum_safe_zero_preserving_scale"], 32.0)
            self.assertTrue(block["quantization_scale_limited_by_ceiling"])
            self.assertEqual(block["expected_onehot_same_variable_integer_edge"], -64)
            self.assertEqual(block["same_variable_onehot_edge_survival_rate"], 1.0)
            # K is exactly zero at initialization.  Pairwise perturbations are
            # disabled here, so both learned-only and submitted cross support
            # are empty; the learned-K gate is vacuously satisfied.
            self.assertEqual(
                block["learned_k_cross_variable_logical_edges_float_nonzero"], 0
            )
            self.assertEqual(
                block["learned_k_cross_variable_logical_edges_integer_nonzero"], 0
            )
            self.assertEqual(
                block[
                    "learned_k_cross_variable_logical_edge_survival_rate"
                ],
                1.0,
            )

    def test_scale_ceiling_falls_back_without_clipping_or_losing_zero(self) -> None:
        energy = CategoricalEnergy(
            pair_costs=np.zeros((1, 2, 2), dtype=np.float64),
            unary=np.asarray([[80.0, -80.0], [0.0, 0.0]], dtype=np.float64),
            pairs=np.asarray([[0, 1]], dtype=np.int64),
        )
        sampler = MultiReferenceCIMFactorSampler(
            backend=FakeCIMBackend(lambda request: None),
            evidence_dir="unused",
            task_prefix="ceiling_fallback",
            reference_spins=2,
            synchronization_penalty=2.0,
            onehot_penalty=8.0,
            unary_scale=0.0,
            pairwise_scale=0.0,
            quantization_scale=16.0,
            sample_number=10,
        )
        blocks, metadata, _ = sampler._compile_blocks(
            energy,
            perturbations=2,
            temperature=1.0,
            rng=np.random.default_rng(23),
        )
        self.assertEqual(len(blocks), 2)
        self.assertEqual(
            metadata[0]["common_step_scale"],
            metadata[1]["common_step_scale"],
        )
        self.assertLess(metadata[0]["common_step_scale"], 16.0)
        for integer, block in zip(blocks, metadata, strict=True):
            self.assertGreaterEqual(int(integer.min()), -128)
            self.assertLessEqual(int(integer.max()), 127)
            self.assertTrue(np.all(np.diag(integer) == 0))
            self.assertEqual(block["exact_zero_to_nonzero"], 0)
            self.assertFalse(block["quantization_scale_limited_by_ceiling"])
            self.assertEqual(
                block["quantization_scale_policy"],
                "adaptive-under-fixed-ceiling",
            )

    def test_all_invalid_all_returned_batch_remains_auditable(self) -> None:
        invalid_logical = -np.ones(N_CELLS * N_VALUES, dtype=np.int8)
        aligned_invalid = _physical(invalid_logical, [1, 1, 1])

        def callback(request):
            return np.repeat(aligned_invalid[None, :], 10, axis=0)

        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="all_invalid",
                reference_spins=3,
                synchronization_penalty=2.0,
                onehot_penalty=8.0,
                unary_scale=0.0,
                pairwise_scale=0.0,
                sample_number=10,
            )
            batch = sampler.sample(
                CRAM9x9().to_categorical(),
                perturbations=1,
                temperature=1.0,
                rng=np.random.default_rng(8),
                step=0,
                candidate_policy="all_returned",
            )
        self.assertEqual(batch.states.shape, (0, 81))
        self.assertEqual(batch.diagnostics["candidate_rows"], 10)
        self.assertEqual(batch.diagnostics["retained_states"], 0)
        self.assertEqual(batch.diagnostics["onehot_valid_rate"], 0.0)

    def test_audits_cross_variable_k_separately_from_onehot_edges(self) -> None:
        # This zero-mean pair table is the learned categorical K contribution.
        # Its logical Ising coefficients are intentionally too small to survive
        # the scale set by the much larger one-hot penalty.
        energy = CategoricalEnergy(
            pair_costs=np.asarray([[[0.01, -0.01], [-0.01, 0.01]]]),
            unary=np.zeros((2, 2), dtype=np.float64),
            pairs=np.asarray([[0, 1]], dtype=np.int64),
        )
        logical = binary_to_spins(np.asarray([1, 0, 1, 0], dtype=np.int8))
        aligned = _physical(logical, [1, 1])

        def callback(request):
            self.assertEqual(request.matrix.shape, (6, 6))
            return np.repeat(aligned[None, :], 10, axis=0)

        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="k_quantization_audit",
                reference_spins=2,
                synchronization_penalty=1.0,
                onehot_penalty=8.0,
                unary_scale=0.0,
                pairwise_scale=0.0,
                sample_number=10,
            )
            batch = sampler.sample(
                energy,
                perturbations=1,
                temperature=1.0,
                rng=np.random.default_rng(5),
                step=0,
            )

        block = batch.diagnostics["task_records"][0]["blocks"][0]
        self.assertEqual(
            block["logical_pair_perturbations_nonzero_before_quantization"], 0
        )
        self.assertEqual(block["logical_pair_perturbation_survival_rate"], 1.0)
        self.assertEqual(block["cross_variable_logical_edges_total"], 4)
        self.assertEqual(block["cross_variable_logical_edges_float_nonzero"], 4)
        self.assertEqual(block["cross_variable_logical_edges_integer_nonzero"], 0)
        self.assertEqual(block["cross_variable_logical_edges_nonzero_to_zero"], 4)
        self.assertEqual(block["cross_variable_logical_edge_survival_rate"], 0.0)
        self.assertEqual(
            block["submitted_cross_variable_logical_edges_float_nonzero"], 4
        )
        self.assertEqual(
            block["submitted_cross_variable_logical_edges_integer_nonzero"], 0
        )
        self.assertEqual(
            block["submitted_cross_variable_logical_edge_survival_rate"], 0.0
        )
        self.assertEqual(
            block["learned_k_cross_variable_logical_edges_float_nonzero"], 4
        )
        self.assertEqual(
            block["learned_k_cross_variable_logical_edges_integer_nonzero"], 0
        )
        self.assertEqual(
            block["learned_k_cross_variable_logical_edges_nonzero_to_zero"], 4
        )
        self.assertEqual(
            block["learned_k_cross_variable_logical_edge_survival_rate"], 0.0
        )
        self.assertEqual(block["same_variable_onehot_edges_total"], 2)
        self.assertEqual(block["same_variable_onehot_edges_float_nonzero"], 2)
        self.assertEqual(block["same_variable_onehot_edges_integer_nonzero"], 2)
        self.assertEqual(block["same_variable_onehot_edges_nonzero_to_zero"], 0)
        self.assertEqual(block["same_variable_onehot_edge_survival_rate"], 1.0)

    def test_pair_perturbations_cannot_masquerade_as_learned_k(self) -> None:
        sampler = MultiReferenceCIMFactorSampler(
            backend=FakeCIMBackend(lambda request: None),
            evidence_dir="unused",
            task_prefix="learned_k_zero",
            reference_spins=2,
            synchronization_penalty=2.0,
            onehot_penalty=8.0,
            unary_scale=0.0,
            pairwise_scale=0.9,
            quantization_scale=16.0,
            sample_number=10,
        )
        _, metadata, _ = sampler._compile_blocks(
            CategoricalEnergy(
                pair_costs=np.zeros((1, 2, 2), dtype=np.float64),
                unary=np.zeros((2, 2), dtype=np.float64),
                pairs=np.asarray([[0, 1]], dtype=np.int64),
            ),
            perturbations=1,
            temperature=1.0,
            rng=np.random.default_rng(27),
        )
        block = metadata[0]
        self.assertEqual(
            block["learned_k_cross_variable_logical_edges_float_nonzero"], 0
        )
        self.assertEqual(
            block["learned_k_cross_variable_logical_edges_integer_nonzero"], 0
        )
        self.assertEqual(
            block["learned_k_cross_variable_logical_edge_survival_rate"], 1.0
        )
        self.assertGreater(
            block["submitted_cross_variable_logical_edges_float_nonzero"], 0
        )
        self.assertEqual(block["same_variable_onehot_float_delta_nonzero"], 0)
        self.assertEqual(block["same_variable_onehot_integer_delta_nonzero"], 0)
        self.assertEqual(block["reference_sync_float_delta_nonzero"], 0)
        self.assertEqual(block["reference_sync_integer_delta_nonzero"], 0)

    def test_repeats_use_randomized_complete_blocks_and_reuse_exact_matrix(self) -> None:
        energy = CategoricalEnergy(
            pair_costs=np.zeros((1, 2, 2), dtype=np.float64),
            unary=np.zeros((2, 2), dtype=np.float64),
            pairs=np.asarray([[0, 1]], dtype=np.int64),
        )
        logical = binary_to_spins(np.asarray([1, 0, 1, 0], dtype=np.int8))
        aligned = _physical(logical, [1, 1])
        schedule_seen_before_solve: list[bool] = []

        def callback(request):
            schedule_seen_before_solve.append(
                (
                    Path(directory)
                    / "submission_schedules"
                    / "step_0004.json"
                ).is_file()
            )
            return np.repeat(aligned[None, :], 10, axis=0)

        backend = FakeCIMBackend(callback)
        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=backend,
                evidence_dir=directory,
                task_prefix="repeat_schedule",
                reference_spins=2,
                synchronization_penalty=2.0,
                onehot_penalty=8.0,
                unary_scale=0.2,
                pairwise_scale=0.3,
                sample_number=10,
                hardware_repeats_per_perturbation=3,
            )
            batch = sampler.sample(
                energy,
                perturbations=2,
                temperature=1.0,
                rng=np.random.default_rng(410),
                step=4,
            )
            schedule_path_exists_after_sample = Path(
                batch.diagnostics["pre_registered_schedule_path"]
            ).is_file()

        self.assertEqual(len(backend.requests), 6)
        self.assertEqual(schedule_seen_before_solve, [True] * 6)
        task_names = [request.task_name for request in backend.requests]
        self.assertEqual(len(set(task_names)), 6)
        for repeat_id in range(3):
            self.assertEqual(
                sum(f"_r{repeat_id:03d}_" in name for name in task_names), 2
            )
        schedules = batch.diagnostics[
            "pre_registered_randomized_complete_block_schedule"
        ]
        self.assertTrue(schedule_path_exists_after_sample)
        self.assertEqual(len(batch.diagnostics["pre_registered_planned_tasks"]), 6)
        self.assertEqual(len(schedules), 3)
        for repeat_id, schedule in enumerate(schedules):
            self.assertEqual(schedule["repeat_id"], repeat_id)
            self.assertEqual(sorted(schedule["perturbation_order"]), [0, 1])
        self.assertEqual(batch.states.shape, (60, 2))
        self.assertEqual(batch.source_perturbation_ids.shape, (60,))
        np.testing.assert_array_equal(
            np.bincount(batch.source_perturbation_ids, minlength=2), [30, 30]
        )
        for cluster in batch.diagnostics["perturbation_clusters"]:
            self.assertEqual(cluster["hardware_repeats_planned"], 3)
            self.assertEqual(cluster["hardware_repeats_completed"], 3)
            self.assertTrue(cluster["repeat_matrix_hash_consistent"])
            self.assertEqual(len(set(cluster["repeat_integer_matrix_sha256"])), 1)
            self.assertEqual(cluster["retained_states"], 30)
            self.assertAlmostEqual(cluster["negative_phase_total_weight"], 0.5)
            self.assertGreater(cluster["duplicate_rate_among_valid"], 0.9)

    def test_one_bad_repeat_is_not_selected_or_retried(self) -> None:
        energy = CategoricalEnergy(
            pair_costs=np.zeros((1, 2, 2), dtype=np.float64),
            unary=np.zeros((2, 2), dtype=np.float64),
            pairs=np.asarray([[0, 1]], dtype=np.int64),
        )
        valid_logical = binary_to_spins(np.asarray([1, 0, 1, 0], dtype=np.int8))
        valid = _physical(valid_logical, [1, 1])
        invalid = _physical(-np.ones(4, dtype=np.int8), [1, 1])
        calls = 0

        def callback(request):
            nonlocal calls
            row = invalid if calls == 0 else valid
            calls += 1
            return np.repeat(row[None, :], 10, axis=0)

        backend = FakeCIMBackend(callback)
        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=backend,
                evidence_dir=directory,
                task_prefix="bad_repeat",
                reference_spins=2,
                synchronization_penalty=2.0,
                onehot_penalty=8.0,
                unary_scale=0.0,
                pairwise_scale=0.0,
                sample_number=10,
                hardware_repeats_per_perturbation=3,
            )
            batch = sampler.sample(
                energy,
                perturbations=2,
                temperature=1.0,
                rng=np.random.default_rng(99),
                step=0,
            )

        # The invalid first task does not short-circuit, disappear, or trigger
        # a replacement: all six pre-registered tasks ran exactly once.
        self.assertEqual(calls, 6)
        self.assertEqual(len(backend.requests), 6)
        retained_by_cluster = sorted(
            cluster["retained_states"]
            for cluster in batch.diagnostics["perturbation_clusters"]
        )
        self.assertEqual(retained_by_cluster, [20, 30])
        evidence = batch.diagnostics
        evidence["evidence"] = "real-cim"
        evidence["hardware_generated"] = True
        _validate_training_evidence(
            evidence,
            TrainingConfig(
                perturbations_per_step=2,
                hardware_repeats_per_perturbation=3,
                minimum_onehot_valid_rate=0.0,
                minimum_block_onehot_valid_rate=0.0,
                minimum_reference_alignment_rate=0.0,
                minimum_valid_samples_per_perturbation_cluster=10,
            ),
        )

    def test_blockwise_map_does_not_replace_misaligned_minimum(self) -> None:
        energy = CategoricalEnergy(
            pair_costs=np.empty((0, 2, 2), dtype=np.float64),
            unary=np.asarray([[-20.0, 20.0]]),
            pairs=np.empty((0, 2), dtype=np.int64),
        )
        # The first row uses the energetically preferred categorical value but
        # has a reference defect.  The second is aligned and one-hot valid but
        # has a much higher integer energy.
        misaligned_preferred = np.asarray([1, -1, 1, -1, 1], dtype=np.int8)
        aligned_unpreferred = np.asarray([-1, 1, 1, 1, 1], dtype=np.int8)

        def callback(request):
            rows = np.stack(
                [misaligned_preferred] * 5 + [aligned_unpreferred] * 5
            )
            energies = np.asarray(matrix_energy(rows, request.matrix))
            self.assertLess(energies[0], energies[-1])
            return rows

        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="map_reject",
                reference_spins=3,
                # Deliberately small so quantization removes sync edges.  The
                # strict decoder must still reject the defective MAP row.
                synchronization_penalty=0.01,
                onehot_penalty=8.0,
                unary_scale=0.0,
                pairwise_scale=0.0,
                sample_number=10,
            )
            with self.assertRaisesRegex(RuntimeError, "aligned references"):
                sampler.sample(
                    energy,
                    perturbations=1,
                    temperature=1.0,
                    rng=np.random.default_rng(2),
                    step=0,
                    candidate_policy="blockwise_map",
                )
            record_path = (
                Path(directory)
                / "task_records"
                / "step_0000_repeat_000_task_0000.json"
            )
            record = json.loads(record_path.read_text(encoding="utf-8"))

        block = record["blocks"][0]
        self.assertEqual(block["selected_row_index"], 0)
        self.assertFalse(block["selected_reference_aligned"])
        self.assertIsNone(block["selected_onehot_valid"])
        self.assertEqual(block["retained_states"], 0)
        self.assertEqual(block["reference_sync_coupling_survival_rate"], 0.0)

    def test_blockwise_map_selects_integer_minimum_when_it_is_valid(self) -> None:
        energy = CategoricalEnergy(
            pair_costs=np.empty((0, 2, 2), dtype=np.float64),
            unary=np.asarray([[-20.0, 20.0]]),
            pairs=np.empty((0, 2), dtype=np.int64),
        )
        preferred = np.asarray([1, -1, 1, 1, 1], dtype=np.int8)
        unpreferred = np.asarray([-1, 1, 1, 1, 1], dtype=np.int8)

        def callback(request):
            rows = np.stack([unpreferred] * 5 + [preferred] * 5)
            energies = np.asarray(matrix_energy(rows, request.matrix))
            self.assertGreater(energies[0], energies[-1])
            return rows

        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=FakeCIMBackend(callback),
                evidence_dir=directory,
                task_prefix="map_valid",
                reference_spins=3,
                synchronization_penalty=1.0,
                onehot_penalty=8.0,
                unary_scale=0.0,
                pairwise_scale=0.0,
                sample_number=10,
            )
            batch = sampler.sample(
                energy,
                perturbations=1,
                temperature=1.0,
                rng=np.random.default_rng(3),
                step=0,
                candidate_policy="blockwise_map",
            )

        np.testing.assert_array_equal(batch.states, [[0]])
        block = batch.diagnostics["task_records"][0]["blocks"][0]
        self.assertEqual(block["selected_row_index"], 5)
        self.assertTrue(block["selected_reference_aligned"])
        self.assertTrue(block["selected_onehot_valid"])
        self.assertEqual(block["selected_categorical_state"], [0])

    def test_rejects_invalid_reference_configuration_before_submission(self) -> None:
        backend = FakeCIMBackend(lambda request: np.empty((0, 0)))
        with TemporaryDirectory() as directory:
            sampler = MultiReferenceCIMFactorSampler(
                backend=backend,
                evidence_dir=directory,
                task_prefix="bad_refs",
                reference_spins=1,
                synchronization_penalty=1.0,
                sample_number=10,
            )
            with self.assertRaisesRegex(ValueError, "reference_spins"):
                sampler.sample(
                    CRAM9x9().to_categorical(),
                    perturbations=1,
                    temperature=1.0,
                    rng=np.random.default_rng(4),
                    step=0,
                )
        self.assertEqual(len(backend.requests), 0)


if __name__ == "__main__":
    unittest.main()
