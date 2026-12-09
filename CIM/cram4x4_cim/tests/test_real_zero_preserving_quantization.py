import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(module_name: str, filename: str):
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# The real-machine runner imports this audit helper by its module name.  Load it
# first so this test remains independent of pytest's file collection order.
_load_script(
    "analyze_zero_preserving_quantization",
    "analyze_zero_preserving_quantization.py",
)
SCRIPT = _load_script(
    "run_real_zero_preserving_quantization",
    "run_real_zero_preserving_quantization.py",
)


class RealZeroPreservingQuantizationOfflineTests(unittest.TestCase):
    @staticmethod
    def _dummy_conditions():
        conditions = {}
        for condition_id, name in enumerate(SCRIPT.CONDITION_NAMES):
            matrix = np.zeros(
                (
                    SCRIPT.PHYSICAL_SPINS_PER_BLOCK,
                    SCRIPT.PHYSICAL_SPINS_PER_BLOCK,
                ),
                dtype=np.int16,
            )
            # A distinct legal coefficient lets the test verify that packing
            # follows the recorded slot label, not merely that shapes agree.
            matrix[0, 1] = matrix[1, 0] = condition_id + 1
            conditions[name] = SCRIPT.Condition(
                name=name,
                family="unit-test",
                mapping_name="unit-test",
                matrix=matrix,
                nominal_scale=None,
                positive_scale=None,
                negative_scale=None,
                affine_shift=None,
                coefficient_audit={},
            )
        return conditions

    def test_six_tasks_rotate_every_physical_slot_through_every_condition(self):
        layouts = [SCRIPT._task_layout(task) for task in range(SCRIPT.N_TASKS)]
        self.assertEqual(SCRIPT.N_TASKS, SCRIPT.N_CONDITIONS)
        for layout in layouts:
            self.assertEqual(len(layout), SCRIPT.BLOCKS_PER_TASK)
            for name in SCRIPT.CONDITION_NAMES:
                self.assertEqual(layout.count(name), SCRIPT.BLOCKS_PER_CONDITION)

        for slot in range(SCRIPT.BLOCKS_PER_TASK):
            self.assertCountEqual(
                [layout[slot] for layout in layouts],
                SCRIPT.CONDITION_NAMES,
            )

        conditions = self._dummy_conditions()
        for task_index, layout in enumerate(layouts):
            packed, slices, labels = SCRIPT._pack_task(task_index, conditions)
            self.assertEqual(labels, layout)
            self.assertEqual(
                packed.shape,
                (SCRIPT.PACKED_SPINS, SCRIPT.PACKED_SPINS),
            )
            self.assertEqual(len(slices), SCRIPT.BLOCKS_PER_TASK)
            for slot, (location, label) in enumerate(zip(slices, labels)):
                condition_id = SCRIPT.CONDITION_NAMES.index(label)
                self.assertEqual(location.start, slot * SCRIPT.PHYSICAL_SPINS_PER_BLOCK)
                self.assertEqual(location.stop, (slot + 1) * SCRIPT.PHYSICAL_SPINS_PER_BLOCK)
                self.assertEqual(packed[location.start, location.start + 1], condition_id + 1)

    def test_sparse_adaptive_preserves_zeros_while_affine_creates_edges(self):
        sparse = np.asarray(
            [
                [0.0, -2.0, 0.0, 0.5],
                [-2.0, 0.0, 0.25, 0.0],
                [0.0, 0.25, 0.0, -0.125],
                [0.5, 0.0, -0.125, 0.0],
            ],
            dtype=np.float64,
        )
        diagonal = np.eye(len(sparse), dtype=bool)
        structural_zeros = (sparse == 0) & ~diagonal

        adaptive = SCRIPT._make_condition(
            name="sparse-adaptive-unit-test",
            family="sparse",
            mapping_name="adaptive_global_zero_preserving",
            float_matrix=sparse,
            fixed_scale=16.0,
        )
        affine = SCRIPT._make_condition(
            name="sparse-affine-unit-test",
            family="sparse",
            mapping_name="affine_minmax_zero_moved",
            float_matrix=sparse,
            fixed_scale=16.0,
        )

        self.assertTrue(np.all(adaptive.matrix[structural_zeros] == 0))
        self.assertEqual(
            adaptive.coefficient_audit["original_offdiagonal_zero_mapped_nonzero"],
            0,
        )
        self.assertTrue(np.all(affine.matrix[structural_zeros] != 0))
        self.assertEqual(
            affine.coefficient_audit["original_offdiagonal_zero_mapped_nonzero"],
            int(structural_zeros.sum()),
        )
        # Device matrices must still satisfy the zero-diagonal contract.  The
        # affine control only retains its artificial *off-diagonal* edges.
        np.testing.assert_array_equal(np.diag(adaptive.matrix), 0)
        np.testing.assert_array_equal(np.diag(affine.matrix), 0)

    def test_temperature_mle_recovers_known_boltzmann_beta(self):
        energies = np.asarray([-3.0, -1.0, 0.0, 2.0, 5.0], dtype=np.float64)
        expected_beta = 0.37
        probabilities = SCRIPT._softmax_beta(energies, expected_beta)

        beta, temperature, fitted = SCRIPT._fit_temperature(
            probabilities * 123.0,
            energies,
        )

        self.assertAlmostEqual(beta, expected_beta, places=11)
        self.assertAlmostEqual(temperature, 1.0 / expected_beta, places=10)
        np.testing.assert_allclose(fitted, probabilities, rtol=0, atol=1e-12)
        self.assertAlmostEqual(
            float(np.dot(fitted, energies)),
            float(np.dot(probabilities, energies)),
            places=12,
        )

    def test_raw_block_histograms_conserve_every_returned_sample(self):
        condition_index = {
            name: index for index, name in enumerate(SCRIPT.CONDITION_NAMES)
        }
        row_counts = (3, 5)
        raw_files = []
        expected_state_counts = []

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for task_index, rows in enumerate(row_counts):
                labels = np.asarray(
                    [condition_index[name] for name in SCRIPT._task_layout(task_index)],
                    dtype=np.int8,
                )
                raw = np.empty((rows, SCRIPT.PACKED_SPINS), dtype=np.int8)
                task_expected = np.zeros(
                    (SCRIPT.N_CONDITIONS, 1 << 12), dtype=np.int64
                )
                for slot, condition_id in enumerate(labels.tolist()):
                    start = slot * SCRIPT.PHYSICAL_SPINS_PER_BLOCK
                    for row in range(rows):
                        state_id = task_index * 100 + row * 10 + condition_id
                        bits = np.asarray(
                            [
                                (state_id >> shift) & 1
                                for shift in range(11, -1, -1)
                            ],
                            dtype=np.int8,
                        )
                        logical = bits * 2 - 1
                        reference = 1 if (slot + row) % 2 == 0 else -1
                        raw[row, start : start + 12] = logical * reference
                        raw[row, start + 12] = reference
                        task_expected[condition_id, state_id] += 1
                path = root / f"task_{task_index:02d}.npz"
                np.savez_compressed(
                    path,
                    raw_spins=raw,
                    condition_ids=labels,
                )
                raw_files.append(path)
                expected_state_counts.append(task_expected)

            counts, totals, audits = SCRIPT._histogram_tasks(
                raw_files,
                condition_index,
            )

            np.testing.assert_array_equal(
                counts,
                np.stack(expected_state_counts),
            )
            for task_index, rows in enumerate(row_counts):
                expected_per_condition = rows * SCRIPT.BLOCKS_PER_CONDITION
                np.testing.assert_array_equal(
                    totals[task_index],
                    np.full(SCRIPT.N_CONDITIONS, expected_per_condition),
                )
                self.assertEqual(
                    int(counts[task_index].sum()),
                    rows * SCRIPT.BLOCKS_PER_TASK,
                )
                self.assertEqual(
                    audits[task_index]["samples_per_condition"],
                    [expected_per_condition] * SCRIPT.N_CONDITIONS,
                )


if __name__ == "__main__":
    unittest.main()
