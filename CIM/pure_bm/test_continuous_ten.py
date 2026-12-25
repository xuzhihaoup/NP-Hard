"""Local-only tests. No license or SDK use."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from continuous_ten import choose, execute
from continuous_ten_review import choose_row, selected, subset_hit_probability


class TenPuzzleTest(TestCase):
    def test_sampling_uses_same_frozen_input_separate_task(self):
        import json
        from continuous_ten import task_inputs

        m = np.array([[0, -1], [-1, 0]], int)
        original = dict(mode="optimization", task_name="original")
        with (
            TemporaryDirectory() as tmp,
            patch("continuous_ten.SAMPLE_ROOT", Path(tmp)),
            patch("continuous_ten.read", return_value=(original, m)),
            patch("continuous_ten.submit_matrix") as submit,
            patch("continuous_ten.fetch_existing") as fetch,
        ):
            folder, plan, sample = task_inputs(1, True)
            self.assertIs(sample, m)
            self.assertEqual(plan["sampling_rows"], 2000)
            self.assertEqual(original["mode"], "optimization")
            self.assertNotEqual(plan["task_name"], original["task_name"])
            folder.mkdir()
            (folder / "plan.json").write_text(json.dumps(plan))
            execute(1, "submit", True)
            execute(1, "submit", True)
            submit.assert_called_once_with(
                folder, plan["task_name"], "sampling", m, 2000
            )
            fetch.assert_called_once()

    def test_subset_probabilities(self):
        self.assertEqual(subset_hit_probability(2000, 0, 2000), 0.0)
        self.assertAlmostEqual(subset_hit_probability(2000, 1, 10), 0.005)
        self.assertEqual(subset_hit_probability(2001, 2, 2000), 1.0)
        self.assertAlmostEqual(subset_hit_probability(4, 2, 2), 5 / 6)
        with self.assertRaises(ValueError):
            subset_hit_probability(10, 1, 11)

    def test_pairing_reads_only_indices_and_clues(self):
        data = dict(indices=np.arange(1000), given=np.full((1000, 81), -1))
        for i, g in enumerate(data["given"]):
            g[: 24 + i % 6] = 1
        selected_ids = [i for pair in choose(data) for i, _ in pair]
        expected = np.random.default_rng(20261224).choice(1000, 10, replace=False)
        self.assertCountEqual(selected_ids, expected.tolist())
        self.assertEqual(len(set(selected_ids)), 10)

    def test_keep_first_minimum_under_ties_and_global_flip(self):
        spins = np.ones((3, 10), dtype=int)
        spins[0, 1:-1] = -1
        spins[1, 0] = -1
        spins[2] = -spins[0]
        m = np.zeros((10, 10), int)
        m[0, -1] = m[-1, 0] = 1
        g = np.zeros(81, dtype=int)
        g[0] = -1
        report, bits = choose_row(spins, m, g)
        self.assertEqual(report["selected_row"], 0)
        self.assertEqual(report["tied_minima"], 2)
        self.assertEqual(report["distinct"], 2)
        self.assertEqual(bits.sum(), 81)
        self.assertFalse(report["valid"])

    def test_multiple_activations_remain_visible(self):
        bits = np.zeros(729, dtype=int)
        bits[[0, 1, 9]] = 1
        digits, conflicts = selected(bits)
        self.assertEqual(digits[:3], [[1, 2], [1], []])
        self.assertEqual(conflicts, [[0, 1, 1]])

    def test_interruption_never_submits_same_slot_twice(self):
        with (
            TemporaryDirectory() as tmp,
            patch("continuous_ten.location", return_value=Path(tmp)),
            patch("continuous_ten.read", return_value=({"task_name": "offline"}, None)),
            patch("continuous_ten.submit_matrix") as submit,
            patch("continuous_ten.fetch_existing") as fetch,
        ):
            execute(1, "submit")
            execute(1, "submit")
            submit.assert_called_once()
            fetch.assert_called_once()
            (Path(tmp) / "raw.npz").touch()
            execute(1, "submit")
            submit.assert_called_once()
            fetch.assert_called_once()
