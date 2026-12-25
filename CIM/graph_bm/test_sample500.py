"""Paired scoring and budget tests, fully offline."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from export_cim import compile_graph
from instances import grade
from model import statistics
from sample500 import select, execute, MODE, ROWS, TASKS
from sample500_review import quality, decoded_rows, summarize_states


class TestSampling(unittest.TestCase):
    def test_identical_stratified_draw_independent_of_file_order(self):
        names = [
            f"{kind}-960-{j}"
            for kind, count in [("band_dense", 4), ("band_sparse", 4), ("block", 12)]
            for j in range(count)
        ]
        a = select(names)
        self.assertEqual(a, select(list(reversed(names))))
        self.assertEqual(len(set(a)), 10)
        self.assertEqual(sum(i.startswith("block-") for i in a), 6)
        self.assertEqual(sum(i.startswith("band_dense-") for i in a), 2)

    def test_quality_is_not_success(self):
        self.assertAlmostEqual(quality("maxcut", True, 4049, 4068), 4049 / 4068)
        self.assertAlmostEqual(quality("cover", True, 769, 766), 766 / 769)
        self.assertIsNone(quality("mis", False, 194, 194))
        self.assertEqual(quality("cover", True, 0, 0), 1)

    def test_all_row_grading(self):
        rng = np.random.default_rng(901)
        a = np.triu(rng.integers(2, size=(12, 12)), 1)
        a = a + a.T
        states = rng.integers(2, size=(501, 12))
        for task in TASKS:
            f, v, violations = decoded_rows(a, states, task)
            np.testing.assert_array_equal(f, statistics(a, states))
            for i, x in enumerate(states):
                self.assertEqual((violations[i] == 0, v[i]), grade(a, x, task))

    def test_selected_by_energy_not_by_feasibility(self):
        # Deliberately reward two adjacent vertices to ensure the grader doesn't repair.
        a = np.array([[0, 1], [1, 0]])
        theta = np.array([-2, 0, 0, 0, 1])
        m, scale, offset, r = compile_graph(a, theta)
        s = np.ones((3, len(m)), np.int64)
        s[0, 1] = -1
        s[2] *= -1
        info = summarize_states(
            a, s, m, dict(task="mis", refs=r, scale=scale, offset=offset), theta
        )
        self.assertEqual(info["pick"], 1)
        self.assertFalse(info["valid"][1])
        self.assertTrue(info["valid"][0])

    def test_no_resubmission(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sample500.OUT", Path(tmp)),
            patch("sample500.read", return_value=None),
            patch("sample500.fetch_existing") as fetch,
            patch("sample500.submit_matrix") as submit,
        ):
            p = dict(job="local", task_name="test")
            folder = Path(tmp) / "local"
            folder.mkdir()
            execute(p, "submit")
            execute(p, "submit")
            submit.assert_called_once_with(folder, "test", MODE, None, ROWS)
            fetch.assert_called_once()
            (folder / "raw.npz").touch()
            execute(p, "submit")
            submit.assert_called_once()
