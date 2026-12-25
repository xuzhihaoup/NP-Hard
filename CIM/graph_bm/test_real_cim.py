"""Run without Kaiwu or any task credits."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from real_cim import execute, sha
from real_review import decode, score_block, costs
from export_cim import compile_graph


class HardwareCheck(unittest.TestCase):
    def test_first_minimum_and_signed_energy(self):
        # Max-cut on a triangle is at most two. All global sign flips are equivalent.
        a = 1 - np.eye(3, dtype=int)
        theta = np.array([0, 0, 0, 8, 8])
        m, scale, offset, refs = compile_graph(a, theta)
        self.assertEqual(refs, 0)
        s = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, -1]], np.int8)
        meta = dict(
            task="maxcut", refs=refs, scale=scale, offset=offset, matrix_sha=sha(m)
        )
        with patch("real_review.load_model", return_value=theta):
            result = score_block(s, m, meta, a)
        self.assertEqual(result["selected"]["row"], 1)
        self.assertEqual(result["selected"]["value"], 2)
        self.assertEqual(result["ties"], 2)
        self.assertGreater(costs(s, m)[0], costs(s, m)[1])

    def test_unknown_reference_and_no_filtering(self):
        x = np.array([[1, -1, 1, 1], [-1, 1, -1, -1], [1, 1, -1, 1]])
        good, values = decode(x, 2)
        np.testing.assert_array_equal(good, [True, True, False])
        np.testing.assert_array_equal(values[0], values[1])

    def test_resume_only_fetches(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("real_cim.ROOT", Path(tmp)),
            patch("real_cim.read", return_value=({"task_name": "offline"}, None)),
            patch("real_cim.submit_matrix") as submit,
            patch("real_cim.fetch_existing") as fetch,
        ):
            folder = Path(tmp) / "mis"
            folder.mkdir()
            execute("mis", "submit")
            execute("mis", "submit")
            submit.assert_called_once()
            fetch.assert_called_once()
            (folder / "raw.npz").touch()
            execute("mis", "submit")
            submit.assert_called_once()
            fetch.assert_called_once()
