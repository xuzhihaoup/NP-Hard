"""Offline invariants for the fixed 20-request stability protocol."""

import unittest
from itertools import combinations
from collections import Counter
import numpy as np

from stability import jobs, build, COUNTS, paired_jobs
from stability_review import hit_probability, queen_histogram, tv


class StabilityTests(unittest.TestCase):
    def test_paired_500(self):
        schedule = paired_jobs()
        self.assertEqual(len(schedule), 10)
        self.assertEqual(
            {(j["task"], j["repeat"]) for j in schedule},
            {(t, i) for t in ("graph", "sudoku") for i in range(1, 6)},
        )
        self.assertEqual(len(set(j["name"] for j in schedule)), 10)
        self.assertFalse(
            set(j["name"] for j in schedule) & set(j["name"] for j in jobs())
        )
        for j in schedule:
            req = build(j, np.array([[0, 1], [1, 0]], dtype=np.int16))
            self.assertEqual(req.task_name, j["name"])
            self.assertEqual(req.task_mode, "sampling")
            self.assertEqual(req.sample_number, 500)

    def test_job_ids_and_schedule(self):
        ids = jobs()
        self.assertEqual(len(ids), 20)
        self.assertEqual(sum(t["requested_rows"] for t in ids), 18000)
        matrix = np.array([[0, 1], [1, 0]], dtype=np.int16)
        requests = [build(j, matrix) for j in ids]
        self.assertEqual(len(set(r.task_name for r in requests)), 20)
        for j, r in zip(ids, requests, strict=True):
            self.assertEqual(r.task_mode, "sampling")
            self.assertEqual(r.sample_number, j["requested_rows"])
            self.assertFalse(r.sort_solutions)
            np.testing.assert_array_equal(matrix, r.matrix)
        for rep in range(1, 6):
            self.assertCountEqual(
                [j["requested_rows"] for j in ids if j["repeat"] == rep], COUNTS
            )
        self.assertEqual(
            Counter(t["requested_rows"] for t in ids), Counter({n: 5 for n in COUNTS})
        )

    def test_equal_budget(self):
        for n, k, size in [(7, 0, 3), (8, 8, 2), (10, 4, 5), (6, 2, 6)]:
            draw = list(combinations(range(n), size))
            target = sum(any(i < k for i in sample) for sample in draw) / len(draw)
            self.assertAlmostEqual(hit_probability(n, k, size), target)
        self.assertAlmostEqual(hit_probability(2000, 1), 0.05)
        self.assertIsNone(hit_probability(90, 5))

    def test_no_outlier_or_duplicate_filter(self):
        p = queen_histogram(np.array([3, 3, 3, 30, 814]))
        q = queen_histogram(np.array([3, 3, 3, 30, 30]))
        self.assertAlmostEqual(p.sum(), 1)
        self.assertAlmostEqual(tv(p, q), 0.2)
        self.assertAlmostEqual(p[3], 0.6)
        self.assertAlmostEqual(p[814], 0.2)
        self.assertAlmostEqual(tv(p, p), 0)
