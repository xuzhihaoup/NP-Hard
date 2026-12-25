"""Small independent controls for the two-task experiment. No network calls."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp
from data import violations, regular, paired, states
from energy import Exact, expand, features, grid
from evaluate import solve
from device import compile_model, run
from device_review import rank


class TripleTests(unittest.TestCase):
    def setUp(self):
        self.t = np.array([[0, 1, 2], [1, 2, 3], [0, 3, 4], [1, 3, 4]])

    def test_pair_counts(self):
        b, w = expand(5, self.t, [-3, 7, 2])
        self.assertEqual(w[1, 2], 14)
        self.assertEqual(b[1], -7)
        self.assertTrue(np.array_equal(w, w.T))
        self.assertTrue((np.diag(w) == 0).all())

    def test_states_and_factor_energy(self):
        x = states(5)
        f = features(5, self.t, x)
        np.testing.assert_array_equal(f, features(5, self.t, x.astype(bool)))
        for t in [[-1.5, 2, 0.3], [1, -2, -1], [0, 0, 0]]:
            b, w = expand(5, self.t, t)
            np.testing.assert_allclose(
                x @ b + 0.5 * ((x @ w) * x).sum(1), f @ t, atol=1e-10
            )

    def test_order_invariance(self):
        p = np.array([1, 3, 4, 0, 2])
        x = states(5)
        a = features(5, self.t, x)
        # Map old variable i to p[i], reverse both row and triple order.
        np.testing.assert_array_equal(
            a, features(5, p[self.t[::-1, ::-1]], x[:, np.argsort(p)])
        )

    def test_positive_minus_negative_phase(self):
        fs = [features(5, t, states(5)) for t in [self.t, self.t[:1]]]
        bm = Exact([np.unique(f, axis=0, return_counts=True) for f in fs])
        pos = np.mean([f[1] for f in fs], axis=0)

        def loss(theta):
            return pos @ theta + np.mean([logsumexp(-f @ theta) for f in fs])

        theta = np.array([0.3, -0.7, 0.1])
        logz, neg = bm.phase(theta)
        self.assertAlmostEqual(pos @ theta + logz, loss(theta))
        finite = [(loss(theta + d) - loss(theta - d)) / 2e-5 for d in np.eye(3) * 1e-5]
        np.testing.assert_allclose(pos - neg, finite, atol=1e-8)
        q = grid(True)[::313]
        np.testing.assert_allclose(
            q @ pos + bm.normalizers(q), [loss(t) for t in q], atol=1e-9
        )

    def test_grader(self):
        t = np.array([[0, 1, 2]])
        for task, ok in [("exact1", [1, 2, 4]), ("nae", [1, 2, 3, 4, 5, 6])]:
            self.assertEqual(
                np.flatnonzero(violations(t, states(3), task) == 0).tolist(), ok
            )

    def test_both_int8_forms(self):
        y = states(5).astype(int)
        for t, refs in [([-4, 8, 0], 1), ([-8, 8, 0], 0)]:
            m, scale, offset, r = compile_model(5, self.t, t)
            self.assertEqual(r, refs)
            s = np.column_stack([2 * y - 1, np.ones((len(y), r), int)])
            for polarity in (1, -1):
                np.testing.assert_array_equal(
                    offset - (((s * polarity) @ m) * (s * polarity)).sum(1) / scale,
                    features(5, self.t, y) @ t,
                )
                val, k, aligned, x = rank(s * polarity, m, 5, r, limit=32)
                self.assertTrue(aligned.all())
                self.assertEqual(k, val.argmin())
                np.testing.assert_array_equal(
                    features(5, self.t, x) @ t, features(5, self.t, y) @ t
                )

    def test_separate_layers(self):
        for task in ("exact1", "nae"):
            t, x = regular(30, 6, task, np.random.default_rng(2))
            np.testing.assert_array_equal(np.bincount(t.ravel()), np.full(30, 6))
            self.assertEqual(violations(t, x, task)[0], 0)
        t, x = paired(30, np.random.default_rng(3))
        self.assertTrue(all(not violations(t, x, a)[0] for a in ("exact1", "nae")))

    def test_bad_inputs(self):
        for bad in [[[0, 0, 2]], [[1, 2, 5]], [[0, 2, 3.1]]]:
            with self.assertRaises(ValueError):
                expand(5, bad, [1, 1, 1])

    def test_rescore_and_seed(self):
        t = [0.36, -0.2, 0.4]
        x, e, _ = solve(5, self.t, t, 31, 4, 60)
        self.assertAlmostEqual(e, (features(5, self.t, x) @ t)[0])
        np.testing.assert_array_equal(x, solve(5, self.t, t, 31, 4, 60)[0])

    def test_submit_isolation(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("device.DEVICE", Path(d)),
            patch(
                "device.read",
                return_value=({"task_name": "dry", "mode": "sampling"}, None),
            ),
            patch("device.submit_matrix") as submit,
            patch("device.fetch_existing") as fetch,
        ):
            f = Path(d) / "dry"
            f.mkdir()
            run("dry", "submit")
            run("dry", "submit")
            submit.assert_called_once_with(f, "dry", "sampling", None, 500)
            fetch.assert_called_once()
