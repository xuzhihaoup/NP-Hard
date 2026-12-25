"""Offline tests for budget, perturbations, rescoring, voting and feedback."""

from unittest import TestCase
from unittest.mock import patch
import numpy as np

import continuous_noise as cn
from continuous_noise_review import vote
from continuous_noise_feedback import apply_feedback
from continuous_eval import from_int8


class NoiseTest(TestCase):
    def test_only_reference_columns_with_two_sided_room(self):
        m = np.zeros((10, 10), dtype=np.int16)
        m[:4, 4] = m[4, :4] = [-128, -127, 126, 127]
        m[5:9, 9] = m[9, 5:9] = [-90, 0, 2, 1]
        m[0, 1] = m[1, 0] = -5
        blocks = [dict(start=0, stop=5, index=31), dict(start=5, stop=10, index=44)]
        for a in cn.LEVELS:
            p, _ = cn.perturb(m, blocks, a, 1, 1)
            np.testing.assert_array_equal(p, p.T)
            self.assertFalse(p[:5, 5:].any())
            np.testing.assert_array_equal(
                abs(p[:4, 4] - m[:4, 4]), np.minimum([0, 1, 1, 0], a)
            )
            np.testing.assert_array_equal(abs(p[5:9, 9] - m[5:9, 9]), np.full(4, a))
            for st, stop in ((0, 5), (5, 10)):
                sub = slice(st, stop)
                orig = from_int8(m[sub, sub])
                noisy = from_int8(p[sub, sub])
                np.testing.assert_array_equal(orig.costs, noisy.costs)
                np.testing.assert_array_equal(
                    noisy.b - orig.b,
                    -4 * (p[st : stop - 1, stop - 1] - m[st : stop - 1, stop - 1]),
                )
            if not a:
                np.testing.assert_array_equal(m, p)

    def test_real_manifest_does_not_share_state_or_job_names(self):
        def fake(slot):
            m = np.zeros((46, 46), dtype=np.int16)
            m[:-1, -1] = m[-1, :-1] = -slot
            return dict(
                sha=cn.sha(m),
                checkpoint="offline",
                blocks=[dict(index=slot, start=0, stop=46)],
            ), m

        with patch.object(cn, "read", side_effect=fake):
            jobs = cn.schedule()
            self.assertEqual(cn.schedule(), jobs)
            self.assertEqual(len(set(j["task_name"] for j in jobs)), 150)
            for a in cn.LEVELS:
                subset = [j for j in jobs if j["level"] == a]
                self.assertEqual(len(subset), 50)
                self.assertEqual(len({j["sha"] for j in subset}), 50 if a else 5)

    def test_equal_trials_duplicates_multiselect_and_abstain(self):
        one = np.zeros((3, 18), int)
        one[0, [0, 2]] = 1
        one[1:, 0] = 1
        two = np.zeros((1, 18), int)
        two[0, 1] = 1
        freq, pick, counts = vote([one, two])
        np.testing.assert_allclose(freq[0, :3], [0.5, 0.5, 1 / 6])
        self.assertEqual(counts[0], 2)
        np.testing.assert_array_equal(pick, [0, -1])

    def test_feedback_orientation_and_symmetry(self):
        m = np.zeros((10, 10), np.int16)
        p = np.zeros(9)
        p[4] = 1
        n = apply_feedback(m, p)
        self.assertEqual(n[4, -1], 4)
        self.assertTrue(np.array_equal(n, n.T))
        self.assertLess(from_int8(n).b[4], 0)
