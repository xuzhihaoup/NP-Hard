"""Full-domain checks, including all-zero and multi-selected bit strings."""

from itertools import product
import unittest

import numpy as np
import torch

from bit_bm import BitBM, Layout, Polynomial, occupancy, sudoku_layout
from bit_eval import clues, compile_aligned, compile_exact


class BitEnergyTests(unittest.TestCase):
    def test_multilevel_forward_and_ste(self):
        net = BitBM(10, "multilevel", bias_limit=4)
        self.assertTrue(torch.equal(net()[1], torch.zeros_like(net.logits)))
        with torch.no_grad():
            net.logits.copy_(
                torch.atanh(
                    torch.tensor(
                        [-0.2, 0.03, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.99],
                        dtype=torch.float64,
                    )
                )
            )
            net.unary.fill_(-3.0)
        b, w = net()
        unit = torch.nn.functional.softplus(net.log_unit)
        np.testing.assert_allclose((w / unit).detach().numpy(), [0, 0, *range(1, 9)])
        self.assertAlmostEqual((b / unit).item(), -4)
        (b + w.sum()).backward()
        self.assertTrue(torch.all(net.logits.grad > 0))
        self.assertGreater(net.unary.grad.item(), 0)

    def test_multilevel_audit_uses_rounded_codes(self):
        from bit_eval import check_sudoku

        net = BitBM(728, "multilevel")
        with torch.no_grad():
            net.logits.fill_(0.01)
        report = check_sudoku(net, 9)
        self.assertEqual(report["intra"] + report["inter"] + report["extra"], 0)
        self.assertEqual(report["missed"], 10206)

    def test_split_fields_preserve_energy_and_force_ground_alignment(self):
        # Large conditional fields and an odd pair prevent exact single-ref export.
        p = Polynomial(
            np.array([95.0, -71.0, 2.0]),
            np.array([[0, 1], [1, 2]]),
            np.array([7.0, 3.0]),
            constant=11.0,
        )
        with self.assertRaises(OverflowError):
            compile_exact(p, 1.0)
        m, scale, offset, refs = compile_aligned(p, 1.0)
        self.assertGreater(refs, 1)
        self.assertTrue(m.min() >= -128 and m.max() <= 127)
        for y in np.array(list(product((0, 1), repeat=3))):
            energies = []
            for r in product((-1, 1), repeat=refs):
                s = np.r_[2 * y - 1, r]
                e = offset - s @ m @ s / scale
                if len(set(r)) == 1:
                    self.assertEqual(e, p.score(y if r[0] == 1 else 1 - y)[0])
                energies.append(e)
            self.assertGreater(min(energies[1:-1]), min(energies[0], energies[-1]))

    def test_multilevel_group_stats_include_every_bit_pair(self):
        net = BitBM(3, "multilevel", 4)
        with torch.no_grad():
            net.logits.copy_(torch.tensor([0.0, 0.4, 1.3]))
            net.unary.fill_(-0.6)
        layout = Layout(
            4, np.array([[0, 1], [0, 2], [0, 3], [2, 3]]), np.array([0, 1, 2, 1]), 3
        )
        states = np.array(list(product((0, 1), repeat=4)))
        b, k = net()
        a, counts = layout.statistics(states)
        self.assertAlmostEqual(
            (a * b + k @ counts).item(), net.build(layout).score(states).mean()
        )

    def test_projection_never_invents_intra_costs(self):
        # A linear-only model has no pair terms even for 11 and 00.
        p = Polynomial(
            np.array([-1.0, -1.0, -1.0]), np.empty((0, 2), int), np.array([])
        )
        m, scale, c = compile_exact(p, 1.0)
        self.assertFalse(m[:-1, :-1].any())
        self.assertEqual(p.score([1, 1, 1])[0], -3)
        self.assertEqual(p.score([0, 0, 0])[0], 0)

    def test_exact_over_all_states_in_both_gauges(self):
        # One clamped variable with nonzero bias and links in both orientations.
        p = Polynomial(
            np.array([-2.0, 1.0, 2.0, -2.0, -1.0, -2.0]),
            np.array([[0, 1], [1, 3], [4, 1], [1, 2], [5, 0], [4, 3]]),
            np.array([8.0, 8.0, 8.0, 8.0, 8.0, 8.0]),
            constant=3.0,
        )
        fixed = np.array([-1, 1, -1, -1, -1, -1])
        reduced, idx = p.condition(fixed)
        matrix, scale, offset = compile_exact(reduced, 1.0)
        x = np.array(list(product(range(2), repeat=len(idx))))
        y = np.tile(fixed, (len(x), 1))
        y[:, idx] = x
        orig = p.score(y)
        np.testing.assert_array_equal(reduced.score(x), orig)
        for sign in (-1, 1):
            s = sign * np.column_stack((2 * x - 1, np.ones(len(x), int)))
            np.testing.assert_array_equal(
                offset - ((s @ matrix) * s).sum(1) / scale, orig
            )

    def test_statistics_match_energy_gradient_even_on_invalid_codes(self):
        layout = Layout(
            4, np.array([[0, 1], [0, 2], [1, 3], [2, 3]]), np.array([0, 1, 1, 0]), 2
        )
        net = BitBM(2)
        with torch.no_grad():
            net.unary.fill_(-1.0)
            net.logits.copy_(torch.tensor([0.1, -0.2]))
        pos = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
        neg = np.array([[0, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 0]])
        b, k = net()

        def direct(y):
            i, j = layout.pairs.T
            return (
                b * y.sum(1).mean()
                + (k[layout.ids] * torch.tensor((y[:, i] * y[:, j]).mean(0))).sum()
            )

        a1, a2 = layout.statistics(pos)
        b1, b2 = layout.statistics(neg)
        moment = b * (a1 - b1) + k @ (a2 - b2)
        proxy = direct(pos) - direct(neg)
        torch.testing.assert_close(moment, proxy)
        actual = torch.autograd.grad(moment, tuple(net.parameters()), retain_graph=True)
        expected = torch.autograd.grad(proxy, tuple(net.parameters()))
        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(x, y)
        f = net.build(layout)
        self.assertAlmostEqual(f.score(neg).mean(), direct(neg).item())

    def test_negative_phase_includes_empty_and_multi(self):
        p = Polynomial(np.zeros(3), np.empty((0, 2), int), np.array([]))
        x, _ = p.sample(np.zeros((4096, 3)), [1.0], 17)
        for n in (0, 1, 2, 3):
            self.assertTrue(np.any(x.sum(1) == n))

    def test_clamp_only_given(self):
        np.testing.assert_array_equal(
            clues(np.array([1, -1, 0]), 3), [0, 1, 0, -1, -1, -1, 1, 0, 0]
        )
        np.testing.assert_array_equal(occupancy([2, 1], 3), [[0, 0, 1, 0, 1, 0]])

    def test_all_pairs_accessible(self):
        layout = sudoku_layout(9)
        self.assertEqual(len(layout.pairs), 729 * 728 // 2)
        self.assertEqual(len(np.unique(layout.ids)), 728)
        net = BitBM(layout.groups)
        self.assertEqual(len(net.build(layout).pairs), 0)


if __name__ == "__main__":
    unittest.main()
