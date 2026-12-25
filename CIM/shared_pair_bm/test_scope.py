"""Independent checks for the normalized unary and the original BM gradient."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from fit import SizeBatch, Pool, fit, load, make_model, soft_integer, structure_input
from experiment import expand
from structures import board, incidence


class BoundsTests(unittest.TestCase):
    def test_interval_bounds_cover_silu_extremum(self):
        from certify_role import S, silu, tanh

        for fn, ref in ((silu, torch.nn.functional.silu), (tanh, torch.tanh)):
            for start, stop in [(-4, -1), (-1, 1), (0, 3), (-2, 0), (-3, -3)]:
                x = torch.linspace(start, stop, 51, dtype=torch.double)
                low, high = fn(start * S, stop * S)
                self.assertLessEqual(low / S, ref(x).min().item())
                self.assertGreaterEqual(high / S, ref(x).max().item())

    def test_displacement_compression(self):
        from scope_bounds import directions

        features, _, sizes, counts = directions(8)
        for n, weights in zip(sizes, counts, strict=True):
            s = board(int(n))
            mask = weights > 0
            torch.testing.assert_close(s.features, features[mask])
            np.testing.assert_array_equal(np.bincount(s.group), weights[mask])


class ScopeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.t = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 2]])
        self.net = make_model("role-pool")
        with torch.no_grad():
            self.net.shift.fill_(np.arctanh(-0.21510425363327035 / 8))

    def test_per_node_not_per_neighbor(self):
        # All pair logits start at zero, so g=1/2. The normalized coefficient
        # is identical for arbitrarily many neighbors, before discretization.
        for n in (6, 9, 30):
            c, b, k = expand(self.net, board(n), False)
            self.assertEqual(c, 0.0)
            np.testing.assert_allclose(b, -0.21510425363327035, rtol=1e-12)
            np.testing.assert_allclose(k.sum(1), 4 * (n * n - 1))

    def test_board_explicit_sum(self):
        net = self.net
        with torch.no_grad():
            net.edge[-1].weight.normal_()
            net.edge[-1].bias.fill_(0.1)
            net.temperature.fill_(0.75)
            net.shift.fill_(-0.31)
        s = board(6)
        for hard in (False, True):
            _, b, k = expand(net, s, hard)
            deg = np.full(s.n, k.sum(1).mean() / 8)
            x = 8 * net.shift.tanh() * torch.as_tensor(deg) * 2 / (s.n - 1)
            expected = x.round() if hard else soft_integer(x, 0.75)
            np.testing.assert_allclose(b, expected.detach().numpy(), atol=1e-12)

    def test_role_sharing_removes_position_preference(self):
        # The two networks differ only by role averaging.
        old = make_model("scope-pool")
        with torch.no_grad():
            self.net.edge[-1].weight.normal_()
            self.net.shift.fill_(-0.3)
        old.load_state_dict(self.net.state_dict())
        s = board(7)
        _, individual, k = expand(old, s, False)
        _, shared, same_k = expand(self.net, s, False)
        np.testing.assert_array_equal(k, same_k)
        self.assertGreater(np.ptp(individual), 1e-6)
        np.testing.assert_allclose(shared, individual.mean())
        # A factor with no incidence labels cannot distinguish endpoints.
        self.assertEqual(float(np.ptp(shared)), 0.0)

    def test_incidence_packed_energy_and_gradient(self):
        # Include duplicate rows, a variable never present, and different
        # numbers of rows and positive samples across the two graphs.
        n = 5
        states = (np.arange(32)[:, None] >> np.arange(n)) & 1
        datasets = [(self.t, states[1:9]), (self.t[1:], states[13:16])]
        examples = [(incidence(n, t, True), x) for t, x in datasets]
        batch = SizeBatch(n, examples, 5, 29, scoped=True)
        net = self.net
        with torch.no_grad():
            net.temperature.fill_(0.61)
            net.edge[-1].weight.normal_()
            net.unary_net[-1].weight.normal_()
        proxy, _ = batch.step(Pool(net), False, 2)
        direct = 0
        for j, (t, x) in enumerate(datasets):
            # Dense direct enumeration: each incidence row and each pair.
            u, v = np.triu_indices(n, 1)
            b = net.bias_codes(2, False)
            fields = b.diff().expand(n)
            pair = 0
            for row in t:
                membership = np.isin(np.arange(n), row).astype(float)
                feat = np.sort(np.stack((membership[u], membership[v]), 1), axis=1) / 2
                gates = net.gates(torch.as_tensor(feat), False)[:, 1, 1]
                pair = pair + 8 * gates
                deg = gates.new_zeros(n).index_add(0, torch.as_tensor(u), gates)
                deg = deg.index_add(0, torch.as_tensor(v), gates)
                fields = fields + soft_integer(
                    8 * net.shift.tanh() * deg * 2 / (len(row) - 1), 0.61
                )

            def energy(y):
                return net.unit() * (
                    n * b[0]
                    + torch.as_tensor(y, dtype=torch.double) @ fields
                    + torch.as_tensor(y[:, u] * y[:, v], dtype=torch.double) @ pair
                )

            direct = (
                direct
                + energy(x).mean()
                - energy(batch.x[:, j * n : (j + 1) * n]).mean()
            )
            c, linear, w = expand(net, examples[j][0], False)
            scores = c + states @ linear + 0.5 * ((states @ w) * states).sum(1)
            np.testing.assert_allclose(
                scores * net.unit().item(), energy(states).detach().numpy(), atol=1e-10
            )
        direct = direct / (2 * n)
        torch.testing.assert_close(proxy, direct)
        params = tuple(net.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(proxy, params), torch.autograd.grad(direct, params)
        )

    def test_permutation_and_single_row(self):
        order = np.array([3, 1, 0, 4, 2])
        with torch.no_grad():
            self.net.edge[-1].weight.normal_()
        a, b, k = expand(self.net, incidence(5, self.t, True), False)
        c, u, w = expand(self.net, incidence(5, order[self.t[::-1, ::-1]], True), False)
        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(b, u[order])
        np.testing.assert_allclose(k, w[np.ix_(order, order)])
        tiny = incidence(3, self.t[:1], True)
        inp = structure_input(self.net, tiny)
        self.assertTrue(torch.equal(inp.incident[1], torch.tensor([0.0, 0.0, 2.0])))
        self.assertTrue(torch.isfinite(self.net(2, inp, False)[0]).all())

    def test_no_selection_calibration_or_ste(self):
        with (
            TemporaryDirectory() as tmp,
            patch("fit.STEPS", 5),
            patch("fit.WARMUP", 2),
            patch("fit.HardSnapshots", side_effect=AssertionError),
            patch("fit.cut", side_effect=AssertionError),
            patch("fit.ste", side_effect=AssertionError),
            patch("signed_train.ste", side_effect=AssertionError),
        ):
            dest = Path(tmp)
            fit("queens", 17, "role-pool", dest=dest, pcd_seed=29)
            self.assertEqual(
                {x.name for x in dest.iterdir()}, {"history.json", "model.pt"}
            )
            model = load(dest / "model.pt")
            self.assertIsNone(model.cuts)
            self.assertEqual(model.temperature.item(), 1 / 3)
            self.assertEqual(
                torch.load(dest / "model.pt", weights_only=True)["step"], 5
            )
