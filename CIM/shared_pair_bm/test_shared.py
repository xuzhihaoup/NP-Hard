"""Unit checks for structural inputs, energy aggregation, PCD statistics and inference."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
from structures import incidence, board
from fit import fit, load, make_model, SizeBatch, Pool, HardSnapshots, soft_integer
from experiment import expand, check_triples, infer
from signed_train import SignedBM


class SharedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(102)
        self.t = np.array([[0, 1, 2], [1, 2, 3], [0, 3, 4]])
        self.states = (np.arange(32)[:, None] >> np.arange(5)) & 1

    def test_unmodified_queen_model(self):
        torch.manual_seed(5)
        old = SignedBM("queens", 8)
        torch.manual_seed(5)
        new = make_model("strict")
        for k, v in old.state_dict().items():
            self.assertTrue(torch.equal(v, new.state_dict()[k]))
        self.assertEqual(sum(p.numel() for p in new.parameters()), 1211)

    def test_extension_contains_original(self):
        old = make_model("strict")
        net = make_model("centered")
        net.load_state_dict(old.state_dict(), strict=False)
        old.cuts = net.cuts = 0.45
        for hard in (False, True):
            for a, b in zip(
                expand(old, board(6), hard), expand(net, board(6), hard), strict=True
            ):
                np.testing.assert_allclose(a, b)

    def test_soft_integer_limits_and_gradient(self):
        x = torch.tensor(
            [-3.9, -2.0, -0.65, 0.0, 0.3, 1.0, 2.8],
            dtype=torch.double,
            requires_grad=True,
        )
        torch.testing.assert_close(soft_integer(x, 1), x)
        torch.testing.assert_close(soft_integer(x, 1 / 1200), x.round())
        torch.autograd.gradcheck(lambda z: soft_integer(z, 0.4), (x,))
        for tau in (0.0, 1.1):
            with self.assertRaises(ValueError):
                soft_integer(x, tau)

    def test_continuation_uses_only_final_weights(self):
        # Exercise both phases without a full research run. These legacy
        # operations must not be called, even for training diagnostics.
        with (
            TemporaryDirectory() as tmp,
            patch("fit.STEPS", 6),
            patch("fit.WARMUP", 2),
            patch("fit.HardSnapshots", side_effect=AssertionError),
            patch("fit.cut", side_effect=AssertionError),
            patch("fit.ste", side_effect=AssertionError),
            patch("signed_train.ste", side_effect=AssertionError),
        ):
            dest = Path(tmp)
            fit("queens", 29, "continuation-pool", dest=dest)
            self.assertEqual(sorted(x.name for x in dest.glob("*.pt")), ["model.pt"])
            self.assertFalse((dest / "selection.json").exists())
            ck = torch.load(dest / "model.pt", weights_only=True)
            self.assertEqual(ck["step"], 6)
            self.assertIsNone(ck["threshold"])
            self.assertNotIn("mode_count", ck)
            self.assertEqual(load(dest / "model.pt").temperature.item(), 0.25)

    def test_annealed_energy_and_gradients(self):
        original = make_model("empirical-pool")
        with torch.no_grad():
            original.edge[-1].weight.normal_()
            original.shift.fill_(-0.23)
            original.unary_net[-1].weight.normal_()
        net = make_model("annealed-pool")
        net.load_state_dict(original.state_dict(), strict=False)
        feat = board(6).features
        for hard in (True, False):
            torch.testing.assert_close(net(2, feat, hard), original(2, feat, hard))
        net.temperature.fill_(0.4)

        # Differentiate the actual energy. A straight-through derivative would
        # generally disagree with the centered finite difference here.
        def energy(x):
            args = dict(net.named_parameters())
            args["shift"] = x
            b, k = torch.func.functional_call(net, args, (2, feat, False))
            return b[1] + k[:, 1, 0].mean()

        torch.autograd.gradcheck(energy, (net.shift,))

    def test_stable_identical_initialization_and_joint_snapshot(self):
        torch.manual_seed(17)
        legacy = make_model("empirical-pool")
        torch.manual_seed(17)
        net = make_model("stable-pool")
        torch.testing.assert_close(net.state_dict(), legacy.state_dict())
        net.cuts = 0.5
        # Inputs are the training tokens only. Duplicates across sizes count once.
        tokens = incidence(5, self.t, True).features
        stream = HardSnapshots([tokens, tokens.flip(0)])
        self.assertEqual(len(stream.inputs), 3)
        with torch.no_grad():
            for step, (shift, logit) in enumerate(
                [(0.0, 1.0), (0.25, 1.0), (0.0, 2.0), (0.0, -1.0)], 1001
            ):
                net.shift.fill_(shift)
                net.edge[-1].bias.fill_(logit)
                net.log_unit.fill_(step - 1000)
                stream.observe(net, step)
        step, state, count = stream.select()
        self.assertEqual((step, count), (1003, 2))
        self.assertEqual(state["log_unit"].item(), 3)
        self.assertEqual(state["edge.4.bias"].item(), 2)
        self.assertEqual(net.log_unit.item(), 4)
        # Tie on full fingerprints is resolved by the latest actual occurrence.
        stream.observe(net, 1005)
        step, state, count = stream.select()
        self.assertEqual((step, count), (1005, 2))
        self.assertEqual(state["edge.4.bias"].item(), -1)

    def test_all_relations_and_permutation(self):
        order = np.array([4, 1, 3, 2, 0])
        for pooled in [True, False]:
            s = incidence(5, self.t, pooled)
            other = incidence(5, order[self.t[::-1, ::-1]], pooled)
            self.assertEqual(len(s.pairs), 10)
            m = make_model("centered")
            with torch.no_grad():
                m.edge[-1].weight.normal_()
                m.shift.fill_(-0.25)
            c, b, k = expand(m, s, False)
            d, u, w = expand(m, other, False)
            np.testing.assert_allclose(c, d)
            np.testing.assert_allclose(b, u[order])
            np.testing.assert_allclose(k, w[np.ix_(order, order)])

    def test_pool_is_sum_of_all_observations(self):
        g = incidence(5, self.t, True)
        H = np.zeros((len(self.t), 5), np.int64)
        H[np.arange(len(H))[:, None], self.t] = 1
        m = make_model("centered-pool")
        with torch.no_grad():
            m.edge[-1].weight.normal_()
            m.shift.fill_(-0.3)
            _, tab = Pool(m)(2, (g.features, g.counts), False)
            for (i, j), h in zip(g.pairs, g.group, strict=True):
                # Explicit MLP calls on all rows including 00 and 01 observations.
                feats = torch.from_numpy(np.sort(H[:, [i, j]], axis=1) / 2)
                _, terms = m(2, feats, False)
                torch.testing.assert_close(terms.sum(0), tab[h])

    def test_packed_phase_gradient_and_energy(self):
        a, b = self.states[:2], self.states[10:20]
        for pooled in (True, False):
            pairs = [
                (incidence(5, self.t, pooled), a),
                (incidence(5, self.t[1:], pooled), b),
            ]
            batch = SizeBatch(5, pairs, 4, 11)
            net = make_model("centered")
            with torch.no_grad():
                net.shift.fill_(-0.17)
                net.edge[-1].weight.normal_()
            field, tab = Pool(net)(2, batch.inp, False)
            pos = field @ batch.pos_b + (tab * batch.pos_k).sum()
            proxy, _ = batch.step(Pool(net), False, 2)
            direct = 0.0
            for j, (graph, y) in enumerate(pairs):
                unary, T = Pool(net)(
                    2,
                    (graph.features, graph.counts) if pooled else graph.features,
                    False,
                )
                i, k = graph.pairs.T

                def calc(x):
                    return unary[x].sum(1) + T[graph.group, x[:, i], x[:, k]].sum(1)

                direct = (
                    direct
                    + calc(y).mean()
                    - calc(batch.x[:, 5 * j : 5 * (j + 1)]).mean()
                )
                c, h, w = expand(net, graph, False)
                scores = c + y @ h + 0.5 * ((y @ w) * y).sum(1)
                np.testing.assert_allclose(
                    scores * net.unit().item(), calc(y).detach().numpy(), atol=1e-8
                )
            torch.testing.assert_close(proxy, direct / 10)
            actual = torch.autograd.grad(proxy, tuple(net.parameters()))
            expected = torch.autograd.grad(direct / 10, tuple(net.parameters()))
            for g, d in zip(actual, expected, strict=True):
                torch.testing.assert_close(g, d)
            self.assertTrue(torch.isfinite(pos))

    def test_expressivity_counterexample(self):
        t = np.array([[0, 1, 2]])
        valid = check_triples("nae", t, self.states[:8, :3]) == 0
        for beta in (-4, -2, 0, 2, 4):
            for g in (0, 1):
                k = self.states[:8, :3].sum(1)
                e = beta * k + 8 * g * (k * (k - 1) // 2)
                self.assertFalse(np.array_equal(valid, e == e.min()))

    def test_clamp(self):
        m = make_model("centered")
        x, e = infer(expand(m, board(6)), [4, 7], 8, chains=3, per_stage=5)
        self.assertTrue(x[4] and x[7])
        self.assertTrue(np.isfinite(e))


if __name__ == "__main__":
    unittest.main()
