"""CPU unit checks. No data downloads or remote access."""

from itertools import product
from unittest import TestCase
import numpy as np
import torch
from signed_train import TASKS, SignedBM, Graph, design, moments, unary_moments
from signed_compile import exact_encoding, QUBO
from signed_review import decode
from signed_device import request, run_label
from graph_coloring_cim.encoding import BITS


class SignedTests(TestCase):
    def test_sampling_count_isolates_jobs_without_changing_matrix(self):
        matrix = np.array([[0, 1], [1, 0]], dtype=np.int16)
        prior = request("graph", "sampling", matrix)
        new = request("graph", "sampling", matrix, 100)
        self.assertEqual(new.sample_number, 100)
        self.assertEqual(prior.sample_number, 2000)
        self.assertEqual(
            prior.task_name, request("graph", "sampling", matrix, 2000).task_name
        )
        self.assertNotEqual(prior.task_name, new.task_name)
        self.assertEqual(run_label("sampling", 100), "sampling-100")
        self.assertEqual(run_label("sampling", 2000), "sampling")
        np.testing.assert_array_equal(new.matrix, prior.matrix)
        for mode, count in (("optimization", 100), ("sampling", 9), ("sampling", 2001)):
            with self.assertRaises(ValueError):
                request("graph", mode, matrix, count)

    def test_likelihood_gradient_with_shared_unary(self):
        torch.manual_seed(5)
        net = SignedBM("graph", 8)
        pairs = np.array([[0, 1, 0], [1, 2, 1], [0, 2, 0]])
        g = Graph(3, pairs)
        with torch.no_grad():
            for p in net.parameters():
                p.normal_(0.0, 0.2)
        pos = np.array([[0, 1, 2], [2, 1, 1]])
        all_x = np.array(list(product(range(3), repeat=3)))
        b, k = net(3, design("graph", 3), False)
        u, v, t = pairs.T

        def energies(x):
            return b[x].sum(1) + k[t, x[:, u], x[:, v]].sum(1)

        e = energies(all_x)
        p = (-e.detach()).softmax(0)
        nll = energies(pos).mean() + torch.logsumexp(-e, 0)
        exp_b = sum(
            w * unary_moments(s[None], 3) for s, w in zip(all_x, p, strict=True)
        )
        exp_k = sum(
            w * moments(g, s[None], 3, 3) for s, w in zip(all_x, p, strict=True)
        )
        proxy = (unary_moments(pos, 3) - exp_b) @ b + (
            (moments(g, pos, 3, 3) - exp_k) * k
        ).sum()
        grads = torch.autograd.grad(nll, tuple(net.parameters()), retain_graph=True)
        estimate = torch.autograd.grad(proxy, tuple(net.parameters()))
        for a, c in zip(grads, estimate, strict=True):
            torch.testing.assert_close(a, c)
        self.assertGreater(grads[-1].norm().item(), 0.0)

    def test_unary_is_not_fixed_and_hard_grid_is_exact(self):
        for task in TASKS:
            net = SignedBM(task, 8)
            d = dict(queens=2, queens_full=2, graph=3, sudoku=9)[task]
            inp = design(task, 9 if d != 3 else 3)
            self.assertFalse(net.bias_codes(d, True).any())
            with torch.no_grad():
                net.unary_net[0].weight.fill_(1)
                net.unary_net[0].bias.zero_()
                net.unary_net[-1].weight.fill_(1)
            up = net.bias_codes(d, True)
            self.assertEqual(up[-1] - up[0], 4)
            with torch.no_grad():
                net.unary_net[-1].weight.neg_()
            self.assertEqual(
                net.bias_codes(d, True)[-1] - net.bias_codes(d, True)[0], -4
            )
            net.calibrate()
            gates = net.gates(inp, True)
            self.assertTrue(torch.all((gates == 0) | (gates == 1)))

    def test_negative_phase_duplicates(self):
        x = np.array([[0, 1], [1, 1], [1, 1]])
        np.testing.assert_allclose(unary_moments(x, 2).numpy(), [1 / 3, 5 / 3])

    def test_hard_unary_backward(self):
        net = SignedBM("queens", 8)
        net.bias_codes(2, True)[1].backward()
        self.assertGreater(net.unary_net[-1].weight.grad.norm().item(), 0.0)

    def test_integer_mapping_and_global_flip(self):
        q = QUBO(
            np.array([-1.0, 3.0, -2.0]),
            np.array([[0, 2, 0], [2, 0, 2], [0, 2, 0]]),
            1.0,
        )
        enc, matrix, scale = exact_encoding(q)
        bits = np.array(list(product(range(2), repeat=3)))
        s = np.column_stack([2 * bits - 1, np.ones((8, 4), int)])
        np.testing.assert_array_equal(enc.matrix * scale, matrix)
        for sign in [1, -1]:
            np.testing.assert_array_equal(enc.energy(sign * s), q.energy(bits))

    def test_graph_codes(self):
        x = np.arange(498) % 3
        s = np.r_[2 * BITS[x].astype(int).ravel() - 1, np.ones(4, int)]
        bad = s.copy()
        bad[:2] = 1
        misaligned = s.copy()
        misaligned[-1] = -1
        boards, _, good, _, extra = decode(
            "graph", np.stack([s, -s, bad, misaligned]), {}
        )
        np.testing.assert_array_equal(boards[:2], [x, x])
        np.testing.assert_array_equal(good, [True, True, False, False])
        self.assertEqual(extra[2], 1)
