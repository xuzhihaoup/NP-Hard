from __future__ import annotations

import numpy as np
import pytest
import torch

from nqueens_cim.exact import enumerate_binary_states, exact_nll_gradient
from nqueens_cim.gibbs_sampling import LocalGibbsSampler
from nqueens_cim.multisize import DenseEnergy, SharedBM, binary_gate, bm_surrogate, geometry
from nqueens_cim.multisize_gibbs import MultisizeSampler
from nqueens_cim.multisize_inference import anneal, condition, puzzles
from nqueens_cim.multisize_metrics import exact_ordering_n8, structure
from nqueens_cim.multisize_training import Config, load_model, train
from nqueens_cim.problem import enumerate_solutions, is_valid_board


def random_model():
    torch.manual_seed(5)
    model = SharedBM()
    with torch.no_grad():
        model.net[-1].weight.normal_(0, 0.1)
        model.bias.fill_(-0.3)
    return model


def test_shared_directions_and_ablation():
    model = random_model()
    assert sum(p.numel() for p in model.parameters()) == 1186
    assert geometry(8).features.shape == (37, 2)
    assert geometry(16).features.shape == (145, 2)
    assert geometry(8, "offset").features.shape == (63, 2)
    assert geometry(8, "unbounded").features.max() == 7
    assert Config(group="B").sizes == (8,)
    assert Config(group="D").l1 == 0
    assert Config(group="A").l1 == 0.01
    assert Config(group="G").l1 == 0
    assert Config(group="G", l1=0.01).l1 == 0.01  # 旧检查点仍记录原始系数
    small = model.energy(8).to_qubo().quadratic
    big = model.energy(16).to_qubo().quadratic
    assert small[0, 10] == pytest.approx(big[0, 5 * 16 + 10])
    np.testing.assert_array_equal(big, big.T)
    assert np.all(big.diagonal() == 0)


@pytest.mark.parametrize("l1", [0.0, 0.01])
def test_exact_gradient_for_shared_weights(l1):
    model = random_model()
    k, b = model(4)
    energy = model.energy(4)
    data = enumerate_solutions(4)
    exact = exact_nll_gradient(energy, data, temperature=0.85)
    proxy = bm_surrogate(
        k, b, torch.tensor(exact.pair_gradient), torch.tensor(exact.unary_gradient), l1
    )
    estimated = torch.autograd.grad(proxy, tuple(model.parameters()))
    k, b = model(4)
    left, right = energy.pairs.T.copy()

    def score(boards):
        x = torch.tensor(boards, dtype=torch.float64)
        return (x @ b + (x[:, left] * x[:, right]) @ k) / 0.85

    nll = score(data).mean() + torch.logsumexp(-score(enumerate_binary_states(16)), 0)
    actual = torch.autograd.grad(nll / 16 + l1 * k.abs().mean(), tuple(model.parameters()))
    for g, ref in zip(estimated, actual):
        torch.testing.assert_close(g, ref, atol=1e-8, rtol=0)


def test_native_and_numpy_gibbs_agree():
    energy = random_model().energy(8)
    batches = []
    for cls in (LocalGibbsSampler, MultisizeSampler):
        sampler = cls(chains=5, samples_per_chain=15, initial_burn_in_sweeps=4)
        batches.append(
            sampler.sample(
                energy, perturbations=5, temperature=1.0, rng=np.random.default_rng(34), step=0
            ).states
        )
    np.testing.assert_array_equal(*batches)


@pytest.mark.parametrize("group", ["A", "G"])
def test_joint_resume_and_checkpoints(tmp_path, group):
    cfg = Config(group=group, steps=4, samples=4, chains=3, burn_in=2, adaptation=1, save_every=2)
    train(cfg, tmp_path / "full")
    out = tmp_path / "resumed"
    train(cfg, out, limit=2)
    assert not (out / "model.pt").exists()
    restored, _, step = load_model(out / "step_0002.pt")
    assert step == 2 and restored.gated == (group == "G")
    train(cfg, out, resume=True)
    saved = torch.load(out / "latest.pt", weights_only=True)
    ref = torch.load(tmp_path / "full" / "latest.pt", weights_only=True)
    assert saved["rng"] == ref["rng"]
    assert saved["optimizer"]["state"][0]["step"].item() == 4
    for k, v in saved["model"].items():
        assert torch.equal(v, ref["model"][k])
    for n in cfg.sizes:
        assert torch.equal(saved["chains"][n]["states"], ref["chains"][n]["states"])
    with pytest.raises(ValueError, match="configuration"):
        train(Config(), out, resume=True)


def test_gate_is_hard_with_sigmoid_derivative():
    logits = torch.tensor([-2.0, 0.0, 0.3, 3.0], dtype=torch.float64, requires_grad=True)
    gate = binary_gate(logits)
    assert gate.tolist() == [0.0, 0.0, 1.0, 1.0]
    gate.sum().backward()
    p = logits.detach().sigmoid()
    torch.testing.assert_close(logits.grad, p * (1 - p))


def test_gated_parameters_and_moment_gradients():
    config = Config(group="G")
    model = config.build_model()
    assert sum(p.numel() for p in model.parameters()) == 1187
    k, b = model(4)
    assert torch.all(k == 0)
    # 关闭的门也要能从负相过多的共现中收到梯度。
    bm_surrogate(k, b, -torch.ones_like(k), torch.zeros_like(b), config.l1).backward()
    assert model.net[-1].bias.grad.item() < 0
    model.zero_grad()
    with torch.no_grad():
        model.net[-1].bias.fill_(1.0)
        model.raw_ratio.fill_(0.4)
        model.raw_strength.fill_(0.7)
    a, rho = model.gate_parameters()
    for n in (4, 8, 16):
        k, b = model(n)
        assert torch.all(k == a) and torch.all(b == -a * rho)
        assert 0 < -b[0] < a
        np.testing.assert_array_equal(model.energy(n).pair_costs, k.detach().numpy())
    k, b = model(4)
    loss = bm_surrogate(k, b, torch.ones_like(k), torch.ones_like(b), config.l1)
    loss.backward()
    expected = model.raw_strength.sigmoid() * (len(k) / len(b) - rho)
    torch.testing.assert_close(model.raw_strength.grad, expected)
    torch.testing.assert_close(model.raw_ratio.grad, -a * rho * (1 - rho))


def test_no_regularization_when_moments_match():
    model = Config(group="G").build_model()
    with torch.no_grad():
        model.net[-1].bias.fill_(1.0)
    k, b = model(8)
    assert torch.all(k > 0)
    loss = bm_surrogate(k, b, torch.zeros_like(k), torch.zeros_like(b))
    loss.backward()
    assert loss.item() == 0
    for param in model.parameters():
        assert torch.count_nonzero(param.grad) == 0


def test_gated_cli_does_not_inherit_group_a_l1(monkeypatch, tmp_path):
    import sys
    from scripts import run_multisize_gibbs as cli

    configs = []
    monkeypatch.setattr(cli, "train_run", lambda cfg, *args, **kwargs: configs.append(cfg))
    monkeypatch.setattr(sys, "argv", ["train.py", "train", "--group", "G", "--output", str(tmp_path)])
    cli.main()
    assert configs == [Config(group="G", l1=0.0)]
    assert cli.study_l1("G", 0.1) == 0
    assert cli.study_l1("A", 0.1) == 0.1


def test_heldout_clues_and_annealing():
    model = random_model()
    for n in (8, 16):
        cases = puzzles(n, limit=2, empty_trials=1)
        assert cases == puzzles(n, limit=2, empty_trials=1)
        energy = model.energy(n)
        matrix = energy.to_qubo().quadratic
        for case in cases:
            clues = case["clues"]
            if clues:
                ref = np.zeros(n * n, dtype=np.int8)
                ref[case["reference"]] = 1
                assert is_valid_board(ref, n) and ref[clues].all()
            free, reduced, bias, offset = condition(matrix, energy.unary, clues)
            boards, scores = anneal(matrix, energy.unary, clues, case["seed"], chains=3, sweeps=1)
            assert boards[:, clues].all()
            x = boards[:, free]
            np.testing.assert_allclose(scores, offset + x @ bias + 0.5 * ((x @ reduced) * x).sum(1))
            np.testing.assert_allclose(scores, energy.evaluate(boards))


def test_full_partial_probe():
    e = DenseEnergy(-np.ones(64), np.empty(0), np.empty((0, 2), dtype=int))
    result = exact_ordering_n8(e)
    assert result["total"] == result["passed"] == 19565
    assert result["by_clues"]["1"]["total"] == 64
    assert result["by_clues"]["7"]["total"] == 736


def test_full_board_bound_and_unseen_directions():
    pairs = geometry(8).pairs
    energy = DenseEnergy(np.zeros(64), -np.ones(len(pairs)), pairs)
    metrics = structure(energy, 8, 6, [])
    assert metrics["full_board_below_all_legal"]
    assert metrics["legal_energy_lower_bound"] == -28
    assert metrics["full_board_energy"] == -2016
    assert metrics["unseen_nonattack"]["edges"] > 0
    assert metrics["stability"]["min_reference_energy"] == -28
