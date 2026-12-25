"""S5 implementation checks, independent of hardware or training artifacts."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nqueens_cim.exact import enumerate_binary_states
from nqueens_cim.problem import enumerate_solutions
from nqueens_cim.rbm import (
    S5RBM,
    clue_bits,
    conditional_moments,
    decode,
    encode,
    float_params,
    free_energy,
    joint_minimum,
    positives,
    s5_features,
    surrogate,
)
from nqueens_cim.rbm_exact import audit, hidden_bounds
from nqueens_cim.rbm_inference import anneal, classify
from nqueens_cim.rbm_training import (
    Config,
    PersistentBatch,
    load_model,
    pseudolikelihood,
    train,
)


def test_lsb_encoding_and_out_of_range():
    data = enumerate_solutions(8)
    bits = encode(data, 8)
    np.testing.assert_array_equal(decode(bits, 8), data.reshape(-1, 8, 8).argmax(2))
    assert classify(np.array([0, 1, 2, 3, 7])) == "out_of_range"
    assert classify(np.array([0, 0, 3, 2])) == "duplicate_column"
    assert classify(np.array([0, 1, 2, 3])) == "diagonal"
    assert classify(np.array([1, 3, 0, 2])) == "legal"
    mask, values = clue_bits(8, [0, 11])
    assert mask.sum() == 6 and values[:6].tolist() == [0, 0, 0, 1, 1, 0]
    with pytest.raises(ValueError):
        encode(np.zeros((1, 64)), 8)
    with pytest.raises(ValueError):
        clue_bits(8, [0, 1])


def test_s5_geometry_and_parameter_sharing():
    model = S5RBM()
    assert sum(p.numel() for p in model.parameters()) == 1395
    w, b, c = model(8)
    assert w.shape == (24, 32) and b.shape == (24,) and c.shape == (32,)
    feat = torch.tensor([2 / 3, 1 / 2, 2 / 3, 1 / 4, 1 / 2], dtype=torch.double)
    torch.testing.assert_close(w[10, 6], model.w_net(feat).squeeze())
    torch.testing.assert_close(w[10, 6], w[13, 10])
    assert model(30)[0].shape == (150, 120)
    assert s5_features(30, 4)[0].shape == (59, 5, 4, 5)


@pytest.mark.parametrize(
    "variant,encoding", [("plain", "binary"), ("fourier-centered", "gray")]
)
def test_exact_joint_distribution_and_gradients(variant, encoding):
    torch.manual_seed(29)
    model = S5RBM(channels=1, variant=variant, encoding=encoding)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.35, 0.35)
    w, b, c = model(4)
    v = torch.tensor(enumerate_binary_states(8), dtype=torch.double)
    h = torch.tensor(enumerate_binary_states(4), dtype=torch.double)
    energies = (v @ b)[:, None] + h @ c + v @ w @ h.T
    bounds = hidden_bounds(w, c)
    field = v @ w + c
    assert bounds["min_field"] == pytest.approx(field.min().item())
    assert bounds["max_field"] == pytest.approx(field.max().item())
    assert bounds["always_off_at_minimum"] == int((field.min(0).values > 0).sum())
    assert bounds["always_on_at_minimum"] == int((field.max(0).values < 0).sum())
    log_z = torch.logsumexp(-energies.flatten(), 0)
    prob = torch.exp(-energies - log_z).detach()
    f = -torch.logsumexp(-energies, 1)
    torch.testing.assert_close(f, free_energy(v, w, b, c))
    torch.testing.assert_close(energies.min(1).values, joint_minimum(v, w, b, c))
    hp = torch.softmax(-energies, dim=1) @ h
    torch.testing.assert_close(hp, torch.sigmoid(-(v @ w + c)))
    torch.testing.assert_close(
        torch.softmax(-energies.T, dim=1) @ v, torch.sigmoid(-(h @ w.T + b))
    )
    pos = positives(4, encoding)
    ids = (pos.long() @ (1 << torch.arange(8))).long()
    nll = f[ids].mean() + log_z
    params = tuple(model.parameters())
    exact = torch.autograd.grad(nll / 8, params, retain_graph=True)
    # 直接按 4096 个联合状态求矩；正相仍由解析条件概率计算。
    with torch.no_grad():
        pw, pb, pc = conditional_moments(pos, w, c)
        dw = pw - v.T @ prob @ h
        db = pb - prob.sum(1) @ v
        dc = pc - prob.sum(0) @ h
    proxy = ((w * dw).sum() + b @ db + c @ dc) / 8
    for ref, est in zip(exact, torch.autograd.grad(proxy, params), strict=True):
        torch.testing.assert_close(est, ref, atol=1e-8, rtol=0)
    report = audit(model, 4, chunk_size=27)
    assert report["exact_nll"] == pytest.approx(nll.item())
    assert report["legal_probability_mass"] == pytest.approx(float(prob[ids].sum()))
    flipped = ids[:, None] ^ (1 << torch.arange(8))
    ref_pl = torch.nn.functional.softplus(f[ids, None] - f[flipped]).mean()
    assert pseudolikelihood(pos, (w, b, c)) == pytest.approx(ref_pl.item())


def test_gibbs_empirical_moments_and_surrogate():
    # 适度的非零耦合可检测符号、转置和 Gibbs 更新顺序错误。
    rng = np.random.default_rng(3)
    w, b, c = [
        torch.tensor(rng.normal(0, 0.4, size=shape), requires_grad=True)
        for shape in [(8, 4), (8,), (4,)]
    ]
    config = Config(sizes=(4,), channels=1, chains=64, burn_in=40, samples=1500)
    batch = PersistentBatch(4, config)
    v, h = batch.sample((w, b, c), 0)
    v = torch.from_numpy(v.reshape(-1, 8))
    h = torch.from_numpy(h.reshape(-1, 4))
    states = torch.tensor(enumerate_binary_states(8), dtype=torch.double)
    with torch.no_grad():
        p = torch.softmax(-free_energy(states, w, b, c), dim=0)
        mean = (p[:, None] * states).T @ torch.sigmoid(-(states @ w + c))
        torch.testing.assert_close(v.T @ h / len(v), mean, rtol=0, atol=0.01)
    loss, diffs = surrogate((w, b, c), batch.data, v, 0.0)
    loss.backward()
    for parameter, diff in zip((w, b, c), diffs, strict=True):
        torch.testing.assert_close(parameter.grad, diff / 8)
    torch.testing.assert_close(conditional_moments(v, w, c)[0], mean, rtol=0, atol=0.01)


def test_clamp_and_joint_rescoring():
    model = S5RBM()
    w, b, c = float_params(model(10))
    cols, scores, _, hidden = anneal(
        (w, b, c), 10, [0, 24], seed=31, chains=5, sweeps=2
    )
    assert (cols[:, :, 0] == 0).all() and (cols[:, :, 2] == 4).all()
    bits = ((cols[0, :, :, None] >> np.arange(4)) & 1).reshape(5, 40)
    true = bits @ b + ((bits @ w + c) * hidden).sum(1)
    np.testing.assert_allclose(scores[0], true, atol=1e-12)


@pytest.mark.parametrize(
    "variant,encoding", [("plain", "binary"), ("fourier-centered", "gray")]
)
def test_resume(tmp_path, variant, encoding):
    cfg = Config(
        sizes=(6, 8),
        steps=4,
        chains=3,
        burn_in=2,
        adaptation=1,
        samples=7,
        save_every=2,
        variant=variant,
        encoding=encoding,
    )
    train(cfg, tmp_path / "full")
    train(cfg, tmp_path / "split", limit=1, checkpoint_every=10)
    train(cfg, tmp_path / "split", resume=True)
    ref, actual = [
        torch.load(tmp_path / d / "latest.pt", weights_only=True)
        for d in ("full", "split")
    ]
    assert ref["rng"] == actual["rng"]
    assert actual["optimizer"]["state"][0]["step"].item() == 4
    for key in ("model", "tails"):
        for name, values in ref[key].items():
            assert torch.equal(actual[key][name], values)
    model, config, step = load_model(tmp_path / "split" / "step_0002.pt")
    assert step == 2 and config == cfg and model(8)[0].shape == (24, 32)
    assert model.encoding == encoding and model.variant == variant


def test_gray_codes_clues_and_invalid_columns():
    for n in (4, 6, 7, 8, 9, 12, 16, 20, 30, 32):
        m = (n - 1).bit_length()
        codes = encode(np.tile(np.eye(n), (1, n)), n, "gray")
        expected = np.arange(n)[:, None].repeat(n, 1)
        np.testing.assert_array_equal(decode(codes, n, "gray"), expected)
        assert (np.abs(np.diff(codes[:, :m], axis=0)).sum(1) == 1).all()
    mask, bits = clue_bits(8, [0, 11], "gray")
    assert mask.sum() == 6 and bits[:6].tolist() == [0, 0, 0, 0, 1, 0]
    assert (decode(np.tile([1, 0, 0, 1], 9), 9, "gray") == 14).all()
    model = S5RBM(variant="fourier-centered", encoding="gray")
    cols, *_ = anneal(float_params(model(9)), 9, [0, 12, 26], 31, 4, 2, encoding="gray")
    assert (cols[:, :, :3] == [0, 3, 8]).all()


def test_fourier_centered_energy():
    model = S5RBM(variant="fourier-centered", encoding="gray")
    assert sum(p.numel() for p in model.parameters()) == 3283
    assert model.proj.shape == (32, 5) and not model.proj.requires_grad
    w, b, c = model(8)
    _, visible, hidden, _ = s5_features(8, 4)
    b0 = model.b_net(visible).flatten().repeat(8)
    c0 = model.c_net(hidden).flatten().repeat(8)
    v = positives(8, "gray")
    h = torch.randint(2, (len(v), 32)).double()
    direct = v @ b0 + h @ c0 + (((v - 0.5) @ w) * (h - 0.5)).sum(1)
    effective = v @ b + h @ c + ((v @ w) * h).sum(1)
    torch.testing.assert_close(direct, effective + 0.25 * w.sum())
