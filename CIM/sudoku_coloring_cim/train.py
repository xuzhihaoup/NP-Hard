"""9×9 数独正负相训练。只读取指定训练 npz 的 solutions，无任何已有权重输入。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from graph_coloring_cim.graph import Graph
from graph_coloring_cim.sampling import Sampler

PAIRS = np.column_stack(np.triu_indices(81, 1))
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data/frm"


def load_solutions(path):
    with np.load(path, allow_pickle=False) as z:
        x = z["solutions"].astype(np.int32) - 1
    if x.ndim != 2 or x.shape[1] != 81 or x.min() < 0 or x.max() > 8:
        raise ValueError("expected complete 9x9 boards with digits 1..9")
    return x


def given_edges():
    # 仅 shared 组以此作为图的输入。blind 组训练时不调用。
    from cram_sudoku.data import sudoku_peer_mask

    return PAIRS[sudoku_peer_mask()[tuple(PAIRS.T)]]


def graph_of(pairs, mode):
    types = (
        np.zeros(len(pairs), dtype=int) if mode == "shared" else np.arange(len(pairs))
    )
    return Graph(81, np.column_stack([pairs, types]))


def moments(x, pairs, mode):
    u, v = pairs.T
    if mode != "shared":
        # 对数字重命名保持不变，每条边独立学习同值相对异值的代价，可以为负。
        return (x[:, u] == x[:, v]).mean(axis=0)
    unary = np.bincount(x.ravel(), minlength=9) / len(x)
    ids = 9 * x[:, u] + x[:, v]
    pair = np.bincount(ids.ravel(), minlength=81).reshape(9, 9) / len(x)
    return np.r_[unary, ((pair + pair.T) * 0.5).ravel()]


def params(theta, mode):
    if mode == "shared":
        return np.tile(theta[:9], (81, 1)), theta[9:].reshape(1, 9, 9)
    return np.zeros((81, 9)), theta[:, None, None] * np.eye(9)


def split_levels(theta):
    values = np.sort(theta.ravel())
    i = int(np.argmax(np.diff(values)))
    return (values[i] + values[i + 1]) / 2


def project(theta, mode, pairs):
    # 只根据训练后参数的数值间隔决定分档，未指定正边数量或数字表对角线。
    weights = theta if mode != "shared" else theta[9:]
    threshold = split_levels(weights)
    mask = weights > threshold
    if mode != "shared":
        return pairs[mask], np.eye(9), float(threshold)
    return pairs, mask.reshape(9, 9).astype(float), float(threshold)


def fit(x, mode, seed, steps, chains, output):
    if mode not in ("shared", "blind", "nonnegative") or min(steps, chains) < 1:
        raise ValueError("invalid training configuration")
    output.mkdir(exist_ok=True, parents=True)
    if (output / "model.npz").exists():
        raise FileExistsError("choose a new output directory")
    pairs = given_edges() if mode == "shared" else PAIRS
    graph = graph_of(pairs, mode)
    sampler = Sampler(graph)
    positive = moments(x, pairs, mode)
    rng = np.random.default_rng(seed)
    state = rng.integers(9, size=(chains, 81))
    theta = np.zeros_like(positive)
    first, second = np.zeros_like(theta), np.zeros_like(theta)
    history = []
    for step in range(1, steps + 1):
        fields, tables = params(theta, mode)
        # 持久链每次更新后仅统计链尾，绝不使用历史最低能量样本。
        state, _, _ = sampler.run(
            fields, tables, state, np.ones(100 if step == 1 else 5), rng.integers(2**63)
        )
        negative = moments(state, pairs, mode)
        diff = positive - negative
        grad = diff / 81
        if mode != "shared":
            grad = grad + 0.001 * theta / 81
        history.append(
            dict(
                step=step,
                positive_energy=float(positive @ theta),
                negative_energy=float(negative @ theta),
                moment_mae=float(np.abs(diff).mean()),
            )
        )
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        theta -= (
            0.05
            * (first / (1 - 0.9**step))
            / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        )
        if mode == "nonnegative":
            np.maximum(theta, 0, out=theta)
        if mode == "shared":
            theta[:9] -= theta[:9].mean()
            theta[9:] -= theta[9:].mean()
        if not np.isfinite(theta).all():
            raise FloatingPointError("nonfinite energy parameters")
    learned, gate, threshold = project(theta, mode, pairs)
    np.savez_compressed(
        output / "model.npz",
        theta=theta,
        pairs=pairs,
        selected=learned,
        gate=gate,
        threshold=threshold,
        mode=mode,
        seed=seed,
        training_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
    )
    meta = dict(
        seed=seed,
        mode=mode,
        steps=steps,
        chains=chains,
        initialization="zero",
        train_rows=len(x),
        parameters=len(theta),
        selected_edges=len(learned),
        high_table_entries=int(gate.sum()),
        threshold=threshold,
        remote_tasks=0,
    )
    (output / "metrics.json").write_text(
        json.dumps(dict(**meta, history=history), indent=2)
    )
    print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=DATA / "split/train-s0.npz")
    p.add_argument("--mode", choices=("shared", "blind", "nonnegative"), required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--chains", type=int, default=64)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    fit(
        load_solutions(args.train),
        args.mode,
        args.seed,
        args.steps,
        args.chains,
        args.output,
    )
