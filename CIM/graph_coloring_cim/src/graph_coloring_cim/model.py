"""共享的一元表与边类型查表层。梯度取正相统计减负相统计。"""

from pathlib import Path
import json
import numpy as np

from .sampling import Sampler


def moments(graph, states, types):
    x = np.atleast_2d(states)
    u, v, t = graph.edges.T
    unary = np.bincount(x.ravel(), minlength=3)
    index = 9 * t + 3 * x[:, u] + x[:, v]
    pair = np.bincount(index.ravel(), minlength=9 * types)
    return np.r_[unary, pair] / len(x)


def unpack(theta):
    return theta[:3], theta[3:].reshape(-1, 3, 3)


def fit(graph, labels, seed, output: Path, steps=400, chains=16):
    if steps < 1 or chains < 1:
        raise ValueError("positive steps and chains required")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "model.npz").exists():
        raise FileExistsError(output / "model.npz")
    types = int(graph.edges[:, 2].max()) + 1
    positive = moments(graph, labels, types)
    rng = np.random.default_rng(seed)
    sampler = Sampler(graph)
    x = rng.integers(3, size=(chains, graph.n))
    theta = np.zeros_like(positive)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    history = []
    for step in range(1, steps + 1):
        b, tables = unpack(theta)
        fields = np.broadcast_to(b, (graph.n, 3))
        x, _, _ = sampler.run(
            fields, tables, x, np.ones(100 if step == 1 else 5), rng.integers(2**63)
        )
        negative = moments(graph, x, types)
        grad = (positive - negative) / graph.n
        # T=1，按节点数归一；使用手算充分统计梯度执行 Adam。
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        history.append(
            dict(
                step=step,
                gradient_norm=float(np.linalg.norm(grad)),
                positive_energy=float(theta @ positive / graph.n),
                negative_energy=float(theta @ negative / graph.n),
            )
        )
        theta -= 0.05 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        # 每种表减去共同常数，对固定图的相对概率没有影响。
        b -= b.mean()
        tables -= tables.mean((1, 2), keepdims=True)
    if not np.isfinite(theta).all():
        raise FloatingPointError("non-finite parameters")
    np.savez(
        output / "model.npz", theta=theta, positive=positive, negative=negative, tails=x
    )
    (output / "metrics.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                chains=chains,
                first_sweeps=100,
                subsequent_sweeps=5,
                training_nodes=graph.n,
                training_edges=len(graph.edges),
                history=history,
                unary=b.tolist(),
                tables=tables.tolist(),
                remote_tasks_used=0,
            ),
            indent=2,
        )
    )
    return theta


def project(theta):
    """按每张 3×3 表排序后的最大间隔二值化。不给同色位置特殊待遇。"""
    b, tables = unpack(theta)
    gates = np.zeros_like(tables)
    for t, table in enumerate(tables):
        z = np.sort(table.ravel())
        i = int(np.diff(z).argmax())
        if z[i + 1] > z[i]:
            gates[t] = table > (z[i] + z[i + 1]) / 2
    # 二值化只用于离线求解对照，不回写训练。去掉连续颜色偏置。
    return np.zeros_like(b), gates
