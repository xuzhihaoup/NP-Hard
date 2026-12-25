"""独立题面上固定线索，比较连续权重和从同一份权重分档得到的能量。"""

import argparse
import hashlib
import json
import numpy as np

from train import DATA, Path, params, load_solutions, graph_of, given_edges
from graph_coloring_cim.graph import Graph
from graph_coloring_cim.sampling import energy, Sampler, kernel

HISTORICAL = (8014, 6133, 9750, 3522, 5921)
TEMPS = np.array([1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.1, 0.05])


def cases():
    train = load_solutions(DATA / "split/train-s0.npz")
    dev = load_solutions(DATA / "dev10k/dev.npz")
    if set(map(bytes, train)) & set(map(bytes, dev)):
        raise ValueError("train/dev solution overlap")
    with np.load(DATA / "dev10k/dev.npz") as z:
        masks = z["clue_mask"].astype(bool)
    # 固定独立抽样，排除历史五题及早期基线用过的前 1000 道。用于方法开发。
    available = np.setdiff1d(np.arange(1000, len(dev)), HISTORICAL)
    indices = (
        list(HISTORICAL)
        + np.random.default_rng(20261221).choice(available, 100, replace=False).tolist()
    )
    return [(i, np.where(masks[i], dev[i], -1), dev[i]) for i in indices]


def conditional(graph, bias, tables, given):
    """固定-固定边合入常数，固定-自由边合入偏置。保留九种候选，不用答案剪枝。"""
    free = np.flatnonzero(given < 0)
    fixed = np.flatnonzero(given >= 0)
    local = np.full(graph.n, -1)
    local[free] = np.arange(len(free))
    b = bias[free].copy()
    offset = float(bias[fixed, given[fixed]].sum())
    u, v, t = graph.edges.T
    known_u, known_v = given[u] >= 0, given[v] >= 0
    a = known_u & ~known_v
    np.add.at(b, local[v[a]], tables[t[a], given[u[a]], :])
    a = ~known_u & known_v
    np.add.at(b, local[u[a]], tables[t[a], :, given[v[a]]])
    a = known_u & known_v
    offset += float(tables[t[a], given[u[a]], given[v[a]]].sum())
    a = ~(known_u | known_v)
    g = Graph(len(free), np.column_stack([local[u[a]], local[v[a]], t[a]]))
    return free, g, b, offset


def solve(graph, bias, tables, given, index, trial, scale, sweeps):
    free, g, b, offset = conditional(graph, bias, tables, given)
    rng = np.random.default_rng([20261221, index, trial])
    initial = rng.integers(9, size=(20, len(free)))
    _, x, _ = Sampler(g).run(
        b, tables, initial, np.repeat(TEMPS * scale, sweeps), rng.integers(2**63)
    )
    scores = energy(g, b, tables, x) + offset
    chosen = int(scores.argmin())
    boards = np.broadcast_to(given, (len(x), 81)).copy()
    boards[:, free] = x
    exact = energy(graph, bias, tables, boards)
    if not np.allclose(scores, exact, atol=1e-8, rtol=0):
        raise RuntimeError("clamping changed relative energies")
    return boards, chosen, float(scores[chosen])


def is_valid(board, given):
    if board.shape != (81,) or (board[given >= 0] != given[given >= 0]).any():
        return False
    x = board.reshape(9, 9)
    boxes = x.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    return bool((np.sort(np.vstack([x, x.T, boxes]), axis=1) == np.arange(9)).all())


def data_for(run):
    with np.load(run / "model.npz", allow_pickle=False) as z:
        if (
            z["training_sha256"].item()
            != hashlib.sha256(
                load_solutions(DATA / "split/train-s0.npz").tobytes()
            ).hexdigest()
        ):
            raise ValueError("training data mismatch")
        mode = str(z["mode"])
        return (
            int(z["seed"]),
            graph_of(z["pairs"], mode),
            *params(z["theta"], mode),
            graph_of(z["selected"], "shared"),
            z["gate"][None, :, :],
        )


def evaluate(run, sweeps):
    trial, graph, b, tables, learned, gate = data_for(run)
    samples = cases()
    kernel()
    groups = {}
    results = []
    # 温度按正的最高/最低代价差的第 95 百分位缩放，以匹配权重的不同量纲。
    for tag, g, bias, k in [
        ("gate", learned, np.zeros((81, 9)), gate),
        ("raw", graph, b, tables),
    ]:
        scale = float(np.percentile(np.ptp(k, axis=(1, 2)), 95))
        for i, given, answer in samples:
            boards, j, score = solve(g, bias, k, given, i, trial, scale, sweeps)
            # 在按能量选好解后，才使用约束和答案评估。
            hits = [is_valid(y, given) for y in boards]
            truth = float(energy(g, bias, k, answer)[0])
            results.append(
                dict(
                    variant=tag,
                    index=i,
                    clues=int((given >= 0).sum()),
                    selected=j,
                    digits="".join(map(str, boards[j] + 1)),
                    valid=hits[j],
                    first=hits[0],
                    any_valid=any(hits),
                    correct=bool(np.array_equal(boards[j], answer)),
                    energy=score,
                    answer_energy=truth,
                    below_answer=bool(score < truth - 1e-7),
                    temperature_scale=scale,
                )
            )
        for name, history in [("history", True), ("holdout", False)]:
            rows = [
                r
                for r in results
                if r["variant"] == tag and (r["index"] in HISTORICAL) == history
            ]
            groups[f"{tag}_{name}"] = dict(
                total=len(rows),
                **{
                    t: sum(r[t] for r in rows)
                    for t in ("valid", "first", "any_valid", "correct", "below_answer")
                },
            )
    # 结构真值只在最终评估调用。
    gold = set(map(tuple, given_edges()))
    actual = set(map(tuple, learned.edges[:, :2]))
    report = dict(
        groups=groups,
        missed_edges=len(gold - actual),
        false_edges=len(actual - gold),
        gate_errors=int((gate[0] != np.eye(9)).sum()),
        chains=20,
        sweeps=sweeps,
        seed=trial,
        records=results,
    )
    (run / f"evaluation-{sweeps}.json").write_text(json.dumps(report, indent=2))
    print(run.name, {k: v["valid"] for k, v in groups.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sweeps", type=int, default=100)
    args = parser.parse_args()
    evaluate(args.run, args.sweeps)
