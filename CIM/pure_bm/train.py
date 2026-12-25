"""Native categorical BM. Local PCD, one task and one random initialization per run."""
# ruff: noqa: E402

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
CIM = HERE.parent
OUT = HERE / "outputs"
DATA = CIM.parent / "data"
sys.path.insert(0, str(CIM / "graph_coloring_cim/src"))
from graph_coloring_cim.graph import Graph, merge, planted
from graph_coloring_cim.sampling import Sampler

KINDS = ("graph", "blind", "flat", "radix", "bounded", "relabel", "tensor", "smooth")
FACTORIZED = ("tensor", "smooth")


def square_graph(d):
    u, v = np.triu_indices(d * d, 1)
    return Graph(d * d, np.column_stack((u, v, np.arange(len(u)))))


def graph_specs():
    for t, task in enumerate(("standard", "typed")):
        for n in (10, 16, 24, 30):
            for k in (3, 4, 5):
                for i in range(8):
                    yield task, n, k, [721, t, n, k, i]


def examples(kind):
    if kind == "graph":
        g, x = merge([planted(*spec) for spec in graph_specs()])
        return g, x[None, :], 3
    with np.load(DATA / "frm/split/train-s0.npz") as data:
        x = data["solutions"].astype(np.int64) - 1
    return square_graph(9), x, 9


def features(kind, d, rng=None):
    """No pair classifications. All positions and all symbols pass through the same maps."""
    coords = np.stack(np.divmod(np.arange(d * d), d), axis=1)
    if kind in ("radix", "bounded", "relabel", *FACTORIZED):
        b = math.isqrt(d)
        if b * b != d:
            raise ValueError("radix requires a square alphabet size")
        coords = np.column_stack(np.divmod(coords, b))
        if kind == "relabel" and rng is not None:
            # Change each coordinate's category names, never the slot order.
            coords = np.stack([rng.permutation(b)[axis] for axis in coords.T], axis=1)
    u, v = np.triu_indices(d * d, 1)
    h = np.abs(coords[u] - coords[v])
    # Compress repeated feature rows for the MLP. Keep all edges in the energy.
    pos, idx = np.unique(h, axis=0, return_inverse=True)
    ids = np.arange(d)
    names = rng.permutation(d) if kind == "relabel" and rng is not None else ids
    diffs = np.abs(names[:, None] - names[None, :])

    def bounded(a):
        return torch.as_tensor(
            np.tanh(a) if kind == "bounded" else a / (1 + a), dtype=torch.float64
        )

    return (
        bounded(pos),
        torch.as_tensor(idx),
        bounded(ids[:, None]),
        torch.as_tensor(diffs),
    )


def head(width):
    return nn.Sequential(
        nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1)
    )


def smoothstep(z):
    """Bounded C1 link with flat tails. Used identically in training and at test time."""
    t = (0.5 + z / 6).clamp(0.0, 1.0)
    return t.square() * (3 - 2 * t)


class TensorHead(nn.Module):
    """Learn the same soft 2-component basis on each axis. No axis names or logical operators."""

    def __init__(self):
        super().__init__()
        self.basis = nn.Sequential(
            nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1), nn.Sigmoid()
        )
        self.coeff = nn.Parameter(torch.zeros(16))

    def forward(self, pos):
        z = self.basis(pos[..., None])
        parts = torch.cat((1 - z, z), dim=2)
        basis = pos.new_ones((len(pos), 1))
        for axis in parts.unbind(1):
            basis = (basis[:, :, None] * axis[:, None, :]).flatten(1)
        return basis @ self.coeff[:, None]


class PairBM(nn.Module):
    """No unary preferences. Energy = sum of the generated pair costs."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "graph":
            self.colors = nn.Parameter(torch.zeros(3, 3, 3))
        elif kind == "blind":
            self.position = nn.Parameter(torch.zeros(3240))
            self.symbol = nn.Parameter(torch.zeros(9, 9))
        elif kind in ("flat", "radix", "bounded", "relabel", *FACTORIZED):
            self.space = (
                TensorHead() if kind in FACTORIZED else head(2 if kind == "flat" else 4)
            )
            self.value = (
                nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1))
                if kind in FACTORIZED
                else head(1)
            )
            # Uniform energy at step zero, no distinguished digit pair.
            nn.init.zeros_(self.value[-1].weight)
            nn.init.zeros_(self.value[-1].bias)
        else:
            raise ValueError(kind)
        self.double()

    def factors(self, d, inputs=None):
        if self.kind == "blind":
            if d != 9:
                raise ValueError("blind table only supports d=9")
            p = self.position
            v = (self.symbol + self.symbol.T) / 2
        else:
            pos, idx, values, diffs = (
                inputs if inputs is not None else features(self.kind, d)
            )
            p = self.space(pos).squeeze(-1)[idx]
            v = self.value(values).squeeze(-1)[diffs]
        link = smoothstep if self.kind == "smooth" else torch.sigmoid
        return link(p - 2), link(v)

    def forward(self, d, inputs=None):
        if self.kind == "graph":
            if d != 3:
                raise ValueError("expected three colors")
            return 8 * self.colors.sigmoid()
        p, v = self.factors(d, inputs)
        return 8 * p[:, None, None] * v


def moments(g, x, d, ntables):
    """Mean number of occurrences per (table, left value, right value) per example."""
    u, v, t = g.edges.T
    counts = np.zeros(ntables * d * d, dtype=np.int64)
    for start in range(0, len(x), 64):
        y = x[start : start + 64]
        idx = t * d * d + y[:, u] * d + y[:, v]
        counts += np.bincount(idx.ravel(), minlength=len(counts))
    return torch.from_numpy(counts.reshape(ntables, d, d) / len(x))


def train(
    kind, seed, steps, chains, sweeps, lr, tag="", boards=None, row=None, shuffle=False
):
    if min(steps, chains, sweeps) < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError(
            "positive steps, chains, sweeps and finite learning rate required"
        )
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    code_rng = np.random.default_rng([seed, 1234])
    g, positive, d = examples(kind)
    if row is not None:
        if kind == "graph" or boards is not None or not 0 <= row < len(positive):
            raise ValueError("--row needs a single valid Sudoku training index")
        positive = positive[row : row + 1]
        tag = f"row{row}-" + tag
    if boards is not None:
        if kind == "graph" or not 1 <= boards <= len(positive):
            raise ValueError("--boards must be between 1 and the Sudoku corpus size")
        positive = positive[:boards]
        tag = f"n{boards}-" + tag
    if shuffle:
        # Negative control: destroy spatial structure, preserve symbol counts.
        # For graphs shuffle within each component of the original training batch.
        permutation_rng = np.random.default_rng(20261229)
        if kind == "graph":
            positive = positive.copy()
            start = 0
            for _, n, _, _ in graph_specs():
                permutation_rng.shuffle(positive[0, start : start + n])
                start += n
        else:
            positive = permutation_rng.permuted(positive, axis=1)
        tag = "shuffle-" + tag
    model = PairBM(kind)
    inp = None if kind in ("blind", "graph") else features(kind, d)
    sampler = Sampler(g)
    bias = np.zeros((g.n, d))
    pos = moments(g, positive, d, int(g.edges[:, 2].max()) + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    x = rng.integers(d, size=(chains, g.n))
    path = OUT / f"{tag}{kind}-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    config = dict(
        kind=kind,
        seed=seed,
        steps=steps,
        chains=chains,
        sweeps=sweeps,
        lr=lr,
        nodes=g.n,
        edges=len(g.edges),
        positives=len(positive),
        shuffle=shuffle,
        row=row,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    history = []
    start = time.monotonic()
    for step in range(1, steps + 1):
        if kind == "relabel":
            inp = features(kind, d, code_rng)
        tables = model(d, inp)
        x, _, _ = sampler.run(
            bias,
            tables.detach().numpy(),
            x,
            np.ones(50 if step == 1 else sweeps),
            rng.integers(2**63),
        )
        # 两相按相同边类型统计。保留所有链尾和重复样本，丢弃求解时才用的历史最优值。
        # T=1 时，这个内积与正相平均能量减负相平均能量等价。它本身不是 NLL。
        neg = moments(g, x, d, len(tables))
        optimizer.zero_grad(set_to_none=True)
        proxy = ((pos - neg) * tables).sum()
        proxy.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == steps:
            with torch.no_grad():
                history.append(
                    dict(
                        step=step,
                        proxy=proxy.item(),
                        positive_energy=(pos * tables).sum().item(),
                        negative_energy=(neg * tables).sum().item(),
                        seconds=time.monotonic() - start,
                    )
                )
            (path / "history.json").write_text(json.dumps(history, indent=2))
    torch.save(dict(config=config, weights=model.state_dict()), path / "model.pt")
    print(kind, seed, config["parameters"], history[-1])


def load(kind, seed, tag=""):
    ckpt = torch.load(
        OUT / f"{tag}{kind}-{seed}/model.pt", map_location="cpu", weights_only=True
    )
    model = PairBM(kind)
    model.load_state_dict(ckpt["weights"])
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--chains", type=int)
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--tag", default="")
    parser.add_argument("--boards", type=int)
    parser.add_argument("--row", type=int)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()
    train(
        args.kind,
        args.seed,
        args.steps,
        args.chains if args.chains is not None else (8 if args.kind == "graph" else 64),
        args.sweeps,
        args.lr,
        args.tag,
        args.boards,
        args.row,
        args.shuffle,
    )
