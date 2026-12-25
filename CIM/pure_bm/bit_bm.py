"""Full binary BM. The same polynomial defines the negative phase and inference."""

import argparse
import ctypes
from dataclasses import dataclass
from functools import lru_cache
from math import isqrt
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn

from train import OUT, examples
from signed_train import ste

ROOT = OUT / "bit-bm-v1"


@lru_cache(maxsize=1)
def kernel():
    with tempfile.TemporaryDirectory(prefix="bit-bm-") as tmp:
        lib = Path(tmp) / "bits.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).sweep_bits
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    b = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS,WRITEABLE")
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_uint64, i, d, d, d, b, b]
    fn.restype = None
    return fn


@dataclass
class Polynomial:
    b: np.ndarray
    pairs: np.ndarray
    costs: np.ndarray
    constant: float = 0.0

    def __post_init__(self):
        self.b = np.ascontiguousarray(self.b, float)
        self.pairs = np.ascontiguousarray(self.pairs, np.int32)
        self.costs = np.ascontiguousarray(self.costs, float)
        if (
            self.b.ndim != 1
            or self.costs.ndim != 1
            or self.pairs.shape != (len(self.costs), 2)
            or np.any((self.pairs < 0) | (self.pairs >= len(self.b)))
            or np.any(self.pairs[:, 0] == self.pairs[:, 1])
            or not np.isfinite(self.costs).all()
            or not np.isfinite(self.b).all()
            or not np.isfinite(self.constant)
        ):
            raise ValueError("invalid bit energy")

    def score(self, y):
        y = np.atleast_2d(y)
        if y.shape[1] != len(self.b) or not np.isin(y, [0, 1]).all():
            raise ValueError("expected binary states")
        i, j = self.pairs.T
        return self.constant + y @ self.b + (y[:, i] * y[:, j]) @ self.costs

    def sample(self, states, temperatures, seed):
        t = np.ascontiguousarray(temperatures, float)
        if (
            states.ndim != 2
            or states.shape[1] != len(self.b)
            or not len(states)
            or not np.isin(states, [0, 1]).all()
            or not len(self.b)
            or t.ndim != 1
            or not len(t)
            or np.any(t <= 0)
            or not np.isfinite(t).all()
        ):
            raise ValueError("bad binary chain or temperature")
        x = np.array(states, order="C", dtype=np.uint8, copy=True)
        best = np.empty_like(x)
        kernel()(
            len(self.b),
            len(self.pairs),
            len(x),
            len(t),
            int(seed),
            self.pairs,
            self.costs,
            self.b,
            t,
            x,
            best,
        )
        return x, best

    def condition(self, evidence):
        # 只代入题面。未给定的格子里所有 bit 都保留，不剪候选。
        evidence = np.asarray(evidence)
        if evidence.shape != self.b.shape or not np.isin(evidence, [-1, 0, 1]).all():
            raise ValueError("expected one fixed or free flag per bit")
        free = np.flatnonzero(evidence < 0)
        fixed = evidence >= 0
        local = np.full(len(evidence), -1)
        local[free] = np.arange(len(free))
        i, j = self.pairs.T
        b = self.b[free].copy()
        for a, d in ((i, j), (j, i)):
            mask = ~fixed[a] & fixed[d]
            np.add.at(b, local[a[mask]], self.costs[mask] * evidence[d[mask]])
        known = fixed[i] & fixed[j]
        const = (
            self.constant
            + self.b[fixed] @ evidence[fixed]
            + self.costs[known] @ (evidence[i[known]] * evidence[j[known]])
        )
        left = ~fixed[i] & ~fixed[j]
        return Polynomial(b, local[self.pairs[left]], self.costs[left], const), free


@dataclass
class Layout:
    width: int
    pairs: np.ndarray
    ids: np.ndarray
    groups: int

    def statistics(self, states):
        # E 的两组充分统计量。所有状态都参与，包括空选和多选。
        x = states.astype(float, copy=False)
        i, j = self.pairs.T
        if self.width <= 1000:
            count = (x.T @ x)[i, j]
        else:
            count = (x[:, i] * x[:, j]).sum(0)
        return torch.tensor(x.sum() / len(x), dtype=torch.float64), torch.from_numpy(
            np.bincount(self.ids, weights=count, minlength=self.groups) / len(x)
        )


def sudoku_layout(d):
    # The same representation for all pairs, including two bits of the same cell.
    # Each position and digit difference was observed on size 9. Larger differences
    # use the last training bin. No equality test or Sudoku adjacency is supplied.
    b = isqrt(d)
    if b * b != d or d < 4:
        raise ValueError("need a square alphabet")
    width = d**3
    i, j = np.triu_indices(width, 1)
    cell, symbol = np.divmod(np.arange(width), d)
    r, c = np.divmod(cell, d)
    code = np.column_stack((r // b, c // b, r % b, c % b, symbol))
    dims = (3, 3, 3, 3, 9)
    diffs = np.minimum(np.abs(code[i] - code[j]), np.array(dims) - 1)
    ids = np.ravel_multi_index(diffs.T, dims) - 1
    return Layout(width, np.column_stack((i, j)).astype(np.int32), ids, 728)


def graph_layout(g):
    # Same three indicator bits per node at training and inference. Type 3 is
    # the shared trainable table for within-node pairs, without assigned costs.
    a, b = np.indices((3, 3)).reshape(2, -1)
    u, v, t = g.edges.T
    cross = np.column_stack(
        ((u[:, None] * 3 + a).ravel(), (v[:, None] * 3 + b).ravel())
    )
    label = (t[:, None] * 9 + 3 * a + b).ravel()
    same = (
        np.tile(np.stack(np.triu_indices(3, 1), axis=1), (g.n, 1))
        + np.repeat(3 * np.arange(g.n), 3)[:, None]
    )
    return Layout(
        g.n * 3,
        np.vstack((cross, same)).astype(np.int32),
        np.r_[label, np.tile(np.arange(27, 30), g.n)],
        30,
    )


COUPLINGS = ("binary", "multilevel", "continuous")


class BitBM(nn.Module):
    def __init__(self, groups, coupling="binary", bias_limit=2):
        super().__init__()
        if coupling not in COUPLINGS or bias_limit not in (2, 4):
            raise ValueError("unsupported energy head")
        self.coupling = coupling
        self.bias_limit = bias_limit
        # A shared intercept is identifiable on the full cube. Do not center it.
        self.unary = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.logits = nn.Parameter(torch.zeros(groups, dtype=torch.float64))
        self.log_unit = nn.Parameter(torch.tensor(-0.8, dtype=torch.float64))

    def forward(self):
        unit = nn.functional.softplus(self.log_unit)
        z = self.bias_limit * self.unary.tanh()
        if self.coupling == "binary":
            gate = ste(self.logits.sigmoid(), (self.logits > 0).double())
            pair = 8 * unit * gate
        else:
            # 每个关系独立选择 0..8。只在前向截断和取整，反向使用
            # 连续函数的梯度，零初始化及暂时关闭的边仍有机会开启。
            raw = 8 * self.logits.tanh()
            if self.coupling == "continuous":
                # 对照组只取消偏置和耦合的取整。保留同一非负投影及其直通梯度。
                return unit * z, unit * ste(raw, raw.clamp_min(0))
            pair = unit * ste(raw, raw.round().clamp_min(0))
        return unit * ste(z, z.round()), pair

    @torch.no_grad()
    def build(self, layout):
        bias, tables = self()
        weights = tables.numpy()[layout.ids]
        active = weights != 0
        return Polynomial(
            np.full(layout.width, bias.item()), layout.pairs[active], weights[active]
        )


def occupancy(labels, d):
    x = np.atleast_2d(labels)
    return np.eye(d, dtype=np.uint8)[x].reshape(len(x), -1)


def run(task, seed, steps, lr, chains, sweeps, tag, coupling="binary", bias_limit=2):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    graph, labels, d = examples("graph" if task == "graph" else "smooth")
    layout = sudoku_layout(d) if task == "sudoku" else graph_layout(graph)
    positive = occupancy(labels, d)
    pos_b, pos_k = layout.statistics(positive)
    model = BitBM(layout.groups, coupling, bias_limit)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    x = rng.integers(2, size=(chains, layout.width), dtype=np.uint8)
    variant = coupling != "binary" or bias_limit != 2
    if variant and not tag:
        raise ValueError("use a separate --tag for a non-default energy head")
    root = ROOT / f"{tag}{task}-{seed}"
    root.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        task=task, seed=seed, steps=steps, lr=lr, chains=chains, sweeps=sweeps, tag=tag
    )
    if variant:
        cfg.update(coupling=coupling, bias_limit=bias_limit)
    if (root / "model.pt").exists():
        old = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        if old["config"] != cfg:
            raise ValueError("checkpoint configuration differs, use a new --tag")
        print(root, "already trained")
        return
    history = []
    for step in range(1, steps + 1):
        f = model.build(layout)
        x, _ = f.sample(x, np.ones(50 if step == 1 else sweeps), rng.integers(2**63))
        neg_b, neg_k = layout.statistics(x)
        b, k = model()
        opt.zero_grad(set_to_none=True)
        proxy = (b * (pos_b - neg_b) + k @ (pos_k - neg_k)) / layout.width
        proxy.backward()
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps:
            with torch.no_grad():
                count = x.reshape(chains, -1, d).sum(2)
                history.append(
                    dict(
                        step=step,
                        bias=float(b),
                        active_pairs=len(f.pairs),
                        mean_ones=neg_b.item(),
                        empty=float((count == 0).mean()),
                        multi=float((count > 1).mean()),
                        proxy=proxy.item(),
                    )
                )
                if variant:
                    # 两相均值使用采样时的更新前参数。带 after 的档位对应更新后。
                    unit = float(nn.functional.softplus(model.log_unit))
                    next_b, next_k = model()
                    history[-1].update(
                        positive_energy=float(b * pos_b + k @ pos_k),
                        negative_energy=float(b * neg_b + k @ neg_k),
                        unit_after=unit,
                    )
                    if coupling == "continuous":
                        history[-1].update(
                            bias_units_after=float(next_b) / unit,
                            group_weights_after=(next_k / unit).tolist(),
                        )
                    else:
                        history[-1].update(
                            bias_code_after=round(float(next_b) / unit),
                            group_histogram_after=torch.bincount(
                                (next_k / unit).round().long(), minlength=9
                            ).tolist(),
                        )
            (root / "history.json").write_text(json.dumps(history, indent=1))
    torch.save(dict(config=cfg, weights=model.state_dict()), root / "model.pt")
    f = model.build(layout)
    print(root.name, f.b[0], len(f.pairs), history[-1])


def load(root):
    ckpt = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = BitBM(
        len(ckpt["weights"]["logits"]),
        cfg.get("coupling", "binary"),
        cfg.get("bias_limit", 2),
    )
    model.load_state_dict(ckpt["weights"])
    return model.eval()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=("sudoku", "graph"))
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--lr", type=float, default=0.03)
    cli.add_argument("--sweeps", type=int, default=5)
    cli.add_argument("--chains", type=int)
    cli.add_argument("--tag", default="")
    cli.add_argument("--coupling", choices=COUPLINGS, default="binary")
    cli.add_argument("--bias-limit", type=int, choices=(2, 4), default=2)
    args = cli.parse_args()
    if args.chains is None:
        args.chains = 64 if args.task == "sudoku" else 8
    if min(args.steps, args.lr, args.sweeps, args.chains) <= 0:
        cli.error("positive parameters required")
    if not args.tag and (args.coupling != "binary" or args.bias_limit != 2):
        cli.error("use a separate --tag for a non-default energy head")
    run(**vars(args))
