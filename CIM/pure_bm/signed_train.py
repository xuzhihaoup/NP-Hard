"""Independent full-visible BM fits. Shared signed unary head, discrete pair costs.
No validation rule is imported by the energy generator. Local CPU only.
"""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn

from train import (
    CIM,
    OUT,
    TensorHead,
    examples,
    features,
    moments,
    smoothstep,
    Graph,
    Sampler,
)

for package in ("nqueens_cim", "cram4x4_cim", "cram9x9_cim"):
    sys.path.insert(0, str(CIM / package / "src"))
from nqueens_cim.multisize import geometry
from nqueens_cim.problem import enumerate_solutions

BASE = OUT / "signed-v1"
TASKS = ("queens", "graph", "sudoku", "queens_full")
MODES = ("soft", "direct", "warm", "calibrated")


def cut(values):
    """Use only the training-size responses. No oracle labels or validation data."""
    a = np.unique(np.asarray(values))
    if len(a) == 1:
        return 0.5
    j = np.diff(a).argmax()
    return float((a[j] + a[j + 1]) / 2)


def ste(soft, hard):
    """Exact discrete forward, gradient of the continuous head."""
    return hard.detach() + (soft - soft.detach())


def head():
    net = nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def design(task, n):
    if task == "graph":
        return torch.eye(3, dtype=torch.float64)
    if task == "sudoku":
        return features("smooth", n)
    return geometry(n).features


class SignedBM(nn.Module):
    """All tasks use E = Delta * (sum of signed codes + m * sum of gates)."""

    def __init__(self, task, m=4):
        super().__init__()
        if task not in TASKS or m < 1:
            raise ValueError("invalid task or coupling unit")
        self.task = task
        self.m = m
        self.cuts = None
        self.unary_net = head()
        self.log_unit = nn.Parameter(torch.zeros(()))
        if task == "graph":
            self.edge = nn.Linear(3, 9, bias=False)
            nn.init.zeros_(self.edge.weight)
        elif task == "sudoku":
            self.space = TensorHead()
            self.value = head()
        else:
            self.edge = nn.Sequential(
                nn.Linear(2, 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, 3 if task == "queens_full" else 1),
            )
            nn.init.zeros_(self.edge[-1].weight)
            nn.init.zeros_(self.edge[-1].bias)
        self.double()

    def unit(self):
        return nn.functional.softplus(self.log_unit)

    def bias_codes(self, d, hard):
        # 候选编号线性缩放。所有节点共享同一网络，无任务专用的正负号或固定偏置。
        ids = torch.linspace(-1.0, 1.0, d, dtype=torch.float64).unsqueeze(1)
        z = self.unary_net(ids).flatten()
        u = 2 * torch.tanh(z - z.mean())
        return ste(u, u.round()) if hard else u

    def factors(self, inp):
        coords, order, digits, diffs = inp
        p = smoothstep(self.space(coords).flatten() - 2)[order]
        v = smoothstep(self.value(digits).flatten())[diffs]
        return p, v

    @torch.no_grad()
    def calibrate(self):
        if self.task == "sudoku":
            self.cuts = [cut(x.numpy()) for x in self.factors(design(self.task, 9))]
        elif self.task == "graph":
            self.cuts = [
                cut(t) for t in self.gates(design(self.task, 3), False).numpy()
            ]
        else:
            g = self.gates(design(self.task, 9), False).numpy()
            self.cuts = cut(g[:, 1, 1] if self.task == "queens" else g)

    def gates(self, inp, hard):
        if self.task == "sudoku":
            p, v = self.factors(inp)
            soft = p[:, None, None] * v
            # 对联合输出使用直通梯度，避免两个硬门同时关闭时相互阻断梯度。
            cp, cv = self.cuts or [0.5, 0.5]
            discrete = ((p[:, None, None] > cp) & (v > cv)).to(soft)
        else:
            z = self.edge(inp)
            soft = z.sigmoid()
            discrete = (z > 0).to(soft)
            if self.task == "queens":
                # Binary BM interaction K*x_i*x_j, like G17. Unary is learned separately.
                soft = nn.functional.pad(soft, (3, 0))
                discrete = nn.functional.pad(discrete, (3, 0))
            if self.task == "queens_full":
                # Exchange the endpoints but learn all 00, 01/10, 11 terms.
                soft = soft[:, [0, 1, 1, 2]]
                discrete = discrete[:, [0, 1, 1, 2]]
            d = 3 if self.task == "graph" else 2
            soft, discrete = soft.reshape(-1, d, d), discrete.reshape(-1, d, d)
            if self.cuts is not None:
                threshold = soft.new_tensor(self.cuts)
                if self.task == "graph":
                    threshold = threshold[:, None, None]
                discrete = (soft > threshold).to(soft)
        return ste(soft, discrete) if hard else soft

    def forward(self, d, inp, hard):
        unit = self.unit()
        return unit * self.bias_codes(d, hard), self.m * unit * self.gates(inp, hard)


def unary_moments(x, d):
    return torch.from_numpy(np.bincount(x.ravel(), minlength=d) / len(x))


def data(task):
    if task.startswith("queens"):
        for n in (6, 7, 8, 9):
            geo = geometry(n)
            g = Graph(n * n, np.column_stack((geo.pairs, geo.inverse.numpy())))
            yield n, g, enumerate_solutions(n).astype(np.int64), 2
    else:
        g, x, d = examples("graph" if task == "graph" else "smooth")
        yield d, g, x, d


class Batch:
    def __init__(self, task, n, g, positive, d, chains, seed):
        self.n = n
        self.d = d
        self.graph = g
        self.rng = np.random.default_rng([seed, n])
        self.x = self.rng.integers(d, size=(chains, g.n))
        self.sampler = Sampler(g)
        self.inp = design(task, n)
        self.nt = int(g.edges[:, 2].max()) + 1
        self.pos_b = unary_moments(positive, d)
        self.pos_k = moments(g, positive, d, self.nt)

    def step(self, model, hard, sweeps):
        b, k = model(self.d, self.inp, hard)
        # 固定参数，在原生状态空间做 T=1 的持久 Gibbs 负相。
        self.x, _, _ = self.sampler.run(
            np.broadcast_to(b.detach().numpy(), (self.graph.n, self.d)),
            k.detach().numpy(),
            self.x,
            np.ones(sweeps),
            self.rng.integers(2**63),
        )
        neg_b = unary_moments(self.x, self.d)
        neg_k = moments(self.graph, self.x, self.d, self.nt)
        # 对每个规模按变量数归一化。所有链尾等权，保留重复，不按合法性筛选。
        proxy = (
            (self.pos_b - neg_b) @ b + ((self.pos_k - neg_k) * k).sum()
        ) / self.graph.n
        return proxy, dict(
            size=self.n,
            positive_count=self.pos_b.tolist(),
            negative_count=neg_b.tolist(),
            active=int((k.detach() > 0).sum()),
            proxy=proxy.item(),
        )


def run(
    task,
    seed,
    mode,
    steps=1000,
    warmup=200,
    lr=0.03,
    chains=None,
    sweeps=5,
    m=4,
    tag="",
):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if chains is None:
        chains = 8 if task == "graph" else 64
    if (
        min(chains, steps, sweeps, m) < 1
        or lr <= 0
        or (mode in ("warm", "calibrated") and not 0 < warmup < steps)
    ):
        raise ValueError("invalid training configuration")
    cfg = dict(
        task=task,
        seed=seed,
        mode=mode,
        steps=steps,
        warmup=warmup,
        lr=lr,
        chains=chains,
        sweeps=sweeps,
        m=m,
    )
    root = BASE / f"{tag}{task}-{mode}-{seed}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "model.pt").exists():
        old = torch.load(root / "model.pt", weights_only=True, map_location="cpu")
        if cfg != old["config"]:
            raise ValueError("use --tag for a different configuration")
        print(root, "already trained")
        return
    net = SignedBM(task, m)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=0)
    batches = [Batch(task, *row, chains, seed) for row in data(task)]
    start = monotonic()
    history = []
    for step in range(1, steps + 1):
        if mode == "calibrated" and step == warmup + 1:
            net.calibrate()
            for group in opt.param_groups:
                group["lr"] = lr * 0.1
            torch.save(
                dict(config=cfg, model=net.state_dict(), cuts=net.cuts, step=warmup),
                root / "before_ste.pt",
            )
        hard = mode == "direct" or (mode in ("warm", "calibrated") and step > warmup)
        opt.zero_grad(set_to_none=True)
        rows = [batch.step(net, hard, 50 if step == 1 else sweeps) for batch in batches]
        proxy = torch.stack([r[0] for r in rows]).mean()
        if not torch.isfinite(proxy):
            raise ArithmeticError("non-finite BM update")
        proxy.backward()
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps or step == warmup + 1:
            with torch.no_grad():
                history.append(
                    dict(
                        step=step,
                        hard=hard,
                        proxy_before=proxy.item(),
                        unit=net.unit().item(),
                        bias_real=net.bias_codes(batches[0].d, False).tolist(),
                        bias_codes=net.bias_codes(batches[0].d, True).tolist(),
                        seconds=monotonic() - start,
                        phases=[r[1] for r in rows],
                    )
                )
            (root / "history.json").write_text(json.dumps(history, indent=1))
    torch.save(
        dict(config=cfg, model=net.state_dict(), cuts=net.cuts), root / "model.pt"
    )
    print(
        root.name,
        history[-1]["bias_codes"],
        history[-1]["unit"],
        round(history[-1]["seconds"], 2),
    )


def load_model(root):
    saved = torch.load(Path(root) / "model.pt", weights_only=True, map_location="cpu")
    cfg = saved["config"]
    net = SignedBM(cfg["task"], cfg["m"])
    net.load_state_dict(saved["model"])
    net.cuts = saved.get("cuts")
    if cfg["mode"] == "calibrated" and net.cuts is None:
        raise ValueError("missing frozen gate thresholds")
    return net.eval(), cfg


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=TASKS)
    cli.add_argument("mode", choices=MODES)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--warmup", type=int, default=200)
    cli.add_argument("--chains", type=int)
    cli.add_argument("--lr", type=float, default=0.03)
    cli.add_argument("--sweeps", type=int, default=5)
    cli.add_argument("--m", type=int, default=4)
    cli.add_argument("--tag", default="")
    run(**vars(cli.parse_args()))
