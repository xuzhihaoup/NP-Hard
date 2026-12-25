"""跨尺寸全可见 BM。坐标决定输入特征，棋盘状态只参与能量与矩估计。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor, nn

from .energy import BinaryEnergy


@dataclass(frozen=True)
class Geometry:
    pairs: np.ndarray
    directions: np.ndarray
    features: Tensor
    inverse: Tensor


@lru_cache(maxsize=24)
def geometry(n: int, feature: str = "primitive") -> Geometry:
    """严格上三角每条边对应一个方向。保留行列顺序，按整数方向去重。"""
    if n < 2 or feature not in ("primitive", "offset", "unbounded"):
        raise ValueError("invalid board size or feature type")
    left, right = np.triu_indices(n * n, k=1)
    delta = np.column_stack((abs(left // n - right // n), abs(left % n - right % n)))
    if feature != "offset":
        delta //= np.gcd(delta[:, 0], delta[:, 1])[:, None]
    directions, inverse = np.unique(delta, axis=0, return_inverse=True)
    inputs = torch.tensor(directions, dtype=torch.float64)
    if feature != "unbounded":
        inputs = inputs / (1 + inputs)
    return Geometry(
        np.column_stack((left, right)),
        directions,
        inputs,
        torch.from_numpy(inverse.reshape(-1)).long(),
    )


class DenseEnergy(BinaryEnergy):
    """用对称矩阵评估一批棋盘，避免创建 (样本数, 边数) 的中间张量。"""

    def evaluate(self, states: np.ndarray) -> np.ndarray | float:
        values = np.asarray(states)
        rows = np.atleast_2d(values)
        if rows.ndim != 2 or rows.shape[1] != self.n_bits or values.ndim not in (1, 2):
            raise ValueError("unexpected state shape")
        if np.any((rows != 0) & (rows != 1)):
            raise ValueError("expected binary states")
        x = rows.astype(np.float64, copy=False)
        matrix = self.to_qubo().quadratic
        result = self.offset + x @ self.unary + 0.5 * ((x @ matrix) * x).sum(1)
        return float(result[0]) if values.ndim == 1 else result


def binary_gate(logits: Tensor) -> Tensor:
    """前向严格二值，反向使用 sigmoid 的导数，包括 logit=0 的位置。"""
    prob = torch.sigmoid(logits)
    hard = (logits > 0).to(prob.dtype)
    return hard + (prob - prob.detach())


class SharedBM(nn.Module):
    """共享方向网络。连续版学习偏置，门控版学习边强度和放置奖励比例。"""

    def __init__(self, feature: str = "primitive", *, gated: bool = False):
        super().__init__()
        self.feature = feature
        self.gated = gated
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        ).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if gated:
            self.raw_strength = nn.Parameter(torch.zeros((), dtype=torch.float64))
            self.raw_ratio = nn.Parameter(torch.zeros((), dtype=torch.float64))
        else:
            self.bias = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def gate_parameters(self) -> tuple[Tensor, Tensor]:
        return nn.functional.softplus(self.raw_strength), self.raw_ratio.sigmoid()

    def forward(self, n: int) -> tuple[Tensor, Tensor]:
        grid = geometry(n, self.feature)
        by_direction = self.net(grid.features).squeeze(-1)
        if self.gated:
            strength, ratio = self.gate_parameters()
            by_direction = strength * binary_gate(by_direction)
            bias = -strength * ratio
        else:
            bias = self.bias
        return by_direction[grid.inverse], bias.expand(n * n)

    @torch.no_grad()
    def energy(self, n: int) -> DenseEnergy:
        k, b = self(n)
        return DenseEnergy(b.numpy(), k.numpy(), geometry(n, self.feature).pairs)


def moments(states: np.ndarray, pairs: np.ndarray) -> tuple[Tensor, Tensor]:
    """等权样本的一、二阶矩。对角线是 E[x_i²] = E[x_i]。"""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("expected a nonempty batch")
    joint = x.T @ x / len(x)
    return torch.from_numpy(joint[tuple(pairs.T)]), torch.from_numpy(joint.diagonal().copy())


def bm_surrogate(
    k: Tensor, b: Tensor, pair_diff: Tensor, unary_diff: Tensor, l1: float = 0.0, temperature: float = 1.0
) -> Tensor:
    """默认只沿 K、B 反传两相矩差。非零 L1 仅用于复现旧的正则化对照。"""
    bm = (k @ pair_diff.detach() + b @ unary_diff.detach()) / (len(b) * temperature)
    if l1 == 0:
        return bm
    return bm + l1 * k.abs().mean()
