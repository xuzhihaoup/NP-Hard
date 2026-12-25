"""Binary row codes and S5-generated restricted Boltzmann machines."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .problem import enumerate_solutions


ENCODINGS = ("binary", "gray")
VARIANTS = ("plain", "fourier-centered")


def _column_bits(cols, n, encoding):
    """零基列号先转成码字，再从低位到高位拆开。线索和正样本共享此实现。"""
    if encoding not in ENCODINGS:
        raise ValueError("unknown column encoding")
    if encoding == "gray":
        cols = cols ^ (cols >> 1)
    return (np.asarray(cols)[..., None] >> np.arange((n - 1).bit_length())) & 1


def encode(boards: np.ndarray, n: int, encoding: str = "binary") -> np.ndarray:
    """每行一个列索引，低位在前。先检查每行的 one-hot 性质。"""
    x = np.asarray(boards)
    if x.ndim != 2 or x.shape[1] != n * n or not np.isin(x, (0, 1)).all():
        raise ValueError("expected binary boards of shape (batch, n*n)")
    rows = x.reshape(-1, n, n)
    if not np.all(rows.sum(2) == 1):
        raise ValueError("expected exactly one queen per row")
    codes = _column_bits(rows.argmax(2), n, encoding)
    return codes.reshape(len(x), -1).astype(np.float64)


def decode(bits: np.ndarray, n: int, encoding: str = "binary") -> np.ndarray:
    """保留越界列号，交给评估程序统计失败。"""
    m = (n - 1).bit_length()
    x = np.asarray(bits)
    if x.shape[-1] != n * m:
        raise ValueError("wrong visible width")
    if encoding not in ENCODINGS:
        raise ValueError("unknown column encoding")
    cols = x.astype(np.int64).reshape(*x.shape[:-1], n, m) @ (1 << np.arange(m))
    if encoding == "gray":
        # 从最高位开始的前缀异或，依次合并 1、2、4 ... 位。
        shift = 1
        while shift < m:
            cols ^= cols >> shift
            shift *= 2
    return cols


def positives(n: int, encoding: str = "binary") -> Tensor:
    return torch.from_numpy(encode(enumerate_solutions(n), n, encoding))


def clue_bits(n: int, clues: list[int], encoding: str = "binary") -> tuple[np.ndarray, np.ndarray]:
    """线索的全部 m 个 bit 都固定，包括编码为 0 的位。"""
    m = (n - 1).bit_length()
    mask = np.zeros((n, m), dtype=bool)
    values = np.zeros((n, m), dtype=np.float64)
    for cell in clues:
        if not 0 <= cell < n * n:
            raise ValueError("clue outside board")
        row, col = divmod(cell, n)
        if mask[row].any():
            raise ValueError("multiple clues in the same row")
        mask[row] = True
        values[row] = _column_bits(col, n, encoding)
    return mask.ravel(), values.ravel()


@lru_cache(maxsize=16)
def s5_features(n: int, channels: int):
    """每个唯一的 (d,k,l) 只求值一次，按 r-s 索引恢复交叉耦合。"""
    m = (n - 1).bit_length()
    k = torch.arange(m, dtype=torch.float64)
    channel = torch.arange(channels, dtype=torch.float64)
    delta = torch.arange(1 - n, n, dtype=torch.float64)
    d, bit, unit = torch.meshgrid(delta, k, channel, indexing="ij")
    pair = torch.stack(
        (d / (1 + d.abs()), bit / (1 + bit), unit / (1 + unit), 2**bit / n, d / (2**bit + d.abs())),
        dim=-1,
    )
    visible = torch.stack((k / (1 + k), 2**k / n), dim=-1)
    hidden = (channel / (1 + channel))[:, None]
    rows = torch.arange(n)
    indices = rows[:, None] - rows[None, :] + n - 1
    return pair, visible, hidden, indices


class S5RBM(nn.Module):
    """生成 W、B、C。隐藏自旋的状态由 Gibbs 采样。"""

    def __init__(self, channels: int = 4, variant: str = "plain", encoding: str = "binary"):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        if variant not in VARIANTS or encoding not in ENCODINGS:
            raise ValueError("unknown RBM variant or column encoding")
        self.channels = channels
        self.variant = variant
        self.encoding = encoding
        self.w_net = nn.Sequential(
            nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.b_net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        self.c_net = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
        self.double()
        for net in (self.w_net, self.b_net, self.c_net):
            nn.init.normal_(net[-1].weight, std=0.01)
            nn.init.zeros_(net[-1].bias)
        if variant == "fourier-centered":
            # 四个频段各 8 个随机投影。随模型保存，所有尺寸共用，优化器不更新。
            scales = torch.tensor([1.0, 4.0, 12.0, 32.0]).repeat_interleave(8)
            self.register_buffer("proj", torch.randn(32, 5, dtype=torch.double) * scales[:, None])
            self.w_net[0] = nn.Linear(64, 32).double()

    def forward(self, n: int) -> tuple[Tensor, Tensor, Tensor]:
        pair, visible, hidden, indices = s5_features(n, self.channels)
        if self.variant == "fourier-centered":
            phase = pair @ self.proj.T
            pair = torch.cat((phase.cos(), phase.sin()), dim=-1)
        # [d,k,l] -> [r,s,k,l] -> [r,k,s,l] -> [V,H]
        blocks = self.w_net(pair).squeeze(-1)[indices]
        w = blocks.permute(0, 2, 1, 3).reshape(n * len(visible), n * self.channels)
        b = self.b_net(visible).flatten().repeat(n)
        c = self.c_net(hidden).flatten().repeat(n)
        if self.variant == "fourier-centered":
            # 展开 (v-0.5)ᵀW(h-0.5)，省略同尺寸下与状态无关的常数。
            # 两个修正项参与反传，训练、采样和精确枚举都用同一组等效偏置。
            b = b - 0.5 * w.sum(1)
            c = c - 0.5 * w.sum(0)
        return w, b, c


def free_energy(v, w, b, c, temperature=1.0):
    return v @ b - temperature * F.softplus(-(v @ w + c) / temperature, threshold=64).sum(-1)


def joint_minimum(v, w, b, c):
    return v @ b + (v @ w + c).clamp_max(0).sum(-1)


def conditional_moments(v, w, c):
    """T=1，给定 v 后用隐藏条件均值精确计算交叉矩。"""
    prob = torch.sigmoid(-(v @ w + c))
    return v.T @ prob / len(v), v.mean(0), prob.mean(0)


def surrogate(params, positive, negative, l1):
    w, b, c = params
    with torch.no_grad():
        pos = conditional_moments(positive, w, c)
        neg = conditional_moments(negative, w, c)
        dw, db, dc = (x - y for x, y in zip(pos, neg, strict=True))
    proxy = ((w * dw).sum() + b @ db + c @ dc) / len(b) + l1 * w.abs().mean()
    return proxy, (dw, db, dc)


def sample_bits(cost: np.ndarray, rng: np.random.Generator, temperature=1.0):
    """P(bit=1)=sigmoid(-cost/T)，按行向量批量操作。"""
    return (
        rng.random(cost.shape) < 1 / (1 + np.exp(np.clip(cost / temperature, -700, 700)))
    ).astype(np.float64)


def float_params(params):
    return tuple(t.detach().numpy() for t in params)
