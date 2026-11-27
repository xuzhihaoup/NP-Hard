"""数独的稠密两两 CRAM 能量模型，对应论文公式 (1)。"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import N_CELLS, N_VALUES


class SudokuCRAM(nn.Module):
    """把 81 个格子视为不透明变量，并为每对格子学习一张 9×9 能量表。

    模型本身没有写入“行、列、宫”等数独几何先验；这些关系完全由训练数据
    反映到 ``W`` 和 ``B`` 中。
    """

    def __init__(self) -> None:
        super().__init__()

        # 只枚举 i < j 的无序格子对，避免同时保存 (i, j) 和 (j, i)。
        # pairs 的形状为 (2, E)，其中 E = C(81, 2) = 3240。
        # 它只描述参数与格子编号的对应关系，因此注册为 buffer 而非可训练参数。
        self.register_buffer("pairs", torch.triu_indices(N_CELLS, N_CELLS, 1))

        # W[e, a, c]：第 e 对格子的左端取候选 a、右端取候选 c 时的两两能量。
        # B[i, a]：第 i 个格子取候选 a 时的一元能量。a、c 均使用内部编码 0..8。
        self.W = nn.Parameter(torch.zeros(self.pairs.shape[1], N_VALUES, N_VALUES))
        self.B = nn.Parameter(torch.zeros(N_CELLS, N_VALUES))

    @property
    def parameter_count(self) -> int:
        """返回 W 和 B 中可训练标量的总数。"""
        return sum(parameter.numel() for parameter in self.parameters())

    def one_hot(self, labels: Tensor) -> Tensor:
        """把形状为 (batch, 81) 的离散棋盘转换为 (batch, 81, 9)。"""
        if labels.ndim != 2 or labels.shape[1] != N_CELLS:
            raise ValueError("labels must have shape (batch, 81)")
        if bool(((labels < 0) | (labels >= N_VALUES)).any()):
            raise ValueError("labels must contain digits 0..8")
        return F.one_hot(labels.long(), N_VALUES).to(self.W.dtype)

    def fields(self, probabilities: Tensor) -> Tensor:
        """计算每个格子、每个候选值的局部代价场 ``Wp + B``。

        ``probabilities`` 可以是离散棋盘的 one-hot 表示，也可以是每格九个候选
        的软概率。返回值 ``result[b, i, a]`` 表示在批次 b 中，固定其他格子的
        当前状态后，令格子 i 取候选 a 所产生的局部代价。
        """
        if probabilities.ndim != 3 or probabilities.shape[1:] != (N_CELLS, N_VALUES):
            raise ValueError("probabilities must have shape (batch, 81, 9)")
        left_cell, right_cell = self.pairs

        # 下标含义：b=批次，e=格子对，a=左端候选，c=右端候选。
        # 对 W[e, a, c] 与右端概率 p[b, e, c] 收缩，得到左端各候选的代价。
        left = torch.einsum("eac,bec->bea", self.W, probabilities[:, right_cell])

        # 反向使用同一张能量表：与左端概率 p[b, e, a] 收缩，得到右端代价。
        # 这等价于从右端观察 W 的转置，因此无须额外保存反向参数。
        right = torch.einsum("eac,bea->bec", self.W, probabilities[:, left_cell])

        # 每个格子会参与许多格子对；index_add_ 将所有相邻边的贡献累加到该格子。
        result = probabilities.new_zeros(probabilities.shape)
        result.index_add_(1, left_cell, left)
        result.index_add_(1, right_cell, right)

        # 最后加上每个格子自身的一元偏置，得到完整局部代价 ell_i(a)。
        return result + self.B

    def energy(self, probabilities: Tensor) -> Tensor:
        """计算一批状态的总能量，不包含论文连续表达中的负熵项。

        实现的是 ``sum_e p_i^T W_e p_j + sum_i p_i^T B_i``，返回形状为
        ``(batch,)`` 的张量。
        """
        if probabilities.ndim != 3 or probabilities.shape[1:] != (N_CELLS, N_VALUES):
            raise ValueError("probabilities must have shape (batch, 81, 9)")
        left_cell, right_cell = self.pairs

        # 同时对每条边两端的候选维求和，得到每个批次的全部两两能量。
        pair = torch.einsum(
            "bea,eac,bec->b",
            probabilities[:, left_cell],
            self.W,
            probabilities[:, right_cell],
        )
        return pair + (probabilities * self.B).sum((1, 2))

    def board_energy(self, labels: Tensor) -> Tensor:
        """计算具体离散棋盘的能量；内部先把数字转换为 one-hot。"""
        return self.energy(self.one_hot(labels))

    def conditional_logits(self, labels: Tensor) -> Tensor:
        """返回每个格子的精确单格条件 logits，即局部代价的相反数。

        能量越低，条件概率应越高，因此 ``q_i(a) ∝ exp(-ell_i(a))``。
        """
        return -self.fields(self.one_hot(labels))

