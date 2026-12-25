"""颜色 0、1、2 对应 00、01、10；11 保留为携带惩罚的物理状态。"""

import numpy as np

from cram4x4_cim.encoding import QUBO, qubo_to_ising
from cram9x9_cim.encoding import (
    compile_multi_reference_encoding,
    maximum_zero_preserving_scale,
    quantize_zero_preserving,
)


BITS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int8)
Z = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 1, 1]], dtype=float)
D = Z[[2, 1]] - Z[0]


def extend(graph, b, tables):
    """把 11 映到仿射坐标 (-1,1,1)，使全部状态的能量都是二次式。

    将图上的 11 全部改成 00。每条边只改一端时的最大增量
    由这一端承担；两端同时改动的增量各分一半。每个节点再加 1 个单位余量。
    """
    bias = np.broadcast_to(Z @ b, (graph.n, 4)).copy()
    ext = Z @ tables @ Z.T
    penalty = np.full(graph.n, 1.0 + max(0.0, bias[0, 0] - bias[0, 3]))
    u, v, t = graph.edges.T
    both = (ext[:, 0, 0] - ext[:, 3, 3]) / 2
    for idx, tab in ((u, ext), (v, ext.transpose(0, 2, 1))):
        one = (tab[:, 0, :3] - tab[:, 3, :3]).max(1)
        np.add.at(penalty, idx, np.maximum(0, np.maximum(one, both))[t])
    # 部分整数表会产生半整数的两端分摊值。向上取整保留严格界，便于 int8 编码。
    if np.array_equal(tables, np.rint(tables)) and np.array_equal(b, np.rint(b)):
        penalty = np.ceil(penalty)
    bias[:, 3] += penalty
    return bias, ext, penalty


def to_qubo(graph, b, tables, penalty):
    """直接按 z=e0+D.T@(x,y) 展开常数、线性及成对项。"""
    n = graph.n
    u, v, t = graph.edges.T
    offset = n * b[0] + tables[t, 0, 0].sum()
    linear = np.broadcast_to(D @ b, (n, 2)).copy()
    np.add.at(linear, u, tables[t, :, 0] @ D.T)
    np.add.at(linear, v, tables[t, 0, :] @ D.T)
    q = np.zeros((n, 2, n, 2))
    i = np.arange(n)
    q[i, 0, i, 1] = q[i, 1, i, 0] = penalty
    q[u, :, v, :] = D @ tables[t] @ D.T
    q[v, :, u, :] = q[u, :, v, :].transpose(0, 2, 1)
    return QUBO(linear.ravel(), q.reshape(2 * n, 2 * n), offset)


def compile_int8(qubo):
    """4 个同步参考自旋。整数表时，32 的倍数可精确表示每项。"""
    enc = compile_multi_reference_encoding(
        qubo_to_ising(qubo), reference_spins=4, synchronization_penalty=2.0
    )
    safe = maximum_zero_preserving_scale(enc.matrix)
    scale = 32 * int(safe / 32)
    if scale < 32:
        raise OverflowError("cannot guarantee exact integer recovery at scale 32")
    quant = quantize_zero_preserving(enc.matrix, scale=scale)
    if quant.maximum_absolute_error > 1e-12:
        raise ValueError("expected an integer-valued logical Hamiltonian")
    return enc, quant.integer.astype(np.int8), scale
