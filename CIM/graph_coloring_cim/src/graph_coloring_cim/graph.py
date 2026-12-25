"""数据生成和独立判题。求解器只拿到 Graph(n, edges)，拿不到生成规则或参考答案。"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Graph:
    n: int
    edges: np.ndarray  # (source, destination, relation)。每个无序节点对最多一条边。

    def __post_init__(self):
        e = np.asarray(self.edges, dtype=np.int64).reshape(-1, 3)
        u, v, t = e.T
        if (
            self.n < 1
            or (e < 0).any()
            or (u >= self.n).any()
            or (v >= self.n).any()
            or (u == v).any()
            or len(set(zip(np.minimum(u, v), np.maximum(u, v)))) != len(e)
        ):
            raise ValueError("invalid endpoints, self edge or duplicate edge")
        object.__setattr__(self, "edges", e)


def rules(task):
    # 第 t 行的第 a 项是颜色 a 在目标端禁止的颜色。仅数据生成与评分模块可用。
    if task == "standard":
        return np.array([[0, 1, 2]])
    if task == "typed":
        return np.array([[0, 1, 2], [2, 0, 1], [0, 2, 1]])
    raise ValueError(task)


def violations(task, graph, colors):
    x = np.asarray(colors)
    if x.shape != (graph.n,) or np.any((x < 0) | (x > 2)):
        raise ValueError("expected a three-colour assignment")
    u, v, t = graph.edges.T
    return int((rules(task)[t, x[u]] == x[v]).sum())


def planted(task, n, degree, seed):
    """随机赋值后从兼容的边中无放回抽样。固定平均度，允许非连通图。"""
    rng = np.random.default_rng(seed)
    table = rules(task)
    m = n * degree // 2
    if not 1 <= m <= n * (n - 1) // 2:
        raise ValueError("impossible edge count")
    a, b = np.triu_indices(n, 1)
    for _ in range(1000):
        x = rng.integers(3, size=n)
        reverse = rng.integers(2, size=len(a)).astype(bool)
        u, v = np.where(reverse, b, a), np.where(reverse, a, b)
        t = rng.integers(len(table), size=len(u))
        ok = np.flatnonzero(table[t, x[u]] != x[v])
        if len(ok) >= m:
            selected = rng.choice(ok, size=m, replace=False)
            return Graph(n, np.column_stack((u, v, t))[selected]), x
    raise ValueError("unable to generate planted graph")


def merge(examples):
    # 不相交并图等价于同时对各图维护独立链，所有边与节点共享参数。
    total = 0
    edges = []
    labels = []
    for g, x in examples:
        edges.append(g.edges + np.array([total, total, 0]))
        labels.append(x)
        total += g.n
    return Graph(total, np.vstack(edges)), np.concatenate(labels)
