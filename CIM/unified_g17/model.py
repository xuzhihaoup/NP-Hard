"""Single binary pair gate over all unordered pairs of candidates."""

import numpy as np
import torch
from torch import nn


FEATURES = ("direction", "endpoints", "full", "evidence")


def relation_keys(x, y):
    # The second description drops absolute coordinates and size, not candidate labels.
    for a, b in zip(x, y, strict=True):
        a, b = a.tobytes(), b.tobytes()
        yield min(a, b), min(a[:8] + a[28:], b[:8] + b[28:])


def fit_counts(examples):
    """Only aggregate observed positive states in one task's training split."""
    counts = ({}, {})
    for _, inst, x in examples:
        u, v = describe(inst, "full")
        f = x.astype(np.float32)
        pair = (f.T @ f)[np.triu_indices(inst.width, 1)]
        for keys, count in zip(relation_keys(u, v), pair, strict=True):
            for group, key in zip(counts, keys, strict=True):
                group[key] = group.get(key, 0) + int(count)
    return counts


def save_counts(path, counts):
    fields = {}
    for i, group in enumerate(counts):
        fields[f"key{i}"] = np.frombuffer(b"".join(group), np.uint8).reshape(
            len(group), -1
        )
        fields[f"value{i}"] = np.array(list(group.values()), np.int64)
    np.savez_compressed(path, **fields)


def load_counts(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            {
                k.tobytes(): int(v)
                for k, v in zip(data[f"key{i}"], data[f"value{i}"], strict=True)
            }
            for i in range(2)
        )


def describe(inst, mode, counts=None):
    """返回正向描述和对称化所需的反向描述。推理和训练不输入任务名。"""
    if mode not in FEATURES:
        raise ValueError(mode)
    i, j = np.triu_indices(inst.width, 1)
    a, b = inst.sites[i], inst.sites[j]
    x = np.zeros((len(i), 32), np.float32)
    if inst.coords is not None:
        xy = inst.coords
        delta = np.abs(xy[i] - xy[j])
        gcd = np.maximum(1, np.gcd(delta[:, 0], delta[:, 1]))[:, None]
        x[:, :2] = delta / (delta + gcd)
        if mode != "direction":
            pos = xy / (1 + xy)
            x[:, 2:4] = pos[i]
            x[:, 4:6] = pos[j]
            x[:, 6] = inst.side / (1 + inst.side)
            x[:, 7] = 1
    if mode != "direction" and inst.labels is not None:
        r = np.arange(len(i))
        x[r, 8 + inst.labels[i]] = 1
        x[r, 17 + inst.labels[j]] = 1
        x[:, 26] = 1
    ordered = np.zeros(len(i), dtype=bool)
    reverse = ordered.copy()
    if mode in ("full", "evidence"):
        x[:, 27] = a == b
        if inst.relations is not None:
            u, v, t = inst.relations.T
            size = int(inst.sites.max() + 1)
            types = np.zeros((size, size), np.int8)
            types[u, v] = t + 1
            types[v, u] = -(t + 1)
            rel = types[a, b]
            x[np.arange(len(i)), 28 + np.abs(rel)] = 1
            if inst.directed:
                ordered = rel != 0
                reverse = rel < 0
    # 无向关系交换位置与类别字段；有向边按源、目的顺序固定。
    perm = np.arange(32)
    perm[2:6] = [4, 5, 2, 3]
    perm[8:26] = np.r_[17:26, 8:17]
    back = x[:, perm].copy()
    x[reverse] = back[reverse]
    back[ordered] = x[ordered]
    if mode == "evidence":
        if counts is None:
            raise ValueError("missing training-only count features")
        extra = np.empty((len(x), 2), np.float32)
        for j, keys in enumerate(relation_keys(x, back)):
            for k, key in enumerate(keys):
                n = counts[k].get(key)
                extra[j, k] = n / (n + 1) if n is not None else 0.5
        return np.column_stack((x, extra)), np.column_stack((back, extra))
    return x, back


class Gate(nn.Module):
    def __init__(self, counts=None):
        super().__init__()
        self.counts = counts
        self.net = nn.Sequential(
            nn.Linear(32 if counts is None else 34, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))

    def scalars(self):
        return torch.nn.functional.softplus(self.alpha), self.beta.sigmoid()

    def logits(self, x, back):
        return (self.net(x).flatten() + self.net(back).flatten()) * 0.5

    def forward(self, x, back):
        z = self.logits(x, back)
        p = z.sigmoid()
        gate = (z > 0).to(z.dtype) + (p - p.detach())
        return gate


def upper_to_matrix(n, gate):
    m = np.zeros((n, n), np.uint8)
    i, j = np.triu_indices(n, 1)
    m[i, j] = gate
    m[j, i] = gate
    return m


@torch.no_grad()
def predict(model, inst, mode, chunk=65536):
    x, y = describe(inst, mode, model.counts)
    device = model.alpha.device
    mask = []
    for start in range(0, len(x), chunk):
        forward, back = (
            torch.as_tensor(z[start : start + chunk], device=device) for z in (x, y)
        )
        mask.append(model(forward, back).cpu().numpy().astype(np.uint8))
    return np.concatenate(mask)
