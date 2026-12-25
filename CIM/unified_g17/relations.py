"""Factor the score for a pair of actions into a context and an ordered value pair.

Only public instance fields enter this module. The model never receives statistics
of the solutions at inference, or a matrix of known incompatible assignments.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from data import Instance


BINS = 9
VALUES = BINS**2 + 1  # token for a pair without category labels


@dataclass
class Layout:
    context: np.ndarray
    index: np.ndarray
    ij: tuple

    def tensors(self, device):
        return (
            torch.as_tensor(self.context, device=device),
            torch.as_tensor(self.index, device=device, dtype=torch.long),
        )


def layout(instance: Instance, absolute=True):
    """No pruning. Every unordered candidate pair gets a score."""
    sites = instance.sites
    nsites = int(sites.max()) + 1
    i, j = np.triu_indices(instance.width, 1)
    a, b = sites[i], sites[j]
    # The site context is independent of the two labels.
    u, v = np.triu_indices(nsites, 0)
    rows = np.zeros((len(u), 8), np.int32)
    rows[:, 4] = instance.coords is not None
    rows[:, 5] = instance.labels is not None
    rows[:, 6] = u == v
    if instance.coords is not None:
        _, idx = np.unique(sites, return_index=True)
        coords = instance.coords[idx]
        diff = np.abs(coords[u] - coords[v])
        gcd = np.maximum(np.gcd(diff[:, 0], diff[:, 1]), 1)
        rows[:, :2] = diff // gcd[:, None]
        # Input token for each pair of endpoint positions along an axis. Neither
        # comparisons between values nor subgrid membership are features.
        if absolute:
            bins = np.rint(coords * (BINS - 1) / max(1, instance.side - 1)).astype(int)
            rows[:, 2:4] = BINS * np.minimum(bins[u], bins[v]) + np.maximum(
                bins[u], bins[v]
            )
    reversed_edge = np.zeros(len(i), bool)
    oriented = np.zeros(len(i), bool)
    if instance.relations is not None:
        src, dst, typ = instance.relations.T
        rel = np.zeros((nsites, nsites), np.int32)
        rel[src, dst] = typ + 1
        rel[dst, src] = -(typ + 1)
        rows[:, 7] = np.abs(rel[u, v])
        if instance.directed:
            oriented = rel[a, b] != 0
            reversed_edge = rel[a, b] < 0
    contexts, inverse = np.unique(rows, axis=0, return_inverse=True)
    ids = np.empty((nsites, nsites), np.int32)
    ids[u, v] = ids[v, u] = inverse.reshape(-1)
    if instance.labels is None:
        labels = VALUES - 1
    else:
        left, right = instance.labels[i], instance.labels[j]
        swap = reversed_edge | (~oriented & (left > right))
        labels = BINS * np.where(swap, right, left) + np.where(swap, left, right)
    return Layout(contexts, ids[a, b] * VALUES + labels, (i, j))


class RelationGate(nn.Module):
    """One architecture and a fresh set of weights for each training task."""

    def __init__(self, absolute=True):
        super().__init__()
        self.absolute = absolute
        self.axis = nn.Embedding(BINS**2, 8)
        self.token = nn.Embedding(VALUES, 16)
        self.net = nn.Sequential(
            nn.Linear(25, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))

    def scalars(self):
        return torch.nn.functional.softplus(self.alpha), self.beta.sigmoid()

    def scores(self, context):
        coords = context[:, :2].float()
        axes = (
            self.axis(context[:, 2:4]).flatten(1) * context[:, 4:5] * int(self.absolute)
        )
        edge = nn.functional.one_hot(context[:, 7].long(), 4)
        x = torch.cat(
            [coords / (1 + coords), axes, context[:, 4:7].float(), edge.float()], dim=1
        )
        return (self.net(x) @ self.token.weight.T / 4).flatten()

    def forward(self, context, index):
        return self.scores(context)[index]


@torch.no_grad()
def predict(model, instance):
    return (
        (model(*layout(instance, model.absolute).tensors(model.alpha.device)) > 0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = RelationGate(ckpt["config"].get("absolute", True))
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt["config"]
