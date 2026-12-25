"""Training-only support probe. No graph predicates or digit comparisons.

Each key is the exact context and token index passed to the neural network.
Supervision here is an empirical estimate from the training states; it is
neither a forbidden-pair oracle nor a claim that unobserved pairs are impossible.
"""

import numpy as np
import torch
from torch.nn import functional as F

from relations import VALUES


def pool(groups, with_noise=False):
    vocabulary = {}
    counts = []
    for group in groups:
        for p in group:
            ids = []
            for row in p.geom.context:
                key = tuple(row.tolist())
                if key not in vocabulary:
                    vocabulary[key] = len(vocabulary)
                    counts.append(np.zeros((VALUES, 3), dtype=np.float64))
                ids.append(vocabulary[key])
            indices = p.geom.index
            obs = np.bincount(indices, minlength=len(ids) * VALUES).reshape(-1, VALUES)
            hit = np.bincount(
                indices, weights=p.pos, minlength=len(ids) * VALUES
            ).reshape(-1, VALUES)
            for i, idx in enumerate(ids):
                counts[idx][:, 0] += obs[i]
                counts[idx][:, 1] += hit[i]
                counts[idx][:, 2] += obs[i] * float(p.pos.mean())
    data = np.asarray(counts).reshape(-1, 3)
    if with_noise:
        return np.asarray(list(vocabulary), dtype=np.int32), data
    return np.asarray(list(vocabulary), dtype=np.int32), data[:, 0], data[:, 1]


def contrast_inputs(groups, device):
    """Frequency-only objective. No check of whether a pair ever co-occurred.

    The denominator is the pair moment after permuting all bits, averaged
    analytically, not a validation signal. Grouping is by neural input only.
    """
    ctx, data = pool(groups, with_noise=True)
    ids = np.flatnonzero(data[:, 0] > 0)  # keys present in instance descriptions
    if not len(ids) or np.any(data[ids, 2] <= 0):
        raise ValueError(
            "need nonzero shuffled pair exposure for each training relation"
        )
    ratio = data[ids, 1] / data[ids, 2]
    return (
        torch.as_tensor(ctx, device=device),
        torch.as_tensor(ids, device=device),
        torch.as_tensor(ratio, dtype=torch.float32, device=device),
    )


def frequency_loss(model, inputs):
    ctx, ids, ratio = inputs
    z = model.scores(ctx)[ids]
    return (4 * ratio * F.softplus(z) + F.softplus(-z)).mean()


def warm_start(model, groups, steps, device):
    context, observed, hits = pool(groups)
    context = torch.as_tensor(context, device=device)
    yes = torch.as_tensor(np.flatnonzero(hits > 0), device=device)
    never = torch.as_tensor(np.flatnonzero((observed > 0) & (hits == 0)), device=device)
    if not len(yes) or not len(never):
        raise ValueError("missing empirical class")
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    logs = []
    for i in range(steps):
        z = model.scores(context)
        loss = (F.softplus(z[yes]).mean() + F.softplus(-z[never]).mean()) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 200 == 0 or i + 1 == steps:
            with torch.no_grad():
                z = model.scores(context)
                logs.append(
                    dict(
                        step=i + 1,
                        loss_before=float(loss.detach()),
                        spurious=int((z[yes] > 0).sum()),
                        missed=int((z[never] <= 0).sum()),
                    )
                )
    return dict(observed=len(yes), absent=len(never), history=logs)
