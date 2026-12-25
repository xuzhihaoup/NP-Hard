"""Post-training bounds on the energy gap, using displacement multiplicities.
The grading rules are never imported by fit.py or by the Gibbs search.
"""

import json
import numpy as np
import torch

from scope_audit import ROOT, FAILED, endpoint, expand, board
from structures import enumerate_solutions
from fit import RoleGate, soft_integer


def directions(max_n):
    # For displacement (r,c) with r,c >= 0 there are (n-r)(n-c) pairs
    # for each sign of the slope. Axes have only one such orientation.
    r, c = np.indices((max_n, max_n)).reshape(2, -1)[:, 1:]
    raw = np.stack([r, c], axis=1) // np.gcd(r, c)[:, None]
    keys, inv = np.unique(raw, axis=0, return_inverse=True)
    features = torch.as_tensor(keys, dtype=torch.double)
    features = features / (1 + features)
    expected = (keys[:, 0] == 0) | (keys[:, 1] == 0) | (keys[:, 0] == keys[:, 1])
    sizes = np.arange(6, max_n + 1)
    rows = []
    for n in sizes:
        weight = (
            np.maximum(n - r, 0)
            * np.maximum(n - c, 0)
            * (1 + ((r > 0) & (c > 0)).astype(int))
        )
        assert weight.sum() == (n * n) * (n * n - 1) // 2
        rows.append(np.bincount(inv.ravel(), weights=weight, minlength=len(keys)))
    return features, expected, sizes, np.stack(rows)


@torch.no_grad()
def evaluate(net, geometry, hard):
    assert isinstance(net, RoleGate)
    features, expected, n, multiplicities = geometry
    gate = net.gates(features, hard)[:, 1, 1].numpy()
    degree = 2 * (multiplicities @ gate) / (n * n)
    raw = net.m * net.shift.tanh() * torch.as_tensor(degree * 2 / (n * n - 1))
    a = raw.round() if hard else soft_integer(raw, net.temperature.item())
    b = net.bias_codes(2, hard).diff().item() + a.numpy()
    # With exact interactions, a valid placement beats any invalid one by
    # at least min(-B, 8, 16+B). The pair perturbation of *a difference*
    # is at most sum |K_ij - K*_ij| since each x_i x_j is either 0 or 1.
    error = 8 * (multiplicities @ np.abs(gate - expected))
    margin = np.minimum(np.minimum(-b, 8.0), 16 + b) - error
    return dict(b=b.tolist(), pair_error=error.tolist(), lower_bound=margin.tolist())


def main():
    torch.set_num_threads(1)
    geometry = directions(128)
    records = {}
    for path in sorted(ROOT.glob("queens-*/model.pt")):
        net = endpoint(path)
        records[path.parent.name] = dict(
            training=evaluate(net, geometry, False),
            export=evaluate(net, geometry, True),
        )
    if not records:
        raise FileNotFoundError("run scope_audit.py train first")
    output = dict(sizes=geometry[2].tolist(), models=records)
    net = endpoint(ROOT / FAILED)
    for n in (6, 7, 8, 9, 12, 16, 20, 30, 32):
        s = board(n)
        for label, hard in [("training", False), ("export", True)]:
            _, b, _ = expand(net, s, hard)
            np.testing.assert_allclose(
                b, records["queens-17-pcd-29"][label]["b"][n - 6], atol=1e-10, rtol=0
            )
    # Old within-scope means versus a single shared role, on the full
    # positive datasets. Values are checked after the models are frozen.
    spreads = {}
    for variant in ("scope-pool", "role-pool"):
        net = endpoint(ROOT.parent / variant / FAILED)
        row = {}
        for n in (6, 7, 8, 9):
            c, b, k = expand(net, board(n), True)
            x = enumerate_solutions(n)
            e = c + x @ b + 0.5 * ((x @ k) * x).sum(1)
            row[n] = dict(
                count=len(x),
                minimum=float(e.min()),
                maximum=float(e.max()),
                at_minimum=int((e == e.min()).sum()),
            )
        spreads[variant] = row
    output["training_solution_energy"] = spreads
    (ROOT / "bounds.json").write_text(json.dumps(output, indent=1))
    for label in ("training", "export"):
        gaps = np.array([r[label]["lower_bound"] for r in records.values()])
        print(label, gaps.shape, "positive", int((gaps > 0).sum()), "worst", gaps.min())
    print(spreads)


if __name__ == "__main__":
    main()
