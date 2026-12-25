"""Freeze the signed BM, then audit the discrete energy. No task truth goes into decoding."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from signed_train import BASE, load_model, design, geometry
from cases import peers
from graph_coloring_cim.graph import rules
from nqueens_cim.problem import attack_pair_mask


class Frozen:
    def __init__(self, root):
        self.root = Path(root)
        self.net, self.cfg = load_model(root)
        self.task = self.cfg["task"]
        self.m = self.net.m
        self.unit = float(self.net.unit().detach())
        if self.cfg["mode"] == "soft":
            self.net.calibrate()
        self.cuts = self.net.cuts

    @torch.no_grad()
    def bias(self, d):
        return self.net.bias_codes(d, True).numpy().astype(np.int64)

    @torch.no_grad()
    def sudoku(self, n):
        p, v = self.net.factors(design(self.task, n))
        cp, cv = self.cuts or [0.5, 0.5]
        return (p.numpy() > cp).astype(np.int64), (v.numpy() > cv).astype(np.int64)

    @torch.no_grad()
    def tables(self, n):
        if self.task == "sudoku":
            p, v = self.sudoku(n)
            return self.m * p[:, None, None] * v
        inp = design(self.task, n)
        return self.m * self.net.gates(inp, True).numpy().astype(np.int64)

    def binary(self, n):
        # Exact gauge conversion of a full 2x2 table; retain induced linear terms.
        geo = geometry(n)
        pairs = geo.pairs
        t = self.tables(n)[geo.inverse.numpy()]
        u = self.bias(2)
        b = np.full(n * n, u[1] - u[0], dtype=np.int64)
        i, j = pairs.T
        np.add.at(b, i, t[:, 1, 0] - t[:, 0, 0])
        np.add.at(b, j, t[:, 0, 1] - t[:, 0, 0])
        matrix = np.zeros((n * n, n * n), dtype=np.int64)
        matrix[i, j] = matrix[j, i] = t[:, 1, 1] - t[:, 0, 1] - t[:, 1, 0] + t[:, 0, 0]
        return b, matrix, int(u[0] * n * n + t[:, 0, 0].sum())


def audit(model):
    task = model.task
    result = dict(
        config=model.cfg,
        unit=model.unit,
        thresholds=model.cuts,
        parameters=sum(p.numel() for p in model.net.parameters()),
        sizes={},
    )
    sizes = (
        [3]
        if task == "graph"
        else ([4, 9, 16, 25, 36] if task == "sudoku" else [6, 7, 8, 9, 12, 16, 20, 30])
    )
    for n in sizes:
        d = n if task == "sudoku" else (3 if task == "graph" else 2)
        b = model.bias(d)
        item = dict(bias=b.tolist(), flat_bias=bool(np.ptp(b) == 0))
        if task == "graph":
            t = model.tables(n)
            expected = rules("typed")[:, :, None] == np.arange(3)
            mistakes = int(((t > 0) != expected).sum())
            item.update(
                errors=mistakes,
                certified=mistakes == 0 and item["flat_bias"],
                tables=t.tolist(),
            )
        elif task == "sudoku":
            p, v = model.sudoku(n)
            mask = peers(n)
            spatial = int((p != mask).sum())
            digit = int((v != np.eye(n)).sum())
            item.update(
                active=int(p.sum()),
                spatial_errors=spatial,
                symbol_errors=digit,
                certified=spatial == 0 and digit == 0 and item["flat_bias"],
            )
        else:
            linear, matrix, offset = model.binary(n)
            truth = attack_pair_mask(n)
            mistakes = int(((matrix > 0) != truth).sum() // 2)
            pairs_ok = np.array_equal(matrix, model.m * truth)
            # Sufficient condition only: each attack costs strictly more than the gain.
            valid = bool(pairs_ok and np.ptp(linear) == 0 and -model.m < linear[0] < 0)
            item.update(
                errors=mistakes,
                linear_range=[int(linear.min()), int(linear.max())],
                pair_values=np.unique(matrix).tolist(),
                offset=offset,
                certified=valid,
            )
        result["sizes"][str(n)] = item
    result["all_certified"] = all(s["certified"] for s in result["sizes"].values())
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("patterns", nargs="*", default=["*"])
    args = cli.parse_args()
    torch.set_num_threads(1)
    for path in sorted(
        {f.parent for p in args.patterns for f in BASE.glob(p + "/model.pt")}
    ):
        result = audit(Frozen(path))
        (path / "audit.json").write_text(json.dumps(result, indent=2))
        print(
            path.name,
            round(result["unit"], 3),
            result["all_certified"],
            [
                (s, a.get("spatial_errors", a.get("errors")), a.get("symbol_errors", 0))
                for s, a in result["sizes"].items()
                if not a["certified"]
            ][:3],
        )


if __name__ == "__main__":
    main()
