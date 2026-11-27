"""Compare this implementation with a pinned Prefrontal-AI/CRAM checkout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from cram_sudoku import SudokuCRAM, pseudolikelihood


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    sys.path[:0] = [str(upstream / "experiments"), str(upstream)]
    import sudoku as reference  # type: ignore  # imported from the supplied checkout

    checkpoint = args.checkpoint or upstream / "checkpoints/sudoku-extreme/seed0/model.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = SudokuCRAM()
    with torch.no_grad():
        model.W.copy_(payload["W"])
        model.B.copy_(payload["B"])

    generator = torch.Generator().manual_seed(args.seed)
    labels = torch.randint(9, (16, 81), generator=generator)
    free = torch.rand((16, 81), generator=generator) > 0.35

    ours_energy = model.board_energy(labels)
    ours_loss = pseudolikelihood(model, labels, free)
    ours_gradient = torch.autograd.grad(ours_loss, (model.W, model.B))

    weights = payload["W"].clone().requires_grad_()
    bias = payload["B"].clone().requires_grad_()
    interactions = reference.full_S(weights, reference.pair_index("cpu"))
    their_energy = reference.board_energy(interactions, bias, labels)
    their_loss = reference.pl_loss(interactions, bias, labels, free)
    their_gradient = torch.autograd.grad(their_loss, (weights, bias))

    report = {
        "checkpoint": str(checkpoint),
        "max_energy_error": float((ours_energy - their_energy).abs().max().detach()),
        "loss_error": float((ours_loss - their_loss).abs().detach()),
        "max_W_gradient_error": float((ours_gradient[0] - their_gradient[0]).abs().max()),
        "max_B_gradient_error": float((ours_gradient[1] - their_gradient[1]).abs().max()),
    }
    report["passed"] = (
        report["max_energy_error"] <= 5e-5
        and report["loss_error"] <= 1e-7
        and report["max_W_gradient_error"] <= 2e-9
        and report["max_B_gradient_error"] <= 2e-9
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

