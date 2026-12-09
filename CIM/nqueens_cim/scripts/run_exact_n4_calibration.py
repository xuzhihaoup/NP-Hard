#!/usr/bin/env python3
"""Train N=4 with an exact full-state negative phase (no CIM tasks)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from nqueens_cim.energy import BinaryBM
from nqueens_cim.exact import exact_boltzmann_distribution, exact_nll_gradient
from nqueens_cim.problem import enumerate_solutions, is_valid_board


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        raise SystemExit("steps and learning-rate must be positive")
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("refusing to mix an exact calibration into a nonempty output")
    output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    positives = enumerate_solutions(4)
    model = BinaryBM(4)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for step in range(args.steps):
        exact = exact_nll_gradient(model.to_binary_energy(), positives)
        optimizer.zero_grad(set_to_none=True)
        model.K.grad = torch.as_tensor(exact.pair_gradient, dtype=model.K.dtype)
        model.B.grad = torch.as_tensor(exact.unary_gradient, dtype=model.B.dtype)
        gradient_norm = float(
            torch.sqrt(
                torch.sum(model.K.grad**2) + torch.sum(model.B.grad**2)
            )
        )
        optimizer.step()
        history.append(
            {
                "step": step,
                "nll_before_update": exact.nll,
                "gradient_norm": gradient_norm,
                "maximum_absolute_K_after_update": float(model.K.detach().abs().max()),
                "maximum_absolute_B_after_update": float(model.B.detach().abs().max()),
            }
        )

    states, probabilities = exact_boltzmann_distribution(model.to_binary_energy())
    valid = np.asarray([is_valid_board(state, 4) for state in states], dtype=bool)
    legal_probabilities = probabilities[valid]
    legal_mass = float(legal_probabilities.sum())
    conditional = legal_probabilities / legal_mass
    uniform = np.full(len(positives), 1.0 / len(positives))
    # enumerate_binary_states and the backtracking generator use different
    # orders, but the legal N=4 set has two states and the target is uniform.
    conditional_tv = float(0.5 * np.abs(conditional - uniform).sum())
    final_exact = exact_nll_gradient(model.to_binary_energy(), positives)
    report = {
        "schema": "nqueens-n4-exact-calibration-v1",
        "remote_cim_tasks": 0,
        "n": 4,
        "bits": 16,
        "enumerated_states": int(len(states)),
        "legal_solutions": int(valid.sum()),
        "training_steps": int(args.steps),
        "learning_rate": float(args.learning_rate),
        "seed": int(args.seed),
        "final_nll": final_exact.nll,
        "model_probability_mass_on_legal_solutions": legal_mass,
        "conditional_legal_distribution_tv_from_uniform": conditional_tv,
        "history": history,
        "seconds": time.perf_counter() - started,
    }
    torch.save(
        {
            "n": 4,
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "report": report,
        },
        output / "model.pt",
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
