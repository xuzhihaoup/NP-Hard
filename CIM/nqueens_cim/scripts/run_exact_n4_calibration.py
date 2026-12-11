#!/usr/bin/env python3
"""Train N=4 with an exact full-state negative phase (no CIM tasks)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from cram4x4_cim.encoding import binary_to_spins
from nqueens_cim.encoding import binary_energy_to_ising, encode_binary_energy
from nqueens_cim.energy import BinaryBM
from nqueens_cim.exact import exact_boltzmann_distribution, exact_nll_gradient
from nqueens_cim.problem import enumerate_solutions, is_valid_board


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    final_energy = model.to_binary_energy()
    qubo = final_energy.to_qubo()
    ising = binary_energy_to_ising(final_energy)
    encoded = encode_binary_energy(
        final_energy,
        reference_spins=4,
        synchronization_penalty=1.984375,
    )
    spins = binary_to_spins(states)
    positive_references = np.ones((len(states), 4), dtype=np.int8)
    negative_references = -positive_references
    positive_gauge = np.concatenate([spins, positive_references], axis=1)
    negative_gauge = np.concatenate([-spins, negative_references], axis=1)
    direct_energies = np.asarray(final_energy.evaluate(states))
    energy_identity_maximum_absolute_error = float(
        max(
            np.max(np.abs(direct_energies - qubo.energy(states))),
            np.max(np.abs(direct_energies - ising.energy(spins))),
            np.max(np.abs(direct_energies - encoded.energy(positive_gauge))),
            np.max(np.abs(direct_energies - encoded.energy(negative_gauge))),
        )
    )

    epsilon = 1e-5
    inverse_temperature = 1.0

    def finite_difference(
        positive_moment: np.ndarray, negative_moment: np.ndarray
    ) -> np.ndarray:
        plus = np.log(
            (1.0 - negative_moment)
            + negative_moment * np.exp(-epsilon * inverse_temperature)
        )
        minus = np.log(
            (1.0 - negative_moment)
            + negative_moment * np.exp(epsilon * inverse_temperature)
        )
        return positive_moment * inverse_temperature + (plus - minus) / (
            2.0 * epsilon
        )

    finite_pair = finite_difference(
        final_exact.positive_pair, final_exact.negative_pair
    )
    finite_unary = finite_difference(
        final_exact.positive_unary, final_exact.negative_unary
    )
    finite_difference_maximum_absolute_error = float(
        max(
            np.max(np.abs(finite_pair - final_exact.pair_gradient)),
            np.max(np.abs(finite_unary - final_exact.unary_gradient)),
        )
    )
    source_paths = (
        Path(__file__).resolve(),
        PROJECT_ROOT / "src" / "nqueens_cim" / "problem.py",
        PROJECT_ROOT / "src" / "nqueens_cim" / "energy.py",
        PROJECT_ROOT / "src" / "nqueens_cim" / "exact.py",
        PROJECT_ROOT / "src" / "nqueens_cim" / "encoding.py",
    )
    report = {
        "schema": "nqueens-n4-exact-calibration-v2",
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
        "energy_identity_maximum_absolute_error": (
            energy_identity_maximum_absolute_error
        ),
        "finite_difference_epsilon": epsilon,
        "finite_difference_maximum_absolute_error": (
            finite_difference_maximum_absolute_error
        ),
        "source_sha256": {
            str(path): _sha256(path) for path in source_paths
        },
        "history": history,
        "seconds": time.perf_counter() - started,
    }
    model_path = output / "model.pt"
    torch.save(
        {
            "n": 4,
            "K": model.K.detach().cpu(),
            "B": model.B.detach().cpu(),
            "report": report,
        },
        model_path,
    )
    report["model_sha256"] = _sha256(model_path)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
