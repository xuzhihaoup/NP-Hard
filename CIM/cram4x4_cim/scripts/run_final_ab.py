#!/usr/bin/env python3
"""Reproduce the final software/simulator 4x4 A/B experiment.

Method B deliberately uses the local CPU simulated-annealing backend.  The
generated artifacts label it ``cim-simulator`` and must not be cited as Kaiwu
hardware evidence.  Replacing this backend with ``KaiwuBackend`` requires an
explicit, separately budgeted real-CIM run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from cram4x4_cim.encoding import (
    binary_to_spins,
    categorical_to_qubo,
    compile_reference_matrix,
    encode_onehot,
    matrix_energy,
    qubo_to_ising,
)
from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.experiment import run_ab_evaluation_and_write
from cram4x4_cim.focused_search import FocusedGibbsConfig
from cram4x4_cim.kaiwu_backend import KaiwuPerturbAndMapSampler
from cram4x4_cim.simulator import SimulatedAnnealingCIMBackend
from cram4x4_cim.sudoku import enumerate_solutions, is_valid_solution


def load_model(path: Path) -> tuple[CRAM4x4, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])
    return model, payload


def model_diagnostics(model: CRAM4x4, *, random_states: int, seed: int) -> dict:
    """Measure legal energies, exact one-cell margins, and random-state separation."""

    energy = model.to_categorical()
    solutions = enumerate_solutions()
    legal_energy = np.asarray(energy.evaluate(solutions), dtype=np.float64)

    corruptions: list[np.ndarray] = []
    source_energies: list[float] = []
    conditional_margins: list[float] = []
    conditional_correct = 0
    for solution, source_energy in zip(solutions, legal_energy):
        fields = energy.fields(solution)
        for cell in range(16):
            alternatives = np.delete(fields[cell], solution[cell])
            margin = float(alternatives.min() - fields[cell, solution[cell]])
            conditional_margins.append(margin)
            conditional_correct += int(int(np.argmin(fields[cell])) == int(solution[cell]))
            for value in range(4):
                if value != solution[cell]:
                    corrupted = solution.copy()
                    corrupted[cell] = value
                    corruptions.append(corrupted)
                    source_energies.append(float(source_energy))
    corrupted_energy = np.asarray(
        energy.evaluate(np.asarray(corruptions, dtype=np.int64)), dtype=np.float64
    )
    source = np.asarray(source_energies, dtype=np.float64)

    rng = np.random.default_rng(seed)
    random_boards = rng.integers(
        0, 4, size=(random_states, 16), dtype=np.int64
    )
    random_energy = np.asarray(energy.evaluate(random_boards), dtype=np.float64)
    random_valid = np.fromiter(
        (is_valid_solution(board) for board in random_boards),
        dtype=bool,
        count=random_states,
    )
    margins = np.asarray(conditional_margins, dtype=np.float64)
    return {
        "legal_solution_count": int(len(solutions)),
        "legal_energy": {
            "minimum": float(legal_energy.min()),
            "mean": float(legal_energy.mean()),
            "maximum": float(legal_energy.max()),
            "standard_deviation": float(legal_energy.std()),
        },
        "single_cell_corruptions": {
            "count": int(len(corrupted_energy)),
            "minimum_energy": float(corrupted_energy.min()),
            "mean_energy": float(corrupted_energy.mean()),
            "all_above_source_solution": bool(np.all(corrupted_energy > source)),
            "fraction_above_source_solution": float(
                np.mean(corrupted_energy > source)
            ),
        },
        "single_cell_conditionals": {
            "count": int(16 * len(solutions)),
            "top1_accuracy": float(conditional_correct / (16 * len(solutions))),
            "minimum_margin": float(margins.min()),
            "mean_margin": float(margins.mean()),
            "positive_margin_rate": float(np.mean(margins > 0)),
        },
        "random_state_audit": {
            "seed": seed,
            "count": random_states,
            "sudoku_valid_rate": float(random_valid.mean()),
            "minimum_energy": float(random_energy.min()),
            "mean_energy": float(random_energy.mean()),
            "fraction_at_or_below_maximum_legal_energy": float(
                np.mean(random_energy <= legal_energy.max())
            ),
        },
    }


def mapping_diagnostics(model: CRAM4x4, *, trials: int, seed: int) -> dict:
    """Recheck categorical/QUBO/Ising/reference identities on the trained model."""

    rng = np.random.default_rng(seed)
    energy = model.to_categorical()
    qubo = categorical_to_qubo(energy, onehot_penalty=4.0)
    ising = qubo_to_ising(qubo)
    reference = compile_reference_matrix(ising)

    boards = rng.integers(0, 4, size=(trials, 16), dtype=np.int64)
    valid_binary = encode_onehot(boards, 4)
    valid_spins = binary_to_spins(valid_binary)
    categorical_values = np.asarray(energy.evaluate(boards))
    qubo_valid = np.asarray(qubo.energy(valid_binary))
    ising_valid = np.asarray(ising.energy(valid_spins))

    arbitrary_binary = rng.integers(0, 2, size=(trials, 64), dtype=np.int8)
    arbitrary_spins = binary_to_spins(arbitrary_binary)
    qubo_arbitrary = np.asarray(qubo.energy(arbitrary_binary))
    ising_arbitrary = np.asarray(ising.energy(arbitrary_spins))
    raw = np.concatenate(
        (arbitrary_spins, np.ones((trials, 1), dtype=np.int8)), axis=1
    )
    reference_values = np.asarray(matrix_energy(raw, reference)) + ising.offset
    flipped_values = np.asarray(matrix_energy(-raw, reference)) + ising.offset
    return {
        "trials": trials,
        "maximum_absolute_errors": {
            "categorical_vs_qubo_valid": float(
                np.max(np.abs(categorical_values - qubo_valid))
            ),
            "qubo_vs_ising_valid": float(np.max(np.abs(qubo_valid - ising_valid))),
            "qubo_vs_ising_arbitrary_binary": float(
                np.max(np.abs(qubo_arbitrary - ising_arbitrary))
            ),
            "ising_vs_reference": float(
                np.max(np.abs(ising_arbitrary - reference_values))
            ),
            "reference_global_flip": float(
                np.max(np.abs(reference_values - flipped_values))
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="outputs/train-gibbs-final/model.pt", type=Path
    )
    parser.add_argument("--output", default="outputs/final_ab_simulator", type=Path)
    parser.add_argument("--puzzles", default=32, type=int)
    parser.add_argument("--clues", default=6, type=int)
    parser.add_argument("--suite-seed", default=20261127, type=int)
    parser.add_argument("--evaluation-seed", default=1200, type=int)
    parser.add_argument("--samples", default=16, type=int)
    parser.add_argument("--temperature", default=0.2, type=float)
    parser.add_argument("--sa-sweeps", default=60, type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model, training_payload = load_model(args.checkpoint)
    diagnostics = model_diagnostics(model, random_states=100_000, seed=9917)
    mapping = mapping_diagnostics(model, trials=2_000, seed=8128)

    backend = SimulatedAnnealingCIMBackend(
        seed=91,
        sweeps=args.sa_sweeps,
        greedy_sweeps=16,
    )
    sampler = KaiwuPerturbAndMapSampler(
        backend=backend,
        onehot_penalty=4.0,
        matrix_scale=16.0,
        unary_scale=0.2,
        pairwise_scale=0.9,
        inner_sample_number=10,
        maximum_submission_factor=3,
        maximum_remote_tasks=max(128, args.puzzles * 4),
        maximum_quantization_resamples=20,
        canonicalize_gauge=True,
        task_prefix="cram4x4_final_sim",
    )

    history = training_payload.get("history", [])
    training_context = {
        "checkpoint": str(args.checkpoint),
        "sampler": training_payload.get("sampler"),
        "config": training_payload.get("config"),
        "seconds": training_payload.get("seconds"),
        "steps_recorded": len(history),
        "last_metric": history[-1] if history else None,
        "important_boundary": (
            "The checkpoint file records only this training/fine-tuning run. "
            "For an initialized fine-tune, inspect the run_summary.json next to "
            "the checkpoint for its input-checkpoint provenance."
        ),
    }
    context = {
        "training": training_context,
        "model_diagnostics": diagnostics,
        "energy_mapping": mapping,
        "simulator_configuration": {
            "backend": type(backend).__name__,
            "backend_parameters": {
                "seed": backend.seed,
                "sweeps": backend.sweeps,
                "greedy_sweeps": backend.greedy_sweeps,
            },
            "sampler_parameters": {
                "onehot_penalty": sampler.onehot_penalty,
                "matrix_scale": sampler.matrix_scale,
                "unary_scale": sampler.unary_scale,
                "pairwise_scale": sampler.pairwise_scale,
                "inner_sample_number": sampler.inner_sample_number,
                "canonicalize_gauge": sampler.canonicalize_gauge,
            },
            "warning": (
                "CPU simulated annealing exercises the integer Ising interface; "
                "it does not emulate coherent optical dynamics."
            ),
        },
        "software_environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_cuda_available": bool(torch.cuda.is_available()),
        },
    }
    bundle, paths = run_ab_evaluation_and_write(
        model.to_categorical(),
        sampler,
        args.output,
        title="4×4 CRAM 推理 A/B 实验报告（软件与 CIM 接口模拟）",
        b_backend="CPU simulated annealing through the CIM integer-matrix contract",
        b_evidence="cim-simulator",
        puzzle_count=args.puzzles,
        target_clues=args.clues,
        suite_seed=args.suite_seed,
        evaluation_seed=args.evaluation_seed,
        focused_config=FocusedGibbsConfig(chains=8, max_moves=20_000),
        b_samples=args.samples,
        b_temperature=args.temperature,
        context=context,
        notes=(
            "All 288 legal completions were used in the positive phase; these are "
            "conditional-inference tests, not held-out-completion generalization tests.",
            "Kaiwu license initialization failed before task creation, so this run "
            "contains no real-CIM timing or success-rate evidence.",
            "Method B filters only invalid one-hot encodings inside the sampler; "
            "Sudoku validity is measured after categorical decoding.",
        ),
        raise_errors=False,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    diagnostics_path = args.output / "model_diagnostics.json"
    diagnostics_path.write_text(
        json.dumps(
            {
                "model": diagnostics,
                "energy_mapping": mapping,
                "training": training_context,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "paths": {name: str(path) for name, path in paths.items()},
                "diagnostics": str(diagnostics_path),
                "summaries": [run.summary() for run in bundle.runs],
                "real_cim": False,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
