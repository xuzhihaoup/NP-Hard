"""Command line entry points for the 4x4 CRAM+CIM experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from .encoding import (
    binary_to_spins,
    categorical_to_qubo,
    compile_reference_matrix,
    encode_onehot,
    matrix_energy,
    quantize_matrix,
    qubo_to_ising,
)
from .energy import CRAM4x4, make_rule_model
from .focused_search import (
    FocusedGibbsConfig,
    calibrate_focused_gibbs,
    focused_gibbs_solve,
)
from .inference import solve_conditionally
from .kaiwu_backend import (
    KaiwuBackend,
    KaiwuPerturbAndMapSampler,
    perturb_ising_factors,
)
from .sampling import CategoricalGibbsSampler
from .sudoku import (
    N_CELLS,
    N_VALUES,
    enumerate_solutions,
    format_board,
    is_valid_solution,
    parse_puzzle,
    save_solutions,
    sudoku_peer_mask,
)
from .training import MLTrainingConfig, fit_maximum_likelihood, save_training_run


DEFAULT_PUZZLE = "1..4.4.22.4.4..1"


def _print(payload: dict) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))


def command_generate_data(args: argparse.Namespace) -> int:
    destination = save_solutions(args.output)
    solutions = np.load(destination)
    unique = len(np.unique(solutions, axis=0))
    valid = sum(is_valid_solution(solution) for solution in solutions)
    peer = sudoku_peer_mask()
    payload = {
        "output": str(destination),
        "shape": list(solutions.shape),
        "unique": unique,
        "valid": valid,
        "peer_edges": int(peer.sum() // 2),
        "peer_degree": np.unique(peer.sum(axis=1)).tolist(),
    }
    _print(payload)
    return 0 if (solutions.shape == (288, N_CELLS) and unique == valid == 288) else 1


def command_build_oracle(args: argparse.Namespace) -> int:
    model = make_rule_model(args.gamma)
    solutions = enumerate_solutions()
    energies = model.board_energy(torch.as_tensor(solutions)).detach().cpu().numpy()
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"K": model.K.detach().cpu(), "B": model.B.detach().cpu(), "gamma": args.gamma}, destination)
    nonzero = int(torch.count_nonzero(model.K)) + int(torch.count_nonzero(model.B))
    _print(
        {
            "output": str(destination),
            "parameters": model.parameter_count,
            "nonzero_parameters": nonzero,
            "peer_edges": int(sudoku_peer_mask().sum() // 2),
            "valid_solution_energy_min": float(energies.min()),
            "valid_solution_energy_max": float(energies.max()),
        }
    )
    return 0 if np.all(energies == 0) else 1


def command_verify_mapping(args: argparse.Namespace) -> int:
    if args.trials < 1 or args.coefficient_scale < 0 or not np.isfinite(args.coefficient_scale):
        raise ValueError("trials must be positive and coefficient scale finite/nonnegative")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = CRAM4x4()
    with torch.no_grad():
        model.K.normal_(0, args.coefficient_scale)
        model.B.normal_(0, args.coefficient_scale)
    categorical = model.to_categorical()
    qubo = categorical_to_qubo(categorical, args.onehot_penalty)
    ising = qubo_to_ising(qubo)

    boards = rng.integers(0, 4, size=(args.trials, 16), dtype=np.int64)
    valid_binary = encode_onehot(boards, 4)
    valid_spins = binary_to_spins(valid_binary)
    categorical_energy = np.asarray(categorical.evaluate(boards))
    qubo_valid_energy = np.asarray(qubo.energy(valid_binary))
    ising_valid_energy = np.asarray(ising.energy(valid_spins))

    arbitrary_binary = rng.integers(0, 2, size=(args.trials, 64), dtype=np.int8)
    arbitrary_spins = binary_to_spins(arbitrary_binary)
    qubo_energy = np.asarray(qubo.energy(arbitrary_binary))
    ising_energy = np.asarray(ising.energy(arbitrary_spins))

    reference = compile_reference_matrix(ising)
    raw_plus = np.concatenate(
        (arbitrary_spins, np.ones((args.trials, 1), dtype=np.int8)), axis=1
    )
    raw_minus = -raw_plus
    reference_plus = np.asarray(matrix_energy(raw_plus, reference)) + ising.offset
    reference_minus = np.asarray(matrix_energy(raw_minus, reference)) + ising.offset
    quantized = quantize_matrix(reference, args.matrix_scale)
    errors = {
        "categorical_vs_qubo_valid": float(np.max(np.abs(categorical_energy - qubo_valid_energy))),
        "qubo_vs_ising_valid": float(np.max(np.abs(qubo_valid_energy - ising_valid_energy))),
        "qubo_vs_ising_arbitrary_binary": float(np.max(np.abs(qubo_energy - ising_energy))),
        "ising_vs_reference_plus": float(np.max(np.abs(ising_energy - reference_plus))),
        "reference_gauge_flip": float(np.max(np.abs(reference_plus - reference_minus))),
    }
    payload = {
        "trials": args.trials,
        "logical_spins": ising.n_spins,
        "physical_spins_with_reference": ising.n_spins + 1,
        "errors": errors,
        "quantization": {
            "scale": quantized.scale,
            "maximum_absolute_error": quantized.maximum_absolute_error,
            "root_mean_square_error": quantized.root_mean_square_error,
            "matrix_sha256": quantized.sha256,
            "minimum": int(quantized.integer.min()),
            "maximum": int(quantized.integer.max()),
        },
    }
    _print(payload)
    return 0 if max(errors.values()) < 1e-10 else 1


def _sampler_from_args(args: argparse.Namespace):
    if args.sampler == "gibbs":
        return CategoricalGibbsSampler(
            chains=args.chains,
            burn_in_sweeps=args.burn_in_sweeps,
            thinning_sweeps=args.thinning_sweeps,
        )
    if not args.confirm_remote:
        raise ValueError(
            "Kaiwu training creates quota-consuming remote tasks; pass --confirm-remote "
            "after reviewing kaiwu-dry-run and the task budget"
        )
    if args.cim_max_spins not in (550, 1000):
        raise ValueError("--cim-max-spins must be 550 or 1000")
    if args.cim_task_mode != "sampling":
        raise ValueError("all-returned negative statistics require Sampling mode")
    if not 10 <= args.cim_sample_number <= 2000:
        raise ValueError("--cim-sample-number must be in [10, 2000]")
    blocks_per_task = args.cim_max_spins // 65
    candidates_per_task = blocks_per_task * args.cim_sample_number
    minimum_tasks = args.steps * math.ceil(
        args.negative_samples / candidates_per_task
    )
    if minimum_tasks > args.max_remote_tasks:
        raise ValueError(
            f"requested run needs at least {minimum_tasks} remote tasks, exceeding "
            f"--max-remote-tasks={args.max_remote_tasks}"
        )
    backend = KaiwuBackend(
        checkpoint_dir=Path(args.output) / "kaiwu_checkpoints",
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
        project_no=args.kaiwu_project_no,
    )
    return KaiwuPerturbAndMapSampler(
        backend=backend,
        onehot_penalty=args.onehot_penalty,
        matrix_scale=args.matrix_scale,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
        inner_sample_number=args.cim_sample_number,
        max_physical_spins=args.cim_max_spins,
        requested_device_profile=f"spqc-{args.cim_max_spins}",
        task_mode=args.cim_task_mode,
        candidate_policy="all_returned",
        fill_device_capacity=True,
        maximum_submission_factor=args.maximum_submission_factor,
        maximum_remote_tasks=args.max_remote_tasks,
        maximum_quantization_resamples=args.maximum_quantization_resamples,
        canonicalize_gauge=args.canonicalize_gauge,
        task_prefix=args.task_prefix,
    )


def command_train(args: argparse.Namespace) -> int:
    positives = enumerate_solutions()
    model = CRAM4x4()
    sampler = _sampler_from_args(args)
    config = MLTrainingConfig(
        steps=args.steps,
        negative_samples=args.negative_samples,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        l2=args.l2,
        gradient_clip=args.gradient_clip,
        parameter_clip=args.parameter_clip,
        seed=args.seed,
    )
    result = fit_maximum_likelihood(
        model,
        positives,
        sampler,
        config,
        checkpoint_dir=Path(args.output) / "checkpoints",
        resume_checkpoint=args.resume,
    )
    checkpoint, report = save_training_run(
        args.output, model, config, result, sampler_name=args.sampler
    )
    _print(
        {
            "checkpoint": str(checkpoint),
            "report": str(report),
            "sampler": args.sampler,
            "steps": args.steps,
            "seconds": result.seconds,
            "last": result.history[-1],
        }
    )
    return 0


def command_kaiwu_dry_run(args: argparse.Namespace) -> int:
    if args.perturbations < 1 or args.max_spins < 2:
        raise ValueError("perturbations must be positive and max_spins at least two")
    rng = np.random.default_rng(args.seed)
    categorical = make_rule_model(args.gamma).to_categorical().canonicalized()
    base = qubo_to_ising(categorical_to_qubo(categorical, args.onehot_penalty))
    perturbed = perturb_ising_factors(
        base,
        unary_scale=args.unary_scale,
        pairwise_scale=args.pairwise_scale,
        rng=rng,
    )
    quantized = quantize_matrix(compile_reference_matrix(perturbed), args.matrix_scale)
    physical = quantized.integer.shape[0]
    blocks = args.max_spins // physical
    if blocks < 1:
        raise ValueError(
            f"one block needs {physical} spins but --max-spins is {args.max_spins}"
        )
    _print(
        {
            "network": False,
            "logical_spins": base.n_spins,
            "physical_spins_per_block": physical,
            "device_max_spins": args.max_spins,
            "blocks_per_task": blocks,
            "requested_perturbations": args.perturbations,
            "minimum_remote_tasks": math.ceil(args.perturbations / blocks),
            "matrix_scale": args.matrix_scale,
            "integer_range": [int(quantized.integer.min()), int(quantized.integer.max())],
            "maximum_quantization_error": quantized.maximum_absolute_error,
            "matrix_sha256": quantized.sha256,
        }
    )
    return 0


def command_solve(args: argparse.Namespace) -> int:
    puzzle = parse_puzzle(args.puzzle)
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = CRAM4x4()
        with torch.no_grad():
            model.K.copy_(payload["K"])
            model.B.copy_(payload["B"])
    else:
        model = make_rule_model(args.gamma)
    energy = model.to_categorical()
    if args.method == "focused":
        calibration = calibrate_focused_gibbs(energy, enumerate_solutions())
        result = focused_gibbs_solve(
            energy,
            puzzle,
            calibration,
            FocusedGibbsConfig(
                chains=args.chains,
                max_moves=args.max_moves,
                high_temperature_scale=args.high_temperature_scale,
                low_temperature_scale=args.low_temperature_scale,
                focus_scale=args.focus_scale,
                temperature_period=args.temperature_period,
                energy_tolerance=args.energy_tolerance,
                exact_refresh=args.exact_refresh,
                seed=args.seed,
            ),
        )
        _print(
            {
                **asdict(result),
                "method": args.method,
                "calibration": asdict(calibration),
                "board": (result.board + 1).tolist(),
            }
        )
        print("\n" + format_board(result.board))
        return 0 if result.valid else 1

    if args.method == "gibbs":
        sampler = CategoricalGibbsSampler(
            chains=args.chains,
            burn_in_sweeps=args.burn_in_sweeps,
            thinning_sweeps=args.thinning_sweeps,
        )
    else:
        free_variables = int(np.count_nonzero(puzzle < 0))
        if free_variables == 0:
            # solve_conditionally returns before invoking its sampler.  A local
            # placeholder avoids requiring credentials/quota for a complete board.
            sampler = CategoricalGibbsSampler(chains=1, burn_in_sweeps=0)
        else:
            if args.max_physical_spins not in (550, 1000):
                raise ValueError("--cim-max-spins must be 550 or 1000")
            physical_spins = free_variables * N_VALUES + 1
            blocks_per_task = args.max_physical_spins // physical_spins
            if blocks_per_task < 1:
                raise ValueError(
                    f"conditional CIM block needs {physical_spins} spins, exceeding "
                    f"--max-physical-spins={args.max_physical_spins}"
                )
            minimum_tasks = math.ceil(args.samples / blocks_per_task)
            if not args.confirm_remote:
                raise ValueError(
                    "CIM inference creates quota-consuming remote tasks; pass "
                    "--confirm-remote after reviewing the sample and task budgets"
                )
            if minimum_tasks > args.max_remote_tasks:
                raise ValueError(
                    f"requested conditional solve needs at least {minimum_tasks} remote tasks, "
                    f"exceeding --max-remote-tasks={args.max_remote_tasks}"
                )
            backend = KaiwuBackend(
                checkpoint_dir=args.kaiwu_checkpoint_dir,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_seconds,
                project_no=args.kaiwu_project_no,
            )
            sampler = KaiwuPerturbAndMapSampler(
                backend=backend,
                onehot_penalty=args.onehot_penalty,
                matrix_scale=args.matrix_scale,
                unary_scale=args.unary_scale,
                pairwise_scale=args.pairwise_scale,
                inner_sample_number=args.cim_sample_number,
                max_physical_spins=args.max_physical_spins,
                requested_device_profile=f"spqc-{args.max_physical_spins}",
                task_mode=args.cim_task_mode,
                maximum_submission_factor=args.maximum_submission_factor,
                maximum_remote_tasks=args.max_remote_tasks,
                maximum_quantization_resamples=args.maximum_quantization_resamples,
                canonicalize_gauge=args.canonicalize_gauge,
                task_prefix=args.task_prefix,
            )
    result = solve_conditionally(
        energy,
        puzzle,
        sampler,
        n_samples=args.samples,
        temperature=args.temperature,
        seed=args.seed,
    )
    _print({**asdict(result), "method": args.method, "board": (result.board + 1).tolist()})
    print("\n" + format_board(result.board))
    return 0 if result.valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate = subcommands.add_parser("generate-data", help="enumerate all 288 solutions")
    generate.add_argument("--output", default="data/solutions.npy")
    generate.set_defaults(function=command_generate_data)

    oracle = subcommands.add_parser("build-oracle", help="build the explicit 56-peer baseline")
    oracle.add_argument("--gamma", type=float, default=1.0)
    oracle.add_argument("--output", default="outputs/oracle/model.pt")
    oracle.set_defaults(function=command_build_oracle)

    verify = subcommands.add_parser("verify-mapping", help="check categorical/QUBO/Ising identity")
    verify.add_argument("--trials", type=int, default=1000)
    verify.add_argument("--seed", type=int, default=0)
    verify.add_argument("--coefficient-scale", type=float, default=0.05)
    verify.add_argument("--onehot-penalty", type=float, default=4.0)
    verify.add_argument("--matrix-scale", type=float, default=16.0)
    verify.set_defaults(function=command_verify_mapping)

    train = subcommands.add_parser(
        "train",
        help="train with Gibbs or Kaiwu factor-perturbed all-returned negative phase",
    )
    train.add_argument("--sampler", choices=("gibbs", "kaiwu-perturb"), default="gibbs")
    train.add_argument("--output", default="outputs/train-gibbs")
    train.add_argument("--steps", type=int, default=20)
    train.add_argument("--negative-samples", type=int, default=256)
    train.add_argument("--temperature", type=float, default=1.0)
    train.add_argument("--learning-rate", type=float, default=0.05)
    train.add_argument("--l2", type=float, default=1e-3)
    train.add_argument("--gradient-clip", type=float, default=10.0)
    train.add_argument("--parameter-clip", type=float, default=8.0)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--resume", help="resume from outputs/.../checkpoints/latest.pt")
    train.add_argument("--chains", type=int, default=32)
    train.add_argument("--burn-in-sweeps", type=int, default=20)
    train.add_argument("--thinning-sweeps", type=int, default=2)
    train.add_argument("--onehot-penalty", type=float, default=4.0)
    train.add_argument("--matrix-scale", type=float, default=32.0)
    train.add_argument("--unary-scale", type=float, default=0.2)
    train.add_argument("--pairwise-scale", type=float, default=0.9)
    train.add_argument("--cim-sample-number", type=int, default=2000)
    train.add_argument("--cim-max-spins", type=int, choices=(550, 1000), default=550)
    train.add_argument(
        "--cim-task-mode", choices=("sampling", "optimization"), default="sampling"
    )
    train.add_argument("--kaiwu-project-no")
    train.add_argument("--poll-seconds", type=float, default=5.0)
    train.add_argument("--timeout-seconds", type=float, default=1800.0)
    train.add_argument("--task-prefix", default="cram4x4_neg")
    train.add_argument("--maximum-submission-factor", type=int, default=4)
    train.add_argument("--maximum-quantization-resamples", type=int, default=20)
    train.add_argument("--max-remote-tasks", type=int, default=64)
    train.add_argument(
        "--no-canonicalize-gauge",
        action="store_false",
        dest="canonicalize_gauge",
        help="compile raw K/B gauge for penalty/gauge calibration experiments",
    )
    train.add_argument(
        "--confirm-remote",
        action="store_true",
        help="confirm that Kaiwu mode may consume remote Sampling quota",
    )
    train.set_defaults(function=command_train)

    dry = subcommands.add_parser("kaiwu-dry-run", help="compile one perturbed block without network")
    dry.add_argument("--seed", type=int, default=0)
    dry.add_argument("--gamma", type=float, default=1.0)
    dry.add_argument("--onehot-penalty", type=float, default=4.0)
    dry.add_argument("--matrix-scale", type=float, default=16.0)
    dry.add_argument("--unary-scale", type=float, default=0.2)
    dry.add_argument("--pairwise-scale", type=float, default=0.9)
    dry.add_argument("--perturbations", type=int, default=64)
    dry.add_argument(
        "--max-spins",
        "--cim-max-spins",
        dest="max_spins",
        type=int,
        choices=(550, 1000),
        default=550,
    )
    dry.set_defaults(function=command_kaiwu_dry_run)

    solve = subcommands.add_parser(
        "solve",
        help="solve one 4x4 puzzle with focused Gibbs, conditional Gibbs, or global CIM sampling",
    )
    solve.add_argument(
        "--method", choices=("focused", "gibbs", "cim"), default="focused"
    )
    solve.add_argument("--puzzle", default=DEFAULT_PUZZLE)
    solve.add_argument("--checkpoint")
    solve.add_argument("--gamma", type=float, default=3.0)
    solve.add_argument("--samples", type=int, default=256)
    solve.add_argument("--temperature", type=float, default=0.2)
    solve.add_argument("--chains", type=int, default=32)
    solve.add_argument("--burn-in-sweeps", type=int, default=30)
    solve.add_argument("--thinning-sweeps", type=int, default=1)
    solve.add_argument("--seed", type=int, default=0)
    solve.add_argument("--max-moves", type=int, default=20_000)
    solve.add_argument("--high-temperature-scale", type=float, default=0.40)
    solve.add_argument("--low-temperature-scale", type=float, default=0.31)
    solve.add_argument("--focus-scale", type=float, default=0.45)
    solve.add_argument("--temperature-period", type=int, default=65_536)
    solve.add_argument("--energy-tolerance", type=float, default=1e-9)
    solve.add_argument("--exact-refresh", type=int, default=2_048)
    solve.add_argument("--onehot-penalty", type=float, default=4.0)
    solve.add_argument("--matrix-scale", type=float, default=16.0)
    solve.add_argument("--unary-scale", type=float, default=0.2)
    solve.add_argument("--pairwise-scale", type=float, default=0.9)
    solve.add_argument("--cim-sample-number", type=int, default=10)
    solve.add_argument(
        "--max-physical-spins",
        "--cim-max-spins",
        dest="max_physical_spins",
        type=int,
        choices=(550, 1000),
        default=550,
    )
    solve.add_argument(
        "--cim-task-mode", choices=("sampling", "optimization"), default="sampling"
    )
    solve.add_argument("--kaiwu-project-no")
    solve.add_argument("--maximum-submission-factor", type=int, default=4)
    solve.add_argument("--maximum-quantization-resamples", type=int, default=20)
    solve.add_argument("--max-remote-tasks", type=int, default=8)
    solve.add_argument("--poll-seconds", type=float, default=5.0)
    solve.add_argument("--timeout-seconds", type=float, default=1800.0)
    solve.add_argument("--task-prefix", default="cram4x4_solve")
    solve.add_argument(
        "--kaiwu-checkpoint-dir", default="outputs/kaiwu_inference_checkpoints"
    )
    solve.add_argument(
        "--no-canonicalize-gauge",
        action="store_false",
        dest="canonicalize_gauge",
        help="compile the raw K/B gauge for controlled calibration experiments",
    )
    solve.add_argument(
        "--confirm-remote",
        action="store_true",
        help="confirm that CIM inference may consume remote Sampling quota",
    )
    solve.set_defaults(function=command_solve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.function(args))
    except (ValueError, OverflowError) as error:
        parser.error(str(error))
        return 2
