#!/usr/bin/env python3
"""Offline calibration of factor-Gumbel scales by exact 4096-state MAP.

This script deliberately does *not* call Kaiwu or any other sampler.  It loads
the frozen three-free-cell CRAM fixture, compiles the same canonical one-hot
Ising model used by the CIM path, enumerates every one of its 2**12 binary
states, and evaluates factor perturb-and-MAP exactly in software.

Each perturbation receives one vote: two Gumbels per unary spin factor and four
Gumbels per pair factor are drawn independently, the exact minimum over all
4096 states is found, and that state increments the histogram once.  Candidate
scale pairs share the same random perturbations, which makes their comparison
less noisy.  Separate seeds are used for scale search and final validation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from cram4x4_cim.encoding import categorical_to_qubo, qubo_to_ising
from cram4x4_cim.energy import CRAM4x4
from cram4x4_cim.sudoku import is_valid_solution, parse_puzzle


EXPECTED_CHECKPOINT_SHA256 = (
    "a3b401500275522f415877d05c69d2c8a3db101607450809ff1d43ce75eef169"
)
EXPECTED_FIXTURE_SHA256 = (
    "969a1ecb4410ea2f230d8d95de6539624482c1080e0b8d6b42f59e054911fc3d"
)
FREE_CELLS = np.asarray([1, 2, 3], dtype=np.int64)
LEGACY_SCALE = (0.2, 0.9)
RECOMMENDED_SCALE = (0.225, 0.725)


@dataclass(frozen=True, order=True)
class ScalePair:
    unary: float
    pairwise: float

    def __post_init__(self) -> None:
        if (
            self.unary < 0
            or self.pairwise < 0
            or not np.isfinite(self.unary)
            or not np.isfinite(self.pairwise)
        ):
            raise ValueError("factor-Gumbel scales must be finite and nonnegative")

    @property
    def label(self) -> str:
        return f"u{self.unary:g}_p{self.pairwise:g}"


@dataclass(frozen=True)
class ExactProblem:
    """Complete binary state space and its unperturbed Boltzmann target."""

    spins: np.ndarray
    pair_features: np.ndarray
    pair_left: np.ndarray
    pair_right: np.ndarray
    base_energies: np.ndarray
    target_probabilities: np.ndarray
    onehot_valid: np.ndarray
    temperature: float
    free_cells: np.ndarray
    target_board: np.ndarray

    def __post_init__(self) -> None:
        spins = np.asarray(self.spins, dtype=np.float64)
        pair_features = np.asarray(self.pair_features, dtype=np.float64)
        pair_left = np.asarray(self.pair_left, dtype=np.int64)
        pair_right = np.asarray(self.pair_right, dtype=np.int64)
        base = np.asarray(self.base_energies, dtype=np.float64)
        target = np.asarray(self.target_probabilities, dtype=np.float64)
        onehot = np.asarray(self.onehot_valid, dtype=bool)
        if spins.ndim != 2 or len(spins) != 1 << spins.shape[1]:
            raise ValueError("spins must enumerate exactly all 2**n binary states")
        if not np.all((spins == -1) | (spins == 1)):
            raise ValueError("spins must contain only -1/+1")
        if pair_left.shape != pair_right.shape or pair_features.shape != (
            len(spins),
            len(pair_left),
        ):
            raise ValueError("pair feature arrays are misaligned")
        if base.shape != (len(spins),) or target.shape != base.shape:
            raise ValueError("energy/probability arrays are misaligned")
        if onehot.shape != base.shape:
            raise ValueError("onehot mask is misaligned")
        if not np.isclose(target.sum(), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("target probabilities must sum to one")
        if self.temperature <= 0 or not np.isfinite(self.temperature):
            raise ValueError("temperature must be finite and positive")
        for value in (
            spins,
            pair_features,
            pair_left,
            pair_right,
            base,
            target,
            onehot,
            self.free_cells,
            self.target_board,
        ):
            value.setflags(write=False)
        object.__setattr__(self, "spins", spins)
        object.__setattr__(self, "pair_features", pair_features)
        object.__setattr__(self, "pair_left", pair_left)
        object.__setattr__(self, "pair_right", pair_right)
        object.__setattr__(self, "base_energies", base)
        object.__setattr__(self, "target_probabilities", target)
        object.__setattr__(self, "onehot_valid", onehot)

    @property
    def n_spins(self) -> int:
        return int(self.spins.shape[1])

    @property
    def state_count(self) -> int:
        return int(len(self.spins))


@dataclass(frozen=True)
class FactorCoefficients:
    """Unit-scale Ising coefficient deltas for a batch of perturbations."""

    unary_bias: np.ndarray
    pair_bias: np.ndarray
    pair_coupling: np.ndarray


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes(order="C")).hexdigest()


def _standard_gumbel(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    uniform = np.clip(rng.random(shape), 1e-12, 1.0 - 1e-12)
    return -np.log(-np.log(uniform))


def draw_unit_factor_coefficients(
    n_spins: int,
    batch_size: int,
    rng: np.random.Generator,
) -> FactorCoefficients:
    """Draw the unit unary and normalized unit pair perturbation coefficients.

    The pair factor scale is divided by ``sqrt(n_spins - 1)``, exactly as in
    :func:`cram4x4_cim.kaiwu_backend.perturb_ising_factors`.  Unary and pair
    contributions stay separate so their two candidate scales are not mixed.
    """

    if n_spins < 1 or batch_size < 1:
        raise ValueError("n_spins and batch_size must be positive")
    plus = _standard_gumbel((batch_size, n_spins), rng)
    minus = _standard_gumbel((batch_size, n_spins), rng)
    unary_bias = 0.5 * (plus - minus)

    pair_left, pair_right = np.triu_indices(n_spins, 1)
    pair_bias = np.zeros((batch_size, n_spins), dtype=np.float64)
    pair_coupling = np.zeros((batch_size, len(pair_left)), dtype=np.float64)
    if n_spins > 1:
        four = _standard_gumbel((batch_size, len(pair_left), 4), rng)
        four /= np.sqrt(n_spins - 1)
        pp, pm, mp, mm = (four[:, :, index] for index in range(4))
        left_linear = (pp + pm - mp - mm) / 4.0
        right_linear = (pp - pm + mp - mm) / 4.0
        pair_coupling[:] = (pp - pm - mp + mm) / 4.0
        # There are only 66 edges in the audited 12-spin problem.  An explicit
        # loop avoids NumPy advanced-index accumulation surprises and is cheap.
        for edge, (left, right) in enumerate(zip(pair_left, pair_right)):
            pair_bias[:, left] += left_linear[:, edge]
            pair_bias[:, right] += right_linear[:, edge]
    return FactorCoefficients(unary_bias, pair_bias, pair_coupling)


def factor_reward_tables(
    problem: ExactProblem,
    coefficients: FactorCoefficients,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unary and pair rewards for every perturbation/state combination."""

    unary_bias = np.asarray(coefficients.unary_bias, dtype=np.float64)
    pair_bias = np.asarray(coefficients.pair_bias, dtype=np.float64)
    pair_coupling = np.asarray(coefficients.pair_coupling, dtype=np.float64)
    if unary_bias.ndim != 2 or unary_bias.shape[1] != problem.n_spins:
        raise ValueError("unary coefficient width does not match the problem")
    if pair_bias.shape != unary_bias.shape:
        raise ValueError("pair-induced bias shape does not match unary bias")
    if pair_coupling.shape != (len(unary_bias), len(problem.pair_left)):
        raise ValueError("pair coupling shape does not match pair features")
    unary_reward = unary_bias @ problem.spins.T
    pair_reward = pair_bias @ problem.spins.T
    pair_reward += pair_coupling @ problem.pair_features.T
    return unary_reward, pair_reward


def _softmax_negative_energy(energies: np.ndarray, temperature: float) -> np.ndarray:
    logits = -np.asarray(energies, dtype=np.float64) / float(temperature)
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()
    return probabilities


def _enumerate_spins(n_spins: int) -> np.ndarray:
    if not 1 <= n_spins <= 16:
        raise ValueError("exact calibration supports 1..16 spins")
    state_ids = np.arange(1 << n_spins, dtype=np.uint32)
    shifts = np.arange(n_spins - 1, -1, -1, dtype=np.uint32)
    bits = ((state_ids[:, None] >> shifts) & 1).astype(np.int8)
    return (2 * bits - 1).astype(np.float64)


def load_exact_problem(
    checkpoint: Path,
    fixture: Path,
    *,
    onehot_penalty: float = 8.0,
    temperature: float = 1.0,
    verify_hashes: bool = True,
) -> ExactProblem:
    """Load the frozen three-free-cell fixture and enumerate all 4096 states."""

    if onehot_penalty <= 0 or not np.isfinite(onehot_penalty):
        raise ValueError("onehot_penalty must be finite and positive")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    checkpoint_sha = _sha256_file(checkpoint)
    fixture_sha = _sha256_file(fixture)
    if verify_hashes and checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint SHA-256 mismatch: {checkpoint_sha}")
    if verify_hashes and fixture_sha != EXPECTED_FIXTURE_SHA256:
        raise RuntimeError(f"fixture SHA-256 mismatch: {fixture_sha}")

    fixture_payload = json.loads(fixture.read_text(encoding="utf-8"))
    records = fixture_payload.get("results")
    if not isinstance(records, list) or len(records) != 1:
        raise RuntimeError("fixture must contain exactly one result")
    record = records[0]
    if not isinstance(record, dict) or not isinstance(record.get("target"), str):
        raise RuntimeError("fixture result lacks a target board")
    target_board = parse_puzzle(record["target"])
    if not is_valid_solution(target_board):
        raise RuntimeError("fixture target is not a valid 4x4 Sudoku solution")

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "K" not in payload or "B" not in payload:
        raise RuntimeError("checkpoint does not contain K/B tensors")
    model = CRAM4x4()
    with torch.no_grad():
        model.K.copy_(payload["K"])
        model.B.copy_(payload["B"])

    clues = target_board.copy()
    clues[FREE_CELLS] = -1
    reduced, free_cells = model.to_categorical().reduce_clues(clues)
    if not np.array_equal(free_cells, FREE_CELLS):
        raise RuntimeError("unexpected free-cell ordering")
    canonical = reduced.canonicalized()
    ising = qubo_to_ising(categorical_to_qubo(canonical, onehot_penalty))
    if ising.n_spins != 12:
        raise RuntimeError(f"expected a 12-spin reduced model, got {ising.n_spins}")

    spins = _enumerate_spins(ising.n_spins)
    pair_left, pair_right = np.triu_indices(ising.n_spins, 1)
    pair_features = spins[:, pair_left] * spins[:, pair_right]
    base_energies = np.asarray(ising.energy(spins), dtype=np.float64)
    target_probabilities = _softmax_negative_energy(base_energies, temperature)
    bits = ((spins + 1.0) / 2.0).astype(np.int8)
    onehot_valid = np.all(
        bits.reshape(len(bits), len(FREE_CELLS), 4).sum(axis=2) == 1,
        axis=1,
    )
    return ExactProblem(
        spins=spins,
        pair_features=pair_features,
        pair_left=pair_left,
        pair_right=pair_right,
        base_energies=base_energies,
        target_probabilities=target_probabilities,
        onehot_valid=onehot_valid,
        temperature=float(temperature),
        free_cells=free_cells.copy(),
        target_board=target_board.copy(),
    )


def _distribution_metrics(problem: ExactProblem, counts: np.ndarray) -> dict[str, Any]:
    values = np.asarray(counts, dtype=np.int64)
    if values.shape != (problem.state_count,) or np.any(values < 0) or values.sum() < 1:
        raise ValueError("counts must be a nonempty state histogram")
    empirical = values.astype(np.float64) / values.sum()
    target = problem.target_probabilities
    mixture = 0.5 * (empirical + target)
    empirical_positive = empirical > 0
    js = 0.5 * float(
        np.sum(empirical[empirical_positive] * np.log(
            empirical[empirical_positive] / mixture[empirical_positive]
        ))
    )
    js += 0.5 * float(np.sum(target * np.log(target / mixture)))
    return {
        "votes": int(values.sum()),
        "observed_state_count": int(np.count_nonzero(values)),
        "total_variation": float(0.5 * np.abs(empirical - target).sum()),
        "jensen_shannon_nats": js,
        "empirical_onehot_mass": float(empirical[problem.onehot_valid].sum()),
        "target_onehot_mass": float(target[problem.onehot_valid].sum()),
        "maximum_empirical_probability": float(empirical.max()),
        "histogram_sha256": _sha256_array(values),
    }


def run_scale_trials(
    problem: ExactProblem,
    scales: Sequence[ScalePair],
    *,
    n_perturbations: int,
    seed: int,
    batch_size: int = 128,
) -> list[dict[str, Any]]:
    """Evaluate all scale pairs using common random perturbations."""

    candidates = list(dict.fromkeys(scales))
    if not candidates:
        raise ValueError("at least one scale pair is required")
    if n_perturbations < 1 or batch_size < 1:
        raise ValueError("n_perturbations and batch_size must be positive")
    rng = np.random.default_rng(seed)
    counts = np.zeros((len(candidates), problem.state_count), dtype=np.int64)
    for start in range(0, n_perturbations, batch_size):
        current = min(batch_size, n_perturbations - start)
        coefficients = draw_unit_factor_coefficients(problem.n_spins, current, rng)
        unary_reward, pair_reward = factor_reward_tables(problem, coefficients)
        for index, scale in enumerate(candidates):
            # Existing CIM sampling multiplies nominal perturbation scale by T.
            perturbed = (
                problem.base_energies[None, :]
                - problem.temperature * scale.unary * unary_reward
            )
            perturbed -= problem.temperature * scale.pairwise * pair_reward
            winners = np.argmin(perturbed, axis=1)
            counts[index] += np.bincount(winners, minlength=problem.state_count)

    results: list[dict[str, Any]] = []
    for scale, histogram in zip(candidates, counts):
        results.append(
            {
                "label": scale.label,
                "unary_scale": scale.unary,
                "pairwise_scale": scale.pairwise,
                "effective_unary_scale": scale.unary * problem.temperature,
                "effective_pairwise_scale": scale.pairwise * problem.temperature,
                **_distribution_metrics(problem, histogram),
            }
        )
    return results


def _parse_grid(text: str) -> list[float]:
    try:
        values = [float(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("grid must be comma-separated floats") from error
    if not values or any(value < 0 or not np.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError("grid values must be finite and nonnegative")
    return list(dict.fromkeys(values))


def _parse_seeds(text: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if not values:
        raise argparse.ArgumentTypeError("at least one validation seed is required")
    return list(dict.fromkeys(values))


def _aggregate_validation(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([row["total_variation"] for row in rows], dtype=np.float64)
    js = np.asarray([row["jensen_shannon_nats"] for row in rows], dtype=np.float64)
    return {
        "replicates": int(len(rows)),
        "total_variation_mean": float(values.mean()),
        "total_variation_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "total_variation_min": float(values.min()),
        "total_variation_max": float(values.max()),
        "jensen_shannon_nats_mean": float(js.mean()),
        "jensen_shannon_nats_std": float(js.std(ddof=1)) if len(js) > 1 else 0.0,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot JSON-encode {type(value).__name__}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _find_result(rows: Iterable[dict[str, Any]], scale: ScalePair) -> dict[str, Any]:
    for row in rows:
        if (
            row["unary_scale"] == scale.unary
            and row["pairwise_scale"] == scale.pairwise
        ):
            return row
    raise KeyError(scale)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/train-cim-allrows-lr030-sweep-20261129a/model.pt"),
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/factor-gumbel-scale-calibration-20261202a/results.json"),
    )
    parser.add_argument("--onehot-penalty", type=float, default=8.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--search-seed", type=int, default=20261202)
    parser.add_argument("--search-perturbations", type=int, default=10_000)
    parser.add_argument(
        "--validation-seeds",
        type=_parse_seeds,
        default=_parse_seeds("20261203,20261204,20261205,20261206"),
    )
    parser.add_argument("--validation-perturbations", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--unary-grid",
        type=_parse_grid,
        default=_parse_grid("0.15,0.2,0.225,0.25,0.3,0.4"),
    )
    parser.add_argument(
        "--pairwise-grid",
        type=_parse_grid,
        default=_parse_grid("0.55,0.6,0.65,0.7,0.725,0.75,0.8,0.9"),
    )
    parser.add_argument(
        "--allow-unverified-inputs",
        action="store_true",
        help="allow checkpoint/fixture hashes other than the audited frozen inputs",
    )
    parser.add_argument(
        "--no-require-improvement",
        action="store_true",
        help="write results even if the recommended scale does not beat the legacy scale",
    )
    args = parser.parse_args()
    if args.search_perturbations < 1 or args.validation_perturbations < 1:
        parser.error("perturbation counts must be positive")
    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    problem = load_exact_problem(
        args.checkpoint,
        args.fixture,
        onehot_penalty=args.onehot_penalty,
        temperature=args.temperature,
        verify_hashes=not args.allow_unverified_inputs,
    )
    legacy = ScalePair(*LEGACY_SCALE)
    recommended = ScalePair(*RECOMMENDED_SCALE)
    search_scales = [
        ScalePair(unary, pairwise)
        for unary in args.unary_grid
        for pairwise in args.pairwise_grid
    ]
    search_scales = list(dict.fromkeys([*search_scales, legacy, recommended]))
    search_results = run_scale_trials(
        problem,
        search_scales,
        n_perturbations=args.search_perturbations,
        seed=args.search_seed,
        batch_size=args.batch_size,
    )
    search_results.sort(key=lambda row: (row["total_variation"], row["label"]))

    validation: list[dict[str, Any]] = []
    for seed in args.validation_seeds:
        trial = run_scale_trials(
            problem,
            [legacy, recommended],
            n_perturbations=args.validation_perturbations,
            seed=seed,
            batch_size=args.batch_size,
        )
        old = _find_result(trial, legacy)
        new = _find_result(trial, recommended)
        validation.append(
            {
                "seed": seed,
                "legacy": old,
                "recommended": new,
                "total_variation_improvement": (
                    old["total_variation"] - new["total_variation"]
                ),
                "recommended_better": (
                    new["total_variation"] < old["total_variation"]
                ),
            }
        )
    legacy_summary = _aggregate_validation([row["legacy"] for row in validation])
    recommended_summary = _aggregate_validation(
        [row["recommended"] for row in validation]
    )
    verified_every_seed = all(row["recommended_better"] for row in validation)
    verified_mean = (
        recommended_summary["total_variation_mean"]
        < legacy_summary["total_variation_mean"]
    )

    target = problem.target_probabilities
    positive = target > 0
    payload = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "offline_exact_factor_gumbel_scale_calibration",
        "hardware_calls": 0,
        "configuration": {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": _sha256_file(args.checkpoint),
            "fixture": str(args.fixture),
            "fixture_sha256": _sha256_file(args.fixture),
            "hashes_verified": not args.allow_unverified_inputs,
            "free_cells": problem.free_cells.tolist(),
            "target_board": "".join(str(int(value) + 1) for value in problem.target_board),
            "onehot_penalty": args.onehot_penalty,
            "temperature": args.temperature,
            "canonicalize_gauge": True,
            "state_space": "all binary states, including invalid one-hot states",
            "state_count": problem.state_count,
            "logical_spins": problem.n_spins,
            "pair_factors": int(len(problem.pair_left)),
            "pair_factor_normalization": "1/sqrt(n_spins-1)",
            "vote_policy": "one exact software MAP winner per independent perturbation",
            "search_seed": args.search_seed,
            "search_perturbations": args.search_perturbations,
            "validation_seeds": args.validation_seeds,
            "validation_perturbations_per_seed": args.validation_perturbations,
            "batch_size": args.batch_size,
            "legacy_scale": {"unary": legacy.unary, "pairwise": legacy.pairwise},
            "recommended_scale": {
                "unary": recommended.unary,
                "pairwise": recommended.pairwise,
            },
        },
        "exact_target": {
            "probability_sha256": _sha256_array(target),
            "energy_sha256": _sha256_array(problem.base_energies),
            "onehot_valid_state_count": int(problem.onehot_valid.sum()),
            "onehot_probability_mass": float(target[problem.onehot_valid].sum()),
            "entropy_nats": float(-np.sum(target[positive] * np.log(target[positive]))),
            "inverse_simpson_state_count": float(1.0 / np.square(target).sum()),
        },
        "search": {
            "candidate_count": len(search_results),
            "results_ranked_by_total_variation": search_results,
            "best": search_results[0],
        },
        "independent_validation": {
            "replicates": validation,
            "legacy_summary": legacy_summary,
            "recommended_summary": recommended_summary,
            "mean_total_variation_improvement": (
                legacy_summary["total_variation_mean"]
                - recommended_summary["total_variation_mean"]
            ),
            "recommended_better_on_every_seed": verified_every_seed,
            "recommended_better_by_mean": verified_mean,
            "verified": verified_every_seed and verified_mean,
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "script": str(Path(__file__).resolve()),
            "script_sha256": _sha256_file(Path(__file__).resolve()),
            "command": " ".join(sys.argv),
        },
    }
    _write_json(args.output, payload)
    validation_payload = payload["independent_validation"]
    print(f"wrote {args.output}")
    print(
        "legacy mean TV="
        f"{legacy_summary['total_variation_mean']:.6f}; "
        "recommended mean TV="
        f"{recommended_summary['total_variation_mean']:.6f}; "
        "improvement="
        f"{validation_payload['mean_total_variation_improvement']:.6f}"
    )
    if not validation_payload["verified"] and not args.no_require_improvement:
        raise RuntimeError(
            "recommended scale did not beat the legacy scale on every validation seed"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
