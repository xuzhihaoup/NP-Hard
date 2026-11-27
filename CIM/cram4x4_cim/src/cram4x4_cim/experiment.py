"""Reusable orchestration for the 4x4 focused-Gibbs/CIM A/B experiment.

This module intentionally does not construct a networked Kaiwu backend.  Method
B receives a sampler through dependency injection, so a caller can use a pure
software sampler, a CIM simulator, or an explicitly configured real backend.
The provenance label is mandatory and is carried into every JSON/CSV/Markdown
artifact; simulated evidence can therefore never silently appear as hardware
evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .energy import CategoricalEnergy
from .evaluation import (
    EvaluationBundle,
    PuzzleSuite,
    SolverSpec,
    evaluate_solver,
    generate_unique_puzzle_suite,
)
from .focused_search import (
    FocusedGibbsCalibration,
    FocusedGibbsConfig,
    calibrate_focused_gibbs,
    focused_gibbs_solve,
)
from .inference import solve_conditionally
from .reporting import write_evaluation_artifacts
from .sampling import NegativePhaseSampler
from .sudoku import N_CELLS, N_VALUES, enumerate_solutions


ABEvidenceKind = Literal["software", "cim-simulator", "real-cim"]
_B_EVIDENCE_KINDS = {"software", "cim-simulator", "real-cim"}


def _validate_energy(energy: CategoricalEnergy) -> None:
    if not isinstance(energy, CategoricalEnergy):
        raise TypeError("energy must be a CategoricalEnergy")
    if energy.n_variables != N_CELLS or energy.n_values != N_VALUES:
        raise ValueError("A/B Sudoku evaluation requires a 16-variable, 4-value energy")


def _b_display_name(evidence: ABEvidenceKind) -> str:
    if evidence == "software":
        return "B Global sampling (software)"
    if evidence == "cim-simulator":
        return "B CIM global sampling (simulator)"
    return "B CIM global sampling (real hardware)"


def run_ab_evaluation(
    energy: CategoricalEnergy,
    b_sampler: NegativePhaseSampler,
    *,
    b_backend: str,
    b_evidence: ABEvidenceKind,
    suite: PuzzleSuite | None = None,
    puzzle_count: int = 32,
    target_clues: int = 6,
    suite_seed: int = 0,
    evaluation_seed: int = 0,
    reference_states: np.ndarray | None = None,
    focused_calibration: FocusedGibbsCalibration | None = None,
    focused_config: FocusedGibbsConfig = FocusedGibbsConfig(),
    b_samples: int = 64,
    b_temperature: float = 1.0,
    context: Mapping[str, Any] | None = None,
    notes: Sequence[str] = (),
    raise_errors: bool = False,
) -> EvaluationBundle:
    """Evaluate methods A and B on exactly the same verified unique puzzles.

    Method A is the original-style clamped focused-Gibbs search.  Method B
    eliminates clue variables exactly, asks ``b_sampler`` for full assignments
    of all remaining categorical variables, reconstructs each board, and picks
    the lowest-energy valid sample when one exists.

    ``b_evidence`` is deliberately required.  Use ``software`` for a normal
    CPU/GPU sampler, ``cim-simulator`` for a simulated CIM response, and
    ``real-cim`` only when ``b_sampler`` actually submits to CIM hardware.
    This module performs no SDK import or credential lookup.  Any external I/O
    is exclusively the responsibility of the explicitly injected sampler.
    """

    _validate_energy(energy)
    if not b_backend or not str(b_backend).strip():
        raise ValueError("b_backend must explicitly identify the injected backend")
    if b_evidence not in _B_EVIDENCE_KINDS:
        raise ValueError(
            "b_evidence must be one of: software, cim-simulator, real-cim"
        )
    if b_samples < 1:
        raise ValueError("b_samples must be positive")
    if b_temperature <= 0 or not np.isfinite(b_temperature):
        raise ValueError("b_temperature must be finite and positive")
    focused_config.validate()

    if suite is None:
        selected_suite = generate_unique_puzzle_suite(
            count=puzzle_count,
            target_clues=target_clues,
            seed=suite_seed,
        )
    else:
        if not isinstance(suite, PuzzleSuite):
            raise TypeError("suite must be a PuzzleSuite")
        selected_suite = suite

    references = (
        enumerate_solutions()
        if reference_states is None
        else np.asarray(reference_states, dtype=np.int64)
    )
    if (
        references.ndim != 2
        or references.shape[1] != N_CELLS
        or len(references) == 0
        or np.any((references < 0) | (references >= N_VALUES))
    ):
        raise ValueError("reference_states must have nonempty shape (batch, 16) in 0..3")
    calibration = focused_calibration or calibrate_focused_gibbs(
        energy, references
    )

    # ``evaluate_solver`` supplies a deterministic, distinct seed per case.
    # Replacing the frozen config avoids accidentally evaluating every puzzle
    # with the same random trajectory.
    def focused_solver(puzzle: np.ndarray, case_seed: int) -> object:
        config = replace(focused_config, seed=case_seed)
        return focused_gibbs_solve(energy, puzzle, calibration, config)

    def global_sampler_solver(puzzle: np.ndarray, case_seed: int) -> object:
        return solve_conditionally(
            energy,
            puzzle,
            b_sampler,
            n_samples=b_samples,
            temperature=b_temperature,
            seed=case_seed,
        )

    focused_spec = SolverSpec(
        method_id="a_focused_gibbs",
        display_name="A Focused Gibbs",
        backend="numpy",
        evidence="software",
        parameters={
            "config": asdict(focused_config),
            "calibration": asdict(calibration),
            "reference_state_count": int(len(references)),
        },
    )
    global_spec = SolverSpec(
        method_id="b_global_sampling",
        display_name=_b_display_name(b_evidence),
        backend=str(b_backend).strip(),
        evidence=b_evidence,
        parameters={
            "samples_per_puzzle": int(b_samples),
            "temperature": float(b_temperature),
            "conditional_clue_elimination": True,
            "sampler_class": type(b_sampler).__name__,
        },
    )
    focused_run = evaluate_solver(
        selected_suite,
        focused_spec,
        focused_solver,
        seed=evaluation_seed,
        raise_errors=raise_errors,
    )
    global_run = evaluate_solver(
        selected_suite,
        global_spec,
        global_sampler_solver,
        seed=evaluation_seed,
        raise_errors=raise_errors,
    )

    experiment_context: dict[str, Any] = {
        "experiment": {
            "comparison": "same-suite A/B",
            "energy_variables": energy.n_variables,
            "energy_values": energy.n_values,
            "energy_pair_terms": int(len(energy.pairs)),
            "evaluation_seed": int(evaluation_seed),
            "method_a": "clamped focused Gibbs",
            "method_b": "exact clue elimination + injected global sampler",
            "b_evidence": b_evidence,
        }
    }
    if context is not None:
        for key, value in context.items():
            if key == "experiment":
                raise ValueError("context key 'experiment' is reserved")
            experiment_context[str(key)] = value

    return EvaluationBundle(
        selected_suite,
        (focused_run, global_run),
        context=experiment_context,
        notes=tuple(str(note) for note in notes),
    )


def run_ab_evaluation_and_write(
    energy: CategoricalEnergy,
    b_sampler: NegativePhaseSampler,
    output_dir: str | Path,
    *,
    title: str = "4×4 CRAM 推理 A/B 实验报告",
    **evaluation_kwargs: Any,
) -> tuple[EvaluationBundle, dict[str, Path]]:
    """Run :func:`run_ab_evaluation` and atomically write JSON/CSV/Markdown."""

    bundle = run_ab_evaluation(energy, b_sampler, **evaluation_kwargs)
    paths = write_evaluation_artifacts(bundle, output_dir, title=title)
    return bundle, paths


__all__ = [
    "ABEvidenceKind",
    "run_ab_evaluation",
    "run_ab_evaluation_and_write",
]
