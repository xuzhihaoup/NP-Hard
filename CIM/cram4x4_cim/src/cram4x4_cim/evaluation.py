"""Deterministic puzzle suites and method-neutral inference evaluation.

The evaluator deliberately checks returned boards itself.  In particular, a
solver's own ``valid`` flag is recorded only as a diagnostic and is never used
to decide whether a case succeeded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import time
from typing import Any, Literal

import numpy as np

from .sudoku import (
    N_CELLS,
    enumerate_solutions,
    is_consistent_partial,
    is_valid_solution,
    solutions_matching,
)


EvidenceKind = Literal["software", "real-cim", "cim-simulator", "mock"]
_EVIDENCE_KINDS = {"software", "real-cim", "cim-simulator", "mock"}


def compact_board(board: np.ndarray) -> str:
    """Return a compact, human-readable 16-character board representation."""

    values = np.asarray(board, dtype=np.int64).reshape(-1)
    if values.shape != (N_CELLS,) or np.any((values < -1) | (values > 3)):
        raise ValueError("board must contain 16 values in -1..3")
    return "".join("." if value < 0 else str(int(value) + 1) for value in values)


@dataclass(frozen=True)
class PuzzleCase:
    """One independently verified unique-solution inference case."""

    case_id: str
    puzzle: np.ndarray
    solution: np.ndarray
    solution_index: int

    def __post_init__(self) -> None:
        puzzle = np.array(self.puzzle, dtype=np.int64, copy=True).reshape(-1)
        solution = np.array(self.solution, dtype=np.int64, copy=True).reshape(-1)
        if not self.case_id:
            raise ValueError("case_id must not be empty")
        if puzzle.shape != (N_CELLS,) or solution.shape != (N_CELLS,):
            raise ValueError("puzzle and solution must each contain 16 cells")
        if not is_consistent_partial(puzzle):
            raise ValueError("puzzle clues are inconsistent")
        if not is_valid_solution(solution, puzzle):
            raise ValueError("solution is invalid or does not preserve the clues")
        matches = solutions_matching(puzzle, limit=2)
        if len(matches) != 1 or not np.array_equal(matches[0], solution):
            raise ValueError("PuzzleCase requires exactly one verified solution")
        if self.solution_index < 0:
            raise ValueError("solution_index must be nonnegative")
        puzzle.setflags(write=False)
        solution.setflags(write=False)
        object.__setattr__(self, "puzzle", puzzle)
        object.__setattr__(self, "solution", solution)

    @property
    def clues(self) -> int:
        return int(np.count_nonzero(self.puzzle >= 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "puzzle": compact_board(self.puzzle),
            "solution": compact_board(self.solution),
            "solution_index": self.solution_index,
            "clues": self.clues,
            "verified_solution_count": 1,
        }


@dataclass(frozen=True)
class PuzzleSuite:
    """A deterministic collection used unchanged for every compared method."""

    suite_id: str
    seed: int
    target_clues: int
    cases: tuple[PuzzleCase, ...]

    def __post_init__(self) -> None:
        cases = tuple(self.cases)
        if not self.suite_id or not cases:
            raise ValueError("suite_id and at least one case are required")
        if not 1 <= self.target_clues <= N_CELLS:
            raise ValueError("target_clues must be in 1..16")
        identifiers = [case.case_id for case in cases]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("case identifiers must be unique")
        if any(case.clues != self.target_clues for case in cases):
            raise ValueError("every case must have exactly target_clues clues")
        object.__setattr__(self, "cases", cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "seed": self.seed,
            "target_clues": self.target_clues,
            "case_count": len(self.cases),
            "all_cases_verified_unique": True,
            "cases": [case.to_dict() for case in self.cases],
        }


def generate_unique_puzzle_suite(
    *,
    count: int = 32,
    target_clues: int = 6,
    seed: int = 0,
    suite_id: str | None = None,
) -> PuzzleSuite:
    """Greedily remove clues while retaining exactly one exhaustive solution.

    All 288 complete boards and every uniqueness check are exact, not sampled.
    A target of six clues is guaranteed to work for all 288 solutions with this
    construction; lower targets may yield fewer candidates and therefore raise
    a clear error if ``count`` is too large.
    """

    if count < 1 or count > 288:
        raise ValueError("count must be in 1..288")
    if not 1 <= target_clues <= N_CELLS:
        raise ValueError("target_clues must be in 1..16")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    solutions = enumerate_solutions()
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(solutions))
    cases: list[PuzzleCase] = []
    for solution_index_raw in order:
        solution_index = int(solution_index_raw)
        solution = solutions[solution_index]
        puzzle = solution.copy()
        for cell_raw in rng.permutation(N_CELLS):
            if np.count_nonzero(puzzle >= 0) <= target_clues:
                break
            cell = int(cell_raw)
            previous = int(puzzle[cell])
            puzzle[cell] = -1
            if len(solutions_matching(puzzle, limit=2)) != 1:
                puzzle[cell] = previous
        if np.count_nonzero(puzzle >= 0) != target_clues:
            continue
        case = PuzzleCase(
            case_id=f"puzzle-{len(cases):03d}",
            puzzle=puzzle,
            solution=solution,
            solution_index=solution_index,
        )
        cases.append(case)
        if len(cases) == count:
            break
    if len(cases) != count:
        raise ValueError(
            f"only constructed {len(cases)} unique puzzles with exactly "
            f"{target_clues} clues; requested {count}"
        )
    identifier = suite_id or f"4x4-unique-c{target_clues}-n{count}-s{int(seed)}"
    return PuzzleSuite(identifier, int(seed), target_clues, tuple(cases))


@dataclass(frozen=True)
class SolverSpec:
    """Method identity and provenance used to keep hardware claims honest."""

    method_id: str
    display_name: str
    backend: str
    evidence: EvidenceKind
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.method_id or not self.display_name or not self.backend:
            raise ValueError("method_id, display_name, and backend are required")
        if self.evidence not in _EVIDENCE_KINDS:
            raise ValueError(f"unsupported evidence kind: {self.evidence!r}")
        object.__setattr__(self, "parameters", dict(self.parameters))

    @property
    def is_real_cim(self) -> bool:
        return self.evidence == "real-cim"

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_id": self.method_id,
            "display_name": self.display_name,
            "backend": self.backend,
            "evidence": self.evidence,
            "is_real_cim": self.is_real_cim,
            "parameters": _json_safe(self.parameters),
        }


@dataclass(frozen=True)
class SolverOutcome:
    """Common result adapter returned by an inference callback."""

    board: np.ndarray
    energy: float | None = None
    reported_valid: bool | None = None
    samples: int | None = None
    valid_samples: int | None = None
    work_count: float | None = None
    work_unit: str | None = None
    stopped: bool | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _read_result(result: object, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def normalize_solver_outcome(result: object) -> SolverOutcome:
    """Adapt ``ConditionalResult``, focused-search results, or a result mapping."""

    if isinstance(result, SolverOutcome):
        return result
    board = _read_result(result, "board")
    if board is None:
        raise ValueError("solver result has no board")
    samples = _read_result(result, "samples")
    valid_samples = _read_result(result, "valid_samples")
    moves = _read_result(result, "moves")
    if moves is None:
        moves_per_chain = _read_result(result, "moves_per_chain")
        if moves_per_chain is not None:
            moves = int(np.asarray(moves_per_chain, dtype=np.int64).sum())
    work_count = _read_result(result, "work_count")
    work_unit = _read_result(result, "work_unit")
    if work_count is None and moves is not None:
        work_count, work_unit = float(moves), work_unit or "moves"
    elif work_count is None and samples is not None:
        work_count, work_unit = float(samples), work_unit or "samples"
    metadata = _read_result(result, "metadata")
    if metadata is None:
        metadata = _read_result(result, "diagnostics", {})
    metadata = dict(metadata)
    # Preserve common focused-search audit fields without coupling this module
    # to a particular result dataclass.
    for name in (
        "stop_reason",
        "wrong_stop",
        "energy_certified",
        "selected_chain",
        "iterations",
        "focused_moves_per_chain",
        "fallback_moves_per_chain",
        "initial_energies",
        "final_energies",
        "best_energies",
        "restarts",
        "energy_certificate_rejections",
        "last_temperature",
        "elapsed_seconds",
    ):
        value = _read_result(result, name)
        if value is not None and name not in metadata:
            metadata[name] = value
    return SolverOutcome(
        board=np.asarray(board),
        energy=_read_result(result, "energy"),
        reported_valid=_read_result(result, "valid"),
        samples=None if samples is None else int(samples),
        valid_samples=None if valid_samples is None else int(valid_samples),
        work_count=None if work_count is None else float(work_count),
        work_unit=work_unit,
        stopped=_read_result(result, "stopped"),
        metadata=metadata,
    )


@dataclass(frozen=True)
class EvaluationRecord:
    """One method/case result, containing only serialization-safe fields."""

    method_id: str
    case_id: str
    seed: int
    puzzle: str
    expected_solution: str
    clues: int
    success: bool
    sudoku_valid: bool
    clues_preserved: bool
    exact_solution: bool
    reported_valid: bool | None
    returned_board: str | None
    energy: float | None
    elapsed_seconds: float
    samples: int | None
    valid_samples: int | None
    work_count: float | None
    work_unit: str | None
    stopped: bool | None
    error: str | None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(self.__dict__)


SolverCallback = Callable[[np.ndarray, int], object]


@dataclass(frozen=True)
class EvaluationRun:
    spec: SolverSpec
    records: tuple[EvaluationRecord, ...]

    def __post_init__(self) -> None:
        records = tuple(self.records)
        if not records:
            raise ValueError("an evaluation run must contain at least one record")
        if any(record.method_id != self.spec.method_id for record in records):
            raise ValueError("record method_id does not match SolverSpec")
        object.__setattr__(self, "records", records)

    def summary(self) -> dict[str, Any]:
        records = self.records
        attempted = len(records)
        elapsed = np.asarray([record.elapsed_seconds for record in records])
        energies = [
            record.energy
            for record in records
            if record.success and record.energy is not None
        ]
        samples = [record.samples for record in records if record.samples is not None]
        valid_samples = [
            record.valid_samples
            for record in records
            if record.samples is not None and record.valid_samples is not None
        ]
        work_units = {record.work_unit for record in records if record.work_unit is not None}
        work_count: float | None = None
        work_unit: str | None = None
        if len(work_units) == 1:
            work_unit = next(iter(work_units))
            counts = [record.work_count for record in records if record.work_count is not None]
            work_count = float(sum(counts)) if counts else None
        summary = {
            "method_id": self.spec.method_id,
            "display_name": self.spec.display_name,
            "backend": self.spec.backend,
            "evidence": self.spec.evidence,
            "is_real_cim": self.spec.is_real_cim,
            "attempted": attempted,
            "successes": sum(record.success for record in records),
            "success_rate": sum(record.success for record in records) / attempted,
            "sudoku_valid_rate": sum(record.sudoku_valid for record in records) / attempted,
            "clue_preservation_rate": sum(record.clues_preserved for record in records)
            / attempted,
            "exact_solution_rate": sum(record.exact_solution for record in records) / attempted,
            "errors": sum(record.error is not None for record in records),
            "elapsed_seconds_total": float(elapsed.sum()),
            "elapsed_seconds_mean": float(elapsed.mean()),
            "elapsed_seconds_median": float(np.median(elapsed)),
            "successful_energy_mean": None if not energies else float(np.mean(energies)),
            "samples_total": None if not samples else int(sum(samples)),
            "valid_samples_total": None if not valid_samples else int(sum(valid_samples)),
            "valid_sample_rate": None,
            "work_count_total": work_count,
            "work_unit": work_unit,
        }
        if samples and valid_samples and len(samples) == len(valid_samples) and sum(samples):
            summary["valid_sample_rate"] = sum(valid_samples) / sum(samples)
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver": self.spec.to_dict(),
            "summary": self.summary(),
            "records": [record.to_dict() for record in self.records],
        }


def evaluate_solver(
    suite: PuzzleSuite,
    spec: SolverSpec,
    solver: SolverCallback,
    *,
    seed: int = 0,
    raise_errors: bool = False,
) -> EvaluationRun:
    """Run one callback on every case and independently verify each answer."""

    records: list[EvaluationRecord] = []
    for index, case in enumerate(suite.cases):
        case_seed = (int(seed) + index) % (2**32)
        started = time.perf_counter()
        try:
            raw_result = solver(case.puzzle.copy(), case_seed)
            outcome = normalize_solver_outcome(raw_result)
            elapsed = time.perf_counter() - started
            board = np.asarray(outcome.board, dtype=np.int64).reshape(-1)
            if board.shape != (N_CELLS,) or np.any((board < 0) | (board > 3)):
                raise ValueError("returned board must contain 16 categorical values in 0..3")
            clues_preserved = bool(
                np.all(board[case.puzzle >= 0] == case.puzzle[case.puzzle >= 0])
            )
            sudoku_valid = is_valid_solution(board)
            exact_solution = bool(np.array_equal(board, case.solution))
            success = sudoku_valid and clues_preserved and exact_solution
            energy = None if outcome.energy is None else float(outcome.energy)
            if energy is not None and not math.isfinite(energy):
                raise ValueError("solver returned a non-finite energy")
            if outcome.samples is not None and outcome.samples < 0:
                raise ValueError("samples must be nonnegative")
            if outcome.valid_samples is not None and (
                outcome.valid_samples < 0
                or (outcome.samples is not None and outcome.valid_samples > outcome.samples)
            ):
                raise ValueError("valid_samples must lie in 0..samples")
            records.append(
                EvaluationRecord(
                    method_id=spec.method_id,
                    case_id=case.case_id,
                    seed=case_seed,
                    puzzle=compact_board(case.puzzle),
                    expected_solution=compact_board(case.solution),
                    clues=case.clues,
                    success=success,
                    sudoku_valid=sudoku_valid,
                    clues_preserved=clues_preserved,
                    exact_solution=exact_solution,
                    reported_valid=outcome.reported_valid,
                    returned_board=compact_board(board),
                    energy=energy,
                    elapsed_seconds=elapsed,
                    samples=outcome.samples,
                    valid_samples=outcome.valid_samples,
                    work_count=outcome.work_count,
                    work_unit=outcome.work_unit,
                    stopped=outcome.stopped,
                    error=None,
                    metadata=_json_safe(outcome.metadata),
                )
            )
        except Exception as error:  # Continue the suite while retaining the exact failure.
            if raise_errors:
                raise
            elapsed = time.perf_counter() - started
            records.append(
                EvaluationRecord(
                    method_id=spec.method_id,
                    case_id=case.case_id,
                    seed=case_seed,
                    puzzle=compact_board(case.puzzle),
                    expected_solution=compact_board(case.solution),
                    clues=case.clues,
                    success=False,
                    sudoku_valid=False,
                    clues_preserved=False,
                    exact_solution=False,
                    reported_valid=None,
                    returned_board=None,
                    energy=None,
                    elapsed_seconds=elapsed,
                    samples=None,
                    valid_samples=None,
                    work_count=None,
                    work_unit=None,
                    stopped=None,
                    error=f"{type(error).__name__}: {error}",
                    metadata={},
                )
            )
    return EvaluationRun(spec, tuple(records))


@dataclass(frozen=True)
class EvaluationBundle:
    """Same-suite results for all methods in a comparison."""

    suite: PuzzleSuite
    runs: tuple[EvaluationRun, ...]
    context: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        runs = tuple(self.runs)
        if not runs:
            raise ValueError("at least one evaluation run is required")
        methods = [run.spec.method_id for run in runs]
        if len(methods) != len(set(methods)):
            raise ValueError("method identifiers must be unique")
        expected_cases = [case.case_id for case in self.suite.cases]
        for run in runs:
            if [record.case_id for record in run.records] != expected_cases:
                raise ValueError("every method must evaluate the same ordered puzzle suite")
        object.__setattr__(self, "runs", runs)
        object.__setattr__(self, "context", dict(self.context))
        object.__setattr__(self, "notes", tuple(self.notes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "suite": self.suite.to_dict(),
            "context": _json_safe(self.context),
            "notes": list(self.notes),
            "runs": [run.to_dict() for run in self.runs],
        }


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Path-like experiment data without ever emitting NaN."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    return str(value)
