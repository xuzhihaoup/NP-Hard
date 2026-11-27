"""Incremental focused-Gibbs inference for the 4x4 categorical energy.

This is the discrete inference path used by the original CRAM reproduction: a
chain always stores one concrete value per cell, clues are clamped, and one free
cell is updated from ``softmax(-local_cost / temperature)`` at a time.  Cells
whose current own-field is unusually expensive are visited first.  Unlike a
generic neural-network forward pass, changing one cell only updates the cached
fields of variables connected to that cell.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import time

import numpy as np

from .energy import CategoricalEnergy
from .sudoku import N_CELLS, N_VALUES, is_consistent_partial, is_valid_solution


@dataclass(frozen=True)
class FocusedGibbsCalibration:
    """Energy scales measured on known legal solutions.

    ``energy_threshold`` is the largest reference-solution energy.  The other
    two values reproduce the original search normalization: temperature is a
    multiple of the mean strictly-positive pair coefficient, and the focus
    threshold is ``mean_own_field + focus_scale * mean_positive_cost``.
    """

    energy_threshold: float
    mean_own_field: float
    mean_positive_cost: float
    minimum_margin: float

    def __post_init__(self) -> None:
        values = (
            self.energy_threshold,
            self.mean_own_field,
            self.mean_positive_cost,
            self.minimum_margin,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("focused-Gibbs calibration values must be finite")
        if self.mean_positive_cost <= 0:
            raise ValueError("mean_positive_cost must be positive")


def calibrate_focused_gibbs(
    energy: CategoricalEnergy,
    reference_states: np.ndarray,
) -> FocusedGibbsCalibration:
    """Measure stopping, focus, and temperature scales on complete legal states."""

    states = np.asarray(reference_states, dtype=np.int64)
    if states.ndim != 2 or states.shape[1] != energy.n_variables or len(states) == 0:
        raise ValueError(
            f"reference_states must have nonempty shape (batch, {energy.n_variables})"
        )
    if np.any((states < 0) | (states >= energy.n_values)):
        raise ValueError("reference_states contain an out-of-range value")

    own_fields: list[np.ndarray] = []
    margins: list[np.ndarray] = []
    variable = np.arange(energy.n_variables)
    for state in states:
        local = energy.fields(state)
        own = local[variable, state]
        alternatives = local.copy()
        alternatives[variable, state] = np.inf
        own_fields.append(own)
        margins.append(alternatives.min(axis=1) - own)

    positive = energy.pair_costs[energy.pair_costs > 0]
    if len(positive) == 0:
        raise ValueError(
            "energy has no strictly positive pair coefficient, so its search scale is undefined"
        )
    return FocusedGibbsCalibration(
        energy_threshold=float(np.max(energy.evaluate(states))),
        mean_own_field=float(np.mean(np.concatenate(own_fields))),
        mean_positive_cost=float(positive.mean()),
        minimum_margin=float(np.min(np.concatenate(margins))),
    )


@dataclass
class IncrementalCategoricalEnergy:
    """Cache-friendly view of a categorical energy for exact single-cell moves."""

    energy: CategoricalEnergy
    _incident: list[list[tuple[int, int, bool]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        incident: list[list[tuple[int, int, bool]]] = [
            [] for _ in range(self.energy.n_variables)
        ]
        for edge, (left_raw, right_raw) in enumerate(self.energy.pairs):
            left, right = int(left_raw), int(right_raw)
            incident[left].append((edge, right, True))
            incident[right].append((edge, left, False))
        self._incident = incident

    def fields(self, state: np.ndarray) -> np.ndarray:
        return self.energy.fields(state)

    def evaluate(self, state: np.ndarray) -> float:
        return float(self.energy.evaluate(state))

    def apply_move(
        self,
        state: np.ndarray,
        fields: np.ndarray,
        current_energy: float,
        cell: int,
        new_value: int,
    ) -> float:
        """Mutate ``state``/``fields`` and return the exact incrementally updated energy."""

        values = np.asarray(state)
        local = np.asarray(fields)
        if values.shape != (self.energy.n_variables,):
            raise ValueError("state has the wrong shape")
        if local.shape != (self.energy.n_variables, self.energy.n_values):
            raise ValueError("fields has the wrong shape")
        if not 0 <= cell < self.energy.n_variables:
            raise ValueError("cell is out of range")
        if not 0 <= new_value < self.energy.n_values:
            raise ValueError("new_value is out of range")
        if not np.isfinite(current_energy):
            raise ValueError("current_energy must be finite")

        old_value = int(values[cell])
        if new_value == old_value:
            return float(current_energy)
        updated = float(
            current_energy + local[cell, new_value] - local[cell, old_value]
        )
        values[cell] = new_value

        # The changed cell's own field depends only on the other variables, so it
        # stays unchanged.  Only fields of variables sharing a pair term change.
        for edge, peer, cell_is_left in self._incident[cell]:
            table = self.energy.pair_costs[edge]
            if cell_is_left:
                local[peer] += table[new_value, :] - table[old_value, :]
            else:
                local[peer] += table[:, new_value] - table[:, old_value]
        return updated


@dataclass(frozen=True)
class FocusedGibbsConfig:
    """Multiple-chain focused-Gibbs search controls."""

    chains: int = 8
    max_moves: int = 20_000
    high_temperature_scale: float = 0.40
    low_temperature_scale: float = 0.31
    focus_scale: float = 0.45
    temperature_period: int = 65_536
    energy_tolerance: float = 1e-9
    exact_refresh: int = 2_048
    seed: int = 0

    def validate(self) -> None:
        if self.chains < 1 or self.max_moves < 0 or self.temperature_period < 1:
            raise ValueError("chains/temperature_period must be positive and max_moves nonnegative")
        temperatures = (self.high_temperature_scale, self.low_temperature_scale)
        if not all(np.isfinite(value) and value > 0 for value in temperatures):
            raise ValueError("temperature scales must be finite and positive")
        if self.high_temperature_scale < self.low_temperature_scale:
            raise ValueError("high_temperature_scale must be at least low_temperature_scale")
        if not np.isfinite(self.focus_scale) or self.focus_scale < 0:
            raise ValueError("focus_scale must be finite and nonnegative")
        if not np.isfinite(self.energy_tolerance) or self.energy_tolerance < 0:
            raise ValueError("energy_tolerance must be finite and nonnegative")
        if self.exact_refresh < 0:
            raise ValueError("exact_refresh must be nonnegative")


@dataclass(frozen=True)
class FocusedGibbsResult:
    """Returned board plus enough counters to audit one search run."""

    board: np.ndarray
    energy: float
    stopped: bool
    valid: bool
    wrong_stop: bool
    stop_reason: str
    energy_certified: bool
    selected_chain: int
    iterations: int
    moves_per_chain: list[int]
    focused_moves_per_chain: list[int]
    fallback_moves_per_chain: list[int]
    initial_energies: list[float]
    final_energies: list[float]
    best_energies: list[float]
    restarts: int
    energy_certificate_rejections: int
    last_temperature: float | None
    elapsed_seconds: float


def _sample_from_costs(
    costs: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> int:
    """Draw one heat-bath update with a numerically stable softmax."""

    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    logits = -np.asarray(costs, dtype=np.float64) / temperature
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()
    return int(rng.choice(len(costs), p=probabilities))


def focused_gibbs_solve(
    energy: CategoricalEnergy,
    puzzle: np.ndarray,
    calibration: FocusedGibbsCalibration,
    config: FocusedGibbsConfig = FocusedGibbsConfig(),
    trace_callback: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> FocusedGibbsResult:
    """Solve one 4x4 puzzle using clamped, incremental focused-Gibbs chains.

    The independent Sudoku validator, rather than energy alone, decides success.
    An invalid board below the learned energy threshold is counted as a rejected
    certificate and search continues; this prevents a learned false minimum from
    being reported as a solved puzzle.
    """

    if energy.n_variables != N_CELLS or energy.n_values != N_VALUES:
        raise ValueError("focused 4x4 Sudoku search requires a 16-variable, 4-value energy")
    clues = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    if clues.shape != (N_CELLS,) or not is_consistent_partial(clues):
        raise ValueError("puzzle must be a consistent 16-cell board with -1 blanks")
    config.validate()
    started = time.perf_counter()
    free = clues < 0
    incremental = IncrementalCategoricalEnergy(energy)

    if not free.any():
        board = clues.copy()
        board_energy = incremental.evaluate(board)
        valid = is_valid_solution(board, clues)
        return FocusedGibbsResult(
            board=board,
            energy=board_energy,
            stopped=valid,
            valid=valid,
            wrong_stop=False,
            stop_reason="valid_solution" if valid else "fully_clued_invalid",
            energy_certified=board_energy <= calibration.energy_threshold + config.energy_tolerance,
            selected_chain=0,
            iterations=0,
            moves_per_chain=[0],
            focused_moves_per_chain=[0],
            fallback_moves_per_chain=[0],
            initial_energies=[board_energy],
            final_energies=[board_energy],
            best_energies=[board_energy],
            restarts=0,
            energy_certificate_rejections=0,
            last_temperature=None,
            elapsed_seconds=time.perf_counter() - started,
        )

    seeds = np.random.SeedSequence(config.seed).spawn(config.chains)
    generators = [np.random.default_rng(seed) for seed in seeds]
    boards = np.stack(
        [
            rng.integers(0, N_VALUES, N_CELLS, dtype=np.int64)
            for rng in generators
        ]
    )
    boards[:, ~free] = clues[~free]
    fields = [incremental.fields(board) for board in boards]
    energies = np.asarray(
        [incremental.evaluate(board) for board in boards], dtype=np.float64
    )
    initial_energies = energies.copy()
    best_boards = boards.copy()
    best_energies = energies.copy()
    moves = np.zeros(config.chains, dtype=np.int64)
    focused_moves = np.zeros(config.chains, dtype=np.int64)
    fallback_moves = np.zeros(config.chains, dtype=np.int64)
    certificate_rejections = 0
    restarts = 0
    last_temperature: float | None = None

    if trace_callback is not None:
        trace_callback(0, boards.copy(), energies.copy())

    def result_for(chain: int, iteration: int) -> FocusedGibbsResult:
        board = boards[chain].copy()
        certified = bool(
            energies[chain]
            <= calibration.energy_threshold + config.energy_tolerance
        )
        return FocusedGibbsResult(
            board=board,
            energy=float(energies[chain]),
            stopped=True,
            valid=True,
            wrong_stop=False,
            stop_reason="valid_solution",
            energy_certified=certified,
            selected_chain=chain,
            iterations=iteration,
            moves_per_chain=moves.tolist(),
            focused_moves_per_chain=focused_moves.tolist(),
            fallback_moves_per_chain=fallback_moves.tolist(),
            initial_energies=initial_energies.tolist(),
            final_energies=energies.tolist(),
            best_energies=best_energies.tolist(),
            restarts=restarts,
            energy_certificate_rejections=certificate_rejections,
            last_temperature=last_temperature,
            elapsed_seconds=time.perf_counter() - started,
        )

    for iteration in range(config.max_moves + 1):
        valid_chains = [
            chain
            for chain in range(config.chains)
            if is_valid_solution(boards[chain], clues)
        ]
        if valid_chains:
            # Prefer the lowest-energy solution if several chains finish together.
            selected = min(valid_chains, key=lambda chain: (energies[chain], chain))
            return result_for(int(selected), iteration)

        certified = energies <= calibration.energy_threshold + config.energy_tolerance
        certificate_rejections += int(certified.sum())
        if iteration == config.max_moves:
            break

        if iteration and iteration % config.temperature_period == 0:
            restarts += 1
            for chain, rng in enumerate(generators):
                boards[chain, free] = rng.integers(
                    0, N_VALUES, int(free.sum()), dtype=np.int64
                )
                fields[chain] = incremental.fields(boards[chain])
                energies[chain] = incremental.evaluate(boards[chain])
                if energies[chain] < best_energies[chain]:
                    best_energies[chain] = energies[chain]
                    best_boards[chain] = boards[chain]
            restarted_valid = [
                chain
                for chain in range(config.chains)
                if is_valid_solution(boards[chain], clues)
            ]
            if restarted_valid:
                selected = min(
                    restarted_valid, key=lambda chain: (energies[chain], chain)
                )
                if trace_callback is not None:
                    trace_callback(iteration, boards.copy(), energies.copy())
                return result_for(int(selected), iteration)

        phase = (iteration % config.temperature_period) / config.temperature_period
        relative_temperature = config.high_temperature_scale * (
            config.low_temperature_scale / config.high_temperature_scale
        ) ** phase
        last_temperature = calibration.mean_positive_cost * relative_temperature
        focus_threshold = (
            calibration.mean_own_field
            + config.focus_scale * calibration.mean_positive_cost
        )

        for chain, rng in enumerate(generators):
            own = fields[chain][np.arange(N_CELLS), boards[chain]]
            high_cost = free & (own > focus_threshold)
            if high_cost.any():
                pool = np.flatnonzero(high_cost)
                focused_moves[chain] += 1
            else:
                pool = np.flatnonzero(free)
                fallback_moves[chain] += 1
            cell = int(rng.choice(pool))
            new_value = _sample_from_costs(
                fields[chain][cell], last_temperature, rng
            )
            energies[chain] = incremental.apply_move(
                boards[chain],
                fields[chain],
                float(energies[chain]),
                cell,
                new_value,
            )
            moves[chain] += 1
            if config.exact_refresh and moves[chain] % config.exact_refresh == 0:
                fields[chain] = incremental.fields(boards[chain])
                energies[chain] = incremental.evaluate(boards[chain])
            if energies[chain] < best_energies[chain]:
                best_energies[chain] = energies[chain]
                best_boards[chain] = boards[chain]
            # Check immediately after the move: once a legal board appears, no
            # later chain in this outer iteration is allowed to overwrite it.
            if is_valid_solution(boards[chain], clues):
                if trace_callback is not None:
                    trace_callback(iteration + 1, boards.copy(), energies.copy())
                return result_for(chain, iteration + 1)

        if trace_callback is not None:
            trace_callback(iteration + 1, boards.copy(), energies.copy())

    selected = int(best_energies.argmin())
    board = best_boards[selected].copy()
    valid = is_valid_solution(board, clues)
    return FocusedGibbsResult(
        board=board,
        energy=float(best_energies[selected]),
        stopped=False,
        valid=valid,
        wrong_stop=False,
        stop_reason="budget_exhausted",
        energy_certified=bool(
            best_energies[selected]
            <= calibration.energy_threshold + config.energy_tolerance
        ),
        selected_chain=selected,
        iterations=config.max_moves,
        moves_per_chain=moves.tolist(),
        focused_moves_per_chain=focused_moves.tolist(),
        fallback_moves_per_chain=fallback_moves.tolist(),
        initial_energies=initial_energies.tolist(),
        final_energies=energies.tolist(),
        best_energies=best_energies.tolist(),
        restarts=restarts,
        energy_certificate_rejections=certificate_rejections,
        last_temperature=last_temperature,
        elapsed_seconds=time.perf_counter() - started,
    )
