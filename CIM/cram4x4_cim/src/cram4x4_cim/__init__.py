"""4x4 categorical CRAM and CIM negative-phase sampling experiment."""

from .energy import CRAM4x4
from .experiment import run_ab_evaluation, run_ab_evaluation_and_write
from .focused_search import (
    FocusedGibbsCalibration,
    FocusedGibbsConfig,
    FocusedGibbsResult,
    calibrate_focused_gibbs,
    focused_gibbs_solve,
)
from .simulator import SimulatedAnnealingCIMBackend
from .sudoku import (
    BOX,
    N_CELLS,
    N_VALUES,
    SIDE,
    enumerate_solutions,
    is_consistent_partial,
    is_valid_solution,
    parse_puzzle,
    sudoku_peer_mask,
)

__all__ = [
    "BOX",
    "CRAM4x4",
    "FocusedGibbsCalibration",
    "FocusedGibbsConfig",
    "FocusedGibbsResult",
    "N_CELLS",
    "N_VALUES",
    "SIDE",
    "SimulatedAnnealingCIMBackend",
    "calibrate_focused_gibbs",
    "enumerate_solutions",
    "focused_gibbs_solve",
    "is_consistent_partial",
    "is_valid_solution",
    "parse_puzzle",
    "run_ab_evaluation",
    "run_ab_evaluation_and_write",
    "sudoku_peer_mask",
]
