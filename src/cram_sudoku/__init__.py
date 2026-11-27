"""Sudoku-first CRAM reproduction for arXiv:2611.17309v1."""

from .counting import CountFit, fit_never_equal
from .data import (
    DEFAULT_PUZZLE,
    format_board,
    generate_completed_board,
    is_valid_solution,
    load_npz,
    parse_puzzle,
    sudoku_peer_mask,
    synthetic_training_set,
)
from .energy import SudokuCRAM
from .search import DiscreteEnergy, SearchConfig, SearchResult, focused_gibbs
from .training import (
    FitConfig,
    FitResult,
    TrainingStatistics,
    fit_pseudolikelihood,
    fit_statistics,
    load_checkpoint,
    pseudolikelihood,
    rule_diagnostics,
    save_checkpoint,
)

__all__ = [
    "CountFit",
    "DEFAULT_PUZZLE",
    "DiscreteEnergy",
    "FitConfig",
    "FitResult",
    "SearchConfig",
    "SearchResult",
    "SudokuCRAM",
    "TrainingStatistics",
    "fit_never_equal",
    "fit_pseudolikelihood",
    "fit_statistics",
    "focused_gibbs",
    "format_board",
    "generate_completed_board",
    "is_valid_solution",
    "load_checkpoint",
    "load_npz",
    "parse_puzzle",
    "pseudolikelihood",
    "rule_diagnostics",
    "save_checkpoint",
    "sudoku_peer_mask",
    "synthetic_training_set",
]

