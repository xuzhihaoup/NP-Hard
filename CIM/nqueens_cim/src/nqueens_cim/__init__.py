"""Binary visible-Boltzmann N-Queens experiments for real CIM hardware."""

from .energy import BinaryBM, BinaryEnergy, sufficient_statistics
from .exact import (
    ExactBoltzmannResult,
    enumerate_binary_states,
    exact_boltzmann_distribution,
    exact_nll_gradient,
)
from .problem import (
    attack_pair_mask,
    conflict_counts,
    enumerate_solutions,
    is_valid_board,
)

__all__ = [
    "BinaryBM",
    "BinaryEnergy",
    "ExactBoltzmannResult",
    "attack_pair_mask",
    "conflict_counts",
    "enumerate_binary_states",
    "enumerate_solutions",
    "exact_boltzmann_distribution",
    "exact_nll_gradient",
    "is_valid_board",
    "sufficient_statistics",
]
