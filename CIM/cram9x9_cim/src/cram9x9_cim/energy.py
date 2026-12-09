"""Dense 81-cell, nine-value categorical CRAM used by the 9x9 experiment."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from cram4x4_cim.energy import CategoricalEnergy, sufficient_statistics

from .sudoku import N_CELLS, N_VALUES, peer_mask


class CRAM9x9(nn.Module):
    """One free 9x9 table for every unordered pair of the 81 cells."""

    def __init__(self, *, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        pairs = torch.triu_indices(N_CELLS, N_CELLS, 1)
        self.register_buffer("pairs", pairs)
        self.K = nn.Parameter(
            torch.zeros(pairs.shape[1], N_VALUES, N_VALUES, dtype=dtype)
        )
        self.B = nn.Parameter(torch.zeros(N_CELLS, N_VALUES, dtype=dtype))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def one_hot(self, labels: Tensor) -> Tensor:
        if labels.ndim != 2 or labels.shape[1] != N_CELLS:
            raise ValueError("labels must have shape (batch,81)")
        if bool(((labels < 0) | (labels >= N_VALUES)).any()):
            raise ValueError("labels must contain 0..8")
        return F.one_hot(labels.long(), N_VALUES).to(self.K.dtype)

    def fields(self, probabilities: Tensor) -> Tensor:
        if probabilities.ndim != 3 or probabilities.shape[1:] != (N_CELLS, N_VALUES):
            raise ValueError("probabilities must have shape (batch,81,9)")
        left_cell, right_cell = self.pairs
        left = torch.einsum("eac,bec->bea", self.K, probabilities[:, right_cell])
        right = torch.einsum("eac,bea->bec", self.K, probabilities[:, left_cell])
        result = probabilities.new_zeros(probabilities.shape)
        result.index_add_(1, left_cell, left)
        result.index_add_(1, right_cell, right)
        return result + self.B

    def energy(self, probabilities: Tensor) -> Tensor:
        if probabilities.ndim != 3 or probabilities.shape[1:] != (N_CELLS, N_VALUES):
            raise ValueError("probabilities must have shape (batch,81,9)")
        left_cell, right_cell = self.pairs
        pair = torch.einsum(
            "bea,eac,bec->b",
            probabilities[:, left_cell],
            self.K,
            probabilities[:, right_cell],
        )
        return pair + (probabilities * self.B).sum((1, 2))

    def board_energy(self, labels: Tensor) -> Tensor:
        return self.energy(self.one_hot(labels))

    def to_categorical(self) -> CategoricalEnergy:
        return CategoricalEnergy(
            pair_costs=self.K.detach().cpu().numpy().copy(),
            unary=self.B.detach().cpu().numpy().copy(),
            pairs=self.pairs.T.detach().cpu().numpy().copy(),
        )


def rule_diagnostics(model: CRAM9x9) -> dict[str, float | int]:
    """Report whether learned diagonal pair costs recover Sudoku peer structure."""

    pair_costs = model.K.detach().cpu().numpy()
    pairs = model.pairs.T.detach().cpu().numpy()
    diagonal = np.diagonal(pair_costs, axis1=1, axis2=2).mean(axis=1)
    off_diagonal = (pair_costs.sum((1, 2)) - np.diagonal(pair_costs, axis1=1, axis2=2).sum(1)) / 72.0
    score = diagonal - off_diagonal
    expected = peer_mask()[pairs[:, 0], pairs[:, 1]]
    peer_scores = score[expected]
    nonpeer_scores = score[~expected]
    threshold = float((peer_scores.min() + nonpeer_scores.max()) / 2.0)
    predicted = score > threshold
    return {
        "expected_peer_pairs": int(expected.sum()),
        "predicted_peer_pairs": int(predicted.sum()),
        "true_positive_pairs": int(np.sum(predicted & expected)),
        "false_positive_pairs": int(np.sum(predicted & ~expected)),
        "false_negative_pairs": int(np.sum(~predicted & expected)),
        "score_threshold": threshold,
        "peer_score_mean": float(peer_scores.mean()),
        "nonpeer_score_mean": float(nonpeer_scores.mean()),
    }


__all__ = [
    "CRAM9x9",
    "CategoricalEnergy",
    "sufficient_statistics",
    "rule_diagnostics",
]
