"""Full categorical pairwise energy for 4x4 Sudoku."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .sudoku import N_CELLS, N_VALUES, sudoku_peer_mask


def all_pairs(n_variables: int) -> np.ndarray:
    """Return all unordered variable pairs as an (E,2) int64 array."""

    left, right = np.triu_indices(n_variables, 1)
    return np.stack((left, right), axis=1).astype(np.int64, copy=False)


@dataclass(frozen=True)
class CategoricalEnergy:
    """NumPy view of E(x)=offset+sum B_i[x_i]+sum K_e[x_l,x_r]."""

    pair_costs: np.ndarray
    unary: np.ndarray
    pairs: np.ndarray
    offset: float = 0.0

    def __post_init__(self) -> None:
        unary = np.array(self.unary, dtype=np.float64, copy=True)
        pairs = np.array(self.pairs, dtype=np.int64, copy=True)
        pair_costs = np.array(self.pair_costs, dtype=np.float64, copy=True)
        if unary.ndim != 2 or unary.shape[0] < 1 or unary.shape[1] < 2:
            raise ValueError("unary must have shape (variables, values)")
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("pairs must have shape (edges, 2)")
        if pair_costs.shape != (len(pairs), unary.shape[1], unary.shape[1]):
            raise ValueError("pair_costs must have shape (edges, values, values)")
        if len(pairs) and (
            np.any(pairs[:, 0] < 0)
            or np.any(pairs[:, 1] >= len(unary))
            or np.any(pairs[:, 0] >= pairs[:, 1])
        ):
            raise ValueError("each pair must satisfy 0 <= left < right < variables")
        if (
            not np.isfinite(unary).all()
            or not np.isfinite(pair_costs).all()
            or not np.isfinite(self.offset)
        ):
            raise ValueError("energy coefficients must be finite")
        unary.setflags(write=False)
        pairs.setflags(write=False)
        pair_costs.setflags(write=False)
        object.__setattr__(self, "unary", unary)
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "pair_costs", pair_costs)
        object.__setattr__(self, "offset", float(self.offset))

    @property
    def n_variables(self) -> int:
        return int(self.unary.shape[0])

    @property
    def n_values(self) -> int:
        return int(self.unary.shape[1])

    def evaluate(self, states: np.ndarray) -> np.ndarray | float:
        """Evaluate one state or a batch without changing categorical encoding."""

        values = np.asarray(states, dtype=np.int64)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.n_variables:
            raise ValueError(f"states must have shape (batch, {self.n_variables})")
        if np.any((values < 0) | (values >= self.n_values)):
            raise ValueError("categorical states contain an out-of-range value")
        batch = np.arange(len(values))[:, None]
        variable = np.arange(self.n_variables)[None, :]
        result = np.full(len(values), self.offset, dtype=np.float64)
        result += self.unary[variable, values].sum(axis=1)
        if len(self.pairs):
            edge = np.arange(len(self.pairs))[None, :]
            result += self.pair_costs[
                edge,
                values[:, self.pairs[:, 0]],
                values[:, self.pairs[:, 1]],
            ].sum(axis=1)
        return float(result[0]) if single else result

    def fields(self, state: np.ndarray) -> np.ndarray:
        """Return all candidate local costs for one complete categorical state."""

        values = np.asarray(state, dtype=np.int64).reshape(-1)
        if values.shape != (self.n_variables,) or np.any(
            (values < 0) | (values >= self.n_values)
        ):
            raise ValueError("state has the wrong shape or categorical range")
        result = self.unary.copy()
        for edge, (left, right) in enumerate(self.pairs):
            result[left] += self.pair_costs[edge, :, values[right]]
            result[right] += self.pair_costs[edge, values[left], :]
        return result

    def canonicalized(self) -> "CategoricalEnergy":
        """Return an exactly equivalent zero-mean gauge for hardware compilation.

        Pair-table row/column means are absorbed into unary terms, then each unary
        mean is absorbed into the additive offset.  Energies of every categorical
        state are unchanged, while redundant large common coefficients are removed.
        """

        pair_costs = self.pair_costs.copy()
        unary = self.unary.copy()
        offset = self.offset
        for edge, (left, right) in enumerate(self.pairs):
            table = pair_costs[edge]
            row_mean = table.mean(axis=1)
            column_mean = table.mean(axis=0)
            grand_mean = float(table.mean())
            pair_costs[edge] = (
                table - row_mean[:, None] - column_mean[None, :] + grand_mean
            )
            unary[left] += row_mean
            unary[right] += column_mean
            offset -= grand_mean
        unary_means = unary.mean(axis=1)
        unary -= unary_means[:, None]
        offset += float(unary_means.sum())
        return CategoricalEnergy(pair_costs, unary, self.pairs.copy(), offset)

    def reduce_clues(self, clues: np.ndarray) -> tuple["CategoricalEnergy", np.ndarray]:
        """Substitute fixed categorical clues and return (free energy, free cell ids)."""

        fixed_values = np.asarray(clues, dtype=np.int64).reshape(-1)
        if fixed_values.shape != (self.n_variables,) or np.any(
            (fixed_values < -1) | (fixed_values >= self.n_values)
        ):
            raise ValueError("clues must use -1 for free variables and valid categorical values")
        free_cells = np.flatnonzero(fixed_values < 0)
        if len(free_cells) == 0:
            raise ValueError("all variables are fixed; evaluate the complete state directly")
        fixed_cells = np.flatnonzero(fixed_values >= 0)
        free_lookup = {int(cell): index for index, cell in enumerate(free_cells)}
        reduced_unary = self.unary[free_cells].copy()
        reduced_pairs: list[tuple[int, int]] = []
        reduced_costs: list[np.ndarray] = []
        offset = self.offset
        if len(fixed_cells):
            offset += float(
                self.unary[fixed_cells, fixed_values[fixed_cells]].sum()
            )
        for edge, (left_raw, right_raw) in enumerate(self.pairs):
            left, right = int(left_raw), int(right_raw)
            left_fixed = fixed_values[left] >= 0
            right_fixed = fixed_values[right] >= 0
            if left_fixed and right_fixed:
                offset += self.pair_costs[
                    edge, fixed_values[left], fixed_values[right]
                ]
            elif left_fixed:
                reduced_unary[free_lookup[right]] += self.pair_costs[
                    edge, fixed_values[left], :
                ]
            elif right_fixed:
                reduced_unary[free_lookup[left]] += self.pair_costs[
                    edge, :, fixed_values[right]
                ]
            else:
                reduced_pairs.append((free_lookup[left], free_lookup[right]))
                reduced_costs.append(self.pair_costs[edge])
        pair_array = np.asarray(reduced_pairs, dtype=np.int64).reshape(-1, 2)
        cost_array = np.asarray(reduced_costs, dtype=np.float64).reshape(
            -1, self.n_values, self.n_values
        )
        return (
            CategoricalEnergy(cost_array, reduced_unary, pair_array, offset),
            free_cells,
        )


class CRAM4x4(nn.Module):
    """16 categorical cells, four values, and one free 4x4 table per pair."""

    def __init__(self, *, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        pairs = torch.triu_indices(N_CELLS, N_CELLS, 1)
        self.register_buffer("pairs", pairs)
        self.K = nn.Parameter(torch.zeros(pairs.shape[1], N_VALUES, N_VALUES, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(N_CELLS, N_VALUES, dtype=dtype))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def one_hot(self, labels: Tensor) -> Tensor:
        if labels.ndim != 2 or labels.shape[1] != N_CELLS:
            raise ValueError("labels must have shape (batch, 16)")
        if bool(((labels < 0) | (labels >= N_VALUES)).any()):
            raise ValueError("labels must contain categorical values 0..3")
        return F.one_hot(labels.long(), N_VALUES).to(self.K.dtype)

    def fields(self, probabilities: Tensor) -> Tensor:
        if probabilities.ndim != 3 or probabilities.shape[1:] != (N_CELLS, N_VALUES):
            raise ValueError("probabilities must have shape (batch, 16, 4)")
        left_cell, right_cell = self.pairs
        left = torch.einsum("eac,bec->bea", self.K, probabilities[:, right_cell])
        right = torch.einsum("eac,bea->bec", self.K, probabilities[:, left_cell])
        result = probabilities.new_zeros(probabilities.shape)
        result.index_add_(1, left_cell, left)
        result.index_add_(1, right_cell, right)
        return result + self.B

    def energy(self, probabilities: Tensor) -> Tensor:
        if probabilities.ndim != 3 or probabilities.shape[1:] != (N_CELLS, N_VALUES):
            raise ValueError("probabilities must have shape (batch, 16, 4)")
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

    def conditional_logits(self, labels: Tensor, temperature: float = 1.0) -> Tensor:
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        return -self.fields(self.one_hot(labels)) / temperature

    def to_categorical(self) -> CategoricalEnergy:
        return CategoricalEnergy(
            # NumPy can otherwise share CPU tensor storage.  A snapshot used by a
            # negative-phase sampler must not change underneath an optimizer step.
            pair_costs=self.K.detach().cpu().numpy().copy(),
            unary=self.B.detach().cpu().numpy().copy(),
            pairs=self.pairs.T.detach().cpu().numpy().copy(),
        )


@torch.no_grad()
def make_rule_model(gamma: float = 1.0, *, dtype: torch.dtype = torch.float64) -> CRAM4x4:
    """Construct the row/column/box conflict oracle used as the first baseline."""

    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError("gamma must be finite and positive")
    model = CRAM4x4(dtype=dtype)
    peer = sudoku_peer_mask()
    left, right = model.pairs.cpu().numpy()
    active_edges = torch.from_numpy(np.flatnonzero(peer[left, right])).to(model.K.device)
    diagonal = torch.arange(N_VALUES, device=model.K.device)
    model.K[active_edges[:, None], diagonal[None, :], diagonal[None, :]] = gamma
    return model


def sufficient_statistics(
    samples: np.ndarray,
    pairs: np.ndarray | None = None,
    *,
    n_values: int = N_VALUES,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean pair and unary one-hot statistics for categorical samples."""

    values = np.asarray(samples, dtype=np.int64)
    if values.ndim != 2:
        raise ValueError("samples must have shape (batch, variables)")
    if len(values) == 0 or np.any((values < 0) | (values >= n_values)):
        raise ValueError("samples must be nonempty and in categorical range")
    edge_pairs = all_pairs(values.shape[1]) if pairs is None else np.asarray(pairs, dtype=np.int64)
    encoded = np.eye(n_values, dtype=np.float64)[values]
    unary = encoded.mean(axis=0)
    pair = np.einsum(
        "bea,bec->eac",
        encoded[:, edge_pairs[:, 0]],
        encoded[:, edge_pairs[:, 1]],
        optimize=True,
    ) / len(values)
    return pair, unary
