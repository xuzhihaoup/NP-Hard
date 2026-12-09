"""Dense binary visible-Boltzmann energy for flattened N-Queens boards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from cram4x4_cim.encoding import QUBO


@dataclass(frozen=True)
class BinaryEnergy:
    """E(x) = offset + sum_i B_i*x_i + sum_(i,j) K_ij*x_i*x_j."""

    unary: np.ndarray
    pair_costs: np.ndarray
    pairs: np.ndarray
    offset: float = 0.0

    def __post_init__(self) -> None:
        unary = np.asarray(self.unary, dtype=np.float64).reshape(-1).copy()
        pair_costs = np.asarray(self.pair_costs, dtype=np.float64).reshape(-1).copy()
        pairs = np.asarray(self.pairs, dtype=np.int64).copy()
        if unary.size < 1:
            raise ValueError("binary energy must contain at least one variable")
        if pairs.shape != (len(pair_costs), 2):
            raise ValueError("pairs must have shape (len(pair_costs),2)")
        if len(pairs):
            if np.any(pairs[:, 0] < 0) or np.any(pairs[:, 1] >= len(unary)):
                raise ValueError("pair indices are out of range")
            if np.any(pairs[:, 0] >= pairs[:, 1]):
                raise ValueError("every pair must satisfy left < right")
            if len(np.unique(pairs, axis=0)) != len(pairs):
                raise ValueError("pairs must be unique")
        if (
            not np.isfinite(unary).all()
            or not np.isfinite(pair_costs).all()
            or not np.isfinite(self.offset)
        ):
            raise ValueError("energy coefficients must be finite")
        unary.setflags(write=False)
        pair_costs.setflags(write=False)
        pairs.setflags(write=False)
        object.__setattr__(self, "unary", unary)
        object.__setattr__(self, "pair_costs", pair_costs)
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "offset", float(self.offset))

    @property
    def n_bits(self) -> int:
        return len(self.unary)

    def evaluate(self, states: np.ndarray) -> np.ndarray | float:
        values = np.asarray(states)
        single = values.ndim == 1
        rows = values[None, :] if single else values
        if rows.ndim != 2 or rows.shape[1] != self.n_bits:
            raise ValueError(
                f"binary states must have shape (batch,{self.n_bits})"
            )
        if np.any((rows != 0) & (rows != 1)):
            raise ValueError("binary states must contain only 0 and 1")
        floating = rows.astype(np.float64, copy=False)
        result = self.offset + floating @ self.unary
        if len(self.pairs):
            left, right = self.pairs.T
            result += (
                floating[:, left]
                * floating[:, right]
                * self.pair_costs[None, :]
            ).sum(axis=1)
        return float(result[0]) if single else result

    def to_qubo(self) -> QUBO:
        quadratic = np.zeros((self.n_bits, self.n_bits), dtype=np.float64)
        if len(self.pairs):
            left, right = self.pairs.T
            quadratic[left, right] = self.pair_costs
            quadratic[right, left] = self.pair_costs
        return QUBO(
            linear=self.unary,
            quadratic=quadratic,
            offset=self.offset,
        )


class BinaryBM(nn.Module):
    """One unary parameter per square and one pair parameter per cell pair."""

    def __init__(self, n: int, *, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        self.n = n
        self.n_bits = n * n
        self.register_buffer("pairs", torch.triu_indices(self.n_bits, self.n_bits, 1))
        self.K = nn.Parameter(torch.zeros(self.pairs.shape[1], dtype=dtype))
        self.B = nn.Parameter(torch.zeros(self.n_bits, dtype=dtype))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def energy(self, states: Tensor) -> Tensor:
        single = states.ndim == 1
        rows = states.unsqueeze(0) if single else states
        if rows.ndim != 2 or rows.shape[1] != self.n_bits:
            raise ValueError(
                f"states must have shape (batch,{self.n_bits})"
            )
        if bool(((rows != 0) & (rows != 1)).any()):
            raise ValueError("states must contain only 0 and 1")
        values = rows.to(dtype=self.K.dtype)
        result = values @ self.B
        if self.K.numel():
            left, right = self.pairs
            result = result + (
                values[:, left] * values[:, right] * self.K
            ).sum(dim=1)
        return result[0] if single else result

    def to_binary_energy(self) -> BinaryEnergy:
        return BinaryEnergy(
            unary=self.B.detach().cpu().numpy().copy(),
            pair_costs=self.K.detach().cpu().numpy().copy(),
            pairs=self.pairs.T.detach().cpu().numpy().copy(),
        )


def sufficient_statistics(
    states: np.ndarray,
    pairs: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pair and unary means, optionally under normalized row weights."""

    values = np.asarray(states)
    edges = np.asarray(pairs, dtype=np.int64)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError("states must be a nonempty rank-2 array")
    if np.any((values != 0) & (values != 1)):
        raise ValueError("states must contain only 0 and 1")
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("pairs must have shape (edges,2)")
    if len(edges) and (
        np.any(edges < 0)
        or np.any(edges >= values.shape[1])
        or np.any(edges[:, 0] >= edges[:, 1])
    ):
        raise ValueError("pairs contain invalid indices")
    if weights is None:
        normalized = np.full(len(values), 1.0 / len(values), dtype=np.float64)
    else:
        normalized = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(normalized) != len(values):
            raise ValueError("weights must match the number of states")
        if (
            not np.isfinite(normalized).all()
            or np.any(normalized < 0)
            or float(normalized.sum()) <= 0
        ):
            raise ValueError("weights must be finite, nonnegative, and nonzero")
        normalized = normalized / normalized.sum()
    floating = values.astype(np.float64, copy=False)
    unary = normalized @ floating
    if len(edges):
        left, right = edges.T
        pair = normalized @ (floating[:, left] * floating[:, right])
    else:
        pair = np.empty(0, dtype=np.float64)
    return pair, unary


__all__ = ["BinaryBM", "BinaryEnergy", "sufficient_statistics"]
