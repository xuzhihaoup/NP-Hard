"""Deterministic local software surrogate for the CIM backend contract.

This module does **not** emulate the analogue dynamics or noise of a physical
coherent Ising machine, and results produced by it must not be reported as
Kaiwu/CIM hardware results.  It is a conventional CPU simulated-annealing
optimizer whose only purpose is to exercise the same integer Ising request and
response path locally before spending remote quota.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

import numpy as np

from .encoding import matrix_energy
from .kaiwu_backend import CIMRequest, validate_integer_matrix


@dataclass
class SimulatedAnnealingCIMBackend:
    """CPU simulated annealing implementing :class:`CIMBackend`'s ``solve`` API.

    The optimized convention is exactly the adapter convention

    ``E(x) = -x.T @ request.matrix @ x``, for ``x`` in ``{-1, +1}``.

    A request-local seed is derived from ``seed``, the task name, and the matrix
    bytes.  Therefore repeated calls with the same request are reproducible and
    independent of Python's randomized ``hash()`` implementation.  A block
    diagonal packed request works without special metadata: a spin flip only
    updates the non-zero neighbours in its own block.

    This is a testing/baseline backend, not a physical CIM simulator and not a
    substitute for hardware validation.
    """

    seed: int = 0
    sweeps: int = 300
    initial_temperature: float | None = None
    final_temperature: float | None = None
    greedy_sweeps: int = 32
    requests: list[CIMRequest] = field(default_factory=list, init=False, repr=False)
    last_initial_energies: np.ndarray | None = field(default=None, init=False, repr=False)
    last_final_energies: np.ndarray | None = field(default=None, init=False, repr=False)

    def _validate_configuration(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        if self.sweeps < 1 or self.greedy_sweeps < 0:
            raise ValueError("sweeps must be positive and greedy_sweeps nonnegative")
        for name, value in (
            ("initial_temperature", self.initial_temperature),
            ("final_temperature", self.final_temperature),
        ):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if (
            self.initial_temperature is not None
            and self.final_temperature is not None
            and self.initial_temperature < self.final_temperature
        ):
            raise ValueError("initial_temperature must not be below final_temperature")

    def _rng(self, request: CIMRequest) -> np.random.Generator:
        digest = hashlib.sha256()
        digest.update(str(int(self.seed)).encode("ascii"))
        digest.update(b"\0")
        digest.update(request.task_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(request.matrix.tobytes(order="C"))
        request_seed = int.from_bytes(digest.digest()[:8], "little", signed=False)
        return np.random.default_rng(request_seed)

    def _temperatures(self, matrix: np.ndarray) -> np.ndarray:
        nonzero = np.abs(matrix[matrix != 0]).astype(np.float64)
        row_l1 = np.abs(matrix.astype(np.int64)).sum(axis=1)
        active_rows = row_l1[row_l1 > 0]
        # A flip has delta E = 4*x_i*sum_j M_ij*x_j.  The row L1 norm is a
        # conservative field scale, while the smallest coefficient defines a
        # suitably cold endpoint for integer matrices.
        automatic_initial = 4.0 * float(np.percentile(active_rows, 75))
        automatic_final = max(1e-3, 0.2 * float(nonzero.min()))
        initial = (
            automatic_initial
            if self.initial_temperature is None
            else float(self.initial_temperature)
        )
        final = automatic_final if self.final_temperature is None else float(self.final_temperature)
        if initial < final:
            # This can happen only for an unusual very sparse automatic scale
            # combined with a user-specified endpoint.  A flat schedule remains
            # well-defined and avoids silently heating instead of annealing.
            initial = final
        return np.geomspace(initial, final, num=self.sweeps, dtype=np.float64)

    @staticmethod
    def _energy(state: np.ndarray, matrix: np.ndarray) -> int:
        return -int(state @ matrix @ state)

    def _anneal_one(
        self,
        matrix: np.ndarray,
        neighbours: list[np.ndarray],
        temperatures: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, int, int]:
        n_spins = matrix.shape[0]
        state = rng.choice(np.array([-1, 1], dtype=np.int64), size=n_spins)
        fields = matrix @ state
        initial_energy = self._energy(state, matrix)
        energy = initial_energy
        best_energy = energy
        best_state = state.copy()

        for temperature in temperatures:
            for spin in rng.permutation(n_spins):
                # With a symmetric zero-diagonal M and E=-x^T M x, flipping
                # x_i changes the energy by 4*x_i*(M x)_i.
                delta = 4 * int(state[spin]) * int(fields[spin])
                if delta <= 0 or rng.random() < np.exp(-delta / temperature):
                    old_value = int(state[spin])
                    state[spin] = -old_value
                    energy += delta
                    adjacent = neighbours[spin]
                    fields[adjacent] -= 2 * old_value * matrix[adjacent, spin]
            if energy < best_energy:
                best_energy = energy
                best_state = state.copy()

        # Polish the best point with strictly improving coordinate descent.
        # Keeping the best annealing point guarantees that this phase can never
        # make the returned objective worse.
        state = best_state
        fields = matrix @ state
        energy = best_energy
        for _ in range(self.greedy_sweeps):
            improved = False
            for spin in rng.permutation(n_spins):
                delta = 4 * int(state[spin]) * int(fields[spin])
                if delta < 0:
                    old_value = int(state[spin])
                    state[spin] = -old_value
                    energy += delta
                    adjacent = neighbours[spin]
                    fields[adjacent] -= 2 * old_value * matrix[adjacent, spin]
                    improved = True
            if not improved:
                break
        # An exact recomputation catches mistakes in the incremental update and
        # ensures the exposed diagnostic uses the public matrix convention.
        final_energy = self._energy(state, matrix)
        if final_energy != energy:
            raise RuntimeError("simulated-annealing incremental energy drifted")
        return state.astype(np.int8), initial_energy, final_energy

    def solve(self, request: CIMRequest) -> np.ndarray:
        """Return local simulated-annealing candidates for an integer request."""

        self._validate_configuration()
        # int64 prevents accumulation overflow (up to 550 signed-8-bit terms).
        matrix = validate_integer_matrix(request.matrix).astype(np.int64, copy=True)
        neighbours = [np.flatnonzero(matrix[:, spin]) for spin in range(len(matrix))]
        temperatures = self._temperatures(matrix)
        rng = self._rng(request)

        states = np.empty((request.sample_number, len(matrix)), dtype=np.int8)
        initial = np.empty(request.sample_number, dtype=np.int64)
        final = np.empty(request.sample_number, dtype=np.int64)
        for row in range(request.sample_number):
            states[row], initial[row], final[row] = self._anneal_one(
                matrix, neighbours, temperatures, rng
            )

        # Sanity-check against the shared evaluator before exposing diagnostics.
        evaluated = np.asarray(matrix_energy(states, matrix), dtype=np.int64)
        if not np.array_equal(evaluated, final):
            raise RuntimeError("simulated-annealing result energy is inconsistent")
        self.requests.append(request)
        self.last_initial_energies = initial.copy()
        self.last_final_energies = final.copy()
        return states
