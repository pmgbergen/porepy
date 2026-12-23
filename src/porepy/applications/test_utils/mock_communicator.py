"""Mock of a communicator, for tests of collective code without MPI."""

from typing import Literal, Optional

import numpy as np

import porepy as pp


class SecondOfTwoProcesses(pp.Communicator):
    """Pretends to be rank 1 of two processes, to test collective code without MPI.

    The process owns the second half of the cells of every grid, the first half is the
    ghost layer. The other process contributes to each reduction a value taken, in the
    order of the calls, from :attr:`others`. If there are none left, it contributes
    nothing, i.e. the neutral element of the reduction.

    Parameters:
        others: Contributions of the other process to the coming reductions.

    """

    def __init__(self, others: Optional[list[float]] = None) -> None:
        self.others: list[float] = [] if others is None else list(others)
        """Contributions of the other process to the coming reductions."""
        self.calls: list[str] = []
        """The reductions made so far, e.g. ``["sum", "max"]``."""

    @property
    def size(self) -> int:
        """Number of processes: this one and the other."""
        return 2

    @property
    def rank(self) -> int:
        """Rank of this process: the second one."""
        return 1

    def owned_cells(self, grid: pp.Grid | pp.MortarGrid) -> np.ndarray:
        """Mask of the cells owned by this process: the second half of the cells.

        Parameters:
            grid: A subdomain or interface grid.

        Returns:
            Boolean array of ``shape=(grid.num_cells,)``. The first half of the cells,
            the ghost layer, is False.

        """
        return np.arange(grid.num_cells) >= grid.num_cells // 2

    def _allreduce(self, value: float, op: Literal["sum", "max", "min"]) -> float:
        """Combine the value of this process with the next of :attr:`others`.

        The call is recorded in :attr:`calls`.

        Parameters:
            value: The value of this process.
            op: How to combine.

        Returns:
            The combined value. The contribution of the other process is the next of
            :attr:`others`, or the neutral element of ``op`` if there are none left.

        """
        self.calls.append(op)
        neutral = {"sum": 0.0, "max": -np.inf, "min": np.inf}[op]
        other = self.others.pop(0) if self.others else neutral
        return {"sum": value + other, "max": max(value, other)}.get(
            op, min(value, other)
        )
