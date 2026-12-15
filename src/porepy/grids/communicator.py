"""Global operations over the cells of a mixed-dimensional grid.

Code that needs a quantity of the whole domain (a maximum, a sum, a norm, a yes/no
decision) gets it from ``mdg.comm``, and is then correct both for serial runs and for
runs on a partitioned grid with MPI::

    owned = mdg.comm.owned_cells(sd)
    largest = mdg.comm.max(np.abs(values[owned]))

This module is the serial (dummy) version and knows nothing about MPI. The MPI-aware
subclass is defined in `pp_solvers`.

Most methods are collective: in parallel, every process must call them, in the same
order, or the run hangs. The docstring of each method says whether it is collective.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    import porepy as pp

__all__ = ["Communicator"]


class Communicator:
    """Reductions over the whole domain; this base class is the serial case."""

    @property
    def size(self) -> int:
        """Number of processes sharing the grid."""
        return 1

    @property
    def rank(self) -> int:
        """Index of this process."""
        return 0

    def _allreduce(self, value: float, op: Literal["sum", "max", "min"]) -> float:
        """Combine one number from every process.

        Collective: all processes must call it, in the same order.

        Parameters:
            value: The number of this process.
            op: How to combine.

        Returns:
            The same result on all processes.

        """
        return value

    def owned_cells(self, grid: pp.Grid | pp.MortarGrid) -> np.ndarray:
        """Which cells of a grid belong to this process.

        Not collective: it only uses information of this process.

        Parameters:
            grid: A subdomain or interface grid.

        Returns:
            Boolean array of ``shape=(num_cells,)``.

        """
        return np.ones(grid.num_cells, dtype=bool)

    def assert_sequential(self, what: str = "This operation") -> None:
        """Raise if the grid is partitioned between processes.

        Not collective: the number of processes is the same on all of them, so they all
        raise or none does.

        Parameters:
            what: Name of the code that works on a sequential run only, used in the
                error message.

        Raises:
            RuntimeError: If :attr:`size` is larger than one.

        """
        if self.size > 1:
            raise RuntimeError(f"{what} does not support parallel runs.")

    def any(self, flag: bool) -> bool:
        """Whether ``flag`` is true on any process.

        Collective: all processes must call it, in the same order.

        Parameters:
            flag: The condition on this process.

        Returns:
            The same boolean on all processes.

        """
        return bool(self._allreduce(float(bool(flag)), "max"))

    def all(self, flag: bool) -> bool:
        """Whether ``flag`` is true on all processes.

        Collective: all processes must call it, in the same order.

        Parameters:
            flag: The condition on this process.

        Returns:
            The same boolean on all processes.

        """
        return bool(self._allreduce(float(bool(flag)), "min"))

    def sum(self, values: np.ndarray | float) -> float:
        """Sum over the whole domain.

        Collective: all processes must call it, in the same order.

        Parameters:
            values: Values of this process. Select the owned entries first, e.g. with
                :meth:`owned_cells`, or ghost values are counted twice.

        Returns:
            The sum.

        """
        return self._allreduce(float(np.sum(values)), "sum")

    def max(self, values: np.ndarray | float) -> float:
        """Maximum over the whole domain.

        Collective: all processes must call it, in the same order.

        Parameters:
            values: Values of this process, see :meth:`sum`.

        Returns:
            The maximum; ``-inf`` if there are no values anywhere.

        """
        return self._allreduce(float(np.max(values, initial=-np.inf)), "max")

    def min(self, values: np.ndarray | float) -> float:
        """Minimum over the whole domain, see :meth:`max`.

        Collective: all processes must call it, in the same order.

        Parameters:
            values: Values of this process, see :meth:`sum`.

        Returns:
            The minimum; ``inf`` if there are no values anywhere.

        """
        return self._allreduce(float(np.min(values, initial=np.inf)), "min")
