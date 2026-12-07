"""Global operations over the cells of a mixed-dimensional grid.

Code that needs a quantity of the whole domain (a maximum, a sum, a norm, a yes/no
decision) gets it from ``mdg.comm``, and is then correct both for serial runs and for
runs on a partitioned grid::

    largest_flux = mdg.comm.max(np.abs(flux), grid=sd, entity="faces")

This module is the serial version and knows nothing about MPI. A partitioned mdg
carries a subclass of :class:`Communicator` (see ``pp_solvers.parallel``), where each
rank holds *owned* cells and copies of other ranks' *ghost* cells.

All methods except :meth:`Communicator.owned_cells` and
:meth:`Communicator.owned_dofs` are collective: in parallel, every rank must call them,
in the same order, or the run hangs.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    import porepy as pp

__all__ = ["Communicator"]


class Communicator:
    """Reductions over the whole domain; this base class is the serial case.

    A parallel subclass overrides :attr:`size`, :attr:`rank`, :meth:`owned_cells` and
    :meth:`_allreduce`.

    """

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

        Parameters:
            value: The number of this process.
            op: How to combine.

        Returns:
            The same result on all processes.

        """
        return value

    def owned_cells(self, grid: pp.Grid | pp.MortarGrid) -> np.ndarray:
        """Which cells of a grid belong to this process.

        Parameters:
            grid: A subdomain or interface grid.

        Returns:
            Boolean array of ``shape=(num_cells,)``.

        """
        return np.ones(grid.num_cells, dtype=bool)

    def owned_dofs(self, indexer: pp.ad.Indexer) -> np.ndarray:
        """Which entries of an equation or variable vector belong to this process.

        Assumes that the values of each equation or variable on a grid are stored cell
        by cell, with the same number of values in every cell.

        Parameters:
            indexer: Equation or variable indexer describing the vector.

        Returns:
            Boolean array of ``shape=(indexer.size,)``.

        """
        owned = np.ones(indexer.size, dtype=bool)
        if self.size == 1:
            return owned
        for item, dofs in indexer.indices.items():
            if dofs.size > 0:
                cells = self.owned_cells(item.domain)
                owned[dofs] = np.repeat(cells, dofs.size // cells.size)
        return owned

    def any(self, flag: bool) -> bool:
        """Whether ``flag`` is true on any process.

        Parameters:
            flag: The condition on this process.

        Returns:
            The same boolean on all processes.

        """
        return bool(self._allreduce(float(bool(flag)), "max"))

    def sum(
        self, values: np.ndarray | float, grid: pp.Grid | pp.MortarGrid | None = None
    ) -> float:
        """Sum over the whole domain.

        Parameters:
            values: Values of this process. If ``grid`` is given, cell values on that
                grid (one or several per cell, stored cell by cell), and ghost cells
                are left out. Otherwise all values are counted.
            grid: The grid the values live on.

        Returns:
            The sum.

        """
        return self._allreduce(float(np.sum(self._select(values, grid))), "sum")

    def max(
        self,
        values: np.ndarray | float,
        grid: pp.Grid | pp.MortarGrid | None = None,
        entity: Literal["cells", "faces"] = "cells",
    ) -> float:
        """Maximum over the whole domain.

        Parameters:
            values: As in :meth:`sum`, or face values if ``entity`` is ``"faces"``.
            grid: The grid the values live on.
            entity: Whether the values are cell or face values.

        Returns:
            The maximum; ``-inf`` if there are no values anywhere.

        """
        selected = self._select(values, grid, entity)
        return self._allreduce(float(np.max(selected, initial=-np.inf)), "max")

    def min(
        self,
        values: np.ndarray | float,
        grid: pp.Grid | pp.MortarGrid | None = None,
        entity: Literal["cells", "faces"] = "cells",
    ) -> float:
        """Minimum over the whole domain, see :meth:`max`.

        Parameters:
            values: As in :meth:`max`.
            grid: The grid the values live on.
            entity: Whether the values are cell or face values.

        Returns:
            The minimum; ``inf`` if there are no values anywhere.

        """
        selected = self._select(values, grid, entity)
        return self._allreduce(float(np.min(selected, initial=np.inf)), "min")

    def _select(
        self,
        values: np.ndarray | float,
        grid: pp.Grid | pp.MortarGrid | None,
        entity: Literal["cells", "faces"] = "cells",
    ) -> np.ndarray:
        """The values this process contributes to a reduction.

        Parameters:
            values: Values on this process.
            grid: The grid they live on, or None to keep all of them.
            entity: Whether they are cell or face values.

        Returns:
            The values of owned cells, or of the faces of owned cells. The latter are
            the faces on which a local discretization is exact. A face between two
            processes counts for both, which does not matter for a maximum or minimum
            (:meth:`sum` does not accept face values).

        """
        array = np.ravel(values)
        if grid is None or self.size == 1 or array.size == 0:
            return array
        owned = self.owned_cells(grid)
        if entity == "faces":
            owned = abs(grid.cell_faces) @ owned.astype(int) > 0  # type: ignore
        return array[np.repeat(owned, array.size // owned.size)]
