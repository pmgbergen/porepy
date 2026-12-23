"""Collection of metrics.

From plain Euclidean norms to model-specific L2 norms of states and equations.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial
from typing import Optional, cast

import numpy as np

import porepy as pp
from porepy.numerics.ad.grid_entity import GridEntity
from porepy.numerics.ad.operator_space import OperatorSpace
from porepy.numerics.ad.operators import DenseArray


class Metric(ABC):
    """Abstract base class for metrics used in convergence checks.

    A metric maps an array of values (e.g., a nonlinear increment or a residual) to a
    dictionary of named norms.

    """

    @abstractmethod
    def __call__(
        self,
        values: np.ndarray,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
    ) -> dict[str, float]:
        """Compute the norms of an array.

        In a parallel run (MPI), the norms are computed by collective operations, over
        the whole distributed domain.

        Parameters:
            values: Array to compute the norms of.
            model: The PorePy model.
            indexer: Describes the layout of ``values``: the variable indexer for
                increments and solutions, the equation indexer for residuals.

        Returns:
            Dictionary mapping a name (e.g., of a variable or equation) to its norm.

        """
        pass


def _normalized_euclidean_norm(
    values: np.ndarray, comm: pp.Communicator, global_size: Optional[float] = None
) -> float:
    """Compute the Euclidean norm of an array, normalized by the root of its size.

    MPI: The norm of the whole distributed array is computed (collective).

    Parameters:
        values: The entries of the array. If running with MPI, only the entities owned
            by this process.
        comm: The communicator of the grid.
        global_size: The size of ``values`` over all the distributed array. If not
            passed, computed in place by one extra reduction.

    Returns:
        Normalized norm of the whole array. Zero if it is empty.

    """
    squares = comm.sum(float(np.vdot(values, values)))
    if global_size is None:
        global_size = comm.sum(values.size)
    return float(np.sqrt(squares / global_size)) if global_size > 0 else 0.0


class EuclideanMetric(Metric):
    """Plain Euclidean norm of an array, without splitting into variables or equations.

    The norm is normalized by the square root of the array size. The result is a
    dictionary with the single key ``"norm"``.

    """

    def __call__(
        self,
        values: np.ndarray,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
    ) -> dict[str, float]:
        """Compute the Euclidean norm of an array.

        MPI: The norm of the whole distributed array is computed (collective).

        Parameters:
            values: Array to compute the norm of, laid out by ``indexer``. If running
                with MPI, it includes both owned and ghost entries.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary with the key ``"norm"`` and the norm as value.

        """
        comm = model.mdg.comm
        return {"norm": _normalized_euclidean_norm(values[indexer.owned(comm)], comm)}


class BlockEuclideanMetric(Metric):
    """Plain Euclidean norm of each variable or equation, computed per name.

    The vector is split into the blocks of the variables or equations of the same name,
    as described by the indexer that is given with it, and the norm of each block is
    normalized by the square root of its size. The same metric serves vectors of
    variables (increments, solutions) and of equations (residuals), since the indexer
    says which they are.

    """

    def __call__(
        self,
        values: np.ndarray,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
    ) -> dict[str, float]:
        """Compute the Euclidean norm of each variable or equation.

        MPI: The norms of the whole distributed arrays are computed (collective). For n
        names, this makes 2n collective reductions. All processes must have the same
        names, though a process may have no entries of a name, e.g. no cells of a
        fracture.

        Parameters:
            values: Algebraic representation of mixed-dimensional variables or
                equations, laid out by ``indexer``. If running with MPI, it holds all
                entries stored on this process, ghosts included. Only the owned ones
                enter the norm.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary mapping each name to the norm of its block of ``values``. A name
            that has no entries on any process is left out.

        """
        comm = model.mdg.comm
        owned = indexer.owned(comm)
        norms = {}
        # Names without entries here must be kept: a process without e.g. fracture
        # cells still takes part in the reductions for the fracture unknowns.
        for name, domains in indexer.group_by_name(drop_empty=False).items():
            dofs = np.concatenate(list(domains.values()))
            # Filtering out ghost entries.
            owned_part = values[dofs[owned[dofs]]]
            # Step by step explanation of the above operation:
            # values = [7.5, 4.2, 2.7, 1.3, 9.8, 3.1]    # multiple equation names here.
            # owned  = [F,   T,   T,   F,   T,   T  ]    # ghosts at 0 and 3
            # dofs   = [3, 4, 5]                         # block of one name
            # owned[dofs]               -> [F, T, T]
            # dofs[owned[dofs]]         -> [4, 5]
            # values[dofs[owned[dofs]]] -> [9.8, 3.2]

            size = comm.sum(owned_part.size)
            if size > 0:
                norms[name] = _normalized_euclidean_norm(
                    owned_part, comm, global_size=size
                )
        return norms


def _lebesgue2_norm(
    model: pp.PorePyModel,
    values: DenseArray,
    dim: int,
    grids: pp.GridLikeSequence,
) -> float:
    """Compute the Lebesgue L2 norm of a variable or equation.

    Parameters:
        model: The PorePy model, used to evaluate and integrate the norm.
        values: Algebraic representation of a mixed-dimensional variable or
            equation, with an entry for each cell of ``grids`` stored on this process.
            If running with MPI, it includes both owned and ghost entries.
        dim: Dimension of the variable or equation.
        grids: Grids over which to integrate.

    Returns:
        Lebesgue L2 norm of ``values`` over ``grids``.

    """
    domain_and_range = OperatorSpace.from_domains(grids)
    l2_norm = pp.ad.Function(partial(pp.ad.l2_norm, dim), "l2_norm", domain_and_range)
    integrals = cast(
        np.ndarray,
        model.equation_system.evaluate(
            model.volume_integral(
                l2_norm(values) * l2_norm(values),
                grids,
                1,
            )
        ),
    )
    comm = model.mdg.comm
    # Count each cell once, on its owner.
    owned = [comm.owned_cells(cast(pp.Grid, grid)) for grid in grids]
    integrals = integrals[np.concatenate(owned)]
    return float(np.sqrt(comm.sum(integrals)))


class VariableBasedLebesgueMetric(Metric):
    """Lebesgue L2 norm for variables, computed per variable block.

    Variables are intensive quantities: the value in a cell is the value of a field,
    e.g. a pressure, which does not depend on the size of the cell. The norm is the
    square root of the integral of the squared field over the domain, with the values
    used as they are.

    Only variables defined on cells are supported. See
    :class:`EquationBasedLebesgueMetric` for the norm of residuals.

    """

    def __call__(
        self,
        values: np.ndarray,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
    ) -> dict[str, float]:
        """Compute the Lebesgue L2 norm of each separate variable.

        MPI: The norm of each name is a collective operation, also if this process has
        no entries of it, e.g. no cells of a fracture. A name without entries on any
        process has the norm zero.

        Parameters:
            values: Algebraic representation of a mixed-dimensional variable.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary mapping each variable name to the norm of the corresponding
            part of ``values``.

        """

        # One variable of each name gives the dofs per cell, which is the same on all
        # domains of the name.
        variables = {variable.name: variable for variable in indexer.indices}
        norms: dict[str, float] = {}
        for name, grids_dofs in indexer.group_by_name(drop_empty=False).items():
            dof_info = variables[name].source.dof_info
            if dof_info.faces != 0 or dof_info.nodes != 0:
                raise NotImplementedError(
                    """VariableBasedLebesgueMetric currently only supports """
                    """variables defined on cells."""
                )
            dim = dof_info.cells
            indices = np.concatenate(list(grids_dofs.values()))
            domains = cast(pp.GridLikeSequence, list(grids_dofs.keys()))
            space = OperatorSpace.from_domains(domains, {GridEntity.cells: dim})
            variable_values = pp.ad.DenseArray(
                values[indices], source=space, target=space
            )
            norms[name] = _lebesgue2_norm(model, variable_values, dim, domains)

        return norms


class EquationBasedLebesgueMetric(Metric):
    """Lebesgue L2 norm for equations, computed per equation block.

    Residuals of equations are extensive quantities: the value in a cell is the
    equation integrated over the cell, e.g. a mass in a mass balance, so it grows with
    the size of the cell. To get a norm that does not depend on the discretization, each
    value is first divided by the volume of its cell, which gives an intensive quantity
    (a density). The norm is the square root of the integral of the squared density
    over the domain. See :class:`VariableBasedLebesgueMetric` for variables, which are
    intensive and are used as they are.

    Only equations defined on cells are supported.

    """

    def __call__(
        self,
        values: np.ndarray,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
    ) -> dict[str, float]:
        """Compute the Lebesgue L2 norm of each separate equation.

        MPI: The norm of each name is a collective operation, also if this process has
        no entries of it, e.g. no cells of a fracture. A name without entries on any
        process has the norm zero.

        Parameters:
            values: Algebraic representation of a mixed-dimensional equation.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary mapping each equation name to the norm of the corresponding
            part of ``values``.

        """
        equation_system = model.equation_system
        norms: dict[str, float] = {}
        for name, grids_dofs in indexer.group_by_name(drop_empty=False).items():
            indices = np.concatenate(list(grids_dofs.values()))
            domains = cast(pp.GridLikeSequence, list(grids_dofs.keys()))
            equation_dim = equation_system.equations[name].target.dof_info.cells
            equation_values = values[indices].reshape((equation_dim, -1), order="F")
            cell_weights = np.hstack([domain.cell_volumes for domain in domains])
            space = OperatorSpace.from_domains(domains, {GridEntity.cells: 1})
            intensive_equation_values = pp.ad.DenseArray(
                np.linalg.norm(equation_values, ord=2, axis=0) / cell_weights,
                source=space,
                target=space,
            )
            norms[name] = _lebesgue2_norm(model, intensive_equation_values, 1, domains)

        return norms
