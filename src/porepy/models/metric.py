"""Collection of metrics.

From plain Euclidean norms to model-specific L2 norms of states and equations.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial
from typing import Optional, Sequence, cast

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


def _norms_by_name(
    values: np.ndarray, model: pp.PorePyModel, indexer: pp.ad.Indexer
) -> dict[str, float]:
    """Normalized Euclidean norm of each variable or equation block.

    MPI: The norms of the whole distributed arrays are computed (collective). For n
    names, this makes 2n collective reductions.

    Parameters:
        values: A vector of variables or equations. If running with MPI, only the
            entities owned by this process.
        model: The PorePy model.
        indexer: Describes the layout of ``values``.

    Returns:
        Dictionary mapping each name to the norm of its block. A name that has no
        entries on any process is left out.

    """
    comm = model.mdg.comm
    owned = indexer.owned(comm)
    norms = {}
    # Names without entries here must be kept: a process without e.g. fracture cells
    # still takes part in the reductions for the fracture unknowns.
    for name, domains in indexer.group_by_name(drop_empty=False).items():
        dofs = np.concatenate(list(domains.values()))
        # Filtering out ghost entries.
        # Example step by step:
        # values = [5.5, 9.1, 2.2, 1.3, 4.9, 1.4]
        # owned  = [F,   T,   T,   F,   T,   T  ]
        # dofs   = [1, 2, 3]
        # owned[dofs]        -> [T, T, F]
        # dofs[owned[dofs]]  -> [2, 3]
        # values[[1, 2]]     -> [2.2, 1.3]
        owned_part = values[dofs[owned[dofs]]]
        size = comm.sum(owned_part.size)
        if size > 0:
            norms[name] = _normalized_euclidean_norm(owned_part, comm, global_size=size)
    return norms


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

        Parameters:
            values: Array to compute the norm of.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary with the key ``"norm"`` and the norm as value.

        """
        comm = model.mdg.comm
        return {"norm": _normalized_euclidean_norm(values[indexer.owned(comm)], comm)}


class VariableBasedEuclideanMetric(Metric):
    """Plain Euclidean norm for variables, computed per variable name."""

    def __call__(
        self,
        values: np.ndarray,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
    ) -> dict[str, float]:
        """Compute the Euclidean norm of each separate variable.

        Parameters:
            values: Algebraic representation of a mixed-dimensional variable.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary mapping each variable name to the norm of its block of
            ``values``.

        """
        return _norms_by_name(values, model, indexer)


class EquationBasedEuclideanMetric(Metric):
    """Plain Euclidean norm for equations, computed per equation name."""

    def __call__(
        self,
        values: np.ndarray,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
    ) -> dict[str, float]:
        """Compute the Euclidean norm of each separate equation.

        Parameters:
            values: Algebraic representation of a mixed-dimensional equation.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary mapping each equation name to the norm of its block of
            ``values``.

        """
        return _norms_by_name(values, model, indexer)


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
            equation. If running with MPI, only the entities owned by this process.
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

        Parameters:
            values: Algebraic representation of a mixed-dimensional variable.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary mapping each variable name to the norm of the corresponding
            part of ``values``.

        """

        # Sanity check: Ensure that variables are defined on cells.
        for variable in indexer.indices:
            dof_info = variable.source.dof_info

            if dof_info.faces != 0 or dof_info.nodes != 0:
                raise NotImplementedError(
                    """VariableBasedLebesgueMetric currently only supports """
                    """variables defined on cells."""
                )

        norms = {v.name: 0.0 for v in indexer.indices}

        for variable, indices in indexer.indices.items():
            dim = variable.source.dof_info.cells
            space = OperatorSpace.from_domains(
                [variable.domain], {GridEntity.cells: dim}
            )
            variable_values = pp.ad.DenseArray(
                values[indices], source=space, target=space
            )
            domains: pp.GridLikeSequence = [variable.domain]  # type: ignore[assignment]
            norms[variable.name] += (
                _lebesgue2_norm(model, variable_values, dim, domains) ** 2
            )
        for name in norms:
            norms[name] = np.sqrt(norms[name])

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
        for name, grids_dofs in indexer.group_by_name().items():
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
