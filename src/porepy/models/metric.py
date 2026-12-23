"""Collection of metrics.

From plain Euclidean norms to model-specific L2 norms of states and equations.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import partial
from typing import cast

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

        Parameters:
            values: Array to compute the norms of.
            model: The PorePy model.
            indexer: Describes the layout of ``values``: the variable indexer for
                increments and solutions, the equation indexer for residuals.

        Returns:
            Dictionary mapping a name (e.g., of a variable or equation) to its norm.

        """
        pass


def _normalized_euclidean_norm(values: np.ndarray) -> float:
    """Compute the Euclidean norm of an array, normalized by the root of its size.

    Parameters:
        values: Array to compute the norm of.

    Returns:
        Normalized norm of ``values``. Zero if ``values`` is empty.

    """
    return float(
        np.linalg.norm(values) / np.sqrt(values.size) if values.size > 0 else 0.0
    )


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
        return {"norm": _normalized_euclidean_norm(values)}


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

        Parameters:
            values: Algebraic representation of mixed-dimensional variables or
                equations.
            model: See :meth:`Metric.__call__`.
            indexer: See :meth:`Metric.__call__`.

        Returns:
            Dictionary mapping each name to the norm of its block of ``values``. Names
            with no entries are left out.

        """
        norms = {}
        for name, domains in indexer.group_by_name().items():
            dofs = np.concatenate(list(domains.values()))
            norms[name] = _normalized_euclidean_norm(values[dofs])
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
            equation.
        dim: Dimension of the variable or equation.
        grids: Grids over which to integrate.

    Returns:
        Lebesgue L2 norm of ``values`` over ``grids``.

    """
    domain_and_range = OperatorSpace.from_domains(grids)
    l2_norm = pp.ad.Function(partial(pp.ad.l2_norm, dim), "l2_norm", domain_and_range)
    return float(
        np.sqrt(
            np.sum(
                model.equation_system.evaluate(
                    model.volume_integral(
                        l2_norm(values) * l2_norm(values),
                        grids,
                        1,
                    )
                )
            )
        )
    )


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

        # One variable of each name gives the dofs per cell, which is the same on all
        # domains of the name.
        variables = {variable.name: variable for variable in indexer.indices}
        norms: dict[str, float] = {}
        for name, grids_dofs in indexer.group_by_name().items():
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
