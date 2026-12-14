"""Collection of metrics.

From plain Euclidean norms to model-specific L2 norms of states and equations.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from typing import Optional, Sequence, cast

import numpy as np

import porepy as pp
from porepy.numerics.ad.grid_entity import GridEntity
from porepy.numerics.ad.operator_space import OperatorSpace
from porepy.numerics.ad.operators import DenseArray


@dataclass(frozen=True, eq=False)
class VectorContext:
    """What a metric or a convergence criterion needs to know about a vector.

    Metrics and criteria can be created before there is a model, so the model and the
    layout of the vector are given when they are applied.

    Parameters:
        model: The PorePy model. Its :attr:`~porepy.models.abstract_equations.mdg`
            gives the communicator, and some metrics need it to integrate.
        indexer: Describes the vector: the variable indexer for increments and
            solutions, the equation indexer for residuals.

    """

    model: pp.PorePyModel
    indexer: pp.ad.Indexer

    @property
    def comm(self) -> pp.Communicator:
        """The communicator of the model's grid."""
        return self.model.mdg.comm

    _selections: dict[tuple, tuple[VectorContext, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False
    )
    """Results of :meth:`select`, by the tags."""

    def check_size(self, values: np.ndarray) -> None:
        """Check that an array is a vector of the kind that this context describes.

        Parameters:
            values: The array to check.

        Raises:
            ValueError: If the array does not have the size of :attr:`indexer`.

        """
        if values.size != self.indexer.size:
            raise ValueError(
                f"The vector has {values.size} entries, but its context describes "
                f"{self.indexer.size}."
            )

    def select(
        self, tags: Sequence[pp.solvers.OperatorTag] | None
    ) -> tuple[VectorContext, np.ndarray | slice]:
        """Get the part of the vector given by tags.

        The result is computed once per set of tags and kept.

        Parameters:
            tags: Tags defining a subset of variables or equations. If None, all of
                them are selected. Tagged operators that are not in the vector are
                ignored.

        Returns:
            Tuple containing:
                - A context describing the selected part as a vector of its own, that
                  is, with indices counted from zero. ``self`` if ``tags`` is None.
                - The indices of the selected part in the vector of ``self``, so that
                  ``values[indices]`` is the vector the new context describes. A
                  slice of everything if ``tags`` is None.

        """
        if tags is None:
            return self, slice(None)
        key = tuple(tags)
        if key not in self._selections:
            selected, _ = self.indexer.filter_by_tags(tags=tags, model=self.model)
            selected = [item for item in selected if item in self.indexer.indices]
            context = VectorContext(
                self.model, self.indexer.construct_restricted_indexer(selected)
            )
            self._selections[key] = (context, self.indexer.projection_indices(selected))
        return self._selections[key]


class Metric(ABC):
    """Abstract base class for metrics used in convergence checks.

    A metric maps an array of values (e.g., a nonlinear increment or a residual) to a
    dictionary of named norms.

    """

    @abstractmethod
    def __call__(self, values: np.ndarray, context: VectorContext) -> dict[str, float]:
        """Compute the norms of an array.

        Parameters:
            values: Array to compute the norms of.
            context: Describes ``values``. The norms are those of the whole array,
                also if it is distributed (collective).

        Returns:
            Dictionary mapping a name (e.g., of a variable or equation) to its norm.

        Raises:
            ValueError: If ``values`` does not have the size that ``context``
                describes.

        """
        pass


def _normalized_euclidean_norm(values: np.ndarray, comm: pp.Communicator) -> float:
    """Compute the Euclidean norm of an array, normalized by the root of its size.

    Parameters:
        values: The entries of the array owned by this process, see
            :meth:`~porepy.numerics.ad.indexers.Indexer.owned`. All entries if
            the communicator is serial.
        comm: The communicator of the grid. The norm of the whole array is computed
            (collective).

    Returns:
        Normalized norm of the whole array. Zero if it is empty.

    """
    squares = comm.sum(float(np.vdot(values, values)))
    size = comm.sum(values.size)
    return float(np.sqrt(squares / size)) if size > 0 else 0.0


def _norms_by_name(context: VectorContext, values: np.ndarray) -> dict[str, float]:
    """Normalized Euclidean norm of each variable or equation block.

    Parameters:
        context: Describes ``values``.
        values: A vector of variables or equations.

    Returns:
        Dictionary mapping each name to the norm of its block. A name that has no
        entries on any process is left out.

    """
    comm = context.comm
    owned = context.indexer.owned(comm)
    norms = {}
    # Names without entries here must be kept: a process without e.g. fracture cells
    # still takes part in the reductions for the fracture unknowns.
    for name, domains in context.indexer.group_by_name(drop_empty=False).items():
        dofs = np.concatenate(list(domains.values()))
        if comm.sum(dofs.size) > 0:
            norms[name] = _normalized_euclidean_norm(values[dofs[owned[dofs]]], comm)
    return norms


class EuclideanMetric(Metric):
    """Plain Euclidean norm of an array, without splitting into variables or equations.

    The norm is normalized by the square root of the array size. The result is a
    dictionary with the single key ``"norm"``.

    """

    def __call__(self, values: np.ndarray, context: VectorContext) -> dict[str, float]:
        """Compute the Euclidean norm of an array.

        Parameters:
            values: Array to compute the norm of.
            context: Describes ``values``.

        Returns:
            Dictionary with the key ``"norm"`` and the norm as value.

        """
        context.check_size(values)
        return {
            "norm": _normalized_euclidean_norm(
                values[context.indexer.owned(context.comm)], context.comm
            )
        }


class VariableBasedEuclideanMetric(Metric):
    """Plain Euclidean norm for variables, computed per variable block.

    Parameters:
        variable_tags: Define a subset of variables to evaluate the metric on. If
            None (default), uses all variables.

    """

    def __init__(
        self,
        variable_tags: Optional[list[pp.solvers.VariableTag]] = None,
    ) -> None:
        self.variable_tags = variable_tags
        """Define a subset of variables to evaluate the metric on. If None (default),
        uses all variables.

        """

    def __call__(self, values: np.ndarray, context: VectorContext) -> dict[str, float]:
        """Compute the Euclidean norm of each separate variable.

        Parameters:
            values: Algebraic representation of a mixed-dimensional variable.
            context: Describes ``values``.

        Returns:
            Dictionary mapping each variable name to the norm of its block of
            ``values``.

        """
        context.check_size(values)
        selected, projection = context.select(self.variable_tags)
        return _norms_by_name(selected, values[projection])


class EquationBasedEuclideanMetric(Metric):
    """Plain Euclidean norm for equations, computed per equation block.

    Parameters:
        equation_tags: Define a subset of equations to evaluate the metric on. If
            None (default), uses all equations.

    """

    def __init__(
        self,
        equation_tags: Optional[list[pp.solvers.EquationTag]] = None,
    ) -> None:
        self.equation_tags = equation_tags
        """Define a subset of equations to evaluate the metric on. If None (default),
        uses all equations.

        """

    def __call__(self, values: np.ndarray, context: VectorContext) -> dict[str, float]:
        """Compute the Euclidean norm of each separate equation.

        Parameters:
            values: Algebraic representation of a mixed-dimensional equation.
            context: Describes ``values``.

        Returns:
            Dictionary mapping each equation name to the norm of its block of
            ``values``.

        """
        context.check_size(values)
        selected, projection = context.select(self.equation_tags)
        return _norms_by_name(selected, values[projection])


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

    Parameters:
        variable_tags: Define a subset of variables to evaluate the metric on. If
            None (default), uses all variables.

    """

    def __init__(
        self,
        variable_tags: Optional[list[pp.solvers.VariableTag]] = None,
    ) -> None:
        self.variable_tags = variable_tags
        """Define a subset of variables to evaluate the metric on. If None (default),
        uses all variables.

        """

    def __call__(self, values: np.ndarray, context: VectorContext) -> dict[str, float]:
        """Compute the Lebesgue L2 norm of each separate variable.

        Parameters:
            values: Algebraic representation of a mixed-dimensional variable.
            context: Describes ``values``.

        Returns:
            Dictionary mapping each variable name to the norm of the corresponding
            part of ``values``.

        """
        context.check_size(values)
        selected_context, projection = context.select(self.variable_tags)
        values = values[projection]
        selected = selected_context.indexer.indices

        # Sanity check: Ensure that variables are defined on cells.
        for variable in selected:
            dof_info = variable.source.dof_info

            if dof_info.faces != 0 or dof_info.nodes != 0:
                raise NotImplementedError(
                    """VariableBasedLebesgueMetric currently only supports """
                    """variables defined on cells."""
                )

        norms = {v.name: 0.0 for v in selected}

        for variable, indices in selected.items():
            dim = variable.source.dof_info.cells
            space = OperatorSpace.from_domains(
                [variable.domain], {GridEntity.cells: dim}
            )
            variable_values = pp.ad.DenseArray(
                values[indices], source=space, target=space
            )
            domains: pp.GridLikeSequence = [variable.domain]  # type: ignore[assignment]
            norms[variable.name] += (
                _lebesgue2_norm(context.model, variable_values, dim, domains) ** 2
            )
        for name in norms:
            norms[name] = np.sqrt(norms[name])

        return norms


class EquationBasedLebesgueMetric(Metric):
    """Lebesgue L2 norm for equations, computed per equation block.

    NOTE: Assumes equations are intensive quantities and defined only on cells.

    Parameters:
        equation_tags: Define a subset of equations to evaluate the metric on. If
            None (default), uses all equations.

    """

    def __init__(
        self,
        equation_tags: Optional[list[pp.solvers.EquationTag]] = None,
    ) -> None:
        self.equation_tags = equation_tags
        """Define a subset of equations to evaluate the metric on. If None (default),
        uses all equations.

        """

    def __call__(self, values: np.ndarray, context: VectorContext) -> dict[str, float]:
        """Compute the Lebesgue L2 norm of each separate equation.

        Parameters:
            values: Algebraic representation of a mixed-dimensional equation.
            context: Describes ``values``.

        Returns:
            Dictionary mapping each equation name to the norm of the corresponding
            part of ``values``.

        """
        equation_system = context.model.equation_system
        norms: dict[str, float] = {}
        context.check_size(values)
        selected_context, projection = context.select(self.equation_tags)
        values = values[projection]
        for name, grids_dofs in selected_context.indexer.group_by_name().items():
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
            norms[name] = _lebesgue2_norm(
                context.model, intensive_equation_values, 1, domains
            )

        return norms
