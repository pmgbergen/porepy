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
    def __call__(self, values: np.ndarray) -> dict[str, float]:
        """Compute the norms of an array.

        Parameters:
            values: Array to compute the norms of.

        Returns:
            Dictionary mapping a name (e.g., of a variable or equation) to its norm.

        """
        pass

    def setup(self, comm: pp.Communicator, indexer: pp.ad.Indexer) -> Metric:
        """Prepare the metric for vectors of a partitioned (parallel) model.

        Called by the nonlinear solver if there is more than one process. Metrics that
        take the model get the communicator from it and need nothing here.

        Parameters:
            comm: The communicator of the model's grid.
            indexer: Describes the vectors the metric will be applied to.

        Returns:
            The metric to use for such vectors.

        """
        return self


def _normalized_euclidean_norm(
    values: np.ndarray, comm: pp.Communicator | None = None
) -> float:
    """Compute the Euclidean norm of an array, normalized by the root of its size.

    Parameters:
        values: Array to compute the norm of.
        comm: If given, ``values`` are this process's owned entries of a distributed
            array, and the norm of the whole array is computed (collective).

    Returns:
        Normalized norm of ``values``. Zero if ``values`` is empty.

    """
    if comm is None:
        return float(
            np.linalg.norm(values) / np.sqrt(values.size) if values.size > 0 else 0.0
        )
    squares = comm.sum(float(np.sum(np.abs(values) ** 2)))
    size = comm.sum(values.size)
    return float(np.sqrt(squares / size)) if size > 0 else 0.0


def _norms_by_name(
    comm: pp.Communicator, indexer: pp.ad.Indexer, values: np.ndarray
) -> dict[str, float]:
    """Normalized Euclidean norm of each variable or equation block.

    Parameters:
        comm: The communicator of the grid.
        indexer: Describes ``values``.
        values: A vector of variables or equations.

    Returns:
        Dictionary mapping each name to the norm of its block.

    """
    if comm.size == 1:
        return {
            name: _normalized_euclidean_norm(
                values[np.concatenate(list(domains.values()))]
            )
            for name, domains in indexer.group_by_name().items()
        }
    owned = comm.owned_dofs(indexer)
    # Not group_by_name(): it drops names without DOFs, and a process without e.g.
    # fracture cells must still take part in the reductions for the fracture unknowns.
    blocks: dict[str, list[np.ndarray]] = {}
    for item, dofs in indexer.indices.items():
        blocks.setdefault(item.name, []).append(dofs)
    norms = {}
    for name, dofs_list in blocks.items():
        dofs = np.concatenate(dofs_list)
        if comm.sum(dofs.size) > 0:
            norms[name] = _normalized_euclidean_norm(values[dofs[owned[dofs]]], comm)
    return norms


def _initialize_indexer[T: (pp.ad.EquationOnDomain, pp.ad.Variable)](
    model: pp.PorePyModel,
    global_indexer: pp.ad.Indexer[T],
    tags: Sequence[pp.solvers.OperatorTag[T]] | None,
) -> pp.ad.Indexer[T]:
    """Get the indexer to be used by a metric, restricted to ``tags`` if given.

    Parameters:
        model: The PorePy model, passed on when restricting the indexer.
        global_indexer: Indexer over all variables or equations of the model.
        tags: Tags defining a subset of variables or equations. If None, no
            restriction is made.

    Returns:
        ``global_indexer`` if ``tags`` is None, otherwise an indexer restricted to the
        entries identified by ``tags``.

    """
    if tags is not None:
        # Restrict to a subset of variables or equations.
        return global_indexer.construct_restricted_indexer_from_tags(
            tags=tags, model=model
        )
    return global_indexer


class EuclideanMetric(Metric):
    """Plain Euclidean norm of an array, without splitting into variables or equations.

    The norm is normalized by the square root of the array size. The result is a
    dictionary with the single key ``"norm"``.

    """

    _comm: pp.Communicator | None = None
    """Set by :meth:`setup` for a parallel model."""
    _owned: np.ndarray
    """Owned entries of the vectors, set together with :attr:`_comm`."""

    def setup(self, comm: pp.Communicator, indexer: pp.ad.Indexer) -> Metric:
        """A copy of the metric that only counts owned entries, and reduces.

        A copy, because one instance is typically given for both increments and
        residuals, whose entries are ordered differently.

        Parameters:
            comm: The communicator of the model's grid.
            indexer: Describes the vectors the metric will be applied to.

        Returns:
            The new metric.

        """
        bound = type(self)()
        bound._comm, bound._owned = comm, comm.owned_dofs(indexer)
        return bound

    def __call__(self, values: np.ndarray) -> dict[str, float]:
        """Compute the Euclidean norm of an array.

        Parameters:
            values: Array to compute the norm of.

        Returns:
            Dictionary with the key ``"norm"`` and the norm as value.

        """
        if self._comm is not None:
            values = values[self._owned]
        return {"norm": _normalized_euclidean_norm(values, self._comm)}


class VariableBasedEuclideanMetric(Metric):
    """Plain Euclidean norm for variables, computed per variable block.

    Parameters:
        model: The model used to compute the metric.
        variable_tags: Define a subset of variables to evaluate the metric on. If
            None (default), uses all variables.

    """

    def __init__(
        self,
        model: pp.PorePyModel,
        variable_tags: Optional[list[pp.solvers.VariableTag]] = None,
    ) -> None:
        self.model = model
        """The PorePy model to access variable DoFs."""
        self.variable_tags = variable_tags
        """Define a subset of variables to evaluate the metric on. If None (default),
        uses all variables.

        """
        self.variable_indexer: pp.ad.VariableIndexer | None = None
        """Indexer for a subset of variables provided by :attr:`variable_tags`.
        Initialized the first time the metric is called.

        """

    def __call__(self, values: np.ndarray) -> dict[str, float]:
        """Compute the Euclidean norm of each separate variable.

        Parameters:
            values: Algebraic representation of a mixed-dimensional variable.

        Returns:
            Dictionary mapping each variable name to the norm of its block of
            ``values``.

        """
        # Lazy initialization of variable indexer.
        if self.variable_indexer is None:
            self.variable_indexer = _initialize_indexer(
                model=self.model,
                global_indexer=self.model.equation_system.variable_indexer,
                tags=self.variable_tags,
            )

        return _norms_by_name(self.model.mdg.comm, self.variable_indexer, values)


class EquationBasedEuclideanMetric(Metric):
    """Plain Euclidean norm for equations, computed per equation block.

    Parameters:
        model: The model used to compute the metric.
        equation_tags: Define a subset of equations to evaluate the metric on. If
            None (default), uses all equations.

    """

    def __init__(
        self,
        model: pp.PorePyModel,
        equation_tags: Optional[list[pp.solvers.EquationTag]] = None,
    ) -> None:
        self.model = model
        """The PorePy model to access equation DoFs."""
        self.equation_tags = equation_tags
        """Define a subset of equations to evaluate the metric on. If None (default),
        uses all equations.

        """
        self.equation_indexer: pp.ad.EquationIndexer | None = None
        """Indexer for a subset of equations provided by :attr:`equation_tags`.
        Initialized the first time the metric is called.

        """

    def __call__(self, values: np.ndarray) -> dict[str, float]:
        """Compute the Euclidean norm of each separate equation.

        Parameters:
            values: Algebraic representation of a mixed-dimensional equation.

        Returns:
            Dictionary mapping each equation name to the norm of its block of
            ``values``.

        """
        # Lazy initialization of equation indexer.
        if self.equation_indexer is None:
            self.equation_indexer = _initialize_indexer(
                model=self.model,
                global_indexer=self.model.equation_system.equation_indexer,
                tags=self.equation_tags,
            )

        return _norms_by_name(self.model.mdg.comm, self.equation_indexer, values)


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
    if comm.size > 1:  # Count each cell once, on its owner.
        owned = [comm.owned_cells(cast(pp.Grid, grid)) for grid in grids]
        integrals = integrals[np.concatenate(owned)]
    return float(np.sqrt(comm.sum(integrals)))


class VariableBasedLebesgueMetric(Metric):
    """Lebesgue L2 norm for variables, computed per variable block.

    Parameters:
        model: The model used to compute the metric.
        variable_tags: Define a subset of variables to evaluate the metric on. If
            None (default), uses all variables.

    """

    def __init__(
        self,
        model: pp.PorePyModel,
        variable_tags: Optional[list[pp.solvers.VariableTag]] = None,
    ) -> None:
        self.model = model
        """The PorePy model to access variable DoFs."""
        self.variable_tags = variable_tags
        """Define a subset of variables to evaluate the metric on. If None (default),
        uses all variables.

        """
        self.variable_indexer: pp.ad.VariableIndexer | None = None
        """Indexer for a subset of variables provided by :attr:`variable_tags`.
        Initialized the first time the metric is called.

        """

    def __call__(self, values: np.ndarray) -> dict[str, float]:
        """Compute the Lebesgue L2 norm of each separate variable.

        Parameters:
            values: Algebraic representation of a mixed-dimensional variable.

        Returns:
            Dictionary mapping each variable name to the norm of the corresponding
            part of ``values``.

        """
        # Lazy initialization of variable indexer.
        if self.variable_indexer is None:
            self.variable_indexer = _initialize_indexer(
                model=self.model,
                global_indexer=self.model.equation_system.variable_indexer,
                tags=self.variable_tags,
            )
        variable_indexer = self.variable_indexer

        # Sanity check: Ensure that variables are defined on cells.
        for variable in variable_indexer.indices:
            dof_info = variable.source.dof_info

            if dof_info.faces != 0 or dof_info.nodes != 0:
                raise NotImplementedError(
                    """VariableBasedLebesgueMetric currently only supports """
                    """variables defined on cells."""
                )

        norms = {v.name: 0.0 for v in variable_indexer.indices}

        for variable, indices in variable_indexer.indices.items():
            dim = variable.source.dof_info.cells
            space = OperatorSpace.from_domains(
                [variable.domain], {GridEntity.cells: dim}
            )
            variable_values = pp.ad.DenseArray(
                values[indices], source=space, target=space
            )
            domains: pp.GridLikeSequence = [variable.domain]  # type: ignore[assignment]
            norms[variable.name] += (
                _lebesgue2_norm(self.model, variable_values, dim, domains) ** 2
            )
        for name in norms:
            norms[name] = np.sqrt(norms[name])

        return norms


class EquationBasedLebesgueMetric(Metric):
    """Lebesgue L2 norm for equations, computed per equation block.

    NOTE: Assumes equations are intensive quantities and defined only on cells.

    Parameters:
        model: The model used to compute the metric.
        equation_tags: Define a subset of equations to evaluate the metric on. If
            None (default), uses all equations.

    """

    def __init__(
        self,
        model: pp.PorePyModel,
        equation_tags: Optional[list[pp.solvers.EquationTag]] = None,
    ) -> None:
        self.model = model
        """The PorePy model to access equation DoFs."""
        self.equation_tags = equation_tags
        """Define a subset of equations to evaluate the metric on. If None (default),
        uses all equations.

        """
        self.equation_indexer: pp.ad.EquationIndexer | None = None
        """Indexer for a subset of equations provided by :attr:`equation_tags`.
        Initialized the first time the metric is called.

        """

    def __call__(self, values: np.ndarray) -> dict[str, float]:
        """Compute the Lebesgue L2 norm of each separate equation.

        Parameters:
            values: Algebraic representation of a mixed-dimensional equation.

        Returns:
            Dictionary mapping each equation name to the norm of the corresponding
            part of ``values``.

        """
        # Lazy initialization of equation indexer.
        if self.equation_indexer is None:
            self.equation_indexer = _initialize_indexer(
                model=self.model,
                global_indexer=self.model.equation_system.equation_indexer,
                tags=self.equation_tags,
            )

        equation_system = self.model.equation_system
        norms: dict[str, float] = {}
        for name, grids_dofs in self.equation_indexer.group_by_name().items():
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
                self.model, intensive_equation_values, 1, domains
            )

        return norms
