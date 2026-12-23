"""Mock objects for tests of metrics and convergence criteria."""

from typing import Optional

import numpy as np

import porepy as pp


class _Model:
    """The only part of a model that a metric needs."""

    def __init__(self, comm: pp.Communicator) -> None:
        self.mdg = pp.MixedDimensionalGrid(comm)
        """Mixed-dimensional grid without grids. It supplies the communicator."""


def mock_model(comm: Optional[pp.Communicator] = None) -> pp.PorePyModel:
    """A stand-in for a model, which has only the mixed-dimensional grid and thus the
    communicator.

    Metrics that need more of the model, e.g. to integrate, need a real model.

    Parameters:
        comm: Communicator of the grid, e.g. a mock of a parallel run. If None, a
            sequential one.

    Returns:
        A new model on each call.

    """
    comm = pp.Communicator() if comm is None else comm
    return _Model(comm)  # type: ignore[return-value]


def mock_indexer(size: int) -> pp.ad.Indexer:
    """The layout of a vector of ``size`` entries: one equation with one value in each
    cell of a grid of ``size`` cells.

    Parameters:
        size: Size of the vector. Zero gives an empty indexer.

    Returns:
        The indexer of the vector.

    """
    indices = {}
    if size > 0:
        sd = pp.CartGrid(np.array([size, 1]))
        sd.compute_geometry()
        indices[pp.ad.EquationOnDomain("x", sd)] = np.arange(size)
    return pp.ad.EquationIndexer(indices)  # type: ignore[arg-type]


class LayoutCheckingCriterion(pp.solvers.ConvergenceCriterion):
    """Convergence criterion that checks that the vectors it is given are laid out as
    their indexers say.

    Every block of the solution and of the residual is compared with the values of the
    variable or equation alone, evaluated with the equation system of the model. So a
    block that is put in the wrong place by an indexer fails the check. It needs a real
    model, and it converges at once.

    Parameters:
        require_nonzero_residual: ``default=False``

            Whether to also assert that every residual block has non-zero entries, so
            that blocks cannot be mixed up unnoticed.

    """

    def __init__(self, require_nonzero_residual: bool = False) -> None:
        self.require_nonzero_residual = require_nonzero_residual
        """Whether the residual blocks must have non-zero entries."""
        self.num_checks: int = 0
        """Number of times that the layout was checked."""

    # The base class takes only **kwargs: criteria name the quantities they use.
    def check(  # type: ignore[override]
        self,
        *,
        model: pp.PorePyModel,
        increment: np.ndarray,
        reference_increment: np.ndarray,
        residual: np.ndarray,
        increment_indexer: pp.ad.VariableIndexer,
        residual_indexer: pp.ad.EquationIndexer,
        **kwargs,
    ) -> tuple[pp.solvers.ConvergenceStatus, dict[str, float]]:
        """Check the layout of the solution and of the residual.

        Parameters:
            model: The model, which supplies the equation system.
            increment: The increment, laid out by ``increment_indexer``.
            reference_increment: The solution, laid out by ``increment_indexer``.
            residual: The residual, laid out by ``residual_indexer``.
            increment_indexer: Describes the layout of the increment and the solution.
            residual_indexer: Describes the layout of the residual.
            **kwargs: Other quantities, not used.

        Returns:
            Status "converged" and a dummy information.

        """
        system = model.equation_system
        solution = reference_increment
        assert increment.size == solution.size == increment_indexer.size
        assert residual.size == residual_indexer.size
        for variable, dofs in increment_indexer.indices.items():
            alone = system.get_variable_values(variables=[variable], iterate_index=0)
            np.testing.assert_array_equal(solution[dofs], alone)
        for equation, dofs in residual_indexer.indices.items():
            alone = system.assemble(evaluate_jacobian=False, equations=[equation])
            np.testing.assert_array_equal(residual[dofs], alone)
            if self.require_nonzero_residual:
                assert np.any(alone != 0)
        self.num_checks += 1
        return pp.solvers.ConvergenceStatus.CONVERGED, {"layout": 0.0}
