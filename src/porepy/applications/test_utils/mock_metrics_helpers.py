"""Mocks of a model and of an indexer, for tests of metrics and convergence criteria."""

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
