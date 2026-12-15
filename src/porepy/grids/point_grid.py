"""Module for creating point grids."""

from typing import Optional

import numpy as np
import scipy.sparse as sps

from porepy.grids.grid import Grid


class PointGrid(Grid):
    """Representation of a 0D grids.

    Parameters:
        pt: ``shape=(3,)``

           Point which represents the grid.
        name: ``default=None``

           Name of grid, passed to super constructor.
        id: ``default=None``

           Identifier of the grid, see :class:`~porepy.grids.grid.Grid`.
        cell_l2g: ``default=None``

           Index of the cell in the global grid. ``None`` in a sequential run.
           See :class:`~porepy.grids.grid.Grid`.
        cell_owner: ``default=None``

           Rank owning the cell. ``None`` in a sequential run. See
           :class:`~porepy.grids.grid.Grid`. If ``cell_l2g`` is given, the face and
           node maps are set to empty arrays, since a point grid has no faces and no
           nodes.

    """

    def __init__(
        self,
        pt: np.ndarray,
        name: Optional[str] = None,
        id: Optional[int] = None,
        cell_l2g: Optional[np.ndarray] = None,
        cell_owner: Optional[np.ndarray] = None,
    ) -> None:
        # check input
        if np.asarray(pt).shape[0] != 3:
            raise ValueError("PointGrid: points must be given in 3 dimensions")

        pt = np.atleast_2d(pt)
        if pt.shape[0] == 1:  # point is given as 1d array
            if pt.shape[1] != 3:
                raise ValueError(
                    "PointGrid: 1d point arrays only allowed for single points"
                )
            pt = pt.T

        name = "PointGrid" if name is None else name

        face_nodes = sps.identity(0, int, "csr")
        cell_faces = sps.csr_matrix((0, pt.shape[1]), dtype=int)

        nodes = np.zeros((3, 0))
        self.cell_centers: np.ndarray = pt

        super().__init__(
            0,
            nodes,
            face_nodes,
            cell_faces,
            name,
            id=id,
            cell_l2g=cell_l2g,
            cell_owner=cell_owner,
            face_l2g=np.zeros(0, dtype=int) if cell_l2g is not None else None,
            node_l2g=np.zeros(0, dtype=int) if cell_l2g is not None else None,
        )
