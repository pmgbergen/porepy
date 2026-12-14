"""Tests of the maps from local to global indices stored on the grids of a local mdg."""

import numpy as np

import porepy as pp
from porepy.grids.mortar_grid import MortarSides


def test_maps_are_none_by_default():
    """A grid built without the maps, as in a sequential run, has them as ``None``."""
    sd = pp.CartGrid([2, 2])
    point = pp.PointGrid(np.zeros(3))
    sd.compute_geometry()
    intf = pp.MortarGrid(2, {MortarSides.LEFT_SIDE: sd})
    for grid in [sd, point]:
        assert grid.cell_l2g is None and grid.cell_owner is None
        assert grid.face_l2g is None and grid.node_l2g is None
    assert intf.cell_l2g is None and intf.cell_owner is None


def test_maps_given_to_constructors_are_stored():
    """The maps passed to the constructors are stored on the grid."""
    sd = pp.CartGrid([2])
    cells, owner = np.array([4, 5]), np.array([0, 1])
    faces, nodes = np.array([7, 8, 9]), np.array([7, 8, 9])
    general = pp.Grid(
        sd.dim,
        sd.nodes,
        sd.face_nodes,
        sd.cell_faces,
        "general",
        cell_l2g=cells,
        cell_owner=owner,
        face_l2g=faces,
        node_l2g=nodes,
    )
    assert np.all(general.cell_l2g == cells) and np.all(general.cell_owner == owner)
    assert np.all(general.face_l2g == faces) and np.all(general.node_l2g == nodes)

    point = pp.PointGrid(np.zeros(3), cell_l2g=np.array([3]), cell_owner=np.array([1]))
    assert point.cell_l2g[0] == 3 and point.cell_owner[0] == 1
    assert point.face_l2g.size == 0 and point.node_l2g.size == 0

    sd.compute_geometry()
    intf = pp.MortarGrid(
        1, {MortarSides.LEFT_SIDE: sd}, cell_l2g=cells, cell_owner=owner
    )
    assert np.all(intf.cell_l2g == cells) and np.all(intf.cell_owner == owner)


def test_copy_keeps_the_maps():
    """A copy of a grid carries the same maps, and does not share the arrays."""
    sd = pp.CartGrid([2])
    sd.cell_l2g, sd.cell_owner = np.array([4, 5]), np.array([0, 1])
    sd.face_l2g, sd.node_l2g = np.array([7, 8, 9]), np.array([7, 8, 9])
    copied = sd.copy()
    assert np.all(copied.cell_l2g == sd.cell_l2g)
    assert np.all(copied.cell_owner == sd.cell_owner)
    assert np.all(copied.face_l2g == sd.face_l2g)
    assert np.all(copied.node_l2g == sd.node_l2g)
    assert copied.cell_l2g is not sd.cell_l2g

    plain = pp.CartGrid([2]).copy()
    assert plain.cell_l2g is None
