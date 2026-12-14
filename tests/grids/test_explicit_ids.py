"""Tests of giving the id of a grid explicitly instead of taking it from the counter."""

import numpy as np

import porepy as pp
from porepy.grids.mortar_grid import MortarSides


def test_default_ids_come_from_the_counter():
    """Without an explicit id, consecutive grids get consecutive ids."""
    first, second = pp.PointGrid(np.zeros(3)), pp.PointGrid(np.ones(3))
    assert second.id == first.id + 1


def test_explicit_ids_do_not_advance_the_counter():
    """A given id is used as is, and the counter is not consumed."""
    before = pp.PointGrid(np.zeros(3)).id
    grid = pp.PointGrid(np.zeros(3), id=100)
    after = pp.PointGrid(np.zeros(3)).id
    assert grid.id == 100
    assert after == before + 1


def test_explicit_id_of_general_grid():
    """The base class accepts an id."""
    sd = pp.CartGrid([2, 2])
    general = pp.Grid(sd.dim, sd.nodes, sd.face_nodes, sd.cell_faces, "general", id=7)
    assert general.id == 7


def test_explicit_id_of_mortar_grid():
    """Mortar grids accept an id as well."""
    sd = pp.CartGrid([2])
    sd.compute_geometry()
    side_grids = {MortarSides.LEFT_SIDE: sd}
    intf = pp.MortarGrid(1, side_grids, id=3)
    default = pp.MortarGrid(1, side_grids)
    assert intf.id == 3
    assert default.id != 3
