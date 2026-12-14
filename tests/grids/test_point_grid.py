"""Tests of the point grid."""

import numpy as np

import porepy as pp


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


def test_global_index_maps_are_none_by_default():
    """A point grid built without the maps, as in a sequential run, has them as None."""
    point = pp.PointGrid(np.zeros(3))
    assert point.cell_l2g is None and point.cell_owner is None
    assert point.face_l2g is None and point.node_l2g is None


def test_global_index_maps_given_to_constructor_are_stored():
    """The cell maps are stored, and the face and node maps are empty."""
    point = pp.PointGrid(np.zeros(3), cell_l2g=np.array([3]), cell_owner=np.array([1]))
    assert point.cell_l2g[0] == 3 and point.cell_owner[0] == 1
    assert point.face_l2g.size == 0 and point.node_l2g.size == 0
