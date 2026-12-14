"""Tests of the point grid."""

import numpy as np

import porepy as pp


def test_global_index_maps_are_none_by_default():
    """A point grid built without the maps, as in a sequential run, has them as None."""
    point = pp.PointGrid(np.zeros(3))
    assert point.cell_l2g is None and point.cell_owner is None
    assert point.face_l2g is None and point.node_l2g is None


def test_global_index_maps_preserved_on_copy():
    """The cell maps are copied."""
    point = pp.PointGrid(np.zeros(3), cell_l2g=np.array([3]), cell_owner=np.array([1]))
    point_copy = point.copy()
    assert point_copy.cell_l2g[0] == 3 and point_copy.cell_owner[0] == 1
    assert point_copy.face_l2g.size == 0 and point_copy.node_l2g.size == 0
