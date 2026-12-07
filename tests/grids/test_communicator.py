"""Tests of ``mdg.comm`` and of the code using it, without MPI.

The parallel case is imitated by a communicator owning the first half of the cells of
every grid; its reductions only see this process.

"""

import numpy as np
import pytest

import porepy as pp


class _HalfOwned(pp.Communicator):
    """Pretends to be one of two processes, owning the first half of each grid."""

    @property
    def size(self) -> int:
        return 2

    def owned_cells(self, grid) -> np.ndarray:
        return np.arange(grid.num_cells) < grid.num_cells // 2


def _grid() -> pp.Grid:
    sd = pp.CartGrid([4, 1])
    sd.compute_geometry()
    return sd


def test_serial_reductions():
    comm, sd = pp.MixedDimensionalGrid().comm, _grid()
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert comm.size == 1 and comm.rank == 0
    assert comm.sum(values, sd) == 10
    assert comm.max(values, sd) == 4 and comm.min(values, sd) == 1
    assert comm.max(np.zeros(0)) == -np.inf
    assert comm.any(True) and not comm.any(False)


def test_ghost_values_are_left_out():
    comm, sd = _HalfOwned(), _grid()
    values = np.array([1.0, 2.0, 30.0, 40.0])
    assert comm.sum(values, sd) == 3
    assert comm.max(values, sd) == 2
    # Two values per cell, stored cell by cell.
    assert comm.sum(np.repeat(values, 2), sd) == 6
    # Faces of owned cells.
    is_owned_face = abs(sd.cell_faces) @ np.array([1, 1, 0, 0]) > 0
    face_values = np.where(is_owned_face, 1.0, 100.0)
    assert comm.max(face_values, sd, entity="faces") == 1


@pytest.mark.parametrize("kind", ["increment", "residual"])
def test_criteria_only_see_owned_entries(kind: str):
    """Ghost entries, even NaN ones, must not affect norms and NaN checks."""
    sd = _grid()
    indexer = pp.ad.Indexer({pp.ad.EquationOnDomain("eq", sd): np.arange(4)})
    values = np.array([3.0, 3.0, np.nan, np.nan])

    cls = "IncrementBased" if kind == "increment" else "ResidualBased"
    criteria = pp.solvers.DivergenceCriteria(
        {"nan": getattr(pp.solvers, f"{cls}NanCriterion")()}
    )
    metric = pp.EuclideanMetric()
    convergence = pp.solvers.ConvergenceCriteria(
        {"abs": getattr(pp.solvers, f"{cls}AbsoluteCriterion")(1.0, metric)}
    )
    for collection in (criteria, convergence):
        collection.setup(_HalfOwned(), indexer, indexer)

    assert not criteria.check(**{kind: values})["nan"].is_failed()
    _, info = convergence.check(**{kind: values})
    assert info["abs"]["norm"] == 3
    # The metric given by the user is not modified.
    assert np.isnan(metric(values)["norm"])


def test_serial_solver_is_rejected_in_parallel():
    model = pp.SinglePhaseFlow({"times_to_export": []})
    model.prepare_simulation()
    model.mdg.comm = _HalfOwned()
    solver = pp.solvers.NewtonSolver(linear_solver=pp.solvers.LinearSolverDirect())
    with pytest.raises(RuntimeError, match="does not support parallel"):
        solver.solve(model)


def test_exporter_is_serial_only(tmp_path):
    mdg = pp.MixedDimensionalGrid()
    mdg.add_subdomains(_grid())
    mdg.comm = _HalfOwned()
    with pytest.raises(NotImplementedError):
        pp.Exporter(mdg, "file", folder_name=tmp_path)


def test_mpfa_on_grid_without_cells():
    """A rank may hold no cell of a 2d fracture."""
    sd = pp.CartGrid([2, 2])
    sd.compute_geometry()
    empty, _, _ = pp.partition.extract_subgrid(sd, np.zeros(0, dtype=int))
    data = pp.initialize_data(
        {},
        "flow",
        {
            "second_order_tensor": pp.SecondOrderTensor(np.ones(0)),
            "bc": pp.BoundaryCondition(empty),
            "ambient_dimension": 3,
        },
    )
    pp.Mpfa("flow").discretize(empty, data)
    matrices = data[pp.DISCRETIZATION_MATRICES]["flow"]
    assert matrices["flux"].shape == (0, 0)
