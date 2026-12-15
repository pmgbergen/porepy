"""Tests of the communicator used for global operations on the grid.

The parallel case is imitated by test doubles: no MPI is needed. A reduction of a
process is combined with a fixed value that stands for the other process.

"""

import numpy as np
import pytest

import porepy as pp


class _TwoProcesses(pp.Communicator):
    """Pretends to be rank 1 of two processes, owning the second half of each grid.

    The other process contributes ``other``, whatever the operation is.

    """

    def __init__(self, other: float = 0.0) -> None:
        self.other = other
        self.calls: list[str] = []

    @property
    def size(self) -> int:
        return 2

    @property
    def rank(self) -> int:
        return 1

    def owned_cells(self, grid) -> np.ndarray:
        return np.arange(grid.num_cells) >= grid.num_cells // 2

    def _allreduce(self, value: float, op: str) -> float:
        self.calls.append(op)
        return {"sum": value + self.other, "max": max(value, self.other)}.get(
            op, min(value, self.other)
        )


@pytest.fixture
def grid() -> pp.Grid:
    sd = pp.CartGrid([4, 1])
    sd.compute_geometry()
    return sd


def test_serial_communicator(grid):
    """Without partitioning, the reductions are those of the values."""
    comm = pp.Communicator()
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert comm.size == 1 and comm.rank == 0
    assert comm.sum(values) == 10
    assert comm.max(values) == 4
    assert comm.min(values) == 1
    assert comm.any(True) and not comm.any(False)
    assert np.all(comm.owned_cells(grid))
    assert comm.owned_cells(grid).shape == (grid.num_cells,)


def test_serial_reductions_of_nothing():
    """A process without values does not contribute to a maximum or a minimum."""
    comm = pp.Communicator()
    assert comm.sum(np.zeros(0)) == 0
    assert comm.max(np.zeros(0)) == -np.inf
    assert comm.min(np.zeros(0)) == np.inf


def test_reductions_combine_with_the_other_processes():
    """The result of a reduction comes from all processes, also if this process has
    nothing to say."""
    comm = _TwoProcesses(other=10.0)
    values = np.array([1.0, 2.0])
    assert comm.sum(values) == 13
    assert comm.max(values) == 10
    assert comm.min(values) == 1  # The smallest of 1, 2 and 10.
    assert comm.calls == ["sum", "max", "min"]
    # No values here: the other process decides.
    assert comm.sum(np.zeros(0)) == 10
    assert comm.max(np.zeros(0)) == 10
    assert comm.min(np.zeros(0)) == 10


@pytest.mark.parametrize(
    "local, other, expected", [(0, 0, False), (1, 0, True), (0, 1, True), (1, 1, True)]
)
def test_any_is_true_if_one_process_says_so(local, other, expected):
    assert _TwoProcesses(other=other).any(bool(local)) is expected


@pytest.mark.parametrize(
    "local, other, expected",
    [(0, 0, False), (1, 0, False), (0, 1, False), (1, 1, True)],
)
def test_all_is_true_if_both_process_says_so(local, other, expected):
    assert _TwoProcesses(other=other).all(bool(local)) is expected


def test_owned_cells_select_values_to_reduce(grid):
    """Ghost values are left out by selecting the owned cells before reducing."""
    comm = _TwoProcesses()
    values = np.array([1.0, 2.0, 30.0, 40.0])
    owned = comm.owned_cells(grid)
    assert np.array_equal(owned, [False, False, True, True])
    assert comm.sum(values[owned]) == 70
    # Without the selection, the ghost values would be counted.
    assert comm.sum(values) == 73


def test_assert_sequential_is_silent_in_a_sequential_run():
    pp.Communicator().assert_sequential()
    pp.Communicator().assert_sequential("Anything")


def test_assert_sequential_raises_in_a_parallel_run():
    """The error names the code that is not parallel, or says "This operation"."""
    with pytest.raises(RuntimeError, match="Foo does not support parallel runs"):
        _TwoProcesses().assert_sequential("Foo")
    with pytest.raises(RuntimeError, match="This operation does not support"):
        _TwoProcesses().assert_sequential()
