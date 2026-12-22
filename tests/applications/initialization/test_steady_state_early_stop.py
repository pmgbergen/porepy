"""Unit tests of the criterion to stop the time stepping at a steady state.

The model is replaced by a mock which only provides what the criterion reads: variable
values, an assembled residual, their indexers and the time.

"""

import logging
from unittest.mock import MagicMock

import numpy as np
import pytest

import porepy as pp
from porepy.applications.test_utils.mock_metrics_helpers import mock_indexer
from porepy.applications.initialization.steady_state_early_stop import (
    SteadyStateEarlyStopCriterion,
    SteadyStateModelRunnerSuccess,
    check_and_log_tolerances,
)


def mock_model(state: np.ndarray, residual: np.ndarray, time: float) -> MagicMock:
    """Model with two variables "a" and "b" of one dof each and one equation "eq"."""
    model = MagicMock()
    model.mdg = pp.MixedDimensionalGrid()
    # Variable "a" in cell 0 and "b" in cell 1, and one equation in both cells.
    cell_0, cell_1, two_cells = pp.CartGrid(1), pp.CartGrid(1), pp.CartGrid(2)
    one_dof = pp.ad.GridEntities(cells=1)
    model.equation_system.variable_indexer = pp.ad.VariableIndexer(
        {
            pp.ad.Variable("a", one_dof, cell_0): np.array([0]),
            pp.ad.Variable("b", one_dof, cell_1): np.array([1]),
        }
    )
    model.equation_system.equation_indexer = pp.ad.EquationIndexer(
        {pp.ad.EquationOnDomain("eq", two_cells): np.array([0, 1])}
    )
    model.equation_system.get_variable_values.return_value = state
    model.equation_system.assemble.return_value = residual
    model.time_manager.time = time
    return model


def tolerances(rate: float, residual: float, **kwargs):
    """Criterion with the same tolerance for all variables and for the equation.

    The metrics are the Euclidean ones, since the default Lebesgue metric of the
    residual needs real grids.

    """
    return SteadyStateEarlyStopCriterion(
        rate_tolerances={"a": rate, "b": rate},
        residual_tolerances={"eq": residual},
        variable_rate_metric=pp.VariableBasedEuclideanMetric(),
        residual_metric=pp.EquationBasedEuclideanMetric(),
        **kwargs,
    )


@pytest.mark.parametrize(
    "rate_tol, residual_tol, earliest_stop_time, stops",
    [
        (1.0, 2.0, 0, True),
        # Rate of "b" is 1 / 2 per second, which is not below the tolerance.
        (0.5, 2.0, 0, False),
        # Residual norm is 1, which is not below a tolerance of 1.
        (1.0, 1.0, 0, False),
        # Tolerances are fulfilled but it is too early.
        (1.0, 2.0, 3, False),
        (1.0, 2.0, 2, True),
    ],
)
def test_simulation_should_stop(rate_tol, residual_tol, earliest_stop_time, stops):
    """Stops if rate and residual are below tolerances after the earliest stop time.
    The first call only stores the state, since the rate needs two states."""
    criterion = tolerances(
        rate_tol, residual_tol, earliest_stop_time=earliest_stop_time
    )

    first_status = criterion.simulation_should_stop(
        mock_model(np.zeros(2), np.ones(2), 0)
    )
    assert isinstance(first_status, pp.EarlyStopNotRequested)

    # Over two seconds, "a" does not change and "b" changes by 1.
    model = mock_model(np.array([0.0, 1.0]), np.ones(2), 2)
    status = criterion.simulation_should_stop(model)
    if stops:
        assert isinstance(status, SteadyStateModelRunnerSuccess)
    else:
        assert isinstance(status, pp.EarlyStopNotRequested)


def test_rate_uses_previous_call():
    """The rate is measured against the state of the previous call, not the first."""
    criterion = tolerances(0.1, np.inf)
    criterion.simulation_should_stop(mock_model(np.zeros(2), np.zeros(2), 0))
    status = criterion.simulation_should_stop(mock_model(np.ones(2), np.zeros(2), 1))
    assert isinstance(status, pp.EarlyStopNotRequested)
    # No change since the previous call.
    status = criterion.simulation_should_stop(mock_model(np.ones(2), np.zeros(2), 2))
    assert isinstance(status, SteadyStateModelRunnerSuccess)


def test_check_and_log_tolerances(caplog):
    """Returns the norms which are not below the tolerance, and logs all."""
    values = np.array([3.0, 4.0])  # Norm is 5 / sqrt(2).
    model = mock_model(values, values, 0)
    with caplog.at_level(logging.INFO):
        failed = check_and_log_tolerances(
            pp.EuclideanMetric(),
            values,
            model,
            mock_indexer(2),
            {"norm": 1.0},
            "rate",
        )
    assert failed == {"norm": pytest.approx(5 / np.sqrt(2))}
    assert "rate" in caplog.text

    assert (
        check_and_log_tolerances(
            pp.EuclideanMetric(),
            values,
            model,
            mock_indexer(2),
            {"norm": 10},
            "",
        )
        == {}
    )
