"""Unit tests for status objects and convergence/divergence criteria.

Overview of tests:
- SolverStatus and ConvergenceStatus enums and their check methods
- ConvergenceStatusCollection and ConvergenceStatusHistory for tracking status evolution
- ConvergenceInfoCollection and ConvergenceInfoHistory for tracking convergence metrics
- Absolute, relative, and combined convergence criteria (single and multiphysics)
- Absolute, relative, and combined divergence criteria (single and multiphysics)
- NanDivergenceCriterion and MaxIterationsCriterion
- Collections of convergence and divergence criteria

"""

import numpy as np
import pytest
from deepdiff import DeepDiff

import porepy as pp
from porepy.applications.test_utils.mock_communicator import SecondOfTwoProcesses
from porepy.applications.test_utils.mock_metrics_helpers import mock_indexer, mock_model

# Import "non-public" classes.
from porepy.numerics.solvers.convergence_check import (
    AbsoluteConvergenceCriterion,
    AbsoluteDivergenceCriterion,
    CombinedConvergenceCriterion,
    CombinedDivergenceCriterion,
    ConvergenceCriteria,
    ConvergenceInfoCollection,
    ConvergenceInfoHistory,
    ConvergenceStatus,
    ConvergenceStatusCollection,
    ConvergenceStatusHistory,
    DivergenceCriteria,
    NanDivergenceCriterion,
    RelativeConvergenceCriterion,
    RelativeDivergenceCriterion,
)


# Reused custom metrics for convergence criteria tests.
def single_physics_metric():
    """Immitate single physics metric like pp.EuclideanMetric."""
    return lambda x, model, indexer: {"norm": np.linalg.norm(x)}


def multiphysics_metric():
    """Immitate dict-based metric like pp.VariableBasedEuclideanMetric."""
    return lambda x, model, indexer: {
        "a": np.linalg.norm(x),
        "b": 2.0 * np.linalg.norm(x),
    }


def multiphysics_check(info, expected_value):
    """Check dict-based metric info for multiphysics criteria."""
    return np.isclose(info["a"], expected_value) and np.isclose(
        info["b"], 2.0 * expected_value
    )


# ! ---- CONVERGENCE STATUS TESTS ---- !


def test_convergence_status_methods():
    """Test the status check methods of ConvergenceStatus enum members."""
    s = ConvergenceStatus

    assert s.CONVERGED.is_converged()
    assert s.CONTINUE_ITERATING.is_iterating()
    assert s.FAILED.is_failed()

    assert not s.CONVERGED.is_iterating()
    assert not s.CONVERGED.is_failed()

    assert not s.CONTINUE_ITERATING.is_converged()
    assert not s.CONTINUE_ITERATING.is_failed()

    assert not s.FAILED.is_converged()
    assert not s.FAILED.is_iterating()


def test_convergence_status_str():
    """Test the string representation of ConvergenceStatus enum members."""
    s = ConvergenceStatus
    assert str(s.CONVERGED) == "converged"
    assert str(s.CONTINUE_ITERATING) == "continue_iterating"
    assert str(s.FAILED) == "failed"


@pytest.mark.parametrize(
    "c1, c2, c3, expected_status",
    [
        # All converged
        (
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONVERGED,
            [True, False, False],
        ),
        # All not converged
        (
            ConvergenceStatus.CONTINUE_ITERATING,
            ConvergenceStatus.CONTINUE_ITERATING,
            ConvergenceStatus.CONTINUE_ITERATING,
            [False, True, False],
        ),
        # All diverged
        (
            ConvergenceStatus.FAILED,
            ConvergenceStatus.FAILED,
            ConvergenceStatus.FAILED,
            [False, False, True],
        ),
        # Mixed: converged, converged, not converged
        (
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONTINUE_ITERATING,
            [False, True, False],
        ),
        # Mixed: not converged, converged, not onverged
        (
            ConvergenceStatus.CONTINUE_ITERATING,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONTINUE_ITERATING,
            [False, True, False],
        ),
        # Mixed: diverged, converged, nc
        (
            ConvergenceStatus.FAILED,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONTINUE_ITERATING,
            [False, True, True],
        ),
    ],
)
def test_convergence_status_collection_parametrized(c1, c2, c3, expected_status):
    """Test behavior for prescribed collections of ConvergenceStatus objects."""

    collection = ConvergenceStatusCollection({"crit1": c1, "crit2": c2, "crit3": c3})

    status = [
        collection.is_converged(),
        collection.is_iterating(),
        collection.is_failed(),
    ]

    assert status == expected_status


def test_convergence_status_collection_union_with_overlap():
    """Test behavior for union of ConvergenceStatusCollection objects with overlap."""
    c1 = ConvergenceStatusCollection(
        {
            "crit1": ConvergenceStatus.CONVERGED,
            "crit2": ConvergenceStatus.CONTINUE_ITERATING,
        }
    )
    c2 = ConvergenceStatusCollection(
        {
            "crit1": ConvergenceStatus.FAILED,
            "crit3": ConvergenceStatus.CONVERGED,
        }
    )

    try:
        _ = c1.union(c2)
        is_assertion_error = False
    except AssertionError:
        is_assertion_error = True

    assert is_assertion_error, "Expected an AssertionError due to overlapping keys."


def test_convergence_status_collection_union_without_overlap():
    """Test union of ConvergenceStatusCollection objects without overlap."""
    c1 = ConvergenceStatusCollection(
        {
            "crit1": ConvergenceStatus.CONVERGED,
            "crit2": ConvergenceStatus.CONTINUE_ITERATING,
        }
    )
    c2 = ConvergenceStatusCollection(
        {
            "crit3": ConvergenceStatus.FAILED,
            "crit4": ConvergenceStatus.CONVERGED,
        }
    )

    union = c1.union(c2)

    for crit in ["crit1", "crit2", "crit3", "crit4"]:
        assert crit in union

    # NOTE: No need to check values here, as those are covered in previous tests.


def test_convergence_status_history_append():
    """Test the correct recursive append of ConvergenceStatusCollection objects."""

    # Start with empty and check structure.
    history = ConvergenceStatusHistory()
    assert len(history.keys()) == 0

    # Add first entry and check structure.
    c1 = ConvergenceStatusCollection(
        {
            "crit1": ConvergenceStatus.CONVERGED,
            "crit2": ConvergenceStatus.CONTINUE_ITERATING,
        }
    )
    history.append(c1)
    assert len(history.keys()) == 2
    for key in history:
        assert isinstance(history[key], list)
        assert len(history[key]) == 1

    # Add second entry and check structure.
    c2 = ConvergenceStatusCollection(
        {
            "crit1": ConvergenceStatus.FAILED,
            "crit2": ConvergenceStatus.CONTINUE_ITERATING,
        }
    )
    history.append(c2)
    assert len(history.keys()) == 2
    for key in history:
        assert isinstance(history[key], list)
        assert len(history[key]) == 2

    # Check values.
    assert history["crit1"] == [ConvergenceStatus.CONVERGED, ConvergenceStatus.FAILED]
    assert history["crit2"] == [
        ConvergenceStatus.CONTINUE_ITERATING,
        ConvergenceStatus.CONTINUE_ITERATING,
    ]


def test_convergence_history_to_str():
    """Test the string representation of ConvergenceStatusHistory."""
    history = ConvergenceStatusHistory()
    c1 = ConvergenceStatusCollection(
        {
            "crit1": ConvergenceStatus.CONVERGED,
            "crit2": ConvergenceStatus.CONTINUE_ITERATING,
        }
    )
    c2 = ConvergenceStatusCollection(
        {
            "crit1": ConvergenceStatus.FAILED,
            "crit2": ConvergenceStatus.CONTINUE_ITERATING,
        }
    )
    history.append(c1)
    history.append(c2)

    # Get string representation.
    history_str = history.to_str()

    # Check values.
    assert history_str["crit1"] == ["converged", "failed"]
    assert history_str["crit2"] == [
        "continue_iterating",
        "continue_iterating",
    ]


# ! ---- CONVERGENCE INFO TESTS ---- !


def test_convergence_info_history():
    """Same as for ConvergenceStatusHistory, but for ConvergenceInfoHistory."""

    # Start with empty and check structure.
    history = ConvergenceInfoHistory()
    assert len(history.keys()) == 0

    # Add first entry and check structure.
    c1 = ConvergenceInfoCollection(
        {
            "crit1": 1.0,  # Criterion with float output.
            "crit2": {
                "v1": 2.0,
                "v2": 1.0,
            },  # Criterion with dict output (e.g., per variable).
        }
    )
    history.append(c1)
    assert len(history.keys()) == 2
    assert len(history["crit1"]) == 1
    for key in history["crit2"]:
        assert len(history["crit2"][key]) == 1

    # Add second entry and check structure.
    c2 = ConvergenceInfoCollection(
        {
            "crit1": 0.1,
            "crit2": {"v1": 0.2, "v2": 0.1},
        }
    )
    history.append(c2)
    assert len(history.keys()) == 2
    assert len(history["crit1"]) == 2
    for key in history["crit2"]:
        assert len(history["crit2"][key]) == 2

    # Check values.
    np.testing.assert_allclose(history["crit1"], [1.0, 0.1])
    assert DeepDiff(history["crit2"], {"v1": [2.0, 0.2], "v2": [1.0, 0.1]}) == {}


# ! ---- CRITERIA TESTS INDEPENDENT OF METRICS ---- !


@pytest.mark.parametrize(
    ("CriterionClass", "key"),
    [
        (NanDivergenceCriterion, "value"),
        (pp.solvers.IncrementBasedNanCriterion, "increment"),
        (pp.solvers.ResidualBasedNanCriterion, "residual"),
    ],
)
@pytest.mark.parametrize(
    ("value", "expected_status"),
    [(1.0, ConvergenceStatus.CONVERGED), (np.nan, ConvergenceStatus.FAILED)],
)
def test_nan_divergence_criterion(CriterionClass, key, value, expected_status):
    """Test of the general NanDivergenceCriterion."""
    crit = CriterionClass()
    indexer = mock_indexer(1)
    status = crit.check(
        **{key: np.array([value])},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status


@pytest.mark.parametrize(
    ("iteration_index", "max_iterations", "expected_status"),
    [
        (0, 3, ConvergenceStatus.CONVERGED),  # Before first iteration
        (1, 3, ConvergenceStatus.CONVERGED),  # First active iteration
        (2, 3, ConvergenceStatus.CONVERGED),  # Second active iteration
        (3, 3, ConvergenceStatus.FAILED),  # Third active iteration (max reached)
        (4, 3, ConvergenceStatus.FAILED),
    ],
)
def test_max_iterations_criterion(iteration_index, max_iterations, expected_status):
    """Test of the MaxIterationsCriterion."""
    crit = pp.solvers.MaxIterationsCriterion(max_iterations=max_iterations)
    status = crit.check(num_iterations=iteration_index)
    assert status == expected_status


# ! ---- CRITERIA TESTS USING A SINGLE METRIC ---- !


@pytest.mark.parametrize(
    "metric",
    [
        single_physics_metric,
        multiphysics_metric,
    ],
)
@pytest.mark.parametrize(
    ("CriterionClass", "key"),
    [
        (AbsoluteConvergenceCriterion, "value"),
        (pp.solvers.IncrementBasedAbsoluteCriterion, "increment"),
        (pp.solvers.ResidualBasedAbsoluteCriterion, "residual"),
    ],
)
@pytest.mark.parametrize(
    ("tol", "value", "expected_status", "expected_info"),
    [
        (1e-3, [1e-4], ConvergenceStatus.CONVERGED, 1e-4),
        (1e-3, [1e-2, 1e-2], ConvergenceStatus.CONTINUE_ITERATING, np.sqrt(2) * 1e-2),
    ],
)
def test_absolute_convergence_criterion(
    metric, CriterionClass, key, tol, value, expected_status, expected_info
):
    """Test of the general AbsoluteConvergenceCriterion."""
    crit = CriterionClass(tol=tol, metric=metric())
    indexer = mock_indexer(np.size(value))
    status, info = crit.check(
        **{key: np.array(value)},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status
    if "norm" in info:
        # Check to single_physics_metric.
        assert np.isclose(info["norm"], expected_info)
    else:
        # Tailor check to multiphysics metric.
        assert multiphysics_check(info, expected_info)


@pytest.mark.parametrize(
    "metric",
    [
        single_physics_metric,
        multiphysics_metric,
    ],
)
@pytest.mark.parametrize(
    ("CriterionClass", "key"),
    [
        (AbsoluteDivergenceCriterion, "value"),
        (pp.solvers.IncrementBasedAbsoluteDivergenceCriterion, "increment"),
        (pp.solvers.ResidualBasedAbsoluteDivergenceCriterion, "residual"),
    ],
)
@pytest.mark.parametrize(
    ("tol", "value", "expected_status"),
    [
        (1e-3, [1e-4], ConvergenceStatus.CONVERGED),
        (1e-3, [1e-2, 1e-2], ConvergenceStatus.FAILED),
    ],
)
def test_absolute_divergence_criterion(
    metric, CriterionClass, key, value, tol, expected_status
):
    """Test of the general AbsoluteDivergenceCriterion."""
    crit = CriterionClass(tol=tol, metric=metric())
    indexer = mock_indexer(np.size(value))
    status = crit.check(
        **{key: np.array(value)},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status


@pytest.mark.parametrize(
    ("CriterionClass", "key", "reference_key"),
    [
        (RelativeConvergenceCriterion, "value", "reference"),
        (
            pp.solvers.IncrementBasedRelativeCriterion,
            "increment",
            "reference_increment",
        ),
        (pp.solvers.ResidualBasedRelativeCriterion, "residual", "reference_residual"),
    ],
)
@pytest.mark.parametrize(
    ("tol", "value", "reference_value", "expected_status", "expected_info"),
    [
        (
            1e-2,
            [1e-5],
            1e-2,
            ConvergenceStatus.CONVERGED,
            1e-3,
        ),  # rel = 1e-5/1e-2 = 1e-3 < tol
        (
            1e-2,
            [1e-2, 1e-2],
            1e-1,
            ConvergenceStatus.CONTINUE_ITERATING,
            np.sqrt(2) * 1e-1,
        ),  # rel = sqrt(2)*1e-2/1e-1 = ~0.014 > tol
    ],
)
def test_relative_convergence_criterion_single_physics(
    CriterionClass,
    key,
    reference_key,
    tol,
    value,
    reference_value,
    expected_status,
    expected_info,
):
    """Test of the general RelativeConvergenceCriterion with a single physics metric."""
    crit = CriterionClass(tol=tol, metric=single_physics_metric())
    indexer = mock_indexer(np.size(value))
    status, info = crit.check(
        **{key: np.array(value), reference_key: reference_value},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status
    assert np.isclose(info["norm"], expected_info)


@pytest.mark.parametrize(
    ("CriterionClass", "key", "reference_key"),
    [
        (RelativeConvergenceCriterion, "value", "reference"),
        (
            pp.solvers.IncrementBasedRelativeCriterion,
            "increment",
            "reference_increment",
        ),
        (pp.solvers.ResidualBasedRelativeCriterion, "residual", "reference_residual"),
    ],
)
@pytest.mark.parametrize(
    ("tol", "value", "reference_value", "expected_status", "expected_info"),
    [
        (1e-2, [1e-5], 1e-2, ConvergenceStatus.CONVERGED, 1e-3),
        (
            1e-2,
            [1e-2, 1e-2],
            [1e-1, 1e-1],
            ConvergenceStatus.CONTINUE_ITERATING,
            1e-1,
        ),
    ],
)
def test_relative_convergence_criterion_multiphysics(
    CriterionClass,
    key,
    reference_key,
    tol,
    value,
    reference_value,
    expected_status,
    expected_info,
):
    """Test of the general RelativeConvergenceCriterion for a multiphysics metric."""
    crit = CriterionClass(tol=tol, metric=multiphysics_metric())
    indexer = mock_indexer(np.size(value))
    status, info = crit.check(
        **{key: np.array(value), reference_key: reference_value},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status
    # Do not use the multiphysics check here, as the relative norm cancels the scaling.
    assert np.isclose(info["a"], expected_info)
    assert np.isclose(info["b"], expected_info)


@pytest.mark.parametrize(
    "metric",
    [
        single_physics_metric,
        multiphysics_metric,
    ],
)
@pytest.mark.parametrize(
    ("CriterionClass", "key", "reference_key"),
    [
        (RelativeDivergenceCriterion, "value", "reference"),
        (
            pp.solvers.IncrementBasedRelativeDivergenceCriterion,
            "increment",
            "reference_increment",
        ),
        (
            pp.solvers.ResidualBasedRelativeDivergenceCriterion,
            "residual",
            "reference_residual",
        ),
    ],
)
@pytest.mark.parametrize(
    ("tol", "value", "reference_value", "expected_status"),
    [
        (1e-2, [1e-5], 1e-2, ConvergenceStatus.CONVERGED),  # rel = 0.001 < tol
        (1e-2, [1e-2, 1e-2], 1e-1, ConvergenceStatus.FAILED),  # rel = ~0.014 > tol
    ],
)
def test_relative_divergence_criterion(
    metric,
    CriterionClass,
    key,
    reference_key,
    tol,
    value,
    reference_value,
    expected_status,
):
    """Test of the general RelativeDivergenceCriterion."""
    crit = CriterionClass(tol=tol, metric=metric())
    indexer = mock_indexer(np.size(value))
    status = crit.check(
        **{key: np.array(value), reference_key: reference_value},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status


@pytest.mark.parametrize(
    "metric",
    [
        single_physics_metric,
        multiphysics_metric,
    ],
)
@pytest.mark.parametrize(
    ("CriterionClass", "key", "reference_key"),
    [
        (CombinedConvergenceCriterion, "value", "reference"),
        (
            pp.solvers.IncrementBasedCombinedCriterion,
            "increment",
            "reference_increment",
        ),
        (pp.solvers.ResidualBasedCombinedCriterion, "residual", "reference_residual"),
    ],
)
@pytest.mark.parametrize(
    ("value", "reference_value", "expected_status", "expected_info"),
    [
        ([1e-5], 1e-2, ConvergenceStatus.CONVERGED, 1e-5),
        ([1e-2, 1e-2], 1e-1, ConvergenceStatus.CONTINUE_ITERATING, np.sqrt(2) * 1e-2),
    ],
)
def test_combined_convergence_criterion(
    metric,
    CriterionClass,
    key,
    reference_key,
    value,
    reference_value,
    expected_status,
    expected_info,
):
    """Test of the CombinedConvergenceCriterion."""
    crit = CriterionClass(
        atol=1e-2,
        rtol=1e-2,
        metric=metric(),
    )
    indexer = mock_indexer(np.size(value))
    status, info = crit.check(
        **{key: np.array(value), reference_key: reference_value},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status
    if "norm" in info:
        # Check to single_physics_metric.
        assert np.isclose(info["norm"], expected_info)
    else:
        # Tailor check to multiphysics metric.
        assert multiphysics_check(info, expected_info)


@pytest.mark.parametrize(
    "metric",
    [
        single_physics_metric,
        multiphysics_metric,
    ],
)
@pytest.mark.parametrize(
    ("CriterionClass", "key", "reference_key"),
    [
        (CombinedDivergenceCriterion, "value", "reference"),
        (
            pp.solvers.IncrementBasedCombinedDivergenceCriterion,
            "increment",
            "reference_increment",
        ),
        (
            pp.solvers.ResidualBasedCombinedDivergenceCriterion,
            "residual",
            "reference_residual",
        ),
    ],
)
@pytest.mark.parametrize(
    ("value", "reference_value", "expected_status"),
    [
        ([1e-5], 1e-2, ConvergenceStatus.CONVERGED),
        ([1e-2, 1e-2], 1e-1, ConvergenceStatus.FAILED),
    ],
)
def test_combined_divergence_criterion(
    metric, CriterionClass, key, reference_key, value, reference_value, expected_status
):
    """Test of the CombinedDivergenceCriterion."""
    crit = CriterionClass(atol=1e-2, rtol=1e-2, metric=metric())
    indexer = mock_indexer(np.size(value))
    status = crit.check(
        **{key: np.array(value), reference_key: reference_value},
        model=mock_model(),
        indexer=indexer,
        increment_indexer=indexer,
        residual_indexer=indexer,
    )
    assert status == expected_status


# ! ---- CRITERIA TESTS USING COLLECTION OF METRICS ---- !


@pytest.mark.parametrize(
    (
        "value",
        "expected_status_crit_single",
        "expected_status_crit_multi",
        "expected_status_collection",
    ),
    [
        (
            1e-4,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONVERGED,
        ),
        (
            2e-3,
            ConvergenceStatus.CONTINUE_ITERATING,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONTINUE_ITERATING,
        ),
        (
            1e-2,
            ConvergenceStatus.CONTINUE_ITERATING,
            ConvergenceStatus.CONTINUE_ITERATING,
            ConvergenceStatus.CONTINUE_ITERATING,
        ),
    ],
)
def test_convergence_criteria_collection(
    value,
    expected_status_crit_single,
    expected_status_crit_multi,
    expected_status_collection,
):
    """Test ConvergenceCriteria with multiple criteria."""
    # Create two simple absolute convergence criteria with different tolerances.
    crit_single = AbsoluteConvergenceCriterion(tol=1e-3, metric=single_physics_metric())
    crit_multi = AbsoluteConvergenceCriterion(tol=1e-2, metric=multiphysics_metric())

    # Create a collection.
    criteria = ConvergenceCriteria(
        {"crit_single": crit_single, "crit_multi": crit_multi}
    )

    indexer = mock_indexer(1)
    status, info = criteria.check(
        value=np.array([value]), model=mock_model(), indexer=indexer
    )
    assert status["crit_single"] == expected_status_crit_single
    assert status["crit_multi"] == expected_status_crit_multi
    if expected_status_collection == ConvergenceStatus.CONVERGED:
        assert status.is_converged()
    else:
        assert status.is_iterating()
    assert np.isclose(info["crit_single"]["norm"], value)
    assert multiphysics_check(info["crit_multi"], value)


@pytest.mark.parametrize(
    (
        "value",
        "expected_status_crit_single",
        "expected_status_crit_multi",
        "expected_status_collection",
    ),
    [
        (
            1e-4,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.CONVERGED,
        ),
        (
            2e-3,
            ConvergenceStatus.FAILED,
            ConvergenceStatus.CONVERGED,
            ConvergenceStatus.FAILED,
        ),
        (
            1e-2,
            ConvergenceStatus.FAILED,
            ConvergenceStatus.FAILED,
            ConvergenceStatus.FAILED,
        ),
    ],
)
def test_divergence_criteria_collection(
    value,
    expected_status_crit_single,
    expected_status_crit_multi,
    expected_status_collection,
):
    """Test DivergenceCriteria with multiple criteria."""
    # Create two simple absolute divergence criteria with different tolerances
    crit_single = AbsoluteDivergenceCriterion(tol=1e-3, metric=single_physics_metric())
    crit_multi = AbsoluteDivergenceCriterion(tol=1e-2, metric=multiphysics_metric())

    # Create a collection
    criteria = DivergenceCriteria(
        {"crit_single": crit_single, "crit_multi": crit_multi}
    )

    indexer = mock_indexer(1)
    status = criteria.check(
        value=np.array([value]), model=mock_model(), indexer=indexer
    )
    assert status["crit_single"] == expected_status_crit_single
    assert status["crit_multi"] == expected_status_crit_multi
    if expected_status_collection == ConvergenceStatus.CONVERGED:
        assert status.is_converged()
    elif expected_status_collection == ConvergenceStatus.FAILED:
        assert status.is_failed()
    else:
        assert False


# ! ---- MPI-related tests ---- !


@pytest.mark.parametrize(
    ("CriterionClass", "key"),
    [
        (pp.solvers.IncrementBasedNanCriterion, "increment"),
        (pp.solvers.ResidualBasedNanCriterion, "residual"),
    ],
)
def test_nan_criterion_fails_on_all_processes(CriterionClass, key):
    """Processes must take the same decision. A process without NaN fails if another
    one has NaN, or it would go on iterating alone."""
    # The other process reports 1.0, i.e. "true".
    clean = np.ones(4)
    model = mock_model(SecondOfTwoProcesses(others=[1.0]))
    assert CriterionClass().check(**{key: clean}, model=model) == (
        ConvergenceStatus.FAILED
    )
    # Nobody has NaN.
    model = mock_model(SecondOfTwoProcesses(others=[0.0]))
    assert CriterionClass().check(**{key: clean}, model=model) == (
        ConvergenceStatus.CONVERGED
    )
    # This process has NaN in a ghost entry: the run is failed everywhere.
    model = mock_model(SecondOfTwoProcesses(others=[0.0]))
    values = np.array([np.nan, 1.0, 1.0, 1.0])
    assert CriterionClass().check(**{key: values}, model=model) == (
        ConvergenceStatus.FAILED
    )

    # This process has NaN in an owned entry: the run is failed everywhere.
    model = mock_model(SecondOfTwoProcesses(others=[0.0]))
    values = np.array([1.0, 1.0, np.nan, 1.0])
    assert CriterionClass().check(**{key: values}, model=model) == (
        ConvergenceStatus.FAILED
    )


def _criteria():
    """Every criterion that reduces over processes, with the given metric."""
    return {
        "absolute": lambda metric: AbsoluteConvergenceCriterion(tol=1.0, metric=metric),
        "absolute_div": lambda metric: AbsoluteDivergenceCriterion(
            tol=1.0, metric=metric
        ),
        "relative": lambda metric: RelativeConvergenceCriterion(tol=1.0, metric=metric),
        "relative_div": lambda metric: RelativeDivergenceCriterion(
            tol=1.0, metric=metric
        ),
        "combined": lambda metric: CombinedConvergenceCriterion(
            atol=1.0, rtol=1.0, metric=metric
        ),
        "combined_div": lambda metric: CombinedDivergenceCriterion(
            atol=1.0, rtol=1.0, metric=metric
        ),
        "increment_absolute": lambda metric: pp.solvers.IncrementBasedAbsoluteCriterion(
            tol=1.0, metric=metric
        ),
        "residual_relative": lambda metric: pp.solvers.ResidualBasedRelativeCriterion(
            tol=1.0, metric=metric
        ),
        "nan": lambda metric: NanDivergenceCriterion(),
        "increment_nan": lambda metric: pp.solvers.IncrementBasedNanCriterion(),
        "max_iterations": lambda metric: pp.solvers.MaxIterationsCriterion(
            max_iterations=5
        ),
    }


@pytest.mark.parametrize(
    "metric",
    [
        pp.EuclideanMetric(),
        pp.EquationBasedEuclideanMetric(),
        pp.VariableBasedEuclideanMetric(),
        # Lebesgue metrics are not included because they would require a more
        # sophisticated model setup.
    ],
)
@pytest.mark.parametrize("criterion_name", list(_criteria()))
def test_criteria_make_the_same_collective_calls_whatever_the_local_data(
    criterion_name, metric
):
    """All processes must make the same reductions in the same order, or they wait for
    each other forever. So the calls cannot depend on the data of this process, e.g. by
    returning early when it converged or when its part is empty or contains NaN."""
    data = [
        np.full(4, 1e-6),  # All converged.
        np.full(4, 1e6),  # Not converged, diverged.
        np.array([1e-6, 1e-6, 1, 1]),  # Other converged, I continue iterating.
        np.array([1, 1, 1e-6, 1e-6]),  # I converged, other continues iterating.
        np.array([1e6, 1e6, 1, 1]),  # Other diverged, I continue iterating.
        np.array([1, 1, 1e6, 1e6]),  # I diverged, other continues iterating.
        np.array([1e-6, 1e-6, 1e6, 1e6]),  # Other converged, I diverged.
        np.array([1e6, 1e6, 1e-6, 1e-6]),  # Other diverged, I converged.
        np.array([np.nan, 1.0, 1.0, 1.0]),  # Other has a nan.
        np.array([1.0, 1.0, np.nan, 1.0]),  # I have a nan.
    ]
    calls = []
    for values in data:
        comm = SecondOfTwoProcesses()
        indexer = mock_indexer(4)
        reference = np.ones(4)
        # Every keyword is given. A criterion takes those it needs and ignores the rest.
        _criteria()[criterion_name](metric).check(
            value=values,
            increment=values,
            residual=values,
            reference=reference,
            reference_increment=reference,
            reference_residual=reference,
            num_iterations=1,
            model=mock_model(comm),
            indexer=indexer,
            increment_indexer=indexer,
            residual_indexer=indexer,
        )
        calls.append(comm.calls)

    assert all(c == calls[0] for c in calls)
