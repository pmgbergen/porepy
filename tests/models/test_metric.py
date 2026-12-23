"""Unit tests for various metric implementations in PorePy.

Tested basic functionality and integration in models for the following metrics:
- EuclideanMetric
- BlockEuclideanMetric
- VariableBasedLebesgueMetric
- EquationBasedLebesgueMetric

The tests combine simple unit tests and comparisons of norm computations for:
- one arrays and one functions over domains
- Gauss summation of squares for Euclidean metrics
- random polynomial expressions for L2 norms

"""

from dataclasses import dataclass
from typing import Literal
from unittest import mock

import numpy as np
import pytest
import sympy as sp
from deepdiff import DeepDiff

import porepy as pp
from porepy.applications.md_grids.domains import nd_cube_domain
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)
from porepy.applications.test_utils.mock_communicator import SecondOfTwoProcesses
from porepy.applications.test_utils.mock_metrics_helpers import mock_indexer, mock_model


@pytest.fixture(scope="module")
def orthogonal_2d_model() -> pp.PorePyModel:
    """Set up parameters for a unit square with two orthogonal fractures."""
    params = {
        "domain_size": 1.0,
        "fracture_indices": [0, 1],  # Use both orthogonal fractures.
        "cell_size": 0.5,
        "grid_type": "simplex",
        "material_constants": {
            "solid": pp.SolidConstants(residual_aperture=1),
        },
    }

    class Model(SquareDomainOrthogonalFractures, pp.Poromechanics):
        pass

    model = Model(params)
    model.prepare_simulation()
    return model


def test_euclidean_metric_basic():
    """Simple unit test of EuclideanMetric - independent of models."""
    m = pp.EuclideanMetric()
    arr = np.array([3.0, 4.0])
    model = mock_model()
    assert np.isclose(m(arr, model, mock_indexer(2))["norm"], 5.0 / np.sqrt(2))
    assert m(np.array([]), model, mock_indexer(0))["norm"] == 0.0
    assert m(np.array([1.0]), model, mock_indexer(1))["norm"] == 1.0
    for i in range(1, 10):
        arr = np.ones(i)
        assert np.isclose(m(arr, model, mock_indexer(i))["norm"], 1.0)


@pytest.mark.parametrize(
    "assignment, expected_value",
    [
        (np.ones, lambda n: 1.0),
        (np.arange, lambda n: np.sqrt(n * (n - 1) * (2 * n - 1) / 6) / np.sqrt(n)),
    ],
)
def test_euclidean_metric_on_grids(orthogonal_2d_model, assignment, expected_value):
    """Test integration of EuclideanMetric in models with grids."""
    m = pp.EuclideanMetric()
    for g in orthogonal_2d_model.mdg.subdomains():
        arr = assignment(g.num_cells)
        assert np.isclose(
            m(arr, orthogonal_2d_model, mock_indexer(g.num_cells))["norm"],
            expected_value(g.num_cells),
        )


@pytest.mark.parametrize(
    "assignment, expected_value",
    [
        (np.ones, lambda n: 1.0),
        (np.arange, lambda n: np.sqrt(n * (n - 1) * (2 * n - 1) / 6) / np.sqrt(n)),
    ],
)
def test_variable_based_euclidean_metric_on_grids(
    orthogonal_2d_model: pp.PorePyModel, assignment, expected_value
):
    """Test BlockEuclideanMetric on the variables of models with grids."""
    m = pp.BlockEuclideanMetric()

    # Fetch variable names and corresponding dofs for each variable block.
    variable_names = set(
        [v.name for v in orthogonal_2d_model.equation_system.variables]
    )
    variable_dofs = {name: [] for name in variable_names}
    for variable in orthogonal_2d_model.equation_system.variables:
        variable_dofs[variable.name].extend(
            orthogonal_2d_model.equation_system.dofs_of([variable])
        )

    # Create a dummy variable and assign each variable block with the values.
    dummy_variable = orthogonal_2d_model.equation_system.get_variable_values(
        time_step_index=0
    )
    for name in variable_names:
        dofs = variable_dofs[name]
        dummy_variable[dofs] = assignment(len(dofs))

    # Compute the corresponding Euclidean metric.
    metric_values = m(
        dummy_variable,
        orthogonal_2d_model,
        orthogonal_2d_model.equation_system.variable_indexer,
    )

    # Check keys
    assert set(metric_values.keys()) == variable_names

    # Check values
    for key, value in metric_values.items():
        dofs = variable_dofs[key]
        assert np.isclose(value, expected_value(len(dofs)))


def test_variable_based_lebesgue_metric_on_grids(orthogonal_2d_model: pp.PorePyModel):
    """Test integration of VariableBasedLebesgueMetric in models with grids.

    Check that the integration of 1-s over the domain results in the expected L2 norm,
    which includes the volume of the domain and the dimensionality of the variable.

    """

    # Create a dummy variable array filled with ones.
    dummy_variable = orthogonal_2d_model.equation_system.get_variable_values(
        time_step_index=0
    )
    dummy_variable.fill(1.0)

    # Compute the corresponding Lebesgue metric.
    m = pp.VariableBasedLebesgueMetric()
    metric_values = m(
        dummy_variable,
        orthogonal_2d_model,
        orthogonal_2d_model.equation_system.variable_indexer,
    )

    # Manually compute expected values - L2 integral of 1 over the domain
    # (incl. dimensionality and sqrt).
    variables = orthogonal_2d_model.equation_system.variables
    result = {v.name: 0.0 for v in variables}
    for v in variables:
        domain = v.domains[0]
        volume = domain.cell_volumes.sum()
        dimensionality = v.target.dof_info.cells
        result[v.name] += volume * dimensionality
    for name in result:
        result[name] = np.sqrt(result[name])

    for name in result:
        assert np.isclose(result[name], metric_values[name])


@pytest.mark.parametrize(
    "assignment, expected_value",
    [
        (np.ones, lambda n: 1.0),
        (np.arange, lambda n: np.sqrt(n * (n - 1) * (2 * n - 1) / 6) / np.sqrt(n)),
    ],
)
def test_equation_based_euclidean_metric_on_grids(
    orthogonal_2d_model: pp.PorePyModel, assignment, expected_value
):
    """Test BlockEuclideanMetric on the equations of models with grids."""
    # Generate a dummy residual array filled with ones.
    dummy_residual_array = orthogonal_2d_model.equation_system.assemble(
        evaluate_jacobian=False
    )

    # Define array and expected norm values from the same row arrangement as the
    # assembled residual.
    equation_indexer = orthogonal_2d_model.equation_system.equation_indexer
    equation_blocks: dict[str, list[np.ndarray]] = {}
    for equation, indices in equation_indexer.indices.items():
        equation_blocks.setdefault(equation.name, []).append(indices)

    result = {}
    for name, index_blocks in equation_blocks.items():
        indices = np.concatenate(index_blocks)
        if indices.size == 0:
            result[name] = 0.0
            continue
        dummy_residual_array[indices] = assignment(indices.size)
        result[name] = expected_value(indices.size)

    # Compute Lebesgue metric values.
    m = pp.BlockEuclideanMetric()
    metric_values = m(
        dummy_residual_array,
        orthogonal_2d_model,
        orthogonal_2d_model.equation_system.equation_indexer,
    )

    # Make sure that the dictionaries are the same.
    deepdiff_result = DeepDiff(
        result,
        metric_values,
        significant_digits=6,
        ignore_order=True,
        number_format_notation="e",
        ignore_numeric_type_changes=True,
    )
    assert deepdiff_result == {}


@dataclass(frozen=True)
class OnDomain(pp.solvers.DomainFilter):
    """Helper domain filter used in the tests:
    - :func:`test_equation_based_metric_with_restricted_indexer`
    - :func:`test_variable_based_metric_with_restricted_indexer`

    """

    domain: pp.GridLike

    def filter(self, domain, model: pp.PorePyModel) -> bool:
        return domain == self.domain


@pytest.mark.parametrize(
    "metric_class", [pp.BlockEuclideanMetric, pp.EquationBasedLebesgueMetric]
)
def test_equation_based_metric_with_restricted_indexer(
    orthogonal_2d_model: pp.PorePyModel, metric_class: type
):
    """Metric computes the residual norms of the equations in the vector it is given,
    which is a part of the system."""
    # Get the first 3 equations an assemble residual only for them. They are:
    # [normal contact on grid 1; normal contact on grid 2; tangential contact on grid 1]
    all_fractures = orthogonal_2d_model.mdg.subdomains(dim=1)
    equations = {
        "normal_fracture_deformation_equation": all_fractures,
        "tangential_fracture_deformation_equation": [all_fractures[0]],
    }
    residual = orthogonal_2d_model.equation_system.assemble(
        evaluate_jacobian=False, equations=equations
    )

    # Assemble and evaluate the metric.
    metric = metric_class()
    # The indexer describes the vector given to the metric: the equations assembled
    # above, not all equations of the model.
    full_indexer = orthogonal_2d_model.equation_system.equation_indexer
    indexer = full_indexer.construct_restricted_indexer_from_tags(
        tags=[
            pp.solvers.EquationTag(name="normal_fracture_deformation_equation"),
            pp.solvers.EquationTag(
                name="tangential_fracture_deformation_equation",
                defined_on=OnDomain(domain=all_fractures[0]),
            ),
        ],
        model=orthogonal_2d_model,
    )
    norms = metric(residual, orthogonal_2d_model, indexer)

    # It will be only 2 norms: for normal contact (on both grids) and tangential (on a
    # single grid).
    assert len(norms) == 2
    # The returned keys must only include expected equation names.
    assert set(norms) == set(equations)
    # The values must be scalar numbers.
    assert all(np.isscalar(val) for val in norms.values())


@pytest.mark.parametrize(
    "metric_class", [pp.BlockEuclideanMetric, pp.VariableBasedLebesgueMetric]
)
def test_variable_based_metric_with_restricted_indexer(
    orthogonal_2d_model: pp.PorePyModel, metric_class: type
):
    """Metric computes the norms of the variables in the vector it is given, which is a
    part of the system."""
    # Get the first 3 variables an assemble residual only for them. They are:
    # [contact traction on grid 1; contact traction on grid 2; pressure on grid 0].
    variables = list(orthogonal_2d_model.equation_system.variables)[:3]
    solution = orthogonal_2d_model.equation_system.evaluate(variables)
    solution = np.concatenate(solution)

    # Assemble and evaluate the metric.
    metric = metric_class()
    # The indexer describes the vector given to the metric: the three variables
    # evaluated above, not all variables of the model.
    full_indexer = orthogonal_2d_model.equation_system.variable_indexer
    indexer = full_indexer.construct_restricted_indexer_from_tags(
        tags=[
            pp.solvers.VariableTag(name="contact_traction"),
            pp.solvers.VariableTag(
                name="pressure",
                defined_on=OnDomain(
                    domain=orthogonal_2d_model.mdg.subdomains(dim=2)[0]
                ),
            ),
        ],
        model=orthogonal_2d_model,
    )
    norms = metric(solution, orthogonal_2d_model, indexer)

    # It will be only 2 norms: for contact traction (on both grids) and pressure.
    assert len(norms) == 2
    # The returned keys must only include expected variable names.
    assert set(norms) == set(variable.name for variable in variables)
    # The values must be scalar numbers.
    assert all(np.isscalar(val) for val in norms.values())


class UnitSquare:
    """Model geometry for a unit square domain."""

    def set_domain(self) -> None:
        """Set domain."""
        self._domain = nd_cube_domain(2, 1.0)

    def meshing_arguments(self) -> dict[str, float]:
        """Set meshing arguments."""
        return {"cell_size": 0.5, "cell_size_boundary": 0.5}

    def grid_type(self) -> Literal["simplex"]:
        # Use a simplex grid to ensure we deal with non-trivial cell volumes and
        # coordinates.
        return "simplex"


class DummyVariables(pp.VariableMixin):
    """Define dummy variables for testing metrics."""

    def create_variables(self) -> None:
        """Create dummy variables associated with spatial coordinates."""
        self.equation_system.create_variables(
            "dummy_variable_x",
            subdomains=self.mdg.subdomains(),
            tags={"si_units": "-"},
        )
        self.equation_system.create_variables(
            "dummy_variable_y",
            subdomains=self.mdg.subdomains(),
            tags={"si_units": "-"},
        )

    def dummy_variable_x(self, subdomains):
        """Fetch dummy variable x."""
        return self.equation_system.md_variable("dummy_variable_x", subdomains)

    def dummy_variable_y(self, subdomains):
        """Fetch dummy variable y."""
        return self.equation_system.md_variable("dummy_variable_y", subdomains)


class DummyEquations(pp.PorePyModel):
    """Define dummy equations for testing metrics."""

    def sd_eq(self, subdomains: pp.GridLikeSequence) -> pp.ad.Operator:
        """Polynom in the variables, integrated over the domain with mass weighting."""

        # Treat variables as spatial coordinates.
        variable_x = self.dummy_variable_x(subdomains)
        variable_y = self.dummy_variable_y(subdomains)
        # Define a polynomial expression in the variables, with coefficients and
        # exponents obtained from model parameters.
        coeff = self.params.get("coeff", [0])
        exp_x = self.params.get("exp_x", [0])
        exp_y = self.params.get("exp_y", [0])
        polynomial_expression = pp.ad.sum_operator_list(
            [
                pp.ad.Scalar(c)
                * variable_x ** pp.ad.Scalar(e_x)
                * variable_y ** pp.ad.Scalar(e_y)
                for c, e_x, e_y in zip(coeff, exp_x, exp_y)
            ]
        )
        # Compute mass weighted integral of the polynomial expression
        # to mimick a typical equation residual.
        mass_weighted_expression = self.volume_integral(
            polynomial_expression, subdomains, 1
        )
        mass_weighted_expression.set_name("sd_eq")
        return mass_weighted_expression

    def set_equations(self):
        """Set dummy equations based on the polynomial expression."""
        subdomains = self.mdg.subdomains()
        sd_eq = self.sd_eq(subdomains)
        self.equation_system.set_equation(sd_eq)


class SimpleVolumeIntegralMixin(pp.models.constitutive_laws.DimensionReduction):
    """Fetch only volume integral from BalanceEquation."""

    def volume_integral(
        self,
        integrand: pp.ad.Operator,
        grids: pp.GridLikeSequence,
        dim: int,
    ) -> pp.ad.Operator:
        """Fetch only volume integral from BalanceEquation for simple cases."""
        return pp.BalanceEquation.volume_integral(self, integrand, grids, dim)


class DummyModel(  # type: ignore[misc]
    UnitSquare,
    DummyVariables,
    DummyEquations,
    SimpleVolumeIntegralMixin,
    pp.SolutionStrategy,
    pp.FluidMixin,
    pp.ModelGeometry,
    pp.BoundaryConditionMixin,
    pp.InitialConditionMixin,
    pp.DataSavingMixin,
):
    """A dummy model combining necessary components to test metrics with random
    polynomial expressions."""


@pytest.fixture
def random_polynomial_setup():
    """Fixture providing a random polynomial expression and its analytical L2 norm."""
    # Define symbols
    x, y = sp.symbols("x y")

    # Define a random polynomial in x,y,z.
    np.random.seed(42)
    coeffs = np.random.randint(-5, 6, size=10)
    exponents_x = np.random.randint(0, 4, size=10)
    exponents_y = np.random.randint(0, 4, size=10)
    expr = sum(
        c * x**e_x * y**e_y for c, e_x, e_y in zip(coeffs, exponents_x, exponents_y)
    )

    # Compute the analytical L2 norm over the unit cube.
    l2_norm_analytical = float(sp.sqrt(sp.integrate(expr**2, (x, 0, 1), (y, 0, 1))))

    return {
        "coeffs": coeffs,
        "exponents_x": exponents_x,
        "exponents_y": exponents_y,
        "l2_norm_analytical": l2_norm_analytical,
    }


def test_variable_based_lebesgue_metric_with_model(random_polynomial_setup):
    """Test integral of a random polynomial expression via variables."""
    # Evaluate the numerical norm using the VariableBasedLebesgueMetric.
    model = DummyModel()
    model.prepare_simulation()
    m_var = pp.BlockEuclideanMetric()

    # Use cell centers to define the polynomial expression.
    assert len(model.mdg.subdomains()) == 1
    cell_center_x = model.mdg.subdomains()[0].cell_centers[0, :]
    cell_center_y = model.mdg.subdomains()[0].cell_centers[1, :]
    polynomial_expression = np.zeros_like(cell_center_x)
    for c, e_x, e_y in zip(
        random_polynomial_setup["coeffs"],
        random_polynomial_setup["exponents_x"],
        random_polynomial_setup["exponents_y"],
    ):
        polynomial_expression += c * cell_center_x**e_x * cell_center_y**e_y

    # Exploit any scalar variable in the model - here the "dummy_variable_x".
    variable_array = model.equation_system.get_variable_values(time_step_index=0)
    variable_x_index = model.equation_system.dofs_of(["dummy_variable_x"])
    variable_array[variable_x_index] = polynomial_expression

    # Compute the Lebesgue norm.
    metric_values_var = m_var(
        variable_array, model, model.equation_system.variable_indexer
    )
    l2_norm_numerical = metric_values_var["dummy_variable_x"]

    # Allow for small numerical errors due to numerical integration.
    assert np.isclose(
        l2_norm_numerical, random_polynomial_setup["l2_norm_analytical"], rtol=1e-1
    ), (
        """Numerical and analytical L2 norms do not match. """
        f"""Numerical: {l2_norm_numerical} """
        f"""Analytical: {random_polynomial_setup["l2_norm_analytical"]} """
    )


def test_equation_based_lebesgue_metric_with_model(random_polynomial_setup):
    """Test integral of a random polynomial expression via equations."""
    # Evaluate the numerical norm using the EquationBasedLebesgueMetric.
    model = DummyModel(
        {
            "coeff": random_polynomial_setup["coeffs"],
            "exp_x": random_polynomial_setup["exponents_x"],
            "exp_y": random_polynomial_setup["exponents_y"],
        }
    )
    model.prepare_simulation()
    m_eq = pp.EquationBasedLebesgueMetric()

    # Use cell centers and pass as values for the model variables.
    assert len(model.mdg.subdomains()) == 1
    cell_centers = model.mdg.subdomains()[0].cell_centers[:2].ravel(order="C")
    model.equation_system.set_variable_values(cell_centers, iterate_index=0)

    # Compute the Lebesgue norm of the equation which corresponds to the
    # mass weighted polynomial expression, defined above.
    linear_system = model.equation_system.assemble()
    dummy_residual_array = linear_system.rhs
    metric_values_eq = m_eq(
        dummy_residual_array, model, model.equation_system.equation_indexer
    )
    l2_norm_numerical = metric_values_eq["sd_eq"]

    # Allow for small numerical errors due to numerical integration.
    assert np.isclose(
        l2_norm_numerical, random_polynomial_setup["l2_norm_analytical"], rtol=1e-1
    ), (
        """Numerical and analytical L2 norms do not match. """
        f"""Numerical: {l2_norm_numerical} """
        f"""Analytical: {random_polynomial_setup["l2_norm_analytical"]} """
    )


def test_metrics_read_the_blocks_by_the_layout_of_the_given_indexer(
    orthogonal_2d_model,
):
    """A solver may work on a part of the system, so the vector is laid out differently
    from the system. The metric finds the blocks by the indexer that comes with the
    vector.

    The vector has the pressures after the other variables, the opposite of the global
    order. Entries are different for every dof, so a norm that took the entries of the
    global layout would be different.

    """
    model = orthogonal_2d_model
    default_indexer = model.equation_system.variable_indexer
    pressures = [v for v in default_indexer.indices if v.name == "pressure"]
    others = [v for v in default_indexer.indices if v.name != "pressure"]
    assert pressures and others, "Both must be present."
    reordered_indexer = default_indexer.construct_restricted_indexer(others + pressures)
    values = np.arange(1.0, reordered_indexer.size + 1)

    # Pressure goes first in the default indexer, but not first in the new indexer.
    assert default_indexer.indices[pressures[0]].min() == 0
    assert reordered_indexer.indices[pressures[0]].min() != 0

    norms = pp.BlockEuclideanMetric()(values, model, reordered_indexer)

    # Assert that results are correct for each variable name, so the metric respected
    # the rearranged indexer.
    for name in [v.name for v in others + pressures]:
        dofs = np.concatenate(
            [
                reordered_indexer.indices[v]
                for v in reordered_indexer.indices
                if v.name == name
            ]
        )
        assert np.isclose(
            norms[name], np.linalg.norm(values[dofs]) / np.sqrt(dofs.size)
        )


# ! ---- MPI-related tests ---- !
#
# The tests run with a sequential communicator and with a mock of the parallel
# communicator. The result should be the same in both. Both communicators trace their
# reductions, so that the tests also check that every process makes the same ones.


class TracingCommunicator(pp.Communicator):
    """Sequential communicator that records its reductions in ``calls``."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def _allreduce(self, value, op):
        self.calls.append(op)
        return super()._allreduce(value, op)


COMMUNICATORS = [
    pytest.param(TracingCommunicator, id="sequential"),
    pytest.param(SecondOfTwoProcesses, id="two_processes"),
]


def _two_names_indexer(num_b: int) -> pp.ad.VariableIndexer:
    """Variables "a", with the DoFs 0 and 1, and "b", with ``num_b`` DoFs after them."""
    grid = pp.CartGrid([2, 1])
    one_dof = pp.ad.GridEntities(cells=1)
    return pp.ad.VariableIndexer(
        {
            pp.ad.Variable("a", one_dof, grid): np.array([0, 1]),
            pp.ad.Variable("b", one_dof, grid): np.arange(2, 2 + num_b),
        }
    )


@pytest.mark.parametrize(
    "make_comm, values",
    [
        (TracingCommunicator, [1.0, 2.0, 3.0, 4.0]),
        # The process owns the last two entries, the other one the first two. The ghosts
        # hold garbage. The other process reduces the sum of squares and the size.
        (lambda: SecondOfTwoProcesses(others=[5.0, 2]), [np.nan, 1e10, 3.0, 4.0]),
    ],
    ids=["sequential", "two_processes"],
)
def test_euclid_whole_vector(make_comm, values):
    """The norm combines the owned entries of all processes, and does not see ghosts.
    The whole vector is [1, 2, 3, 4]."""
    comm = make_comm()
    values = np.array(values)
    norm = pp.EuclideanMetric()(values, mock_model(comm), mock_indexer(4))["norm"]
    assert np.isclose(norm, np.linalg.norm([1.0, 2.0, 3.0, 4.0]) / 2)
    assert comm.calls == ["sum", "sum"]


@pytest.mark.parametrize(
    "make_comm, expected",
    [
        # Nowhere any entries: the norm is zero, there is nothing to divide by.
        (TracingCommunicator, 0.0),
        # No entries here, e.g. no cells of a fracture. The other process has two, with
        # the sum of squares 25.
        (lambda: SecondOfTwoProcesses(others=[25.0, 2]), np.sqrt(25 / 2)),
    ],
    ids=["sequential", "two_processes"],
)
def test_euclid_empty(make_comm, expected):
    """A process without entries takes part, and the norm is that of the others."""
    comm = make_comm()
    norm = pp.EuclideanMetric()(np.zeros(0), mock_model(comm), mock_indexer(0))["norm"]
    assert np.isclose(norm, expected)
    assert comm.calls == ["sum", "sum"]


@pytest.mark.parametrize(
    "make_comm, values",
    [
        (TracingCommunicator, [1.0, 3.0, 2.0, 4.0]),
        # The other process owns one entry of each name: 1 of "a" and 2 of "b". This
        # process owns the second entry of each name, the first one is a ghost.
        (
            lambda: SecondOfTwoProcesses(others=[1, 1.0, 1, 4.0]),
            [np.nan, 3.0, 1e10, 4.0],
        ),
    ],
    ids=["sequential", "two_processes"],
)
def test_block_owned(make_comm, values):
    """Each name is normalized by the number of its owned entries on all processes. In
    the whole vector, "a" is [1, 3] and "b" is [2, 4]."""
    comm = make_comm()
    indexer = _two_names_indexer(num_b=2)
    norms = pp.BlockEuclideanMetric()(np.array(values), mock_model(comm), indexer)
    assert np.isclose(norms["a"], np.linalg.norm([1.0, 3.0]) / np.sqrt(2))
    assert np.isclose(norms["b"], np.linalg.norm([2.0, 4.0]) / np.sqrt(2))
    # The number of entries and the sum of squares, for each name.
    assert comm.calls == ["sum"] * 4


@pytest.mark.parametrize(
    "make_comm, values, num_b",
    [
        (TracingCommunicator, [1.0, 3.0, 2.0], 1),
        # No entry of "b" here, the other process owns one DoF, with the value 2. If
        # this process skipped the reductions for "b", the other one would wait forever.
        (
            lambda: SecondOfTwoProcesses(others=[1, 1.0, 1, 4.0]),
            [np.nan, 3.0],
            0,
        ),
    ],
    ids=["sequential", "two_processes"],
)
def test_block_name_empty_here(make_comm, values, num_b):
    """A process without entries of a name takes part in its reductions."""
    comm = make_comm()
    indexer = _two_names_indexer(num_b)
    norms = pp.BlockEuclideanMetric()(np.array(values), mock_model(comm), indexer)
    assert np.isclose(norms["a"], np.linalg.norm([1.0, 3.0]) / np.sqrt(2))
    assert np.isclose(norms["b"], 2.0)
    assert comm.calls == ["sum"] * 4


@pytest.mark.parametrize("make_comm", COMMUNICATORS)
def test_block_name_nowhere(make_comm):
    """A name without entries on any process is left out."""
    indexer = _two_names_indexer(num_b=0)
    values = np.ones(indexer.size)
    norms = pp.BlockEuclideanMetric()(values, mock_model(make_comm()), indexer)
    assert set(norms) == {"a"}


@pytest.mark.parametrize("make_comm", COMMUNICATORS)
def test_variable_lebesgue_owned(make_comm):
    """The L2 norm of 1 is the root of the volume of the owned cells. Ghost cells are
    left out, so that the processes add up to the whole domain."""
    model = DummyModel()
    model.prepare_simulation()
    sd = model.mdg.subdomains()[0]
    model.mdg.comm = comm = make_comm()
    owned = comm.owned_cells(sd)
    ones = np.ones(model.equation_system.num_dofs())

    indexer = model.equation_system.variable_indexer
    norms = pp.VariableBasedLebesgueMetric()(ones, model, indexer)

    assert np.isclose(norms["dummy_variable_x"], np.sqrt(sd.cell_volumes[owned].sum()))
    assert comm.calls == ["sum"] * len(norms)  # One reduction per name.


@pytest.mark.parametrize("make_comm", COMMUNICATORS)
def test_equation_lebesgue_owned(make_comm):
    """The L2 norm of a residual of density 1, which is the cell volumes, is the root
    of the volume of the owned cells."""
    model = DummyModel()
    model.prepare_simulation()
    sd = model.mdg.subdomains()[0]
    model.mdg.comm = comm = make_comm()
    owned = comm.owned_cells(sd)
    indexer = model.equation_system.equation_indexer
    # The only equation, "sd_eq", has one value per cell of the subdomain.
    assert indexer.size == sd.num_cells

    norms = pp.EquationBasedLebesgueMetric()(sd.cell_volumes.copy(), model, indexer)

    assert np.isclose(norms["sd_eq"], np.sqrt(sd.cell_volumes[owned].sum()))
    assert comm.calls == ["sum"] * len(norms)  # One reduction per name.


@pytest.mark.parametrize("kind", ["variable", "equation"])
def test_lebesgue_name_empty_here(kind):
    """A process without cells of a name, e.g. of a fracture, takes part in its
    reduction. Names "a" and "b" are each on a grid of one cell, but this process has no
    cell of "b". If it skipped "b", the other processes would wait forever."""
    grid_a, grid_b = pp.CartGrid(1), pp.CartGrid(1)
    for grid in (grid_a, grid_b):
        grid.compute_geometry()
    # A grid without cells cannot be made, so take the cell away from one.
    grid_b.num_cells = 0
    grid_b.cell_volumes = np.zeros(0)
    one_cell = pp.ad.GridEntities(cells=1)
    no_dofs = np.zeros(0, dtype=int)
    if kind == "variable":
        metric = pp.VariableBasedLebesgueMetric()
        indexer = pp.ad.VariableIndexer(
            {
                pp.ad.Variable("a", one_cell, grid_a): np.array([0]),
                pp.ad.Variable("b", one_cell, grid_b): no_dofs,
            }
        )
    else:
        metric = pp.EquationBasedLebesgueMetric()
        indexer = pp.ad.EquationIndexer(
            {
                pp.ad.EquationOnDomain("a", grid_a): np.array([0]),
                pp.ad.EquationOnDomain("b", grid_b): no_dofs,
            }
        )
    # The integrals are not of interest here, only the reductions: one value per cell.
    comm = TracingCommunicator()
    model = mock_model(comm)
    model.volume_integral = mock.MagicMock()
    model.equation_system = mock.MagicMock()
    model.equation_system.equations = {
        name: mock.MagicMock(**{"target.dof_info.cells": 1}) for name in ("a", "b")
    }
    model.equation_system.evaluate.side_effect = [np.zeros(1), np.zeros(0)]

    metric(np.ones(1), model, indexer)

    assert comm.calls == ["sum", "sum"]  # One for each name.
