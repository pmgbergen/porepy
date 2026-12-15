"""Tests of functionality found within data_saving_model_mixin.py.

The following is covered:

- Test that only the specified exported times are exported.
- Test that the physical times are exported, and that there is a match between the
  specified schedule and all exported files.
- Test reconstruction of cell-centered Darcy fluxes from face fluxes.
- Test the compute_slip_tendency static method for a variety of cases, including edge
  cases such as zero normal traction, positive normal traction, and custom tolerances.

"""

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import porepy as pp
from porepy.applications.md_grids.model_geometries import (
    SquareDomainOrthogonalFractures,
)
from porepy.models.momentum_balance import MomentumBalance
from porepy.viz.data_saving_model_mixin import (
    ExportingCellDarcyFlux,
    FractureDeformationExporting,
)


@pytest.fixture
def data_folder(request):
    """Fixture with cleanup of the file. Making the file name unique for each test to
    facilitate runing in parallel without collisions.

    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / str(request.node.nodeid)
        yield path


class DataSavingModelMixinModel(SquareDomainOrthogonalFractures, MomentumBalance):
    """Model for testing data saving."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exported_times = []

    def write_pvd_and_vtu(self) -> None:
        """Logger for the times that are exported.

        This method is called for every time step that is to be exported. It is now
        converted to a logger, meaning that every time step that is to be exported is
        logged in the model attribute exported_times.

        """
        self.exported_times.append(self.time_manager.time)


@pytest.mark.parametrize(
    "times_to_export", [None, [], [0.0, 0.5, 0.6], [0.0, 0.2, 0.5, 0.4, 1.0]]
)
def test_export_chosen_times(times_to_export):
    """Testing if only exported times are exported.

    We test exporting of:
    * All time steps
    * No time steps
    * A selection of time steps in ascending order
    * A selection of time steps in random order

    """
    time_steps = 10
    tf = 1.0
    dt = tf / time_steps

    time_manager = pp.TimeManager(
        schedule=[0.0, tf],
        dt_init=dt,
        constant_dt=True,
    )

    model_params = {
        "time_manager": time_manager,
        "times_to_export": times_to_export,
    }

    model = DataSavingModelMixinModel(model_params)
    pp.ModelRunner(model).run()

    # The actual test of exported times based on the log stored in model.exported_times:
    if times_to_export is None:
        times_to_export = np.linspace(0.0, tf, time_steps + 1)
        np.testing.assert_allclose(
            model.exported_times, times_to_export, equal_nan=False
        )
    else:
        np.testing.assert_allclose(
            model.exported_times, np.sort(times_to_export), equal_nan=False
        )


@pytest.mark.parametrize(
    "times_to_export, expected_times",
    [
        (
            None,
            [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25],
        ),
        ([0.0, 0.1, 0.2], [0.0, 0.1, 0.2]),
    ],
)
def test_exported_times_consistency_with_files(
    times_to_export, expected_times, data_folder
):
    """Verify consistency between exported times and visualization files.

    The test ensures that:
        * Exported times match the times listed in the `times.json` file.
        * Exported times align with the timesteps in the `data.pvd` file.
        * The correct number of visualization files are generated.
    """
    time_steps = 10
    tf = 0.25
    dt = tf / time_steps

    time_manager = pp.TimeManager(
        schedule=[0.0, tf],
        dt_init=dt,
        constant_dt=True,
    )

    params = {
        "time_manager": time_manager,
        "times_to_export": times_to_export,
        "folder_name": data_folder,
    }

    model = pp.SinglePhaseFlow(params)
    pp.ModelRunner(model).run()

    # Read times.json to get time data.
    times_file = data_folder / "times.json"
    with open(times_file, "r") as f:
        times_data = json.load(f)

    # Compare exported times with the times in times.json.
    np.testing.assert_allclose(
        model.time_manager.exported_times, times_data["time"], equal_nan=False
    )

    # Compare exported times with the expected times.
    np.testing.assert_allclose(
        model.time_manager.exported_times, expected_times, equal_nan=False
    )

    # Check that the correct number of files are exported.
    # Parse the PVD file.
    pvd_file = data_folder / "data.pvd"
    tree = ET.parse(pvd_file)
    root = tree.getroot()

    # Extract unique timesteps.
    timesteps = set()
    for dataset in root.findall(".//DataSet"):
        timestep = dataset.get("timestep")
        timesteps.add(float(timestep))

    # Compare unique timesteps with times.json.
    np.testing.assert_allclose(sorted(timesteps), times_data["time"], equal_nan=False)


class _FakeOperator:
    """Minimal stand-in for an Ad operator: holds a value, supports division."""

    def __init__(self, value):
        self.value = np.asarray(value, dtype=float)

    def __truediv__(self, other):
        return _FakeOperator(self.value / other.value)


class _FakeEquationSystem:
    @staticmethod
    def evaluate(operator):
        return operator.value


def _make_darcy_flux_model(
    mdg, face_fluxes, fractional_flow=False, phase_mobility=1.0, total_mobility=1.0
):
    """Model stub providing what ``interpolate_darcy_flux`` needs."""

    class Model(ExportingCellDarcyFlux):
        equation_system = _FakeEquationSystem()
        params = {"fractional_flow": fractional_flow}
        fluid = type("Fluid", (), {"reference_phase": None})()

        def __init__(self):
            self.mdg = mdg

        def darcy_flux(self, subdomains):
            assert subdomains == mdg.subdomains()
            return _FakeOperator(face_fluxes)

        def phase_mobility(self, phase, domains):
            return _FakeOperator(phase_mobility)

        def total_element_mass_mobility(self, domains):
            return _FakeOperator(total_mobility)

    return Model()


def _single_grid_mdg(domain):
    mdg = pp.MixedDimensionalGrid()
    mdg.add_subdomains(domain)
    return mdg


@pytest.mark.parametrize(
    "shape, expected_flux",
    [
        ([3], [2.0]),
        ([2, 3], [2.0, -3.0]),
        ([2, 2, 3], [2.0, -3.0, 4.0]),
    ],
)
def test_interpolate_darcy_flux(shape, expected_flux):
    """Recover a constant cell flux and its magnitude from exact face fluxes."""
    domain = pp.CartGrid(shape)
    domain.compute_geometry()
    mdg = _single_grid_mdg(domain)

    expected_flux = np.asarray(expected_flux)
    face_fluxes = expected_flux @ domain.face_normals[: domain.dim]

    model = _make_darcy_flux_model(mdg, face_fluxes)
    returned_domain, cell_fluxes, flux_magnitude = model.interpolate_darcy_flux()

    expected_cell_fluxes = np.tile(expected_flux[:, None], domain.num_cells)
    assert returned_domain is domain
    assert cell_fluxes.shape == (domain.dim, domain.num_cells)
    assert flux_magnitude.shape == (domain.num_cells,)
    assert np.allclose(cell_fluxes, expected_cell_fluxes)
    assert np.allclose(flux_magnitude, np.linalg.norm(expected_flux))


@pytest.mark.parametrize(
    "grid",
    [
        pp.CartGrid([3, 2, 2]),
        pp.StructuredTriangleGrid([3, 3]),
        pp.StructuredTetrahedralGrid([2, 2, 2]),
    ],
    ids=["cart3d", "triangle2d", "tetrahedral3d"],
)
def test_reconstruct_cell_vectors_matches_per_cell_least_squares(grid):
    """The vectorized reconstruction equals a per-cell ``lstsq`` on arbitrary fluxes.

    Random face fluxes are generally not divergence-free, which also covers the
    overdetermined (simplex) case.

    """
    grid.compute_geometry()
    face_fluxes = np.random.default_rng(0).normal(size=grid.num_faces)

    cell_faces = grid.cell_faces.tocsc()
    expected = np.zeros((grid.dim, grid.num_cells))
    for c in range(grid.num_cells):
        sl = slice(cell_faces.indptr[c], cell_faces.indptr[c + 1])
        faces, signs = cell_faces.indices[sl], cell_faces.data[sl]
        normals = grid.face_normals[: grid.dim, faces] * signs
        expected[:, c], *_ = np.linalg.lstsq(
            normals.T, face_fluxes[faces] * signs, rcond=None
        )

    actual = ExportingCellDarcyFlux._reconstruct_cell_vectors(grid, face_fluxes)

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("fractional_flow", [False, True])
@pytest.mark.parametrize("cellwise", [False, True])
def test_interpolate_darcy_flux_is_volumetric(fractional_flow, cellwise):
    """The exported velocity is volumetric, with and without fractional flow.

    Without fractional flow, the model's Darcy flux is ``K grad(p)``, and the
    velocity is that times the phase mobility. With fractional flow, the total mass
    mobility ``M`` is part of the permeability, so the Darcy flux is ``M K grad(p)``;
    ``M`` must then be divided out. Both must give the same velocity.

    """
    domain = pp.CartGrid([2, 2, 2])
    domain.compute_geometry()
    mdg = _single_grid_mdg(domain)

    # ``K grad(p)``, constant in space.
    base_flux = np.array([2.0, -3.0, 4.0])
    if cellwise:
        rng = np.random.default_rng(1)
        phase_mobility = rng.uniform(1.0, 2.0, domain.num_cells)
        total_mobility = rng.uniform(3.0, 5.0, domain.num_cells)
    else:
        phase_mobility, total_mobility = 5.0, 7.0

    # In the fractional flow case, the face fluxes contain M. Since M is not
    # constant in the cellwise case, only the cell-wise conversion is tested there,
    # and the face fluxes are kept equal to ``K grad(p)``; the division by M is then
    # expected on top of the multiplication by the phase mobility.
    face_fluxes = base_flux @ domain.face_normals[: domain.dim]
    if fractional_flow and not cellwise:
        face_fluxes = total_mobility * face_fluxes

    model = _make_darcy_flux_model(
        mdg,
        face_fluxes,
        fractional_flow=fractional_flow,
        phase_mobility=phase_mobility,
        total_mobility=total_mobility,
    )
    _, cell_fluxes, magnitude = model.interpolate_darcy_flux()

    scale = np.asarray(phase_mobility, dtype=float)
    if fractional_flow and cellwise:
        scale = scale / total_mobility
    expected = base_flux[:, None] * np.broadcast_to(scale, domain.num_cells)

    np.testing.assert_allclose(cell_fluxes, expected)
    np.testing.assert_allclose(magnitude, np.linalg.norm(expected, axis=0))


class TestComputeSlipTendency:
    """Test suite for the compute_slip_tendency static method."""

    def test_normal_contact(self):
        """Test slip tendency computation for normal contact conditions."""
        # 2D case: traction shape (2, 3) for 3 cells, one friction coefficient value for
        # each cell.
        traction = np.array([[3.0, 0.0, 1.0], [-10.0, -5.0, -2.0]])
        friction = np.array([0.6, 0.5, 0.4])

        result = FractureDeformationExporting.compute_slip_tendency(traction, friction)

        expected = np.array(
            [
                -np.linalg.norm([3.0]) / (-10.0 * 0.6),  # 0.5
                -np.linalg.norm([0.0]) / (-5.0 * 0.5),  # 0.0
                -np.linalg.norm([1.0]) / (-2.0 * 0.4),  # 1.25
            ]
        )

        np.testing.assert_allclose(result, expected, equal_nan=False)

    def test_zero_normal_traction_gives_nan(self):
        """Test that zero normal traction results in NaN slip tendency."""
        # Open fracture: normal traction = 0
        traction = np.array([[1.0, 2.0], [0.0, -5.0]])  # First cell has zero normal
        friction = np.array([0.6, 0.5])

        result = FractureDeformationExporting.compute_slip_tendency(traction, friction)

        # First cell should be NaN, second should be valid.
        assert np.isnan(result[0])
        assert not np.isnan(result[1])
        assert np.isclose(result[1], -2.0 / (-5.0 * 0.5))

    def test_3d_case(self):
        """Test slip tendency computation in 3D."""
        # 3D case: traction shape (3, 2) for 2 cells
        # First cell: Shear = [3, 4], Normal = -10, friction = 0.6
        # Expected: -sqrt(3^2 + 4^2) / (-10 * 0.6) = -5 / -6 = 0.8333
        traction = np.array([[3.0, 1.0], [4.0, 2.0], [-10.0, -8.0]])
        friction = np.array([0.6, 0.4])

        result = FractureDeformationExporting.compute_slip_tendency(traction, friction)

        expected = np.array(
            [
                -np.linalg.norm([3.0, 4.0]) / (-10.0 * 0.6),  # 5/6 = 0.8333...
                -np.linalg.norm([1.0, 2.0]) / (-8.0 * 0.4),  # sqrt(5)/3.2 = 0.6989...
            ]
        )

        np.testing.assert_allclose(result, expected, equal_nan=False)

    def test_no_input_modification(self):
        """Test that input arrays are not modified."""
        traction = np.array([[1.0, 2.0], [0.0, -5.0]])
        friction = np.array([0.6, 0.5])

        # Make copies to check against.
        traction_orig = traction.copy()
        friction_orig = friction.copy()

        _ = FractureDeformationExporting.compute_slip_tendency(traction, friction)

        # Verify inputs weren't modified.
        assert np.array_equal(traction, traction_orig)
        assert np.array_equal(friction, friction_orig)

    def test_near_zero_normal_traction(self):
        """Test that near-zero normal traction (within tolerance) gives NaN."""
        # Use a value that is close to zero but not exactly zero
        traction = np.array([[1.0, 2.0], [1e-12, -5.0]])
        friction = np.array([0.6, 0.5])

        result = FractureDeformationExporting.compute_slip_tendency(traction, friction)

        # Should be NaN due to np.isclose tolerance defaulting to 1e-8 in the method.
        assert np.isnan(result[0])
        assert not np.isnan(result[1])

    def test_positive_normal_traction(self):
        """Test behavior with positive (tensile) normal traction.

        Note: This is non-physical for contact mechanics but mathematically valid.
        """
        traction = np.array([[3.0], [5.0]])  # Positive (tensile) normal traction
        friction = np.array([0.6])

        result = FractureDeformationExporting.compute_slip_tendency(traction, friction)

        # Result should be negative (non-physical but mathematically correct).
        expected = -3.0 / (5.0 * 0.6)
        assert np.isclose(result[0], expected)
        assert result[0] < 0  # Negative slip tendency

    def test_uniform_friction_coefficient(self):
        """Test with uniform friction coefficient across all cells."""
        traction = np.array([[1.0, 2.0, 3.0], [-2.0, -4.0, -6.0]])
        friction = 0.5  # Scalar - should be broadcast

        # Should work with scalar friction coefficient.
        friction_array = np.full(3, friction)
        result = FractureDeformationExporting.compute_slip_tendency(
            traction, friction_array
        )

        expected = -np.array([1.0, 2.0, 3.0]) / (-np.array([2.0, 4.0, 6.0]) * 0.5)
        np.testing.assert_allclose(result, expected, equal_nan=False)

    def test_custom_tolerance(self):
        """Test that custom tolerance parameter works correctly."""
        # Test with a value that is within default tolerance but outside custom one.
        traction = np.array([[1.0, 2.0, 3.0], [1e-6, 1e-10, -5.0]])
        friction = np.array([0.6, 0.5, 0.4])

        # With default tolerance (1e-8), first value should not be NaN.
        result_default = FractureDeformationExporting.compute_slip_tendency(
            traction, friction
        )
        assert not np.isnan(result_default[0])  # 1e-6 > 1e-8
        assert np.isnan(result_default[1])  # 1e-10 < 1e-8
        assert not np.isnan(result_default[2])

        # With stricter tolerance (1e-5), first value should be NaN
        result_strict = FractureDeformationExporting.compute_slip_tendency(
            traction, friction, atol=1e-5
        )
        assert np.isnan(result_strict[0])  # 1e-6 < 1e-5
        assert np.isnan(result_strict[1])
        assert not np.isnan(result_strict[2])

        # With looser tolerance (1e-12), second value should not be NaN.
        result_loose = FractureDeformationExporting.compute_slip_tendency(
            traction, friction, atol=1e-12
        )
        assert not np.isnan(result_loose[0])
        assert not np.isnan(result_loose[1])  # 1e-10 > 1e-12
        assert not np.isnan(result_loose[2])
