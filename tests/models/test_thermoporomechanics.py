"""Tests for thermoporomechanics.

The positive fracture gap value ensures positive aperture for all simulation. This is
needed to avoid degenerate mass and energy balance equations in the fracture.

"""

from __future__ import annotations

import copy

import numpy as np
import pytest

import porepy as pp
from porepy.applications.md_grids import model_geometries
from porepy.applications.test_utils import well_models
from porepy.applications.test_utils.models import (
    Thermoporomechanics,
    compare_scaled_model_quantities,
    compare_scaled_primary_variables,
)

from .test_poromechanics import NonzeroFractureGapPoromechanics
from .test_poromechanics import get_variables as get_variables_poromechanics


class TailoredThermoporomechanics(
    NonzeroFractureGapPoromechanics,
    pp.model_boundary_conditions.TimeDependentMechanicalBCsDirNorthSouth,
    pp.model_boundary_conditions.BoundaryConditionsEnergyDirNorthSouth,
    pp.model_boundary_conditions.BoundaryConditionsMassDirNorthSouth,
    Thermoporomechanics,
):
    """Model with tailored values for testing."""

    pass


class TailoredThermoporomechanicsTpsa(
    pp.poromechanics.TpsaPoromechanicsMixin, TailoredThermoporomechanics
):
    """Model with tailored values for testing, using tpsa to discretize the mechanics
    problem."""

    pass


def create_fractured_model(
    solid_vals: dict, fluid_vals: dict, params: dict, model_class: type
) -> TailoredThermoporomechanics:
    """Create a model for a 2d problem with a single fracture.

    Parameters:
        solid_vals: Dictionary with keys as those in :class:`pp.SolidConstants`
            and corresponding values.
        fluid_vals: Dictionary with keys as those in :class:`pp.FluidComponent`
            and corresponding values.
        params: Dictionary with keys as those in params of
            :class:`TailoredThermoporomechanics`.

    Returns:
        model: Model object for the problem.

    """
    # Instantiate constants and store in params.
    solid_vals["fracture_gap"] = 0.042
    solid_vals["residual_aperture"] = 1e-10
    solid_vals["biot_coefficient"] = 1.0
    solid_vals["thermal_expansion"] = 1e-1
    fluid_vals["compressibility"] = 1
    fluid_vals["thermal_expansion"] = 1e-1
    solid = pp.SolidConstants(**solid_vals)
    fluid = pp.FluidComponent(**fluid_vals)

    default = {
        "times_to_export": [],  # Suppress output for tests
        "material_constants": {"solid": solid, "fluid": fluid},
        "nl_max_iterations": 20,
        "nl_convergence_inc_atol": 1e-6,
    }
    default.update(params)
    if issubclass(model_class, TailoredThermoporomechanicsTpsa):
        # Tpsa is only consistent with Cartesian grids.
        default["cartesian"] = True

    model = model_class(default)
    return model


def get_variables(model: TailoredThermoporomechanics) -> tuple[np.ndarray, ...]:
    u_vals, p_vals, p_frac, jump, traction = get_variables_poromechanics(model)
    t_var = model.equation_system.get_variables(
        [model.temperature_variable], model.mdg.subdomains()
    )
    t_vals = model.equation_system.get_variable_values(
        variables=t_var, time_step_index=0
    )
    t_var = model.equation_system.get_variables(
        [model.temperature_variable], model.mdg.subdomains(dim=model.nd - 1)
    )
    t_frac = model.equation_system.get_variable_values(
        variables=t_var, time_step_index=0
    )
    return u_vals, p_vals, p_frac, jump, traction, t_vals, t_frac


@pytest.mark.parametrize(
    "solid_vals,uy_north",
    [
        ({}, 0.0),
        ({}, -0.1),
        ({"porosity": 0.5}, 0.1),
    ],
)
@pytest.mark.parametrize(
    "model_class", [TailoredThermoporomechanicsTpsa, TailoredThermoporomechanics]
)
def test_2d_single_fracture(solid_vals: dict, uy_north: float, model_class: type):
    """Test that the solution is qualitatively sound.

    Parameters:
        solid_vals: Dictionary with keys as those in :class:`pp.SolidConstants`
            and corresponding values.
        uy_north: Value of displacement on the north boundary.
        model: Model class to use.

    """

    # Create model and run simulation
    model = create_fractured_model(
        solid_vals, {}, {"u_north": [0.0, uy_north]}, model_class
    )
    pp.ModelRunner(model).run()

    # Check that the pressure is linear
    sd = model.mdg.subdomains(dim=model.nd)[0]
    u_vals, p_vals, _, jump, traction, t_vals, _ = get_variables(model)

    top = sd.cell_centers[1] > 0.5
    bottom = sd.cell_centers[1] < 0.5
    tol = 1e-10
    if np.isclose(uy_north, 0.0):
        assert np.allclose(u_vals[:, bottom], 0)
        # Zero x and nonzero y displacement in top
        assert np.allclose(u_vals[0, top], 0)
        assert np.allclose(u_vals[1, top], model.solid.fracture_gap)
        # Zero displacement relative to initial value implies zero pressure and
        # temperature
        assert np.allclose(p_vals, 0)
        assert np.allclose(t_vals, 0)
    elif uy_north < 0:
        # Boundary displacement is negative, so the y displacement should be
        # negative
        assert np.all(u_vals[1] < 0)

        # Check that x displacement is negative for left half and positive for right
        # half. Tolerance excludes cells at the centerline, where the displacement is
        # zero.
        left = sd.cell_centers[0] < model.domain.bounding_box["xmax"] / 2 - tol
        assert np.all(u_vals[0, left] < 0)
        right = sd.cell_centers[0] > model.domain.bounding_box["xmax"] / 2 + tol
        assert np.all(u_vals[0, right] > 0)
        # Compression implies pressure and temperature increase
        assert np.all(p_vals > 0 - tol)
        assert np.all(t_vals > 0 - tol)
    else:
        # Check that y displacement is positive in top half of domain
        assert np.all(u_vals[1, top] > 0)
        # Fracture cuts the domain in half, so the bottom half is only affected by
        # the pressure, which is negative, and thus the displacement should be
        # expansive, i.e. positive
        assert np.all(u_vals[1, bottom] > 0)
        # Expansion implies pressure reduction
        assert np.all(p_vals < 0 + tol)
        assert np.all(t_vals < 0 + tol)

    # Check that the displacement jump and traction are as expected.
    if uy_north > 0:
        # Normal component of displacement jump should be positive.
        assert np.all(jump[1] > -tol)
        # Traction should be zero
        assert np.allclose(traction, 0)
    else:
        # Displacement jump should be equal to initial displacement.
        assert np.allclose(jump[0], 0.0)
        assert np.allclose(jump[1], model.solid.fracture_gap)
        # Normal traction should be non-positive. Zero if uy_north equals
        # initial gap, negative otherwise.
        if uy_north < 0:
            assert np.all(traction[model.nd - 1 :: model.nd] <= tol)
        else:
            assert np.allclose(traction, 0)


def test_thermoporomechanics_model_no_modification():
    """Test that the raw contact thermoporomechanics model with no modifications can be
    run with no error messages.

    Failure of this test would signify rather fundamental problems in the model.

    """
    model = pp.Thermoporomechanics({"times_to_export": []})
    pp.ModelRunner(model).run()


@pytest.mark.parametrize(
    "model_class", [TailoredThermoporomechanicsTpsa, TailoredThermoporomechanics]
)
def test_pull_north_positive_opening(model_class: type):
    model = create_fractured_model({}, {}, {"u_north": [0.0, 0.001]}, model_class)
    pp.ModelRunner(model).run()
    u_vals, p_vals, p_frac, jump, traction, t_vals, t_frac = get_variables(model)

    # All components should be open in the normal direction
    assert np.all(jump[1] > 0)

    # By symmetry (reasonable to expect from this grid), the jump in tangential
    # deformation should be zero. EK note: I believe the lower accuracy is caused by the
    # grid not being face-orthogonal (see Tpsa paper for definition), which causes the
    # discretization to be inconsistent.
    tol = 1e-4 if model_class == TailoredThermoporomechanicsTpsa else 1e-5
    assert np.abs(np.sum(jump[0])) < tol

    # The contact force in normal direction should be zero

    # NB: This assumes the contact force is expressed in local coordinates
    assert np.all(np.abs(traction) < 1e-7)

    # Check that the dilation of the fracture yields a negative fracture pressure
    assert np.all(p_frac < -1e-7)
    assert np.all(t_frac < -1e-7)


def test_pull_south_positive_opening():
    model = create_fractured_model(
        {}, {}, {"u_south": [0.0, -0.001]}, TailoredThermoporomechanics
    )
    pp.ModelRunner(model).run()
    u_vals, p_vals, p_frac, jump, traction, t_vals, t_frac = get_variables(model)

    # All components should be open in the normal direction
    assert np.all(jump[1] > 0)

    # By symmetry (reasonable to expect from this grid), the jump in tangential
    # deformation should be zero.
    assert np.abs(np.sum(jump[0])) < 1e-5

    # The contact force in normal direction should be zero

    # NB: This assumes the contact force is expressed in local coordinates
    assert np.all(np.abs(traction) < 1e-7)

    # Check that the dilation yields a negative pressure and temperature
    assert np.all(p_vals < -1e-7)
    assert np.all(t_vals < -1e-7)


@pytest.mark.parametrize(
    "model_class", [TailoredThermoporomechanicsTpsa, TailoredThermoporomechanics]
)
def test_push_north_zero_opening(model_class: type):
    model = create_fractured_model({}, {}, {"u_north": [0.0, -0.001]}, model_class)
    pp.ModelRunner(model).run()
    _, _, p_frac, jump, traction, _, t_frac = get_variables(model)

    # All components should be closed in the normal direction
    assert np.allclose(jump[1], model.solid.fracture_gap)

    # Contact force in normal direction should be negative
    assert np.all(traction[1] < 0)

    # Compression of the domain yields a (slightly) positive fracture pressure
    assert np.all(p_frac > 1e-10)
    assert np.all(t_frac > 1e-10)


@pytest.mark.parametrize(
    "model_class", [TailoredThermoporomechanicsTpsa, TailoredThermoporomechanics]
)
def test_positive_p_frac_positive_opening(model_class):
    model = create_fractured_model(
        {}, {}, {"fracture_source_value": 0.004}, model_class
    )
    pp.ModelRunner(model).run()
    _, _, p_frac, jump, traction, _, t_frac = get_variables(model)

    # All components should be open in the normal direction.
    assert np.all(jump[1] > model.solid.fracture_gap)

    # By symmetry (reasonable to expect from this grid), the jump in tangential
    # deformation should be zero. See comment in test_pull_north_positive_opening()
    # regarding accuracy obtained with tpsa on this test.
    tol = 1e-4 if model_class == TailoredThermoporomechanicsTpsa else 1e-5
    assert np.abs(np.sum(jump[0])) < tol

    # The contact force in normal direction should be zero.

    # NB: This assumes the contact force is expressed in local coordinates.
    assert np.all(np.abs(traction) < 1e-7)

    # EK: The original reference values are for mesh with 4 fracture cells. Since the
    # fracture source is set constant per fracture cell, effectively acting as an
    # intensive quantity, the total source term and hence the fracture pressure scales
    # with the number of fracture cells. We do a (perhaps somewhat rough) correction
    # here by scaling with the ratio between number of fracture cells in the current
    # model and the original number of fracture cells (4). For the temperature we also
    # need to increase the tolerance to account for the non-linear relation between
    # the pressure and temperature.
    mean_pressure = 4.8e-4
    pressure_deviation = 2e-5
    mean_temperature = 8.3e-6
    temperature_deviation = 1e-6

    # Fracture pressure and temperature are both positive.
    assert np.allclose(p_frac, mean_pressure, atol=pressure_deviation)
    assert np.allclose(t_frac, mean_temperature, atol=temperature_deviation)


class HeatedWestBoundary(pp.PorePyModel):
    """Temperature increase on the west boundary, reference temperature elsewhere."""

    def bc_type_fourier_flux(self, sd: pp.Grid) -> pp.BoundaryCondition:
        return pp.BoundaryCondition(sd, self.domain_boundary_sides(sd).all_bf, "dir")

    def bc_values_temperature(self, bg: pp.BoundaryGrid) -> np.ndarray:
        values = np.full(bg.num_cells, self.reference_variable_values.temperature)
        values[self.domain_boundary_sides(bg).west] += 10.0
        return values


class HeatedMatrix(
    HeatedWestBoundary,
    pp.model_boundary_conditions.TimeDependentMechanicalBCsDirNorthSouth,
    model_geometries.SquareDomainOrthogonalFractures,
    pp.Thermoporomechanics,
):
    """Unfractured domain with a thermal load only."""


class HeatedMatrixTpsa(pp.poromechanics.TpsaPoromechanicsMixin, HeatedMatrix):
    """As HeatedMatrix, with tpsa discretization of the mechanics problem."""


def test_thermal_load_tpsa_and_mpsa():
    """A thermal load should give the same deformation with tpsa as with mpsa.

    Failure most likely means that the temperature is missing or has the wrong weight
    in the solid mass equation (displacement) or in the porosity change from
    displacement, both of which are specific to the tpsa formulation.

    """
    displacements, porosity_changes = [], []
    for model_class in [HeatedMatrix, HeatedMatrixTpsa]:
        solid = pp.SolidConstants(
            shear_modulus=2.0,
            lame_lambda=3.0,
            biot_coefficient=0.8,
            thermal_expansion=1e-2,
        )
        model = model_class(
            {
                "times_to_export": [],
                "material_constants": {"solid": solid},
                "fracture_indices": [],
                # Tpsa is only consistent with Cartesian grids.
                "grid_type": "cartesian",
                "meshing_arguments": {"cell_size": 0.1},
            }
        )
        pp.ModelRunner(model).run()

        displacements.append(
            model.equation_system.get_variable_values(
                variables=[model.displacement_variable], time_step_index=0
            )
        )
        subdomains = model.mdg.subdomains()
        porosity_change = model.equation_system.evaluate(
            model.porosity_change_from_displacement(subdomains)
        )
        # Skip the cells close to the boundary, where the temperature jump makes the
        # divergence converge slowly.
        x, y, _ = subdomains[0].cell_centers
        inner = (np.abs(x - 0.5) < 0.3) & (np.abs(y - 0.5) < 0.3)
        porosity_changes.append(porosity_change[inner])

    # The discretizations differ, thus the solutions only agree up to a grid error.
    for mpsa, tpsa in [displacements, porosity_changes]:
        assert np.linalg.norm(tpsa - mpsa) < 0.1 * np.linalg.norm(mpsa)


def test_robin_boundary_flux():
    """Tests model with Robin boundary conditions.

    Neumann and Robin boundary values are set by the same method
    (bc_values_"flux_name"). This test ensures that the correct values are assigned to
    the correct domain boundary sides (Robin values to Robin boundaries, Neumann values
    to Neumann boundaries). The test also covers checking if the Dirichlet values are
    assigned to the correct boundary sides. Thus, this test also checks that there is no
    overlap between the three boundary condition types.

    Model setup:
    * West boundary: Robin
    * East boundary: Neumann
    * North and south boundaries: Dirichlet

    Flux types that are tested: Mechanical stress, Fourier flux and Darcy flux.

    """

    class TailoredPoromechanicsRobin(
        pp.test_utils.models.RobinDirichletNeumannConditions,
        Thermoporomechanics,
    ):
        def set_domain(self) -> None:
            self._domain = pp.domains.unit_cube_domain(dimension=2)

    model_params = {
        "meshing_arguments": {"cell_size": 0.5},
        "grid_type": "cartesian",
        "pressure_north": 1e-3,
        "pressure_south": -1e-3,
        "darcy_flux_west": 1e-2,
        "darcy_flux_east": -1e-2,
        "fourier_flux_west": 2e-2,
        "fourier_flux_east": -2e-2,
        "mechanical_stress_west": 3e-2,
        "mechanical_stress_east": -3e-2,
        "times_to_export": [],
    }

    model = TailoredPoromechanicsRobin(model_params)
    pp.ModelRunner(model).run()

    sd = model.mdg.subdomains(dim=model.nd, return_data=True)[0][0]

    bc_operators = {
        "darcy_flux": model.combine_boundary_operators_darcy_flux,
        "fourier_flux": model.combine_boundary_operators_fourier_flux,
        "mechanical_stress": model.combine_boundary_operators_mechanical_stress,
    }

    # Create dictionary of evaluated boundary operators in bc_operators
    values = {
        key: model.equation_system.evaluate(operator([sd]))
        for key, operator in bc_operators.items()
    }

    # Reshape mechanical stress values
    values["mechanical_stress"] = values["mechanical_stress"].reshape(
        (model.nd, sd.num_faces), order="F"
    )

    # Get boundary sides and assert boundary condition values
    domain_sides = model.domain_boundary_sides(sd)

    assert np.allclose(
        values["darcy_flux"][domain_sides.west], model_params["darcy_flux_west"]
    )
    assert np.allclose(
        values["darcy_flux"][domain_sides.east], model_params["darcy_flux_east"]
    )

    assert np.allclose(
        values["fourier_flux"][domain_sides.west], model_params["fourier_flux_west"]
    )
    assert np.allclose(
        values["fourier_flux"][domain_sides.east], model_params["fourier_flux_east"]
    )

    assert np.allclose(
        values["mechanical_stress"][0][domain_sides.west],
        model_params["mechanical_stress_west"],
    )
    assert np.allclose(
        values["mechanical_stress"][0][domain_sides.east],
        model_params["mechanical_stress_east"],
    )

    # Final check to see that the Dirichlet values are also assigned as expected. The
    # different bc types should not overlap. If all these tests pass, that suggest there
    # is no such overlap.

    # First constructing the pressure operator and evaluating it, then finding the
    # indices of the north and south boundaries in the pressure_values array, before
    # finally asserting that the values are correct.
    bg = model.mdg.subdomain_to_boundary_grid(sd)
    pressure_values = model.equation_system.evaluate(model.pressure([bg]))

    ind_north = np.nonzero(
        np.isin(domain_sides.all_bf, np.where(domain_sides.north)[0])
    )[0]
    ind_south = np.nonzero(
        np.isin(domain_sides.all_bf, np.where(domain_sides.south)[0])
    )[0]

    assert np.allclose(pressure_values[ind_north], model_params["pressure_north"])
    assert np.allclose(pressure_values[ind_south], model_params["pressure_south"])


@pytest.mark.parametrize(
    "units",
    [
        {"m": 0.29, "kg": 0.31, "K": 4.1},
    ],
)
@pytest.mark.parametrize(
    "model_class", [TailoredThermoporomechanicsTpsa, TailoredThermoporomechanics]
)
def test_unit_conversion(units: dict, model_class: type):
    """Test that solution is independent of units.

    Parameters:
        units: Dictionary with keys as those in
            :class:`~pp.compositional.materials.Constants`.
        model_class: Model class to use.

    """

    solid_vals = pp.solid_values.extended_granite_values_for_testing
    fluid_vals = pp.fluid_values.extended_water_values_for_testing
    numerical_vals = pp.numerical_values.extended_numerical_values_for_testing
    ref_vals = pp.reference_values.extended_reference_values_for_testing
    solid = pp.SolidConstants(**solid_vals)
    fluid = pp.FluidComponent(**fluid_vals)
    numerical = pp.NumericalConstants(**numerical_vals)
    reference_values = pp.ReferenceVariableValues(**ref_vals)

    model_params = {
        "times_to_export": [],  # Suppress output for tests
        "fracture_indices": [0],
        "grid_type": "cartesian",
        "u_north": [0.0, -1e-5],
        "material_constants": {"solid": solid, "fluid": fluid, "numerical": numerical},
        "reference_variable_values": reference_values,
    }
    model_params_ref = copy.deepcopy(model_params)

    # Create model and run simulation
    reference_model = model_class(model_params_ref)
    pp.ModelRunner(reference_model, {"nl_convergence_res_atol": 1e-7}).run()

    model_params["units"] = pp.Units(**units)
    model = model_class(model_params)

    pp.ModelRunner(model, {"nl_convergence_res_atol": 1e-7}).run()
    variables = [
        model.pressure_variable,
        model.interface_darcy_flux_variable,
        model.displacement_variable,
        model.interface_displacement_variable,
        model.temperature_variable,
        model.interface_fourier_flux_variable,
        model.interface_enthalpy_flux_variable,
    ]
    variable_units = [
        "Pa",
        "Pa * m^2 * s^-1",
        "m",
        "m",
        "K",
        "m^-1 * s^-1 * J",
        "m^-1 * s^-1 * J",
    ]
    compare_scaled_primary_variables(reference_model, model, variables, variable_units)
    secondary_variables = ["darcy_flux", "fluid_flux", "stress", "porosity"]
    secondary_units = ["Pa * m^2 * s^-1", "kg * m^-1 * s^-1", "Pa * m", "-"]
    domain_dimensions = [None, None, 2, None]
    compare_scaled_model_quantities(
        reference_model, model, secondary_variables, secondary_units, domain_dimensions
    )


class ThermoporomechanicsWell(
    well_models.OneVerticalWell,
    model_geometries.CubeDomainOrthogonalFractures,
    well_models.BoundaryConditionsWellSetup,
    pp.Thermoporomechanics,
):
    def meshing_arguments(self) -> dict:
        # Length scale:
        ls = self.units.convert_units(1, "m")
        h = 1.0 * ls
        mesh_sizes = {
            "cell_size": h,
        }
        return mesh_sizes


def test_thermoporomechanics_well():
    """Test that the thermoporomechanics model runs without errors."""
    # These parameters hopefully yield a relatively easy problem
    model_params = {
        "fracture_indices": [2],
        "well_flux": -1e-2,
        "times_to_export": [],
    }
    model = ThermoporomechanicsWell(model_params)
    pp.ModelRunner(model).run()
