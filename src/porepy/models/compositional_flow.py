"""Model mixins for compositional flow (CF) and fractional flow (CFF).

Also serves as a basis for compositional flow with local equilibrium formulations
(CFLE).

The CF settings is general in terms of number of phases, number of components and
thermal conditions. It therefore does not contain a runnable model, but building blocks
for models concretized in terms of phases, components and thermal setting.

The following equations are available:

- :class:`ComponentMassBalanceEquations`: While the :class:`~porepy.models.
  fluid_mass_balance.FluidMassBalanceEquations` represent the balance of total mass
  (pressure equation), this equation represent the balance equation of individual
  components in the fluid mixture. Interface fluxes are handled using the overall
  Darcy interface flux implemented in the pressure equations and an adapted non-linear
  term. It introduces a single equation, all interface equations are introduced by
  :class:`~porepy.models.fluid_mass_balance.FluidMassBalanceEquations`. Interface fluxes
  for individual components are computed using the total interface flux and a
  corresponding weight. As of now, the component mass balance equations are purely
  advective.
- :class:`MassicPressureEquations`: A diffusive variant of the total mass
  balance, where the total mobility is an isotropic contribution to the permeability
  tensor. To be used in a fractional flow model. This model is computationally
  expensive, since it requires a re-discretization of the MPFA, but also numerically
  consistent.
- :class:`EnthalpyBasedEnergyBalanceEquations`: A specialized total energy balance
  using an independent (specific fluid) enthalpy variable in the accumulation term.
  Otherwise completely analogous to its base
  :class:`~porepy.models.energy_balance.TotalEnergyBalanceEquations`.

The primary equations include a total mass balance, component balance and the energy
balance equation. A collection for non-isothermal, non-diffusive flow is given in
:class:`PrimaryEquationsCF`.

The primary variables are assumed to be a single pressure (no capillarity), an enthalpy
or temperature variable, and overall fraction variables. They are collected in
:class:`VariablesCF`.

Considering solely the flow formulation without constitutive modelling, where phase
properties are given by :class:`~porepy.numerics.ad.surrogate_operator.SurrogateFactory`
, special IC and BC classes handling the consistent update are given by
:class:`InitialConditionsPhaseProperties` and :class:`BoundaryConditionsPhaseProperties`
respectively. They handle the automatized computation of respective values during the
simulation.

The following IC mixins are available:

- :class:`InitialConditionsFractions`: Provides an interface to set initial conditions
  for overall fractions and active tracer fractions, if any. Other fractions are for now
  not covered since they are considered secondary and their initialization can be done
  based on the primary fractions.
- :class:`InitialConditionsPhaseProperties`: An initialization routine for models where
  phase properties are represented by :class:`~porepy.numerics.ad.surrogate_operator.
  SurrogateFactory`. Their initialization is dependent on variable values, and is
  automatized to happen after the variables are initialized.
- :class:`InitialConditionsCF`: A collection of above initialization
  routines, and the IC mixins for mass & energy, including an independent enthalpy
  variable.

The following BC mixins are available:

- :class:`BoundaryConditionsMulticomponent`: The analogy to
  :class:`InitialConditionsFractions` but for BC.
- :class:'BoundaryConditionsPhaseProperties': The analogy to
  :class:`InitialConditionsPhaseProperties` but for BC. Their update can be automatized
  to happen after values for variables are set on the boundary.
- :class:`BoundaryConditionsFractionalFlow`: An alternative to
  :class:`BoundaryConditionsPhaseProperties` for the fractional flow setting, where
  various non-linear terms in fluxes can be given explicitly on the boundary,
  instead of providing variable values which in return compute phase properties
  appearing in those expressions.
- :class:`BoundaryConditionsCF`: A collection of BC update routines for
  primary variables and phase properties as surrogate factories, including those from
  mass & energy, enthalpy and fractions.
- :class:`BoundaryConditionsCFF`: The alternative to
  :class:`BoundaryConditionsCF` for the fractional flow setting with
  explicit values for non-linear weights in fluxes.

The following solution strategy mixins are available:

- :class:`SolutionStrategyPhaseProperties`: A mixed in strategy for evaluating and
  storing fluid phase properties based on the underlying EoS and using the surrogate
  operator framework. This is a proper mixin, meaning it is not inheriting from any
  solution strategy and must be used together with some solution strategy for equations.
- :class:`SolutionStrategyCF`: Combining the solution strategy for updating phase
  properties, with the strategy for fluid mass and energy balance.

The two template models, :class:`CompositionalFlowTemplate` and
:class:`CompositionalFractionalFlowTemplate` are starting points for non-isothermal,
multiphase, multicomponent flow & transport models. They do not contain the constitutive
modelling of fluid properties though and are hence not runable.
The steps required by users to close the models and obtain runable models are:

1. Define a fluid with all its phases and components.
2. Close the system with local equations for dangling, fractional variables. These can
   either be :class:`~porepy.models.abstract_equations.LocalElimination` using some
   map or third-party correlations, or a closure in form of a local equilibrium system.

"""

from __future__ import annotations

import logging
from functools import partial
from typing import Callable, Optional, Sequence, cast

import numpy as np
import scipy.sparse as sps

import porepy as pp
import porepy.compositional as compositional
from porepy.models.abstract_equations import EquationMixin

logger = logging.getLogger(__name__)


def _fischer_burmeister(
    var_0: np.ndarray | pp.ad.AdArrayBase,
    var_1: np.ndarray | pp.ad.AdArrayBase,
) -> np.ndarray | pp.ad.SparseJacAdArray:
    """Evaluate the Fischer-Burmeister function with a finite derivative at zero.

    At ``(0, 0)``, the function is not differentiable. For the semi-smooth Newton
    method, we select ``(-1, -1)`` from its generalized Jacobian.

    Both sparse and diagonal Ad arrays are accepted (see
    :class:`~porepy.numerics.ad.ad_array.AdArrayBase`); the result is always a
    :class:`~porepy.numerics.ad.ad_array.SparseJacAdArray`.
    """
    is_ad_0 = isinstance(var_0, pp.ad.AdArrayBase)
    is_ad_1 = isinstance(var_1, pp.ad.AdArrayBase)
    value_0 = var_0.val if is_ad_0 else var_0
    value_1 = var_1.val if is_ad_1 else var_1
    norm = np.sqrt(value_0**2 + value_1**2)
    value = norm - value_0 - value_1

    if not is_ad_0 and not is_ad_1:
        return value

    derivative_0 = -np.ones_like(norm, dtype=float)
    derivative_1 = -np.ones_like(norm, dtype=float)
    nonzero = norm > 0.0
    derivative_0[nonzero] += value_0[nonzero] / norm[nonzero]
    derivative_1[nonzero] += value_1[nonzero] / norm[nonzero]

    ad_var = var_0 if is_ad_0 else var_1
    assert isinstance(ad_var, pp.ad.AdArrayBase)
    jacobian = sps.csr_matrix(ad_var.sparse_jac.shape)
    if is_ad_0:
        jacobian += sps.diags(derivative_0) @ var_0.sparse_jac
    if is_ad_1:
        jacobian += sps.diags(derivative_1) @ var_1.sparse_jac

    return pp.ad.SparseJacAdArray(value, jacobian)


def update_phase_properties(
    sd: pp.Grid,
    phase: pp.Phase,
    props: compositional.PhaseProperties,
    depth: int,
    update_derivatives: bool = True,
    use_extended_derivatives: bool = False,
    update_fugacities: bool = False,
) -> None:
    """Helper method to update the phase properties and its derivatives.

    This method is intended for a grid-local update of properties and their derivatives,
    using the methods of the
    :class:`~porepy.numerics.ad.surrogate_operator.SurrogateFactory`.

    Parameters:
        sd: A subdomain grid in the md-domain.
        phase: Any phase.
        props: A phase property structure containing the new values to be set.
        depth: An integer used to shift existing iterate values backwards.
        update_derivatives: ``default=True``

            If True, updates also the derivative values.
        use_extended_derivatives: ``default=False``

            If True, and if ``update_derivatives==True``, uses the extended derivatives
            of the ``state``.

            To be used in the the CFLE setting with the unified equilibrium formulation,
            where partial fractions are obtained by normalization of extended fractions.
        update_fugacities: ``default=False``

            If True, fugacity coefficients are also updates. To be used in combination
            with local equilibrium conditions.

    """
    if isinstance(phase.density, pp.ad.SurrogateFactory):
        phase.density.progress_iterate_values_on_grid(props.rho, sd, depth=depth)
        if update_derivatives:
            phase.density.set_derivatives_on_grid(
                props.drho_ext if use_extended_derivatives else props.drho, sd
            )
    if isinstance(phase.specific_enthalpy, pp.ad.SurrogateFactory):
        phase.specific_enthalpy.progress_iterate_values_on_grid(
            props.h, sd, depth=depth
        )
        if update_derivatives:
            phase.specific_enthalpy.set_derivatives_on_grid(
                props.dh_ext if use_extended_derivatives else props.dh, sd
            )
    if isinstance(phase.viscosity, pp.ad.SurrogateFactory):
        phase.viscosity.progress_iterate_values_on_grid(props.mu, sd, depth=depth)
        if update_derivatives:
            phase.viscosity.set_derivatives_on_grid(
                props.dmu_ext if use_extended_derivatives else props.dmu, sd
            )
    if isinstance(phase.thermal_conductivity, pp.ad.SurrogateFactory):
        phase.thermal_conductivity.progress_iterate_values_on_grid(
            props.kappa, sd, depth=depth
        )
        if update_derivatives:
            phase.thermal_conductivity.set_derivatives_on_grid(
                props.dkappa_ext if use_extended_derivatives else props.dkappa, sd
            )

    if update_fugacities:
        dphis = props.dphis_ext if use_extended_derivatives else props.dphis
        for k, comp in enumerate(phase.components):
            phi = phase.fugacity_coefficient_of[comp]
            if isinstance(phi, pp.ad.SurrogateFactory):
                phi.progress_iterate_values_on_grid(props.phis[k], sd, depth=depth)
                if update_derivatives:
                    phi.set_derivatives_on_grid(dphis[k], sd)


def is_fractional_flow(model: pp.PorePyModel) -> bool:
    """Checking the model parameters for the ``'fractional_flow'`` flag.

    This check is separated from the models and their mixins for compatibility reasons
    since it is mainly used in the CF framework.

    Parameters:
        model: A PorePy model.

    Returns:
        True if ``model.params['fractional_flow'] == True`. Defaults to False.

    """
    return bool(model.params.get("fractional_flow", False))


def log_cf_model_configuration(model: pp.PorePyModel) -> None:
    """Performs a log of some model parameters and properties relevant for the CF
    framework."""

    p_elim = model._is_reference_phase_eliminated()
    c_elim = model._is_reference_component_eliminated()
    is_ff = is_fractional_flow(model)
    et = compositional.get_local_equilibrium_condition(model)
    var_names = set([v.name for v in model.equation_system.variables])
    dofs = model.equation_system.num_dofs()
    dofs_loc = dofs / len(var_names)
    var_msg = "\n\t\t".join(var_names)

    logger.info(
        f"Configuration of model {model}:\n"
        + f"\tEquilibrium condition: {et}\n"
        + f"\tFractional flow: {is_ff}"
        + f"\tNumber of phases: {model.fluid.num_phases}\n"
        + f"\tNumber of components: {model.fluid.num_components}\n"
        + f"\tReference phase eliminated: {p_elim}\n"
        + f"\tReference component eliminated: {c_elim}\n"
        + f"\tDOFs (locally): {dofs} ({dofs_loc})\n"
        + f"\tVariables: \n\t\t{var_msg}\n"
    )


def get_primary_equations_cf(model: pp.PorePyModel) -> list[str]:
    """Returns a list of primary equations assumed to be the default in the CF
    setting.

    The list includes:

    1. The total mass balance equation.
    2. The total energy balance equation.
    3. Component mass balance equations for each independent component.

    Parameters:
        model: A PorePy model instance.

    Returns:
        A list of equation names.

    """
    equ_names: list[str] = []
    if isinstance(model, pp.fluid_mass_balance.FluidMassBalanceEquations):
        equ_names += [
            pp.fluid_mass_balance.FluidMassBalanceEquations.primary_equation_name()
        ]
    if isinstance(model, pp.energy_balance.TotalEnergyBalanceEquations):
        equ_names += [
            pp.energy_balance.TotalEnergyBalanceEquations.primary_equation_name()
        ]
    if isinstance(model, ComponentMassBalanceEquations):
        equ_names += model.component_mass_balance_equation_names()

    return equ_names


def get_primary_variables_cf(model: pp.PorePyModel) -> list[str]:
    """Returns a list of primary variables assumed to be the default in the CF setting.

    The list includes:

    1. The pressure variable.
    2. The (specific fluid) enthalpy variable, in enthalpy-based formulations, else the
       temperature.
    3. The overall fraction variables for each independent component.
    4. The tracer fraction variables for tracers in compounds (if any).

    Parameters:
        model: A PorePy model instance.

    Returns:
        A list of variable names.

    """
    var_names: list[str] = []
    if isinstance(model, pp.fluid_mass_balance.SolutionStrategySinglePhaseFlow):
        var_names += [model.pressure_variable]

    if isinstance(model, SolutionStrategyExtendedFluidMassAndEnergy):
        var_names += [model.enthalpy_variable]
    elif isinstance(model, pp.energy_balance.SolutionStrategyEnergyBalance):
        var_names += [model.temperature_variable]

    if isinstance(model, pp.compositional.CompositionalVariables):
        var_names += model.overall_fraction_variables
        var_names += model.tracer_fraction_variables

    return var_names


# region general PDEs.


class MassicPressureEquations(pp.fluid_mass_balance.FluidMassBalanceEquations):
    """A version of the pressure equation (total mass balance) which does not rely on
    upwinding of non-linear weights in the fluid flux on both subdomains and interfaces.

    This balance equation assumes that the transported mass and mobility terms are part
    of the diffusive, second-order tensor in the non-linear (MPFA) discretization of the
    Darcy flux. Correspondingly, the fluxes are not volumetric anymore, but massic.

    It **requires** a re-discretization of the flux (MPFA) for a correct computation
    of the flux at every iteration due to a non-linear tensor.

    """

    interface_darcy_flux: Callable[
        [list[pp.MortarGrid]], pp.ad.MixedDimensionalVariable
    ]
    """See :class:`~porepy.models.fluid_mass_balance.VariablesSinglePhaseFlow`."""
    well_flux: Callable[[list[pp.MortarGrid]], pp.ad.MixedDimensionalVariable]
    """See :class:`~porepy.models.fluid_mass_balance.VariablesSinglePhaseFlow`."""

    def fluid_flux(self, domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
        """The fluid flux is given solely by the :attr:`darcy_flux`, assuming the total
        mobility is part of the (non-linear) diffuse tensor.

        Parameters:
            domains: List of subdomains or boundary grids.

        Returns:
            Whatever :attr:`darcy_flux` returns.

        """
        return self.darcy_flux(domains)

    def interface_fluid_flux(self, interfaces: list[pp.MortarGrid]) -> pp.ad.Operator:
        """The interface fluid flux is given solely by the :attr:`interface_darcy_flux`,
        assuming it is a massic flux.

        Parameters:
            interfaces: List of mortar grids.

        Returns:
            Whatever :attr:`interface_darcy_flux` returns.

        """
        return self.interface_darcy_flux(interfaces)

    def well_fluid_flux(self, interfaces: list[pp.MortarGrid]) -> pp.ad.Operator:
        """The well fluid flux is given solely by the :attr:`well_flux`,
        assuming it is a massic flux.

        Parameters:
            interfaces: List of mortar grids.

        Returns:
            Whatever :attr:`well_flux` returns.

        """
        return self.well_flux(interfaces)


class EnthalpyBasedEnergyBalanceEquations(
    pp.energy_balance.TotalEnergyBalanceEquations
):
    """Mixed-dimensional balance of total energy in a fluid mixture, formulated with an
    independent (specific fluid) enthalpy variable in the accumulation term *and* a
    temperature variable in the Fourier flux.

    Balance equation for all subdomains and advective and diffusive fluxes (Fourier
    flux) internally and on all interfaces of codimension one and advection on
    interfaces of codimension two (well-fracture intersections).

    The :meth:`advection_weight_energy_balance` is implemented such that this class is
    compatible with the fractional flow formulation. I.e., in the case where the total
    mass mobility is part of the permability tensor, the weight is equal to the
    transported enthalpy divided by total mass mobility. In the standard formulation it
    is only the transported enthalpy.

    Notes:
        1. Since enthalpy is an independent variable, models using this balance need
           a local equation relating temperature to the fluid enthalpy.
        2. This class relies on an interface enthalpy flux variable, which is put into
           relation with the interface darcy flux. It can be eliminated by using the
           interface darcy flux, weighed with the transported enthalpy. Room for
           optimization.

    """

    enthalpy: Callable[[pp.SubdomainsOrBoundaries], pp.ad.Operator]
    """See :class:`EnthalpyVariable`."""

    total_mass_mobility: Callable[[pp.SubdomainsOrBoundaries], pp.ad.Operator]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""
    fractional_phase_mass_mobility: Callable[
        [pp.Phase, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""
    total_element_mass_mobility: Callable[
        [pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobilityReactiveTransport`."""

    enthalpy_buoyancy: Callable[[pp.SubdomainsOrBoundaries], pp.ad.Operator]
    """See :class:`~porepy.models.fluid_property_library.FluidBuoyancy`."""

    enthalpy_buoyancy_jump: Callable[[pp.SubdomainsOrBoundaries], pp.ad.Operator]
    """See :class:`~porepy.models.fluid_property_library.FluidBuoyancy`."""

    bc_data_fractional_flow_energy_key: str
    """See :class:`BoundaryConditionsMulticomponent`."""

    def fluid_internal_energy(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        r"""Returns the internal energy of the fluid using the independent
        :meth:`~porepy.models.energy_balance.EnthalpyVariable.enthalpy` variable and the
        :attr:`~porepy.compositional.base.Fluid.density` of the fluid mixture

        .. math::

                \Phi\left(\rho h - p\right),

        in AD operator form on the ``subdomains``.

        """
        energy = self.porosity(subdomains) * (
            self.fluid.density(subdomains) * self.enthalpy(subdomains)
            - self.pressure(subdomains)
        )
        energy.set_name("fluid_internal_energy")
        return energy

    def fractional_flow_energy_balance_scale(
        self, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Scale the fractional-flow enthalpy weight to the transported quantity.

        The standard fractional-flow energy weight is normalized by the total mass
        mobility. Reactive-transport pressure equations instead absorb the total element
        mobility into the Darcy tensor. In that setting, enthalpy and its boundary data
        are still given per unit mass and must be converted by

        .. math::

            \frac{M_\mathrm{mass}}{M_\mathrm{elem}},

        before being multiplied by the Darcy flux.

        Parameters:
            domains: Subdomains or boundary grids on which to evaluate the scale.

        Returns:
            Unity for regular compositional flow models and the mass-to-element mobility
            ratio for reactive-transport models.

        """
        if isinstance(
            self, pp.fluid_mass_balance.FluidMassBalanceEquationsReactiveTransport
        ):
            scale = self.total_mass_mobility(
                domains
            ) / self.total_element_mass_mobility(domains)
        else:
            scale = pp.ad.Scalar(1.0)
        scale.set_name("fractional_flow_energy_balance_scale")
        return scale

    def advection_weight_energy_balance(
        self, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """The non-linear weight in the (advective) enthalpy flux.

        In the fractional flow setting, this returns a time-dependent dense array on the
        boundary. On the internal domain it returns :math:`\\sum_j h_j f_j`, with
        :math:`j` denoting a phase and :math:`f_j` the fractional phase mobility. In
        reactive-transport models this quantity is additionally rescaled by the ratio of
        total mass mobility to total element mobility, to stay consistent with the Darcy
        tensor used in the pressure equation.

        In the regular setting it performs a super-call to the parent class
        implementation.

        """

        op: pp.ad.Operator | pp.ad.TimeDependentDenseArray

        if len(domains) == 0:
            op = pp.wrap_as_dense_ad_array(
                0, size=0, grids=[], name="advected_enthalpy"
            )
        elif is_fractional_flow(self) and all(
            [isinstance(g, pp.BoundaryGrid) for g in domains]
        ):
            op = self.create_boundary_operator(
                self.bc_data_fractional_flow_energy_key,
                cast(Sequence[pp.BoundaryGrid], domains),
            )
        elif is_fractional_flow(self):
            # Implementation NOTE: The operator tree size can be reduced, by pulling the
            # division by total mobility out of the sum. Consider at some point.
            op = pp.ad.sum_operator_list(
                [
                    phase.specific_enthalpy(domains)
                    * self.fractional_phase_mass_mobility(phase, domains)
                    for phase in self.fluid.phases
                ],
            )
            op = op * self.fractional_flow_energy_balance_scale(domains)
            op.set_name("advected_enthalpy")
        else:
            # If the fractional-flow framework is not used, the weight corresponds to
            # the advected enthalpy and a super call is performed (where the respective
            # term is implemented).
            op = super().advection_weight_energy_balance(domains)

        return op

    def enthalpy_flux(self, subdomains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
        """Enthalpy flux, extended to the fractional flow setting and to buoyancy
        effects.

        If buoyancy effects are enabled (parameter ``'enable_buoyancy_effects'``), the
        :attr:`enthalpy_buoyancy` is added to the flux on subdomains.

        Parameters:
            subdomains: List of subdomains or boundary grids.

        Returns:
            Operator representing the enthalpy flux.

        """
        if len(subdomains) == 0:
            return pp.wrap_as_dense_ad_array(0, size=0, grids=[], name="enthalpy_flux")

        on_boundary = all(isinstance(d, pp.BoundaryGrid) for d in subdomains)
        if on_boundary and is_fractional_flow(self):
            flux = self.advection_weight_energy_balance(subdomains) * self.darcy_flux(
                subdomains
            )
        else:
            flux = super().enthalpy_flux(subdomains)
        buoyancy_condition: bool = (
            self.params.get("enable_buoyancy_effects", False) and not on_boundary
        )
        if buoyancy_condition:
            flux += self.enthalpy_buoyancy(subdomains)
        return flux

    def energy_source(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        """Energy source term, extended to buoyancy effects.

        If buoyancy effects are enabled (parameter ``'enable_buoyancy_effects'``), the
        :attr:`enthalpy_buoyancy_jump` is added to the source term of the parent class.

        Parameters:
            subdomains: List of subdomains.

        Returns:
            Operator representing the energy source term.

        """
        source = super().energy_source(subdomains)
        buoyancy_condition: bool = self.params.get("enable_buoyancy_effects", False)
        if buoyancy_condition:
            source += self.enthalpy_buoyancy_jump(subdomains)
        return source


class ComponentMassBalanceEquations(pp.BalanceEquation):
    """Mixed-dimensional balance of mass in a fluid mixture for present components.

    Since feed fractions per independent component are unknowns, the model requires
    additional transport equations to close the system.

    This equation is defined on all subdomains. Due to a single pressure and interface
    flux variable, there is no need for additional equations as is the case in the
    pressure equation. The interface flux for individual components is computed using
    the total interface flux provided by the pressure equation, a respective weight and
    upwind-coupling discretization.

    Important:
        The component mass balance equations expect the total mass balance (pressure
        equation) to be part of the system. That equation defines interface fluxes
        between subdomains, which are used by the present class to advected components.

        Also, this class relies on the Upwind discretization implemented there,
        especially on the definition of the boundary faces as either Neumann-type or
        Dirichlet-type. This is for memory and sanity reasons. The alternative would be
        to give every component mass balance the opportunity to define the advective
        flux on the boundary (not supported).

        In any case, the total fluid flux on the boundary is the sum of each component
        flux on the boundary (advection). For this reason, this class overrides the
        representation of the total mass flux on the boundary given by
        :class:`~porepy.models.fluid_mass_balance.FluidMassBalanceEquations.
        boundary_fluid_flux`.

    """

    porosity: Callable[[list[pp.Grid]], pp.ad.Operator]
    """See :class:`ConstitutiveLawsSolidSkeletonCF`."""

    advective_flux: Callable[
        [
            list[pp.Grid],
            pp.ad.Operator,
            pp.ad.UpwindAd,
            pp.ad.Operator,
            Optional[Callable[[list[pp.MortarGrid]], pp.ad.Operator]],
        ],
        pp.ad.Operator,
    ]
    """See :class:`~porepy.models.constitutive_laws.AdvectiveFlux`."""
    interface_advective_flux: Callable[
        [list[pp.MortarGrid], pp.ad.Operator, pp.ad.UpwindCouplingAd], pp.ad.Operator
    ]
    """See :class:`~porepy.models.constitutive_laws.AdvectiveFlux`."""
    well_advective_flux: Callable[
        [list[pp.MortarGrid], pp.ad.Operator, pp.ad.UpwindCouplingAd], pp.ad.Operator
    ]
    """See :class:`~porepy.models.constitutive_laws.AdvectiveFlux`."""

    fractional_component_mass_mobility: Callable[
        [pp.Component, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""

    component_mass_mobility: Callable[
        [pp.Component, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""
    mobility_discretization: Callable[[list[pp.Grid]], pp.ad.UpwindAd]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""
    interface_mobility_discretization: Callable[
        [list[pp.MortarGrid]], pp.ad.UpwindCouplingAd
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""

    bc_type_fluid_flux: Callable[[pp.Grid], pp.BoundaryCondition]
    """See :class:`~porepy.models.fluid_mass_balance.BoundaryConditionsSinglePhaseFlow`.
    """

    component_buoyancy: Callable[
        [pp.Component, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidBuoyancy`."""

    component_buoyancy_jump: Callable[
        [pp.Component, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidBuoyancy`."""

    bc_data_fractional_flow_component_key: Callable[[pp.Component], str]
    """See :class:`BoundaryConditionsFractionalFlow`."""
    bc_data_component_flux_key: Callable[[pp.Component], str]
    """See :class:`BoundaryConditionsMulticomponent`."""

    has_independent_fraction: Callable[[pp.Component | pp.Phase], bool]
    """Provided by mixin for compositional variables."""

    total_molar_concentration: Callable[[list[pp.Grid]], pp.ad.Operator]


    subdomains_to_well_interfaces: Callable[[list[pp.Grid]], list[pp.MortarGrid]]

    def _mass_balance_equation_name(self, component: pp.Component) -> str:
        """Method returning a name to be given to the mass balance equation of a
        component."""
        return f"component_mass_balance_equation_{component.name}"

    def component_mass_balance_equation_names(self) -> list[str]:
        """Returns the names of mass balance equations set by this class,
        which are primary PDEs on all subdomains for each independent fluid component.
        """
        return [
            self._mass_balance_equation_name(component)
            for component in self.fluid.components
            if self.has_independent_fraction(component)
        ]

    def set_equations(self) -> None:
        """Set the equations for the mass balance problem.

        A mass balance equation is set for all independent components on all subdomains.

        """
        super().set_equations()

        subdomains = self.mdg.subdomains()

        for component in self.fluid.components:
            if self.has_independent_fraction(component):
                sd_eq = self.component_mass_balance_equation(component, subdomains)
                self.equation_system.set_equation(sd_eq)

    def component_mass_balance_equation(
        self, component: pp.Component, subdomains: list[pp.Grid]
    ) -> pp.ad.Operator:
        """Mass balance equation for subdomains for a given component.

        Parameters:
            component: A component in the :attr:`fluid`.
            subdomains: List of subdomains.

        Returns:
            Operator representing the mass balance equation.

        """
        # Assemble the terms of the mass balance equation.
        accumulation = self.volume_integral(
            self.component_mass(component, subdomains), subdomains, dim=1
        )
        flux = self.component_flux(component, subdomains)
        if self.params.get("enable_buoyancy_effects", False):
            flux += self.component_buoyancy(component, subdomains)
        source = self.component_source(component, subdomains)

        # Feed the terms to the general balance equation method.
        eq = self.balance_equation(subdomains, accumulation, flux, source, dim=1)
        eq.set_name(self._mass_balance_equation_name(component))
        return eq

    def component_mass(
        self, component: pp.Component, subdomains: list[pp.Grid]
    ) -> pp.ad.Operator:
        r"""Returns the accumulation term in a ``component``'s mass balance equation
        using the :attr:`~porepy.compositional.base.Fluid.density` of the fluid mixture
        and the component's :attr:`~porepy.compositional.base.Component.fraction`

        .. math::

            \Phi \rho \z_{\eta},

            new form: n=n_T*z_\eta, n_T = total molar concentration
            the purpose is to introduce mineral calculations

        in AD operator form on the given ``subdomains``.

        Parameters:
            component: A component in the :attr:`fluid`.
            subdomains: A list of subdomains on which above operator is called.

        Returns:
            Above expression in AD operator form.

        """
        if component in self.fluid.solid_components:
            mass_density = (
                component.mineral_saturation(subdomains)
                * self.total_porosity(subdomains)
                / pp.ad.Scalar(component.molar_volume)
            )
        else:
            mass_density = self.total_molar_concentration(
                subdomains
            ) * component.fraction(subdomains)
        mass_density.set_name(f"component_mass_{component.name}")
        return mass_density

    def advection_weight_component_mass_balance(
        self, component: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """The non-linear weight in the advective component flux.

        In the standard formulation, this term represents the mass of the component,
        advected by the Darcy flux. The advected quantity then has the physical
        dimensions [kg * m^(-3) * Pa^(-1) * s^(-1)].

        In the fractional flow formulation, it uses the ``component``'s
        :meth:`~porepy.models.fluid_property_library.FluidMobility.
        fractional_component_mass_mobility`, assuming the flux contains the total
        mobility in the diffusive tensor. Creates a boundary operator, in case explicit
        values for fractional flow BC are used.
        The advected quantity is dimensionless in this case.

        Parameters:
            component: A component in the :attr:`fluid`.
            domains: A list of subdomains or boundaries on which the operator is called.

        Returns:
            The non-linear weight in AD operator form.

        """

        op: pp.ad.Operator | pp.ad.TimeDependentDenseArray

        if len(domains) == 0:
            op = pp.wrap_as_dense_ad_array(
                0, size=0, grids=[], name="advected_component_mass"
            )
        elif is_fractional_flow(self) and all(
            [isinstance(g, pp.BoundaryGrid) for g in domains]
        ):
            op = self.create_boundary_operator(
                self.bc_data_fractional_flow_component_key(component),
                cast(Sequence[pp.BoundaryGrid], domains),
            )
        elif is_fractional_flow(self):
            op = self.fractional_component_mass_mobility(component, domains)
        else:
            op = self.component_mass_mobility(component, domains)

        return op

    def component_flux(
        self, component: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """The advective flux for the component mass balance equation.

        Can be called on the boundary to obtain a representation of user-given Neumann
        data.

        See Also:
            :meth:`advection_weight_component_mass_balance`

        Parameters:
            component: A component in the :attr:`fluid`.
            domains: A list of subdomains or boundaries on which the operator is called.

        Returns:
            If called with boundary grids, the Neumann data for the mass flux are
            returned wrapped in a dense array.

            If called with subdomains, the complete flux (including BC operators) is
            returned as an AD operator.

        """
        if len(domains) == 0:
            return pp.wrap_as_dense_ad_array(
                0, size=0, grids=[], name=f"component_flux_{component.name}"
            )

        if all(isinstance(d, pp.BoundaryGrid) for d in domains):
            if is_fractional_flow(self):
                return self.advection_weight_component_mass_balance(
                    component, domains
                ) * self.darcy_flux(domains)
            else:
                return self.create_boundary_operator(
                    self.bc_data_component_flux_key(component),
                    cast(Sequence[pp.BoundaryGrid], domains),
                )

        # Verify that the domains are subdomains.
        if not all(isinstance(d, pp.Grid) for d in domains):
            raise ValueError("Domains must consist entirely of subdomains.")
        domains = cast(list[pp.Grid], domains)

        flux = self.advective_flux(
            domains,
            self.advection_weight_component_mass_balance(component, domains),
            self.mobility_discretization(domains),
            self.boundary_component_flux(component, domains),
            cast(
                Callable[[list[pp.MortarGrid]], pp.ad.Operator],
                partial(self.interface_component_flux, component),
            ),
        )
        flux.set_name(f"component_flux_{component.name}")
        return flux

    def boundary_component_flux(
        self, component: pp.Component, domains: Sequence[pp.Grid]
    ) -> pp.ad.Operator:
        """
        Parameters:
            component: A component in the :attr:`fluid`.

        Returns:
            An operator representing the combined BC data for the advective flux on the
            boundary
            (see :class:`~porepy.models.boundary_condition.BoundaryConditionMixin`).

        """
        return self._combine_boundary_operators(  # type: ignore[call-arg]
            subdomains=domains,
            dirichlet_operator=cast(
                Callable[[Sequence[pp.BoundaryGrid]], pp.ad.Operator],
                partial(self.advection_weight_component_mass_balance, component),
            ),
            neumann_operator=cast(
                Callable[[Sequence[pp.BoundaryGrid]], pp.ad.Operator],
                partial(self.component_flux, component),
            ),
            robin_operator=None,
            bc_type=self.bc_type_fluid_flux,
            name=f"bc_values_component_flux_{component.name}",
        )

    def boundary_fluid_flux(self, subdomains: Sequence[pp.Grid]) -> pp.ad.Operator:
        """Overrides the total fluid flux on the boundary in the pressure equation for
        consistency.

        In the multi-component case, an in/out-flux of mass can be provided for
        individual components. In this case though, the total flux accross the boundary
        is not a quantity which can be given independently. The total flux is given
        consistently by summing over individual component mass fluxes crossing the
        boundary. The respective term on the boundary in the total mass balance equation
        is hence not an explicit term, but implicitly computed. For this reason,
        :class:`~porepy.models.fluid_mass_balance.FluidMassBalanceEquations.
        boundary_fluid_flux` needs to be overridden.

        Important:
            When combining equation classes into a collective mixin, this class must be
            above the total mass balance for the override to hold.

        Parameters:
            subdomains: A list of subdomains.

        Returns:
            The total fluid flux accross the boundaries corresponding to ``subdomains``,
            given as a sum of fluxes accross boundaries of individual components.

        """
        return pp.ad.sum_operator_list(
            [
                self.boundary_component_flux(component, subdomains)
                for component in self.fluid.components
            ],
            "bc_values_total_fluid_flux",
        )

    def interface_component_flux(
        self, component: pp.Component, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.Operator:
        """Interface component flux using a the interface darcy flux and
        :meth:`advection_weight_component_mass_balance`.

        See Also:
            :attr:`interface_advective_flux`

        Parameters:
            component: A component in the :attr:`fluid`.
            interfaces: A list of mortar grids in the :attr:`mdg` grid.

        Returns:
            The interface flux of mass corresponding to the given component.

        """
        subdomains = self.interfaces_to_subdomains(interfaces)
        discr = self.interface_mobility_discretization(interfaces)
        weight = self.advection_weight_component_mass_balance(component, subdomains)
        flux: pp.ad.Operator = self.interface_advective_flux(interfaces, weight, discr)
        flux.set_name(f"interface_component_flux_{component.name}")
        return flux

    def well_component_flux(
        self, component: pp.Component, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.Operator:
        """Well component flux using a the well flux and
        :meth:`advection_weight_component_mass_balance`.

        See Also:
            :attr:`well_advective_flux`

        Parameters:
            component: A component in the :attr:`fluid`.
            interfaces: A list of mortar grids in the :attr:`mdg` grid.

        Returns:
            The well flux of mass corresponding to the given component.

        """
        subdomains = self.interfaces_to_subdomains(interfaces)
        discr = self.interface_mobility_discretization(interfaces)
        weight = self.advection_weight_component_mass_balance(component, subdomains)
        flux: pp.ad.Operator = self.well_advective_flux(interfaces, weight, discr)
        flux.set_name(f"well_component_flux_{component.name}")
        return flux

    def component_source(
        self, component: pp.Component, subdomains: list[pp.Grid]
    ) -> pp.ad.Operator:
        """Source term in a component's mass balance equation.

        Analogous to
        :meth:`~porepy.models.fluid_mass_balance.FluidMassBalanceEquations.fluid_source`
        , but using :meth:`interface_component_flux` and :meth:`well_component_flux` to
        obtain the correct component flux accross
        interfaces.

        Parameters:
            component: A component in the :attr:`fluid`.
            subdomains: A list of subdomains in the :attr:`mdg`.

        Returns:
            The base method returns the sources corresponding to the fluxes in the
            mixed-dimensional setting.

        """
        # Interdimensional fluxes manifest as source terms in lower-dimensional
        # subdomains.
        interfaces = self.subdomains_to_interfaces(subdomains, [1])
        #well_interfaces = self.subdomains_to_interfaces(subdomains, [2])
        well_interfaces = self.subdomains_to_well_interfaces(subdomains)
        well_subdomains = self.interfaces_to_subdomains(well_interfaces)
        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces)
        well_projection = pp.ad.MortarProjections(
            self.mdg, well_subdomains, well_interfaces
        )
        subdomain_projection = pp.ad.SubdomainProjections(self.mdg.subdomains())
        source = projection.mortar_to_secondary_int() @ self.interface_component_flux(
            component, interfaces
        )
        if self.params.get("enable_buoyancy_effects", False):
            source += self.component_buoyancy_jump(component, subdomains)

        source.set_name(f"interface_component_flux_source_{component.name}")
        well_fluxes = (
            well_projection.mortar_to_secondary_int()
            @ self.well_component_flux(component, well_interfaces)
            - well_projection.mortar_to_primary_int()
            @ self.well_component_flux(component, well_interfaces)
        )
        well_fluxes.set_name(f"well_component_flux_source_{component.name}")
        source += subdomain_projection.cell_restriction(subdomains) @ (
            subdomain_projection.cell_prolongation(well_subdomains) @ well_fluxes
        )

        if hasattr(self, "reactions") and self.reactions:
            # Add reactive source term, if reactions are defined.
            reactive_source = component.reactive_source(subdomains)

            reactive_source_volume = self.volume_integral(
                reactive_source, subdomains, dim=1
            )

            source += reactive_source_volume

        return source


class EquationsChemical(EquationMixin):
    has_independent_partial_fraction: Callable[[pp.Component, pp.Phase], bool]

    def set_equations(self):
        super().set_equations()
        subdomains = self.mdg.subdomains()

        if self.fluid.num_fluid_phases > 1:
            raise NotImplementedError(
                "This example only covers single-phase flow settings."
            )
        for phase in self.fluid.phases:
            # Distribute masses equally accross phases.
            # For the gas phase, which has two components, we say that half of the mass
            # of the independent component in the reference phase, undergoes phase
            # change and appears in the gas phase.
            if len(phase.components) > 1:
                for component in phase:
                    if self.has_independent_partial_fraction(component, phase):
                        equ = component.fraction(
                            subdomains
                        ) - phase.partial_fraction_of[component](
                            subdomains
                        ) * self.fluid_molar_fraction(subdomains)
                        equ.set_name(
                            f"partial_fraction_equation_{component.name}_{phase.name}"
                        )
                        self.equation_system.set_equation(equ)

        # set the relation between temperature and enthalpy
        #applicable for the case where both temperature and enthalpy are variables
        if hasattr(self, "temperature") and hasattr(self, "enthalpy"):
            equ = self.mixture_enthalpy_constraint(subdomains)
            self.equation_system.set_equation(equ)

        if hasattr(self,"reactions") and self.reactions:
            for reaction in self.reactions:
                if reaction.has_independent_variable:
                    #extract the mineral saturation variable from the reaction
                    corresponding_mineral = reaction.corresponding_mineral
                    #equ=reaction.actual_reaction_rate(subdomains)-reaction.reaction_rate(subdomains)
                    # Fischer-Burmeister equation, ref: Kräutle, S. (2011).
                    reaction_rate_array = np.asarray(
                        self.equation_system.evaluate(
                            reaction.reaction_rate(subdomains)
                        ),
                        dtype=float,
                    )
                    reaction_rate_scale = float(
                        np.max(np.abs(reaction_rate_array))
                    )
                    if reaction_rate_scale == 0.0:
                        reaction_rate_scale = 1.0
                    part1 = (
                        reaction.reaction_rate(subdomains)
                        - reaction.actual_reaction_rate(subdomains)
                    ) / pp.ad.Scalar(
                        reaction_rate_scale,
                        f"{reaction.name}_rate_scale",
                    )
                    initial_mineral_saturation = (
                        self.ic_values_mineral_saturation_wrap(
                            corresponding_mineral, subdomains
                        )
                    )
                    mineral_saturation_scale = float(
                        np.max(initial_mineral_saturation)
                    )
                    if mineral_saturation_scale == 0.0:
                        mineral_saturation_scale = 1.0
                    part2 = corresponding_mineral.mineral_saturation(
                        subdomains
                    ) / pp.ad.Scalar(
                        mineral_saturation_scale,
                        f"initial_{corresponding_mineral.name}_saturation_scale",
                    )
                    fischer_burmeister = pp.ad.Function(
                        _fischer_burmeister,
                        "fischer_burmeister",
                        pp.ad.OperatorSpace.from_domains(subdomains),
                    )
                    equ = fischer_burmeister(part1, part2)

                    equ.set_name(f"actual_reaction_rate_{reaction.name}")
                    self.equation_system.set_equation(equ)

        # set the equation for mineral saturation
        """
        for comp in self.fluid.solid_components:
            equ = comp.mineral_saturation(subdomains) - comp.fraction(
                subdomains
            ) * self.total_molar_concentration(subdomains) * pp.ad.Scalar(
                comp.molar_volume
            ) / pp.ad.Scalar(self.solid.total_porosity)
            equ.set_name(f"mineral_saturation_equation_{comp.name}")
            self.equation_system.set_equation(equ)
            
            # set the time derivative for mineral saturation
            dt_operator = pp.ad.time_derivatives.dt
            time_step = self.ad_time_step
            equ = dt_operator(
                comp.mineral_saturation(subdomains), time_step
            ) - comp.reactive_source(subdomains)
            equ.set_name(f"mineral_saturation_time_derivative_{comp.name}")
            self.equation_system.set_equation(equ)
            """




    def mixture_enthalpy_constraint(
        self, subdomains: Sequence[pp.Grid]
    ) -> pp.ad.Operator:
        """Constructs the enthalpy constraint for the mixture enthalpy and the
        transported enthalpy variable.

        .. math::

            \\sum_j y_j h_j  - h = 0~,~
            (\\sum_j y_j h_j) / h - 1= 0~

        - :math:`y_j`: Phase :attr:`~porepy.compositional.base.Phase.fraction`.
        - :math:`h_j`: Phase :attr:`~porepy.compositional.base.Phase.specific_enthalpy`.
        - :math:`h`: The transported enthalpy :attr:`enthalpy`.

        The first term represents the mixture enthalpy based on the thermodynamic state.
        The second term represents the target enthalpy in the equilibrium problem.
        The target enthalpy is a transportable quantity in flow and transport.

        Parameters:
            subdomains: A list of subdomains on which to define the equation.

        Returns:
            The left-hand side of above equations. If the normalization of state
            constraints is required by the solution strategy, the second form is
            returned.

        """
        #equ = self.fluid.specific_enthalpy(subdomains) - self.enthalpy(subdomains)
        equ = self.fluid.specific_enthalpy(subdomains) / self.enthalpy(
            subdomains
        ) - pp.ad.Scalar(1.0)
        equ.set_name("local_fluid_enthalpy_constraint")
        return equ


class EquationsChemicalWithoutEnergy(EquationMixin):
    has_independent_partial_fraction: Callable[[pp.Component, pp.Phase], bool]

    def set_equations(self):
        super().set_equations()
        subdomains = self.mdg.subdomains()

        if self.fluid.num_fluid_phases > 1:
            raise NotImplementedError(
                "This example only covers single-phase flow settings."
            )
        for phase in self.fluid.phases:
            # Distribute masses equally accross phases.
            # For the gas phase, which has two components, we say that half of the mass
            # of the independent component in the reference phase, undergoes phase
            # change and appears in the gas phase.
            if len(phase.components) > 1:
                for component in phase:
                    if self.has_independent_partial_fraction(component, phase):
                        equ = component.fraction(
                            subdomains
                        ) - phase.partial_fraction_of[component](
                            subdomains
                        ) * self.fluid_molar_fraction(subdomains)
                        equ.set_name(
                            f"partial_fraction_equation_{component.name}_{phase.name}"
                        )
                        self.equation_system.set_equation(equ)

        # set the equation for mineral saturation
        """
        for comp in self.fluid.solid_components:
            equ = comp.mineral_saturation(subdomains) - comp.fraction(
                subdomains
            ) * self.total_molar_concentration(subdomains) * pp.ad.Scalar(
                comp.molar_volume
            ) / pp.ad.Scalar(self.solid.total_porosity)
            equ.set_name(f"mineral_saturation_equation_{comp.name}")
            self.equation_system.set_equation(equ)
            # set the time derivative for mineral saturation
            dt_operator = pp.ad.time_derivatives.dt
            time_step = self.ad_time_step
            equ = dt_operator(
                comp.mineral_saturation(subdomains), time_step
            ) - comp.reactive_source(subdomains)
            equ.set_name(f"mineral_saturation_time_derivative_{comp.name}")
            self.equation_system.set_equation(equ)
            """


# endregion
# region Intermediate mixins collecting variables, equations and constitutive laws.


class PrimaryEquationsCF(
    EnthalpyBasedEnergyBalanceEquations,
    ComponentMassBalanceEquations,
    pp.fluid_mass_balance.FluidMassBalanceEquations,
):
    """A collection of primary equations in the CF setting.

    They are PDEs consisting of

    - 1 fluid mass balance equation,
    - mass balance equations per component,
    - 1 energy balance,

    in this order (reverse order to the base classes).

    """


class PrimaryEquationsCFF(
    EnthalpyBasedEnergyBalanceEquations,
    ComponentMassBalanceEquations,
    MassicPressureEquations,
):
    """A collection of primary equations in the CFF setting.

    They are PDEs consisting of

    - 1 (massic) pressure equation,
    - mass balance equations per component,
    - 1 energy balance,

    and relies on re-discretization of the Darcy flux.

    """


class VariablesCF(
    compositional.CompositionalVariables,
    pp.energy_balance.EnthalpyVariable,
    pp.mass_and_energy_balance.VariablesFluidMassAndEnergy,
):
    """Bundles standard variables for non-isothermal flow (pressure and temperature)
    with fractional variables and an independent enthalpy variable."""


class ConstitutiveLawsSolidSkeletonCF(
    pp.constitutive_laws.MassWeightedPermeability,
    pp.constitutive_laws.ConstantPorosity,
    pp.constitutive_laws.ConstantSolidDensity,
    pp.constitutive_laws.EnthalpyFromTemperature,
):
    """Collection of constitutive laws for the solid skeleton in the compositional
    flow framework.

    Note:
        It additionally provides a mixed-in method for relative permability which can be
        overridden until a proper framework for relative permabilities is developed.

    """

    def relative_permeability(
        self, phase: pp.Phase, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """Constitutive law implementing the relative permeability.

        Parameters:
            phase: A phase in the fluid.
            domains: A list of subdomains or boundaries.

        Returns:
            The base class method implements the linear law.

        """
        return phase.saturation(domains)


class ConstitutiveLawsCF(
    # NOTE must be on top to overwrite phase properties as general surrogate factories
    compositional.FluidMixin,
    ConstitutiveLawsSolidSkeletonCF,
    pp.constitutive_laws.ThermalConductivityCF,
    pp.constitutive_laws.FluidMobility,
    # Contains the Upwind for the enthalpy flux, otherwise not required.
    # TODO Consider putting discretizations strictly outside of classes providing
    # reformulation of fluid properties.
    pp.constitutive_laws.FluidBuoyancy,
    pp.constitutive_laws.EnthalpyFromTemperature,
    pp.constitutive_laws.ZeroGravityForce,
    pp.constitutive_laws.SecondOrderTensorUtils,
    pp.constitutive_laws.FouriersLaw,
    pp.constitutive_laws.DimensionReduction,
    pp.constitutive_laws.AdvectiveFlux,
    pp.constitutive_laws.DarcysLaw,
    pp.constitutive_laws.PeacemanWellFlux,
):
    """Constitutive laws for compositional flow with mobility and thermal conductivity
    laws adapted to general fluid mixtures.

    It also uses a separate class, which collects constitutive laws for the solid
    skeleton, and puts the FluidMixin on top to overwrite the base class treatment of
    thermodynamic phase properties with general surrogate factories provided by the
    fluid mixin.

    All other constitutive laws are analogous to the underlying mass and energy
    transport.

    """


# endregion
# region Boundary condition mixins.


class BoundaryConditionsMulticomponent(pp.BoundaryConditionMixin):
    """Mixin providing boundary values for primary variables concering multi-component
    flow, and component flux values.

    Note:
        As for the enthalpy, these variables are only in specific cases accessed on the
        boundary. But they are required in case phase properties depend on them, and
        subsequently a consistent evaluation of non-linear terms in advective fluxes is
        required.

        A case where overall fractions appear explicitely on the boundary, is the
        single-phase, multi-component model. In this case the partial fractions of the
        single phase are equal to the overall fractions.

        The component flux values on the other hand, appear in every equation where
        Neumann-type data is given for the advective flux in the component mass balance
        equations.

    Important:
        In theory, each component flux can be given either as Neumann-type (mass flux)
        or Dirichlet-type (advection weight times volumetric flux) on the boundary for
        the Upwind discretization.

        With current states of implementations, this requires individual Upwind classes
        and respective storage of matrices, which can easily explode.

        For this reason, the discretization-type of the advected mass on the
        boundary is only given by ``bc_type_fluid_flux`` for *all* advective mass fluxes
        (component mass balance). Its implementation is mixed in by :class:`~porepy.
        models.mass_and_energy_balance.BoundaryConditionsMassAndEnergy`.

    """

    _overall_fraction_variable: Callable[[pp.Component], str]
    """Provided by mixin for compositional variables."""
    _tracer_fraction_variable: Callable[[pp.Component, compositional.Compound], str]
    """Provided by mixin for compositional variables."""
    has_independent_fraction: Callable[[pp.Component], bool]
    """Provided by mixin for compositional variables."""

    def update_all_boundary_conditions(self) -> None:
        """After the super-call, an update of component flux values on the boundary
        is performed for **all** components."""
        super().update_all_boundary_conditions()

        for component in self.fluid.components:
            # NOTE: We need the massic boundary flux for all components, also the
            # dependent one, since the total flux on the boundary is computed using the
            # user-provided values in bc_values_component_flux.
            self.update_boundary_condition(
                name=self.bc_data_component_flux_key(component),
                function=cast(
                    Callable[[pp.BoundaryGrid], np.ndarray],
                    partial(self.bc_values_component_flux, component),
                ),
            )

        for ele in self.fluid.elements:
            self.update_boundary_condition(
                name=self.bc_data_element_flux_key(ele),
                function=cast(
                    Callable[[pp.BoundaryGrid], np.ndarray],
                    partial(self.bc_values_element_flux, ele),
                ),
            )

    def update_boundary_values_primary_variables(self) -> None:
        """Calls the user-provided data for overall fractions and tracer fractions after
        a super-call.

        See also:

            - :meth:`bc_values_overall_fraction`
            - :meth:`bc_values_tracer_fraction`

        """
        super().update_boundary_values_primary_variables()

        for component in self.fluid.components:
            # Update of tracer fractions on Dirichlet boundary.
            if isinstance(component, compositional.Compound):
                for tracer in component.active_tracers:
                    bc_vals = cast(
                        Callable[[pp.BoundaryGrid], np.ndarray],
                        partial(self.bc_values_tracer_fraction, tracer, component),
                    )
                    self.update_boundary_condition(
                        self._tracer_fraction_variable(tracer, component),
                        function=bc_vals,
                    )

            # Update of independent overall fractions on Dirichlet boundary.
            if self.has_independent_fraction(component):
                bc_vals = cast(
                    Callable[[pp.BoundaryGrid], np.ndarray],
                    partial(self.bc_values_overall_fraction, component),
                )
                self.update_boundary_condition(
                    name=self._overall_fraction_variable(component),
                    function=bc_vals,
                )

    def bc_data_component_flux_key(self, component: pp.Component) -> str:
        r"""
        Parameters:
            component: A component in the :attr:`fluid`.

        Returns:
            The name under which BC data in the form of
            :math:`\mathbf{f}\cdot\mathbf{n}` for the advective flux :math:`\mathbf{f}`
            in :class:`ComponentMassBalance` are stored in the dictionaries in the
            :attr:`mdg`.

        """
        return f"component_flux_{component.name}"

    def bc_values_overall_fraction(
        self, component: pp.Component, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        """BC values for overall fraction of a component (primary variable).

        Used to evaluate secondary expressions and variables on the boundary.

        Parameters:
            component: A component in the :attr:`fluid`.
            bg: A boundary grid in the domain.

        Returns:
            An array with ``shape=(bg.num_cells,)`` containing the value of the overall
            fraction.

        """
        return np.zeros(bg.num_cells)

    def bc_values_tracer_fraction(
        self,
        tracer: pp.Component,
        compound: compositional.Compound,
        bg: pp.BoundaryGrid,
    ) -> np.ndarray:
        """BC values for active tracer fractions (primary variable).

        Used to evaluate secondary expressions and variables on the boundary.

        Parameters:
            tracer: A tracer in the ``compound``.
            compound: A component in the fluid mixture.
            bg: A boundary grid in the domain.

        Returns:
            An array with ``shape=(bg.num_cells,)`` containing the value of the overall
            fraction.

        """
        return np.zeros(bg.num_cells)

    def bc_values_component_flux(
        self, component: pp.Component, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        r"""**Massic** component flux values on the boundary flagged as ``'neu'`` by
        :meth:`bc_type_fluid_flux`.

        The values represent the boundary contribution of the component mass flux
        :math:`\mathbf{f}\cdot\mathbf{n} = (a\mathbf{d})\cdot\mathbf{n}`
        integrated over each boundary face, with SI unit
        :math:`\mathrm{kg} \cdot \mathrm{m}^{n_d - 3} \cdot \mathrm{s}^{-1}`
        where :math:`n_d` is the ambient dimension. Here :math:`\mathbf{d}` is the Darcy
        flux and :math:`a` is the advection weight; the massic component flux combines
        the two.

        Important:
            The component flux must be given for **each** component on the boundary,
            also for the (dependent) reference component. Otherwise the total advective
            flux on the boundary cannot be consistently computed.

        See also:
            :class:`ComponentMassBalance`

        Parameters:
            component: A component in the :attr:`fluid`.
            bg: Boundary grid to provide values for.

        Returns:
            An array with ``shape=(bg.num_cells,)`` containing the mass component flux
            values on the provided boundary grid. Defaults to a zero array.

        """
        return np.zeros(bg.num_cells)

    def bc_values_element_flux(
        self, element: pp.Element, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        r"""**Massic** component flux values on the boundary flagged as ``'neu'`` by
        :meth:`bc_type_fluid_flux`.

        The value of the component flux is given by :math:`\mathbf{f}\cdot\mathbf{n}`,
        where :math:`\mathbf{f} = a\mathbf{d}`. I.e. the massic component flux is
        given by the Darcy flux and an additional advection weight.

        Important:
            The component flux must be given for **each** component on the boundary,
            also for the (dependent) reference component. Otherwise the total advective
            flux on the boundary cannot be consistently computed.

        See also:
            :class:`ComponentMassBalance`

        Parameters:
            component: A component in the :attr:`fluid`.
            bg: Boundary grid to provide values for.

        Returns:
            An array with ``shape=(bg.num_cells,)`` containing the mass
            component flux values on the provided boundary grid.
            Defaults to a zero array.

        """
        # return np.zeros(bg.num_cells)

        # the element flux is computed as a weighted sum of component fluxes
        W = self.fluid.fluid_formula_matrix  # shape (E, C)
        species_names = self.fluid.fluid_species_names
        components = self.fluid.components

        # Map species name -> AD function
        z_funcs = {
            comp.name: self.bc_values_component_flux(comp, bg) for comp in components
        }

        # Evaluate z_ξ(subdomains) to get a list of Operators
        try:
            z_ops = [z_funcs[name] for name in species_names]  # shape (C,)
        except KeyError as e:
            raise KeyError(f"Species name '{e.args[0]}' not found in fluid components.")

        # Extract row for the element
        # find the row index according to element name
        try:
            element_index = self.fluid.element_names.index(element.name)
        except ValueError as e:
            raise ValueError(f"Element name '{e.args[0]}' not found in fluid elements.")
        W_row = W[element_index, :]  # shape (C,)
        # Compute ∑_{e} ∑_{ξ} W[e, ξ] * z_ξ

        element_flux = np.zeros(bg.num_cells)
        for w, z in zip(W_row, z_ops):
            element_flux += w * z

        return element_flux

    def bc_data_element_flux_key(self, element: pp.Element) -> str:
        r"""
        Parameters:
            element: An element in the :attr:`fluid`.

        Returns:
            The name under which BC data in the form of
            :math:`\mathbf{f}\cdot\mathbf{n}` for the advective flux :math:`\mathbf{f}`
            in :class:`ElementMassBalance` are stored in the dictionaries in the
            :attr:`mdg`.

        """
        return f"element_flux_{element.name}"


class BoundaryConditionsFractions(pp.BoundaryConditionMixin):
    """Mixin for providing BC values for an independent enthalpy variable.

    Note:
        Though strictly speaking not appearing in the flux terms, this method is
        required for completeness reasons. E.g., for cases where phase properties depend
        on the fluid enthalpy. They subsequently appear in non-linear weight of
        advective fluxes.

    """

    bc_data_fluid_flux_key_reactive_transport: str = "fluid_flux_reactive_transport"
    bc_values_element_flux: Callable[[pp.Element, pp.BoundaryGrid], np.ndarray]
    has_independent_fraction: Callable[[pp.Component], bool]

    has_independent_partial_fraction: Callable[[pp.Component, pp.Phase], bool]

    def update_all_boundary_conditions(self):
        super().update_all_boundary_conditions()

        sds = self.mdg.subdomains()

        for phase in self.fluid.phases:
            for comp in phase:
                if self.has_independent_partial_fraction(comp, phase):
                    x_bc = cast(
                        Callable[[pp.BoundaryGrid], np.ndarray],
                        partial(self.bc_values_partial_fraction, comp, phase),
                    )
                    self.update_boundary_condition(
                        phase.partial_fraction_of[comp](sds).name, x_bc
                    )

        for component in self.fluid.solid_components:
            if self.has_independent_fraction(component):
                bc_vals = cast(
                    Callable[[pp.BoundaryGrid], np.ndarray],
                    partial(self.bc_values_mineral_saturation, component),
                )
                self.update_boundary_condition(
                    name=self._mineral_saturation_variable(component),
                    function=bc_vals,
                )

        if hasattr(self, "reactions") and self.reactions:
            for reaction in self.reactions:
                if reaction.has_independent_variable:
                    bc_vals = cast(
                        Callable[[pp.BoundaryGrid], np.ndarray],
                        partial(self.bc_values_actual_reaction_rate, reaction),
                    )
                    self.update_boundary_condition(
                        name=self._actual_reaction_rate_variable(reaction),
                        function=bc_vals,
                    )

        self.update_boundary_condition(
            name=self.bc_data_fluid_flux_key_reactive_transport,
            function=self.bc_values_fluid_flux_reactive_transport,
        )

    def bc_values_partial_fraction(
        self, component: pp.Component, phase: pp.Phase, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        """BC values for overall fraction of a component (primary variable).

        Used to evaluate secondary expressions and variables on the boundary.

        Parameters:
            component: A component in the :attr:`fluid`.
            bg: A boundary grid in the domain.

        Returns:
            An array with ``shape=(bg.num_cells,)`` containing the value of the overall
            fraction.
        """
        return np.zeros(bg.num_cells)

    def bc_values_mineral_saturation(
        self, component: pp.Component, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        """BC values for overall fraction of a component (primary variable).

        Used to evaluate secondary expressions and variables on the boundary.

        Parameters:
            component: A component in the :attr:`fluid`.
            bg: A boundary grid in the domain.

        Returns:
            An array with ``shape=(bg.num_cells,)`` containing the value of the overall
            fraction.
        """
        return np.zeros(bg.num_cells)

    def bc_values_fluid_flux_reactive_transport(
        self, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        total_flux = np.zeros(bg.num_cells)
        for ele in self.fluid.elements:
            total_flux += self.bc_values_element_flux(ele, bg)
        return total_flux


    def bc_values_actual_reaction_rate(
        self, reaction: pp.Reaction, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        """BC values for the actual reaction rate of a reaction (primary variable)."""
        return np.zeros(bg.num_cells)




class BoundaryConditionsPhaseProperties(pp.BoundaryConditionMixin):
    """Intermediate mixin layer to provide an interface for calculating values of phase
    properties on the boundary, which are represented by surrogate factories.

    Allows the user to define ``model.params['phase_property_params']`` which are passed
    as ``params`` to :meth:`~porepy.compositional.base.Phase.compute_properties`.

    Important:
        The computation of phase properties is performed on all boundary cells,
        Neumann and Dirichlet. This may require non-trivial values for primary
        variables like pressure on the Neumann boundary as well.

        This is due to phase properties being part of the non-linear advection term,
        i.e. on the Neumann boundary they are multiplied with the flux.

        The users themselves must implement zero values on non-inlet/outlet
        boundaries if specified.

        For a more direct approach, see :class:`BoundaryConditionsFractionalFlow`,
        where the value of the non-linear terms in the advection must be given
        directly.

    """

    def update_all_boundary_conditions(self) -> None:
        """Calls :meth:`update_boundary_values_phase_properties` after the
        super-call."""
        super().update_all_boundary_conditions()
        self.update_boundary_values_phase_properties()

    def update_boundary_values_phase_properties(self) -> None:
        """Evaluates the phase properties using underlying EoS and progresses
        their values in time on the boundary.

        This base method updates only properties which are expected in the non-linear
        weights of the advective and diffusive flux:

        - phase densities
        - phase enthalpies
        - phase viscosities
        - phase thermal conductivities

        Phase volumes are not updated, as their assumed to be the reciprocals of
        density.

        """

        nt = self.time_step_indices.size
        for bg in self.mdg.boundaries():
            for phase in self.fluid.phases:
                # Some work is required for BGs with zero cells.
                if bg.num_cells == 0:
                    rho_bc = np.zeros(0)
                    h_bc = np.zeros(0)
                    mu_bc = np.zeros(0)
                    kappa_bc = np.zeros(0)
                else:
                    dep_vals = [
                        self.equation_system.evaluate(d([bg]))
                        for d in self.dependencies_of_phase_properties(phase)
                    ]
                    state = phase.compute_properties(
                        *cast(list[np.ndarray], dep_vals),
                        params=self.params.get("phase_property_params", None),
                    )
                    rho_bc = state.rho
                    h_bc = state.h
                    mu_bc = state.mu
                    kappa_bc = state.kappa

                if isinstance(phase.density, pp.ad.SurrogateFactory):
                    phase.density.update_boundary_values(rho_bc, bg, depth=nt)
                if isinstance(phase.specific_enthalpy, pp.ad.SurrogateFactory):
                    phase.specific_enthalpy.update_boundary_values(h_bc, bg, depth=nt)
                if isinstance(phase.viscosity, pp.ad.SurrogateFactory):
                    phase.viscosity.update_boundary_values(mu_bc, bg, depth=nt)
                if isinstance(phase.thermal_conductivity, pp.ad.SurrogateFactory):
                    phase.thermal_conductivity.update_boundary_values(
                        kappa_bc, bg, depth=nt
                    )


class BoundaryConditionsFractionalFlow(pp.BoundaryConditionMixin):
    """Analogous to :class:`BoundaryConditionsPhaseProperties`, but providing means to
    define values of the non-linear terms in fluxes directly without using their full
    expression.

    This mixin requires a fractional flow model.

    """

    bc_data_fractional_flow_energy_key: str = "bc_data_fractional_flow_energy"
    """Key to store the BC values for the non-linear weight in the advective flux in the
    energy balance equation, for the case where explicit values are provided."""

    has_independent_fraction: Callable[[pp.Component], bool]
    """Provided by mixin for compositional variables."""

    def update_all_boundary_conditions(self) -> None:
        """Calls :meth:`update_boundary_values_fractional_flow` after the super-call.

        Raises:
            CompositionalModellingError: If this mixin is used in a non-fractional flow
                setting (see :class:`SolutionStrategyCFF`).

        """
        super().update_all_boundary_conditions()
        if is_fractional_flow(self):
            self.update_boundary_values_fractional_flow()
        else:
            pass
            # raise pp.compositional.CompositionalModellingError(
            #     "Computing boundary values of fractional weights without flagging a"
            #     + " fractional flow setting in model parameters."
            # )

    def bc_data_fractional_flow_component_key(self, component: pp.Component) -> str:
        """Key to store the BC values of the non-linear weight in the advective flux
        of a component's mass balance equation"""
        return f"bc_data_fractional_flow_{component.name}"


    def bc_data_fractional_flow_element_key(self, element: pp.Element) -> str:
        """Key to store the BC values of the non-linear weight in the advective flux
        of an element's mass balance equation"""
        return f"bc_data_fractional_flow_{element.name}"


    def update_boundary_values_fractional_flow(self) -> None:
        """Evaluates user provided data for non-linear terms in advective fluxes on the
        boundary and stores them.

        Values fetched and stored include:

        - :meth:`bc_values_fractional_flow_component` (advection in component mass
          balance)
        - :meth:`bc_values_fractional_flow_energy` (advection in total energy mass
          balance)


        """

        # Updating BC values of non-linear weights in component mass balance equations.
        # Dependent components are skipped.
        for component in self.fluid.components:
            # NOTE: The independency of overall fractions is used to characterize the
            # dependency of fractional flow, since the fractional weights also fulfill
            # the unity constraint.
            # In practice, the fractional flow weight for the dependent component is
            # never used in any equation, since it's mass balance is not part of the
            # model equations.
            if self.has_independent_fraction(component):
                bc_func = cast(
                    Callable[[pp.BoundaryGrid], np.ndarray],
                    partial(self.bc_values_fractional_flow_component, component),
                )

                self.update_boundary_condition(
                    name=self.bc_data_fractional_flow_component_key(component),
                    function=bc_func,
                )

        # Updating BC values of the non-linear weight in the energy balance (advected
        # enthalpy).
        self.update_boundary_condition(
            name=self.bc_data_fractional_flow_energy_key,
            function=self.bc_values_fractional_flow_energy,
        )


        for ele in self.fluid.elements:
            self.update_boundary_condition(
                name=self.bc_data_fractional_flow_element_key(ele),
                function=cast(
                    Callable[[pp.BoundaryGrid], np.ndarray],
                    partial(self.bc_values_fractional_flow_element, ele),
                ),
            )

    def bc_values_fractional_flow_component(
        self, component: pp.Component, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        """BC values for the non-linear weight in the advective flux in
        :class:`ComponentMassBalanceEquations`, determining how much mass for respective
        ``component`` is entering the system on some inlet faces in relative terms.

        Parameters:
            component: A component in the :attr:`fluid`.
            bg: A boundary grid in the mixed-dimensional grid.

        Returns:
            By default a zero array with shape ``(boundary_grid.num_cells,)``.

        """
        return np.zeros(bg.num_cells)

    def bc_values_fractional_flow_energy(self, bg: pp.BoundaryGrid) -> np.ndarray:
        """BC values for the non-linear weight in the advective flux in the energy
        balance equation, determining how much energy/enthalpy is entering the system on
        some inlet faces in terms relative to the mass.

        Parameters:
            bg: A boundary grid in the mixed-dimensional grid.

        Returns:
            By default a zero array with shape ``(boundary_grid.num_cells,)``.

        """
        return np.zeros(bg.num_cells)


    def bc_values_fractional_flow_element(
        self, element: pp.Element, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        r"""**Massic** element flux values on the boundary flagged as ``'neu'`` by
        :meth:`bc_type_fluid_flux`.

        The value of the element flux is given by :math:`\mathbf{f}\cdot\mathbf{n}`,
        where :math:`\mathbf{f} = a\mathbf{d}`. I.e. the massic element flux is
        given by the Darcy flux and an additional advection weight.

        Important:
            The element flux must be given for **each** element on the boundary,
            also for the (dependent) reference element. Otherwise the total advective
            flux on the boundary cannot be consistently computed.

        See also:
            :class:`ComponentMassBalance`

        Parameters:
            element: An element in the :attr:`fluid`.
            bg: Boundary grid to provide values for.

        Returns:
            An array with ``shape=(bg.num_cells,)`` containing the mass
            element flux values on the provided boundary grid.
            Defaults to a zero array.

        """
        # return np.zeros(bg.num_cells)

        # the element flux is computed as a weighted sum of component fluxes
        W = self.fluid.fluid_formula_matrix  # shape (E, C)
        species_names = self.fluid.fluid_species_names
        components = self.fluid.components

        # Map species name -> AD function
        z_funcs = {
            comp.name: self.bc_values_fractional_flow_component(comp, bg) for comp in components
        }

        # Evaluate z_ξ(subdomains) to get a list of Operators
        try:
            z_ops = [z_funcs[name] for name in species_names]  # shape (C,)
        except KeyError as e:
            raise KeyError(f"Species name '{e.args[0]}' not found in fluid components.")

        # Extract row for the element
        # find the row index according to element name
        try:
            element_index = self.fluid.element_names.index(element.name)
        except ValueError as e:
            raise ValueError(f"Element name '{e.args[0]}' not found in fluid elements.")
        W_row = W[element_index, :]  # shape (C,)
        # Compute ∑_{e} ∑_{ξ} W[e, ξ] * z_ξ

        element_flux = np.zeros(bg.num_cells)
        for w, z in zip(W_row, z_ops):
            element_flux += w * z

        return element_flux



class BoundaryConditionsCF(
    # Put on top for override of update_all_boundary_values, which includes sub-routine
    # for updating phase properties on boundaries.
    BoundaryConditionsPhaseProperties,
    # Put enthalpy above BC for p,T and fractions, in case they are required to evaluate
    # enthalpy.
    pp.energy_balance.BoundaryConditionsEnthalpy,
    pp.mass_and_energy_balance.BoundaryConditionsFluidMassAndEnergy,
    BoundaryConditionsMulticomponent,
):
    """Collection of BC values update routines required for CF, where phase properties
    are represented by surrogate factories and values need to be computed on the
    boundary, depending on primary variables."""


class BoundaryConditionsCFF(
    # Put on top for override of update_all_boundary_values, which includes sub-routine
    # for fractional flow. This way the BC values of variables and phase properties are
    # already provided in case they are required to compute f.e. the advective weight
    # in the energy balance equation in the FF setting.
    BoundaryConditionsFractionalFlow,
    BoundaryConditionsCF,
):
    """Collection of BC value routines required for CF in the fractional flow
    formulation."""


# endregion
# region Initial condition mixins.


class InitialConditionsFractions(pp.InitialConditionMixin):
    """Class providing interfaces to set initial values for various fractions in a
    general multi-component mixture.

    This base class provides only initialization routines for primary fractional
    variables, namely overall fractions per components and tracer fractions in
    compounds. Other fractions are assumed secondary.

    """

    has_independent_tracer_fraction: Callable[
        [pp.Component, compositional.Compound], bool
    ]
    """Provided by mixin for compositional variables."""
    has_independent_fraction: Callable[[pp.Phase | pp.Component], bool]
    """Provided by mixin for compositional variables."""

    def set_initial_values_primary_variables(self) -> None:
        """Method to set initial values for fractions at iterate index 0.

        See also:

            - :meth:`ic_values_overall_fraction`
            - :meth:`ic_values_tracer_fraction`

        """
        super().set_initial_values_primary_variables()
        print("Setting initial values for overall fractions.")
        for sd in self.mdg.subdomains():
            # Setting overall fractions and tracer fractions.
            for component in self.fluid.components:
                # independent overall fractions must have an initial value.
                if self.has_independent_fraction(component) and isinstance(
                    component.fraction([sd]), pp.ad.Variable
                ):
                    self.equation_system.set_variable_values(
                        self.ic_values_overall_fraction(component, sd),
                        [cast(pp.ad.Variable, component.fraction([sd]))],
                        iterate_index=0,
                    )

                # All tracer fractions must have an initial value.
                if isinstance(component, compositional.Compound):
                    for tracer in component.active_tracers:
                        if self.has_independent_tracer_fraction(tracer, component):
                            self.equation_system.set_variable_values(
                                self.ic_values_tracer_fraction(tracer, component, sd),
                                [
                                    cast(
                                        pp.ad.Variable,
                                        component.tracer_fraction_of[tracer]([sd]),
                                    )
                                ],
                                iterate_index=0,
                            )

    def ic_values_overall_fraction(
        self, component: pp.Component, sd: pp.Grid
    ) -> np.ndarray:
        """
        Parameters:
            component: A component in the :attr:`fluid` with an independent overall
                fraction.
            sd: A subdomain in the md-grid.

        Returns:
            The initial overall fraction values for a component on a subdomain. Defaults
            to zero array.

        """
        return np.zeros(sd.num_cells)

    def ic_values_tracer_fraction(
        self, tracer: pp.Component, compound: compositional.Compound, sd: pp.Grid
    ) -> np.ndarray:
        """
        Parameters:
            tracer: An active tracer in the ``compound``.
            component: A compound in the :attr:`fluid`.
            sd: A subdomain in the md-grid.

        Returns:
            The initial solute fraction values for a solute in a compound on a
            subdomain. Defaults to zero array.

        """
        return np.zeros(sd.num_cells)


class InitialConditionsPhaseProperties(pp.InitialConditionMixin):
    """Extension of the initial condition mixing to provide a method which initializes
    values and derivative values for phase properties.

    This class assumes that phase properties are given as surrogate factories, which
    can get values assigned after initial values for their dependencies are set.

    Allows the user to define ``model.params['phase_property_params']`` which are passed
    as ``params`` to :meth:`~porepy.compositional.base.Phase.compute_properties`.

    """

    def initial_condition(self) -> None:
        """Calls :meth:`set_initial_values_phase_properties` after the super-call."""
        super().initial_condition()
        self.set_initial_values_phase_properties()

    def set_initial_values_phase_properties(self) -> None:
        """Method to set the initial values and derivative values of phase
        properties, which are surrogate factories with some dependencies.

        This method also fills all time and iterate indices with the initial values.
        Derivative values are only stored for the current iterate.

        """
        equilibrium_defined = (
            compositional.get_local_equilibrium_condition(self) is not None
        )

        # Set the initial values on individual grids for the iterate indices.
        for sd in self.mdg.subdomains():
            for phase in self.fluid.phases:
                dep_vals = [
                    self.equation_system.evaluate(d([sd]))
                    for d in self.dependencies_of_phase_properties(phase)
                ]

                phase_props = phase.compute_properties(
                    *cast(list[np.ndarray], dep_vals),
                    params=self.params.get("phase_property_params", None),
                )

                # Set values and derivative values for current current index.
                update_phase_properties(
                    sd, phase, phase_props, 0, update_fugacities=equilibrium_defined
                )


class InitialConditionsCF(
    # Put this on top because it overrides initial_condition.
    InitialConditionsPhaseProperties,
    # Put this above mass and energy, in case enthalpy is evaluated depending on
    # p, T and fractions.
    pp.energy_balance.InitialConditionsEnthalpy,
    pp.mass_and_energy_balance.InitialConditionsMassAndEnergy,
    InitialConditionsFractions,
):
    """Collection of initialization procedures for the general CF model."""


# endregion
# region Solution strategies.
class InitialConditionsChemical(pp.InitialConditionMixin):
    # we don't set initial conditions for partial fractions, instead we let the system compute them.
    # this only works for secondary variables.
    has_independent_partial_fraction: Callable[[pp.Component, pp.Phase], bool]

    has_independent_fluid_fraction: Callable[[pp.Element], bool]

    ic_values_overall_fraction: Callable[[pp.Component, pp.Grid], np.ndarray]

    def ic_values_partial_fraction(
        self, component: pp.Component, phase: pp.Phase, sd: pp.Grid
    ) -> np.ndarray:
        """
        Parameters:
            component: A component in the :attr:`fluid` with an independent partial
                fraction.
            sd: A subdomain in the md-grid.

        Returns:
            The initial partial fraction values for a component on a subdomain. Defaults
            to zero array.

        """
        phase_conc = np.zeros(sd.num_cells, dtype=np.float64)
        for comp in phase.components:
            conc = self.ic_values_species_concentration(comp, sd)
            phase_conc += conc

        if self.has_independent_partial_fraction(component, phase):
            #assert phase.name == "aqueous"
            initial_conc = self.ic_values_species_concentration(component, sd)
            return initial_conc / phase_conc


    def ic_values_partial_fraction_wrap(
        self,
        component: pp.Component,
        phase: pp.Phase,
        subdomains: list[pp.Grid],
    ) -> np.ndarray:
        """Collect initial partial fractions of a component in a phase on all
        subdomains (concatenated in the order of ``subdomains``).

        Wraps :meth:`ic_values_partial_fraction`, e.g. to obtain the initial
        value xi_0 of a partial fraction inside an AD expression.

        """
        return np.hstack(
            [
                self.ic_values_partial_fraction(component, phase, sd)
                for sd in subdomains
            ]
        )



    def ic_values_mineral_saturation(
        self, component: pp.Component, sd: pp.Grid
    ) -> np.ndarray:
        """
        Parameters:
            component: A component in the :attr:`fluid` with an independent partial
                fraction.
            sd: A subdomain in the md-grid.

        Returns:
            The initial partial fraction values for a component on a subdomain. Defaults
            to zero array.

        """

            # Some initial mineral saturation.
        initial_conc = self.ic_mineral_bulk_concentration(component, sd)


        total_porosity=self.total_porosity([sd])
        if isinstance(total_porosity, pp.numerics.ad.operators.DenseArray):
            total_porosity_values=total_porosity._values
        elif isinstance(total_porosity, pp.ad.Scalar):
            total_porosity_values=total_porosity._value

        ic_mineral_saturation = component.molar_volume * initial_conc / total_porosity_values

        return ic_mineral_saturation

    def set_initial_values_primary_variables(self) -> None:
        """Method to set initial values for fractions at iterate index 0.

        See also:

            - :meth:`ic_values_overall_fraction`
            - :meth:`ic_values_tracer_fraction`

        """
        super().set_initial_values_primary_variables()
        print(
            "Setting initial values for independent partial fractions and mineral saturations."
        )
        for sd in self.mdg.subdomains():
            for component in self.fluid.solid_components:
                # independent overall fractions must have an initial value.
                self.equation_system.set_variable_values(
                    self.ic_values_mineral_saturation(component, sd),
                    [cast(pp.ad.Variable, component.mineral_saturation([sd]))],
                    iterate_index=0,
                )

            # Setting overall fractions and tracer fractions.
            for j, phase in enumerate(self.fluid.phases):
                for k, comp in enumerate(phase.components):
                    # independent overall fractions must have an initial value.
                    if self.has_independent_partial_fraction(comp, phase):
                        self.equation_system.set_variable_values(
                            self.ic_values_partial_fraction(comp, phase, sd),
                            [
                                cast(
                                    pp.ad.Variable,
                                    phase.partial_fraction_of[comp]([sd]),
                                )
                            ],  # type: ignore[arg-type]
                            iterate_index=0,
                        )

            for ele in self.fluid.elements:
                if self.has_independent_fluid_fraction(ele) and isinstance(
                    ele.fluid_fraction([sd]), pp.ad.Variable
                ):
                    self.equation_system.set_variable_values(
                        self.ic_values_element_fraction(ele, sd),
                        [cast(pp.ad.Variable, ele.fluid_fraction([sd]))],
                        iterate_index=0,
                    )

            if hasattr(self, "reactions") and self.reactions:
                for reaction in self.reactions:
                    if reaction.has_independent_variable:
                        self.equation_system.set_variable_values(
                            self.ic_values_actual_reaction_rate(reaction, sd),
                            [cast(pp.ad.Variable, reaction.actual_reaction_rate([sd]))],
                            iterate_index=0,
                        )

    def ic_values_element_fraction(
        self, element: pp.Element, sd: pp.Grid
    ) -> np.ndarray:
        """
        Parameters:
            component: A component in the :attr:`fluid` with an independent partial
                fraction.
            sd: A subdomain in the md-grid.

        Returns:
            The initial partial fraction values for a component on a subdomain. Defaults
            to zero array.

        """
        # return np.zeros(sd.num_cells)

        # the initial element fraction is computed as a weighted sum of component fractions
        W = self.fluid.fluid_formula_matrix  # shape (E, C)
        species_names = self.fluid.fluid_species_names
        components = self.fluid.components

        # Map species name -> AD function
        z_funcs = {
            comp.name: self.ic_values_overall_fraction(comp, sd) for comp in components
        }

        # Evaluate z_ξ(subdomains) to get a list of Operators
        try:
            z_ops = [z_funcs[name] for name in species_names]  # shape (C,)
        except KeyError as e:
            raise KeyError(f"Species name '{e.args[0]}' not found in fluid components.")

        # Extract row for the element
        # find the row index according to element name
        try:
            element_index = self.fluid.element_names.index(element.name)
        except ValueError as e:
            raise ValueError(f"Element name '{e.args[0]}' not found in fluid elements.")
        W_row = W[element_index, :]  # shape (C,)
        # Compute ∑_{e} ∑_{ξ} W[e, ξ] * z_ξ

        element_fraction = np.zeros(sd.num_cells)
        for w, z in zip(W_row, z_ops):
            element_fraction += w * z

        return element_fraction


    def ic_values_species_concentration(
        self, component: pp.Component, sd: pp.Grid
    ) -> np.ndarray:
        ms = np.zeros(sd.num_cells)
        for comp in self.fluid.solid_components:
            ms += self.ic_values_mineral_saturation(comp, sd)

        total_porosity=self.total_porosity([sd])
        if isinstance(total_porosity, pp.numerics.ad.operators.DenseArray):
            total_porosity_values = total_porosity._values
        elif isinstance(total_porosity, pp.ad.Scalar):
            total_porosity_values = total_porosity._value

        porosity = total_porosity_values * (np.ones(sd.num_cells) - ms)
        if component in self.fluid.solid_components:
            ic = self.ic_mineral_bulk_concentration(component, sd)
        elif component.name != "H2O":
            ic= self.ic_solute_concentration(component, sd)* porosity
        elif component.name == "H2O":
            ic= self.ic_water_concentration(sd)* porosity
        return ic

    def ic_water_concentration(
        self, sd: pp.Grid
    ) -> np.ndarray:
        solute_conc = np.zeros(sd.num_cells)
        for comp in self.fluid.components:
            if comp.name != "H2O" and comp not in self.fluid.solid_components:
                solute_conc += self.ic_solute_concentration(comp, sd)

        # mc=self.params["material_constants"]
        # mode=mc.get("molar_density_mode","fully_coupled")

        # if mode=="provided":
        #     fluid_density=self.fluid.reference_component.molar_density * np.ones(sd.num_cells)


        fluid_density = self.fluid.reference_component.molar_density * np.ones(
            sd.num_cells
        )
        water_conc = fluid_density - solute_conc
        return water_conc

    def ic_solute_concentration(
        self, component: pp.Component, sd: pp.Grid
    ) -> np.ndarray:
        return np.zeros(sd.num_cells)


    def ic_values_overall_fraction(
        self, component: pp.Component, sd: pp.Grid
    ) -> np.ndarray:
        """
        Parameters:
            component: A component in the :attr:`fluid` with an independent overall
                fraction.
            sd: A subdomain in the md-grid.

        Returns:
            The initial overall fraction values for a component on a subdomain. Defaults
            to zero array.

        """
        total_conc = np.zeros(sd.num_cells)
        for comp in self.fluid.components:
            total_conc += self.ic_values_species_concentration(comp, sd)

        initial_conc = self.ic_values_species_concentration(component, sd)
        return initial_conc / total_conc


    def ic_mineral_bulk_concentration(
        self, component: pp.Component, sd: pp.Grid
    ) -> np.ndarray:
        return np.zeros(sd.num_cells)

    def ic_minerals_bulk_concentration_wrap(self,comp:pp.Component,subdomains:list[pp.Grid])->np.ndarray:

        ic_subdomains=[]
        for sd in subdomains:
            ic=self.ic_mineral_bulk_concentration(comp, sd)
            ic_subdomains.append(ic)

        return np.hstack(ic_subdomains)

    def ic_values_mineral_saturation_wrap(
        self, component: pp.Component, subdomains: list[pp.Grid]
    ) -> np.ndarray:
        """Collect initial mineral saturations on all subdomains."""
        return np.hstack(
            [
                self.ic_values_mineral_saturation(component, sd)
                for sd in subdomains
            ]
        )

    def ic_values_actual_reaction_rate(
        self, reaction: pp.Reaction, sd: pp.Grid
    ) -> np.ndarray:
        return np.zeros(sd.num_cells)




class SolutionStrategyPhaseProperties(pp.PorePyModel):
    """A mixin solution strategy for CF models which use surrogate operators for phase
    properties (as is the default in the fluid mixin).

    In this case, the phase properties must be evaluated and respective values and
    derivative values stored. The EoS of each phase is used to perform respective
    evaluation.

    Intended use is for models which implement custom EoS or correlations as EoS objects
    and use them as part of the constitutive modelling of fluid phase properties.

    This is a proper mixin providing only overloads of some methods. It is to be used
    in a model on top of a fully functional solution strategy.

    An understanding of constitutive modelling using
    :attr:`~porepy.compositional.base.Phase.eos` and :attr:`~porepy.compositional.
    compositional_mixins.FluidMixin.dependencies_of_phase_properties` is required.

    Allows the user to define ``model.params['phase_property_params']`` which are passed
    as ``params`` to :meth:`~porepy.compositional.base.Phase.compute_properties`.

    Note:
        When using this solution strategy mixin, make sure it is **above** all other
        solution strategies in order to work property. This is due to the assumed order
        of execution implemented here (property update before any super-call).

    """

    def update_material_properties(self) -> None:
        """Calls :meth:`update_thermodynamic_properties_of_phases` after the
        super-call."""

        assert isinstance(self, pp.SolutionStrategy), (
            "This is a mixin. Require SolutionStrategy as base."
        )
        super().update_material_properties()  # type:ignore[safe-super]
        self.update_thermodynamic_properties_of_phases()

    def update_thermodynamic_properties_of_phases(
        self, state: Optional[np.ndarray] = None
    ) -> None:
        """This method uses for each phase the underlying EoS to calculate new values
        and derivative values of phase properties and to update them in the iterative
        sense, on all subdomains."""

        subdomains = self.mdg.subdomains()
        equilibrium_defined = (
            compositional.get_local_equilibrium_condition(self) is not None
        )

        for grid in subdomains:
            for phase in self.fluid.phases:
                # Compute the values of variables/state functions on which the phase
                # properties depend.
                dep_vals = [
                    self.equation_system.evaluate(d([grid]), state=state)
                    for d in self.dependencies_of_phase_properties(phase)
                ]
                # Compute phase properties using the phase EoS.
                phase_state = phase.compute_properties(
                    *cast(list[np.ndarray], dep_vals),
                    params=self.params.get("phase_property_params", None),
                )

                # Set current iterate indices of values and derivatives.
                # NOTE: Setting depth to zero does not shift the properties in the
                # iterative sense, but updates only the current iterate.
                update_phase_properties(
                    grid,
                    phase,
                    phase_state,
                    0,
                    update_fugacities=equilibrium_defined,
                )

    def after_nonlinear_convergence(self) -> None:
        """Progresses phase properties in time, if they are surrogate factories.

        Phase properties expected in the accumulation term (time-derivative) include
        density and specific enthalpy.

        The progression is performed after the super-call.

        """
        assert isinstance(self, pp.SolutionStrategy), (
            "This is a mixin. Require SolutionStrategy as base."
        )
        super().after_nonlinear_convergence()  # type:ignore[safe-super]

        subdomains = self.mdg.subdomains()
        nt = self.time_step_indices.size
        for phase in self.fluid.phases:
            if isinstance(phase.density, pp.ad.SurrogateFactory):
                phase.density.progress_values_in_time(subdomains, depth=nt)
            if isinstance(phase.specific_enthalpy, pp.ad.SurrogateFactory):
                phase.specific_enthalpy.progress_values_in_time(subdomains, depth=nt)

    def initialize_previous_iterate_and_time_step_values(self) -> None:
        """Attaches to the iterate and time step initialization and copies the values
        of phase properties found at iterate index 0 to all other iterate and time step
        indices.

        This is done for all phases on all subdomains.

        While iterate indices are copied for all properties, time step indices are
        copied only for density and specific enthalpy, as they are expected in
        accumulation terms in balance equations.

        """
        assert isinstance(self, pp.SolutionStrategy), (
            "This is a mixin. Require SolutionStrategy as base."
        )
        super().initialize_previous_iterate_and_time_step_values()  # type:ignore

        ni = self.iterate_indices.size
        nt = self.time_step_indices.size
        equilibrium_defined = (
            compositional.get_local_equilibrium_condition(self) is not None
        )

        for sd in self.mdg.subdomains():
            for phase in self.fluid.phases:
                # Progress iterate values to all iterate indices.
                # NOTE need the if-checks for models where different properties are
                # modelled with mixins providing constitutive laws (not surrogate
                # operators).
                for _ in self.iterate_indices:
                    if isinstance(phase.density, pp.ad.SurrogateFactory):
                        vals = phase.density.get_values_on_grid(sd, iterate_index=0)
                        phase.density.progress_iterate_values_on_grid(
                            vals, sd, depth=ni
                        )
                    if isinstance(phase.specific_enthalpy, pp.ad.SurrogateFactory):
                        vals = phase.specific_enthalpy.get_values_on_grid(
                            sd, iterate_index=0
                        )
                        phase.specific_enthalpy.progress_iterate_values_on_grid(
                            vals, sd, depth=ni
                        )
                    if isinstance(phase.viscosity, pp.ad.SurrogateFactory):
                        vals = phase.viscosity.get_values_on_grid(sd, iterate_index=0)
                        phase.viscosity.progress_iterate_values_on_grid(
                            vals, sd, depth=ni
                        )
                    if isinstance(phase.thermal_conductivity, pp.ad.SurrogateFactory):
                        vals = phase.thermal_conductivity.get_values_on_grid(
                            sd, iterate_index=0
                        )
                        phase.thermal_conductivity.progress_iterate_values_on_grid(
                            vals, sd, depth=ni
                        )

                    if equilibrium_defined:
                        for k, comp in enumerate(phase.components):
                            phi = phase.fugacity_coefficient_of[comp]
                            if isinstance(phi, pp.ad.SurrogateFactory):
                                vals = phi.get_values_on_grid(sd, iterate_index=0)
                                phi.progress_iterate_values_on_grid(vals, sd, depth=ni)

                # Copy values to all time step indices.
                for _ in self.time_step_indices:
                    if isinstance(phase.density, pp.ad.SurrogateFactory):
                        phase.density.progress_values_in_time([sd], depth=nt)
                    if isinstance(phase.specific_enthalpy, pp.ad.SurrogateFactory):
                        phase.specific_enthalpy.progress_values_in_time([sd], depth=nt)


class SolutionStrategyExtendedFluidMassAndEnergy(
    pp.mass_and_energy_balance.SolutionStrategyFluidMassAndEnergy
):
    """Extended solution strategy for fluid mass and energy balance including an
    independent enthalpy variable.

    This solutionstrategy also equates the storage keyword for the hyperbolic
    discretization in the energy equation to the keyword of the hyperbolic
    discretization in the mass balance equations.

    This is a simple optimization step to reduce the number of upwind discretizations
    and stored matrices.

    In theory, the hyperbolic discretization for the advective flux in the energy
    equation can have its own class of discretization. But in practice it is the same as
    for the advective fluxes in various mass balances (upwinding). All are based on the
    total mass flux (Darcy).

    """

    def __init__(self, params: Optional[dict] = None) -> None:
        """Initialize the solution strategy and set the name of the enthalpy variable
        and the enthalpy keyword.

        Parameters:
            params: Model parameters, passed on to the parent class.

        """
        super().__init__(params)

        self.enthalpy_variable: str = "enthalpy"
        """Primary variable in the compositional flow model, denoting the total,
        transported (specific molar) enthalpy of the fluid."""

        self.enthalpy_keyword = self.mobility_keyword
        """Overwrites the enthalpy keyword for storing upwinding matrices for the
        advected enthalpy to be equal to the upwinding discretization for component
        mass balances."""


class SolutionStrategyCF(
    SolutionStrategyPhaseProperties,
    SolutionStrategyExtendedFluidMassAndEnergy,
):
    """Solution strategy for general compositional flow.

    The generality refers to the fluid phase properties being surrogate operators. I.e,
    they are given by some underlying EoS and their values must be computed and stored
    explicitly at several steps in the algorithm.

    It uses a mixed-in solution strategy for phase property updates and is based on the
    fully functional solution strategy for fluid mass and energy balance equations,
    including an independent fluid enthalpy variable.

    Supports the following model parameters:

    - ``'eliminate_reference_phase'``: Defaults to True. If True, the molar fraction
      and saturation of the reference phase are eliminated by unity, reducing the size
      of the system. If False, more work is required by the modeller.
    - ``'eliminate_reference_component'``: Defaults to True. If True, the overall
      fraction of the reference component is eliminated by unity, reducing the number
      of unknowns. Also, the mass balance equation for the reference component is
      removed as an equation. If False, the modeller must close the system.
    - ``'fractional_flow'``: Defaults to False. If True, the model treats the
      non-linear weights in the advective fluxes in mass and energy balances as closed
      terms on the boundary. The user must then provide values for the non-linear
      weights explicitly. It also uses fractional mobilities, instead of regular ones.
      To be used with consistently discretized diffusive parts or balance equations.
    - ``'equilibrium_type'``: Defaults to None. If the model contains an equilibrium
      part, it should be a string indicating the fixed state of the local phase
      equilibrium problem e.g., ``'p-T'``,``'p-h'``. The string can also contain other
      qualifiers providing information about the equilibrium model, for example
      ``'unified-p-h'``.

    """

    def add_nonlinear_darcy_flux_discretization(self) -> None:
        """If the fractional flow formulation is used, the nonlinear Darcy flux
        discretization is added by default for all subdomains to the update routine."""
        if is_fractional_flow(self):
            self.add_nonlinear_diffusive_flux_discretization(
                self.darcy_flux_discretization(self.mdg.subdomains()).flux(),
            )

    def add_nonlinear_fourier_flux_discretization(self) -> None:
        """Compositional flow models relay on re-discretization of the
        Fourier flux, since the thermal conductivity is presumably a nonlinear fluid
        property.

        The discretization is added by default for all subdomains to the update routine.

        """
        self.add_nonlinear_diffusive_flux_discretization(
            self.fourier_flux_discretization(self.mdg.subdomains()).flux(),
        )


# endregion


class CompositionalFlowTemplate(  # type: ignore[misc]
    ConstitutiveLawsCF,
    PrimaryEquationsCF,
    VariablesCF,
    BoundaryConditionsCF,
    InitialConditionsCF,
    SolutionStrategyCF,
    pp.ModelGeometry,
    pp.DataSavingMixin,
):
    """General class for setting up a multi-phase multi-component flow model, with
    thermodynamic properties of phases being represented as surrogate factories.

    The model can be used as a starting point to add various thermodynamic models and
    correlations (constitutive modelling).

    The primary, transportable variables are:

    - pressure
    - specific enthalpy of the mixture
    - overall fractions per independent component
    - tracer fractions for pure transport without equilibrium (if any)

    The secondary, local variables are:

    - saturations per independent phase
    - phase fractions per independent phase (if any, related to equilibrium formulation)
    - fractions of components in phases (extended or partial)
    - temperature

    The primary block of equations consists of:

    - pressure equation / transport of total mass
    - energy balance / transport of total energy
    - transport equations for each independent component

    The secondary block of equations must be provided using constitutive relations or an
    equilibrium model for the fluid.

    Important:
        This model is not runable. It is a skeleton for non-isothermal compositional
        flow. To close it, constitutive modelling is required.

    Note:
        The model inherits the md-treatment of Darcy flux, advective enthalpy flux and
        Fourier flux. Some interface variables and interface equations are introduced
        there. They are treated as secondary equations and variables.

    """


class CompositionalFractionalFlowTemplate(  # type: ignore[misc]
    ConstitutiveLawsCF,
    PrimaryEquationsCFF,
    VariablesCF,
    BoundaryConditionsCFF,
    InitialConditionsCF,
    SolutionStrategyCF,
    pp.ModelGeometry,
    pp.DataSavingMixin,
):
    """Similar to :class:`CompositionalFlowTemplate`, with the difference being the
    mixed-in BC values class.

    Fractional flow offer the possibility to provide non-linear terms in advective
    fluxes explicitely, without evaluating phase properties. This functionality is given
    by :class:`BoundaryConditionsFractionalFlow`.

    Correspondingly, this is a skeleton model. It is not runable and requires
    constitutive modelling from the user's side.

    """


class ElementMassBalanceEquations(pp.BalanceEquation):
    """Mixed-dimensional balance of mass/moles in a fluid mixture for present elements.

    Since fluid fractions per independent element are unknowns, the model requires
    additional transport equations to close the system.

    This equation is defined on all subdomains. Due to a single pressure and interface
    flux variable, there is no need for additional equations as is the case in the
    pressure equation. The interface flux for individual elements is computed using
    the total interface flux provided by the pressure equation, a respective weight and
    upwind-coupling discretization.

    Important:
        The element mass balance equations expect the total mass balance (pressure
        equation) to be part of the system. That equation defines interface fluxes
        between subdomains, which are used by the present class to advect components.

        Also, this class relies on the Upwind discretization implemented there,
        especially on the definition of the boundary faces as either Neumann-type or
        Dirichlet-type. This is for memory and sanity reasons. The alternative would be
        to give every element mass balance the opportunity to define the advective
        flux on the boundary (not supported).

        In any case, the total fluid flux on the boundary is the sum of each element
        flux on the boundary (advection). For this reason, this class overrides the
        representation of the total mass flux on the boundary given by
        :class:`~porepy.models.fluid_mass_balance.FluidMassBalanceEquations.
        boundary_fluid_flux`.

    """

    porosity: Callable[[list[pp.Grid]], pp.ad.Operator]
    """See :class:`ConstitutiveLawsSolidSkeletonCF`."""

    advective_flux: Callable[
        [
            list[pp.Grid],
            pp.ad.Operator,
            pp.ad.UpwindAd,
            pp.ad.Operator,
            Optional[Callable[[list[pp.MortarGrid]], pp.ad.Operator]],
        ],
        pp.ad.Operator,
    ]
    """See :class:`~porepy.models.constitutive_laws.AdvectiveFlux`."""
    interface_advective_flux: Callable[
        [list[pp.MortarGrid], pp.ad.Operator, pp.ad.UpwindCouplingAd], pp.ad.Operator
    ]
    """See :class:`~porepy.models.constitutive_laws.AdvectiveFlux`."""
    well_advective_flux: Callable[
        [list[pp.MortarGrid], pp.ad.Operator, pp.ad.UpwindCouplingAd], pp.ad.Operator
    ]
    """See :class:`~porepy.models.constitutive_laws.AdvectiveFlux`."""

    fractional_component_mass_mobility: Callable[
        [pp.Component, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""
    component_mass_mobility: Callable[
        [pp.Component, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""

    element_mass_mobility: Callable[
        [pp.Element, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""

    fractional_element_mass_mobility: Callable[
        [pp.Element, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""

    mobility_discretization: Callable[[list[pp.Grid]], pp.ad.UpwindAd]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""
    interface_mobility_discretization: Callable[
        [list[pp.MortarGrid]], pp.ad.UpwindCouplingAd
    ]
    """See :class:`~porepy.models.fluid_property_library.FluidMobility`."""

    bc_type_fluid_flux: Callable[[pp.Grid], pp.BoundaryCondition]
    """See :class:`~porepy.models.fluid_mass_balance.BoundaryConditionsSinglePhaseFlow`.
    """

    bc_data_fractional_flow_component_key: Callable[[pp.Component], str]
    """See :class:`BoundaryConditionsFractionalFlow`."""

    bc_data_fractional_flow_element_key: Callable[[pp.Element], str]
    """See :class:`BoundaryConditionsFractionalFlow`."""

    bc_data_element_flux_key: Callable[[pp.Element], str]
    """See :class:`BoundaryConditionsMulticomponent`."""

    has_independent_fraction: Callable[[pp.Component], bool]
    """Provided by mixin for compositional variables."""

    has_independent_fluid_fraction: Callable[[pp.Element], bool]
    """Provided by mixin for compositional variables."""

    subdomains_to_well_interfaces: Callable[[list[pp.Grid]], list[pp.MortarGrid]]


    def _element_mass_balance_equation_name(self, element: pp.Element) -> str:
        """Method returning a name to be given to the mass balance equation of an
        element."""
        return f"element_mass_balance_equation_{element.name}"

    def element_mass_balance_equation_names(self) -> list[str]:
        """Returns the names of mass balance equations set by this class,
        which are primary PDEs on all subdomains for each independent element of the fluid.
        """
        return [
            self._element_mass_balance_equation_name(element)
            for element in self.fluid.elements
            if self.has_independent_fluid_fraction(element)
        ]

    def set_equations(self) -> None:
        """Set the equations for the mass balance problem.

        A mass balance equation is set for all independent elements on all subdomains.

        """
        super().set_equations()

        subdomains = self.mdg.subdomains()

        for element in self.fluid.elements:
            if (
                self.has_independent_fluid_fraction(element)
                and self.fluid.enable_chemical_equilibrium
            ):
                sd_eq = self.element_mass_balance_equation(element, subdomains)
                self.equation_system.set_equation(sd_eq)

    def element_mass_balance_equation(
        self, element: pp.Element, subdomains: list[pp.Grid]
    ) -> pp.ad.Operator:
        """Mass balance equation for subdomains for a given element.

        Parameters:
            element: An element in the :attr:`fluid`.
            subdomains: List of subdomains.

        Returns:
            Operator representing the mass balance equation.

        """
        # Assemble the terms of the mass balance equation.
        accumulation = self.volume_integral(
            self.element_mass(element, subdomains), subdomains, dim=1
        )
        flux = self.element_flux(element, subdomains)
        source = self.element_source(element, subdomains)

        # Feed the terms to the general balance equation method.
        eq = self.balance_equation(subdomains, accumulation, flux, source, dim=1)
        eq.set_name(self._element_mass_balance_equation_name(element))
        return eq

    def element_mass(
        self, element: pp.Element, subdomains: list[pp.Grid]
    ) -> pp.ad.Operator:
        r"""Returns the accumulation term in an ``element``'s mass balance equation
        using the :attr:`~porepy.compositional.base.FluidMixture.density` of the fluid
        mixture and the component's
        :attr:`~porepy.compositional.base.Element.fluid_fraction`

        .. math::

            \Phi \rho \z_{\eta},

        in AD operator form on the given ``subdomains``.

        Parameters:
            element: An element in the :attr:`fluid`.
            subdomains: A list of subdomains on which above operator is called.

        Returns:
            Above expression in AD operator form.

        """
        mass_density = (
            self.total_molar_concentration(subdomains)
            * element.fluid_fraction(subdomains)
            * self.fluid.element_density_ratio(subdomains)
        )
        mass_density.set_name(f"element_mass_{element.name}")
        return mass_density

    def advection_weight_element_mass_balance(
        self, element: pp.Element, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """The non-linear weight in the advective element flux.

        In the standard formulation, this term represents the mass of the element,
        advected by the Darcy flux. The advected quantity then has the physical
        dimensions [kg * m^(-3) * Pa^(-1) * s^(-1)].


        Parameters:
            element: An element in the :attr:`fluid`.
            domains: A list of subdomains or boundaries on which the operator is called.

        Returns:
            The non-linear weight in AD operator form.

        """

        op: pp.ad.Operator | pp.ad.TimeDependentDenseArray

        if is_fractional_flow(self) and all(
            [isinstance(g, pp.BoundaryGrid) for g in domains]
        ):
            op = self.create_boundary_operator(
                self.bc_data_fractional_flow_element_key(element),
                cast(Sequence[pp.BoundaryGrid], domains),
            )
        elif is_fractional_flow(self):
            op = self.fractional_element_mass_mobility(element, domains)
        else:
            op = self.element_mass_mobility(element, domains)

        return op

    def element_flux(
        self, element: pp.Element, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """The advective flux for the element mass balance equation.

        Can be called on the boundary to obtain a representation of user-given Neumann
        data.

        See Also:
            :meth:`advection_weight_element_mass_balance`

        Parameters:
            element: An element in the :attr:`fluid`.
            domains: A list of subdomains or boundaries on which the operator is called.

        Returns:
            If called with boundary grids, the Neumann data for the mass flux are
            returned wrapped in a dense array.

            If called with subdomains, the complete flux (including BC operators) is
            returned as an AD operator.

        """
        if len(domains) == 0 or all(isinstance(d, pp.BoundaryGrid) for d in domains):
            if is_fractional_flow(self):
                return self.advection_weight_element_mass_balance(
                    element, domains
                ) * self.darcy_flux(domains)
            else:
                return self.create_boundary_operator(
                    self.bc_data_element_flux_key(element),
                    cast(Sequence[pp.BoundaryGrid], domains),
                )

        # Verify that the domains are subdomains.
        if not all(isinstance(d, pp.Grid) for d in domains):
            raise ValueError("Domains must consist entirely of subdomains.")
        domains = cast(list[pp.Grid], domains)

        flux = self.advective_flux(
            domains,
            self.advection_weight_element_mass_balance(element, domains),
            self.mobility_discretization(domains),
            self.boundary_element_flux(element, domains),
            cast(
                Callable[[list[pp.MortarGrid]], pp.ad.Operator],
                partial(self.interface_element_flux, element),
            ),
        )
        flux.set_name(f"element_flux_{element.name}")
        return flux

    def boundary_element_flux(
        self, element: pp.Element, domains: Sequence[pp.Grid]
    ) -> pp.ad.Operator:
        """
        Parameters:
            element: An element in the :attr:`fluid`.

        Returns:
            An operator representing the combined BC data for the advective flux on the
            boundary
            (see :class:`~porepy.models.boundary_condition.BoundaryConditionMixin`).

        """
        return self._combine_boundary_operators(  # type: ignore[call-arg]
            subdomains=domains,
            dirichlet_operator=cast(
                Callable[[Sequence[pp.BoundaryGrid]], pp.ad.Operator],
                partial(self.advection_weight_element_mass_balance, element),
            ),
            neumann_operator=cast(
                Callable[[Sequence[pp.BoundaryGrid]], pp.ad.Operator],
                partial(self.element_flux, element),
            ),
            robin_operator=None,
            bc_type=self.bc_type_fluid_flux,
            name=f"bc_values_element_flux_{element.name}",
        )

    def boundary_fluid_flux(self, subdomains: Sequence[pp.Grid]) -> pp.ad.Operator:
        """Overrides the total fluid flux on the boundary in the pressure equation for
        consistency.

        In the multi-component case, an in/out-flux of mass can be provided for
        individual components. In this case though, the total flux accross the boundary
        is not a quantity which can be given independently. The total flux is given
        consistently by summing over individual component mass fluxes crossing the
        boundary. The respective term on the boundary in the total mass balance equation
        is hence not an explicit term, but implicitly computed. For this reason,
        :class:`~porepy.models.fluid_mass_balance.FluidMassBalanceEquations.
        boundary_fluid_flux` needs to be overridden.

        Important:
            When combining equation classes into a collective mixin, this class must be
            above the total mass balance for the override to hold.

        Parameters:
            subdomains: A list of subdomains.

        Returns:
            The total fluid flux accross the boundaries corresponding to ``subdomains``,
            given as a sum of fluxes accross boundaries of individual components.

        """
        return pp.ad.sum_operator_list(
            [
                self.boundary_element_flux(element, subdomains)
                for element in self.fluid.elements
            ],
            "bc_values_total_fluid_flux",
        )

    def interface_element_flux(
        self, element: pp.Element, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.Operator:
        """Interface element flux using an interface darcy flux and
        :meth:`advection_weight_element_mass_balance`.

        See Also:
            :attr:`interface_advective_flux`

        Parameters:
            element: An element in the :attr:`fluid`.
            interfaces: A list of mortar grids in the :attr:`mdg` grid.

        Returns:
            The interface flux of mass corresponding to the given element.

        """
        subdomains = self.interfaces_to_subdomains(interfaces)
        discr = self.interface_mobility_discretization(interfaces)
        weight = self.advection_weight_element_mass_balance(element, subdomains)
        flux: pp.ad.Operator = self.interface_advective_flux(interfaces, weight, discr)
        flux.set_name(f"interface_element_flux_{element.name}")
        return flux

    def well_element_flux(
        self, element: pp.Element, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.Operator:
        """Well element flux using a the well flux and
        :meth:`advection_weight_element_mass_balance`.

        See Also:
            :attr:`well_advective_flux`

        Parameters:
            element: An element in the :attr:`fluid`.
            interfaces: A list of mortar grids in the :attr:`mdg` grid.

        Returns:
            The well flux of mass corresponding to the given element.

        """
        subdomains = self.interfaces_to_subdomains(interfaces)
        discr = self.interface_mobility_discretization(interfaces)
        weight = self.advection_weight_element_mass_balance(element, subdomains)
        flux: pp.ad.Operator = self.well_advective_flux(interfaces, weight, discr)
        flux.set_name(f"well_element_flux_{element.name}")
        return flux

    def element_source(
        self, element: pp.Element, subdomains: list[pp.Grid]
    ) -> pp.ad.Operator:
        """Source term in an element's mass balance equation.

        Analogous to
        :meth:`~porepy.models.fluid_mass_balance.FluidMassBalanceEquations.fluid_source`
        , but using :meth:`interface_element_flux` and :meth:`well_element_flux` to
        obtain the correct element flux accross
        interfaces.

        Parameters:
            element: An element in the :attr:`fluid`.
            subdomains: A list of subdomains in the :attr:`mdg`.

        Returns:
            The base method returns the sources corresponding to the fluxes in the
            mixed-dimensional setting.

        """
        # Interdimensional fluxes manifest as source terms in lower-dimensional
        # subdomains.
        interfaces = self.subdomains_to_interfaces(subdomains, [1])
        #well_interfaces = self.subdomains_to_interfaces(subdomains, [2])
        well_interfaces = self.subdomains_to_well_interfaces(subdomains)
        well_subdomains = self.interfaces_to_subdomains(well_interfaces)
        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces)
        well_projection = pp.ad.MortarProjections(
            self.mdg, well_subdomains, well_interfaces
        )
        subdomain_projection = pp.ad.SubdomainProjections(self.mdg.subdomains())
        source = projection.mortar_to_secondary_int() @ self.interface_element_flux(
            element, interfaces
        )
        source.set_name(f"interface_element_flux_source_{element.name}")
        well_fluxes = (
            well_projection.mortar_to_secondary_int()
            @ self.well_element_flux(element, well_interfaces)
            - well_projection.mortar_to_primary_int()
            @ self.well_element_flux(element, well_interfaces)
        )
        well_fluxes.set_name(f"well_element_flux_source_{element.name}")
        source += subdomain_projection.cell_restriction(subdomains) @ (
            subdomain_projection.cell_prolongation(well_subdomains) @ well_fluxes
        )
        return source
