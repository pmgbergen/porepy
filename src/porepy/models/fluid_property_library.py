"""Module containing some constant heuristic fluid property implementations and
the mixin :class:`FluidMobility`, which is required in all flow & transport problems.

Most of the laws implemented here are meant for 1-phase, 1-component mixtures, using
some fluid component stored in the fluid's reference component and have an analytical
expression which can be handled by PorePy's AD framework.

Note:
    In order to override default implementations of fluid properties in
    :class:`~porepy.compositional.compositional_mixins.FluidMixin`, the classes hererin
    must be mixed into the model *before* the fluid mixin.

    .. code::python

        class MyModel(
            # ...
            ConstitutiveLawFromFluidLibrary,
            # ...
            FluidMixin,
            # ...
        )

    E.g., Python must find :meth:`FluidDensityFromPressure.density_of_phase` before
    it finds the default
    :meth:`porepy.compositional.compositional_mixins.FluidMixin.density_of_phase`.

"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Callable, List, Literal, Sequence, Union, cast
from porepy.compositional._core import PhysicalState
import numpy as np

import porepy as pp
from porepy.numerics.ad import OperatorSpace

__all__ = [
    "FluidDensityFromPressure",
    "FluidDensityFromTemperature",
    "FluidDensityFromPressureAndTemperature",
    "FluidMobility",
    "FluidBuoyancy",
    "ConstantViscosity",
    "ConstantFluidThermalConductivity",
    "FluidEnthalpyFromTemperature",
    "FluidMobilityReactiveTransport",
]

Scalar = pp.ad.Scalar

if TYPE_CHECKING:
    ExtendedDomainFunctionType = pp.ExtendedDomainFunctionType


class FluidDensityFromPressure(pp.PorePyModel):
    """Fluid density as a function of pressure for a single-phase, single-component
    fluid."""

    def fluid_compressibility(self, subdomains: Sequence[pp.Grid]) -> pp.ad.Operator:
        """Constant compressibility [Pa^-1] taken from the reference component of the
        fluid.

        Parameters:
            subdomains: List of subdomain grids. Not used in this implementation, but
                included for compatibility with other implementations.

        Returns:
            The fluid constant wrapped as an AD Scalar.

        """
        return Scalar(
            self.fluid.reference_component.compressibility,
            "fluid_compressibility",
            domains=subdomains,
        )

    def density_of_phase(self, phase: pp.Phase) -> ExtendedDomainFunctionType:
        """Mixin method for :class:`~porepy.compositional.compositional_mixins.
        FluidMixin` to provide a density exponential law for the fluid's phase.

        .. math::
            \\rho = \\rho_0 \\exp \\left[ c_p \\left(p - p_0\\right) \\right]

        The reference density and the compressibility are taken from the material
        constants of the reference component, while the reference pressure is accessible
        by mixin; a typical implementation will provide this in a variable class.

        Parameters:
            phase: The single fluid phase.

        Returns:
            A function representing above expression on some domains.

        """

        def rho(domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
            rho_ref = Scalar(
                self.fluid.reference_component.density,
                "reference_fluid_density",
                domains=domains,
            )
            rho_ = rho_ref * self.pressure_exponential(cast(list[pp.Grid], domains))
            rho_.set_name("fluid_density_from_pressure")
            return rho_

        return rho

    def pressure_exponential(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        """Exponential term in the fluid density as a function of pressure.

        Extracted as a separate method to allow for easier combination with temperature
        dependent fluid density.

        The perturbation is measured relative to the thermodynamic state values.

        Parameters:
            subdomains: List of subdomain grids.

        Returns:
            Exponential term in the fluid density as a function of pressure.

        """
        domain_and_range = OperatorSpace.from_domains(subdomains)

        exp = pp.ad.Function(
            pp.ad.exp,
            "density_exponential",
            source=domain_and_range,
        )

        # Reference variables are defined in a variables class which is assumed to be
        # available by mixin.
        dp = self.perturbation_from_thermodynamic_state("pressure", subdomains)

        # Wrap compressibility from fluid class as matrix (left multiplication with dp).
        c = self.fluid_compressibility(subdomains)
        return exp(c * dp)

    def perturbation_from_reference(self, name: str, grids: list[pp.Grid]):
        """Perturbation of some quantity ``name`` from its reference value.

        The parameter ``name`` should be the name of a mixed-in method, returning an
        AD operator for given ``grids``.

        ``name`` should also be defined in the model's :attr:`reference_values`.

        This method calls the model method with given ``name`` on given ``grids`` to
        create an operator ``A``. It then fetches the respective reference value and
        wraps it into an AD scalar ``A_0``. The return value is an operator ``A - A_0``.

        Parameters:
            name: Name of the quantity to be perturbed from a reference value.
            grids: List of subdomain or interface grids on which the quantity is
                defined.

        Returns:
            Operator for the perturbation.

        """
        quantity = getattr(self, name)
        # This will throw an error if the attribute is not callable
        quantity_op = cast(pp.ad.Operator, quantity(grids))
        # the reference values are a data class instance storing only numbers

        if name == "pressure":
            quantity_ref = cast(
                pp.number, getattr(self.reference_variable_values, name) + 1
            )
        else:
            quantity_ref = cast(
                pp.number, getattr(self.reference_variable_values, name)
            )
        # The casting reflects the expected outcome, and is used to help linters find
        # the set_name method
        quantity_perturbed = quantity_op - pp.ad.Scalar(quantity_ref)
        quantity_perturbed.set_name(f"{name}_perturbation")
        return quantity_perturbed


class FluidDensityFromTemperature(pp.PorePyModel):
    """Fluid density as a function of temperature for a single-phase, single-component
    fluid."""

    def fluid_thermal_expansion(self, subdomains: Sequence[pp.Grid]) -> pp.ad.Operator:
        """Constant thermal expansion [K^-1] taken from the reference component of the
        fluid.

        Parameters:
            subdomains: List of subdomains. Not used, but included for consistency with
                other implementations.

        Returns:
            The constant wrapped in as an AD scalar.

        """
        val = self.fluid.reference_component.thermal_expansion
        return Scalar(val, "fluid_thermal_expansion", domains=subdomains)

    def density_of_phase(self, phase: pp.Phase) -> ExtendedDomainFunctionType:
        """Analogous to :meth:`FluidDensityFromPressure.density_of_phase`, but using
        temperature and the thermal expansion of the reference component.

        .. math::
            \\rho = \\rho_0 \\exp \\left[ - c_T \\left(T - T_0\\right) \\right]

        Parameters:
            phase: The single fluid phase.

        Returns:
            A function representing above expression on some domains.

        """

        def rho(domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
            rho_ref = Scalar(
                self.fluid.reference_component.density,
                "reference_fluid_density",
                domains=domains,
            )
            rho_ = rho_ref * self.temperature_exponential(cast(list[pp.Grid], domains))
            rho_.set_name("fluid_density")
            return rho_

        return rho

    def temperature_exponential(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        """Exponential term in the fluid density as a function of temperature.

        Extracted as a separate method to allow for easier combination with temperature
        dependent fluid density.

        The perturbation is measured relative to the thermodynamic state values.

        Parameters:
            subdomains: List of subdomain grids.

        Returns:
            Exponential term in the fluid density as a function of pressure.

        """
        domain_and_range = OperatorSpace.from_domains(subdomains)
        exp = pp.ad.Function(
            pp.ad.exp,
            "density_exponential",
            source=domain_and_range,
        )

        # Reference variables are defined in a variables class which is assumed to be
        # available by mixin.
        dtemp = self.perturbation_from_thermodynamic_state("temperature", subdomains)
        c = self.fluid_thermal_expansion(subdomains)
        return exp(Scalar(-1) * c * dtemp)


class FluidDensityFromPressureAndTemperature(
    FluidDensityFromPressure, FluidDensityFromTemperature
):
    """Fluid density which is a function of pressure and temperature, for a single-phase
    single-component fluid."""

    def density_of_phase(self, phase: pp.Phase) -> ExtendedDomainFunctionType:
        """Returns a combination of the laws in the parent class methods:

        .. math::
            \\rho = \\rho_0 \\exp \\left[ c_p \\left(p - p_0\\right)
            - c_T\\left(T - T_0\\right) \\right]

        Parameters:
            phase: The single fluid phase.

        Returns:
            A function representing above expression on some domains.

        """

        def rho(domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
            rho_ref = Scalar(
                self.fluid.reference_component.density,
                "reference_fluid_density",
                domains=domains,
            )

            rho_ = (
                rho_ref
                * self.pressure_exponential(cast(list[pp.Grid], domains))
                * self.temperature_exponential(cast(list[pp.Grid], domains))
            )
            rho_.set_name("fluid_density_from_pressure_and_temperature")
            return rho_

        return rho


class FluidMobility(pp.PorePyModel):
    """Class for fluid mobility and its discretization in flow & transport equations."""

    relative_permeability: Callable[
        [pp.Phase, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """Provided by some mixin dealing with the porous medium (work in progress).

    Only relevant in the multi-phase case.

    """

    mobility_keyword: str
    """Keyword for the discretization of the mobility. Normally provided by a mixin of
    instance :class:`~porepy.models.SolutionStrategy`.

    """

    def mobility_discretization(self, subdomains: list[pp.Grid]) -> pp.ad.UpwindAd:
        r"""Discretization of the fluid mobility.

        This includes any non-linear, scalar expression :math:`a` in front of the
        advective flux :math:`q`.

        .. math::

            -\nabla \cdot \left(a q\right).

        Parameters:
            subdomains: List of subdomains.

        Returns:
            Discretization of the fluid mobility.

        """
        return pp.ad.UpwindAd(self.mobility_keyword, subdomains)

    def interface_mobility_discretization(
        self, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.UpwindCouplingAd:
        """Discretization of the interface mobility.

        As for :meth:`mobility_discretization`, this involves any advection weight.

        Parameters:
            interfaces: List of interface grids.

        Returns:
            Discretization for the interface mobility.

        """
        return pp.ad.UpwindCouplingAd(self.mobility_keyword, interfaces)

    def total_mass_mobility(self, domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
        r"""Total mass mobility of the fluid mixture is given by

        .. math::

                \sum_j \frac{\rho_j k_r(s_j)}{\mu_j}.

        Used as a non-linear part of the diffusive tensor in the (total) mass balance
        equation.

        Note:
            In the single-phase, single-component case, this is reduced to
            :math:`\frac{\rho}{\mu}`.

        Parameters:
            domains: A list of subdomains or boundary grids.

        Returns:
            Above expression in operator form.

        """
        name = "total_mass_mobility"
        mobility = pp.ad.sum_operator_list(
            [
                phase.density(domains) * self.phase_mobility(phase, domains)
                for phase in self.fluid.phases
            ],
            name,
        )
        return mobility

    def phase_mobility(
        self, phase: pp.Phase, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Returns the mobility of a phase :math:`j`

        .. math::

            \frac{k_r(s_j)}{\mu_j}.

        Notes:
            For the single-phase case it returns simply :math:`\frac{1}{\mu}`.

        Important:
            Contrary to all other mobility methods implemented here, this one does not
            contain any mass term, it is a volumetric term. This is the term commonly
            denoted 'mobility in the literature.

        Parameters:
            phase: A phase in the fluid mixture.
            domains: A sequence of subdomains or boundary grids.

        Returns:
            Above expression in operator form.

        """
        # Distinguish between single-phase case and multi-phase case: Usage of rel-perm
        # makes this class compatible with single-phase models, without requiring some
        # rel-perm mixin.
        if phase.state == PhysicalState.solid:
            # Solid phase mobility is zero, but we still need to return an operator.
            mobility = pp.ad.Scalar(0.0, "solid_phase_mobility")
        else:
            if self.fluid.num_fluid_phases > 1:
                mobility = self.relative_permeability(phase, domains) / phase.viscosity(
                    domains
                )
            elif phase == self.fluid.reference_phase:
                mobility = phase.viscosity(domains) ** pp.ad.Scalar(-1.0)
        mobility.set_name(f"phase_mobility_{phase.name}")
        return mobility

    def component_mass_mobility(
        self, component: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Non-linear term in the advective flux in a component mass balance equation.

        It is obtained by summing :meth:`phase_mobility` weighed with
        :attr:`~porepy.compositional.base.Phase.partial_fraction_of` the component,
        and the phase :attr:`~porepy.compositional.base.Phase.density`,
        if the component is present in the phase.

        .. math::

                \sum_j x_{n, ij} \rho_j \frac{k_r(s_j)}{\mu_j},

        Note:
            In the single-phase, single-component case, this is reduced to
            :math:`\frac{\rho}{\mu}`.

        Parameters:
            component: A component in the fluid mixture.
            domains: A sequence of subdomains or boundary grids.

        Returns:
            Above expression in operator form.

        """
        if self.fluid.num_phases > 1 or self.fluid.num_components > 1:
            # NOTE: This method is kept as general as possible when typing the
            # signature. But the default fluid of the PorePyModel consists of
            # FluidComponent, not Component. Adding type:ignore for this reason.
            mobility = pp.ad.sum_operator_list(
                [
                    phase.partial_fraction_of[component](domains)
                    * phase.density(domains)
                    * self.phase_mobility(phase, domains)
                    for phase in self.fluid.phases
                    if component in phase  # type:ignore[operator]
                ],
            )
        # This branch is for compatibility with single-phase or single component
        # models, which do not have the complete notion of fractions.
        else:
            assert component == self.fluid.reference_component
            mobility = self.fluid.reference_phase.density(
                domains
            ) * self.phase_mobility(self.fluid.reference_phase, domains)

        mobility.set_name(f"component_mass_mobility_{component.name}")
        return mobility

    def fractional_component_mass_mobility(
        self, component: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Returns the :meth:`component_mass_mobility` divided by the
        :meth:`total_mass_mobility` for a component :math:`\eta`.

        To be used in component mass balance equations in a fractional flow model, where
        the total mobility is part of the non-linear diffusive tensor in the Darcy flux.

        .. math::

            - \nabla \cdot \left(f_{\eta} D(x) \nabla p\right),

        where the tensor :math:`D(x)` contains the total mobility.

        Parameters:
            component: A component in the fluid mixture.
            domains: A sequence of subdomains or boundary grids.

        Returns:
            The term :math:`f_{\eta}` in above expession in operator form.

        """
        frac_mob = self.component_mass_mobility(
            component, domains
        ) / self.total_mass_mobility(domains)
        frac_mob.set_name(f"fractional_component_mass_mobility_{component.name}")
        return frac_mob

    def fractional_phase_mass_mobility(
        self, phase: pp.Phase, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Returns the product of the ``phase`` density and :meth:`phase_mobility`
        divided by the :meth:`total_mass_mobility`.

        To be used in balance equations in a fractional flow model, where the total
        mobility is part of the non-linear diffusive tensor in the Darcy flux.

        I.e. for a phase :math:`\gamma`

        .. math::

            - \nabla \cdot \left(f_{\gamma} D(x) \nabla p\right),

        assuming the tensor :math:`D(x)` contains the total mobility.

        Parameters:
            phase: A phase in the fluid mixture.
            domains: A sequence of subdomains or boundary grids.

        Returns:
            The term :math:`f_{\gamma}` in above expession in operator form.

        """
        frac_mob = (
            phase.density(domains)
            * self.phase_mobility(phase, domains)
            / self.total_mass_mobility(domains)
        )
        frac_mob.set_name(f"fractional_phase_mass_mobility_{phase.name}")
        return frac_mob

    def element_mass_mobility(
        self, element: pp.Element, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Non-linear term in the advective flux in an element mass balance equation in the single-phase, multi-component case.


        .. math::

                 z_{e}^E  \frac{\rho_f^E}{\mu},


        Parameters:
            element: An element in the fluid mixture.
            domains: A sequence of subdomains or boundary grids.

        Returns:
            Above expression in operator form.

        """
        # if self.fluid.num_fluid_phases > 1:
        #     raise NotImplementedError("Not implemented!")
        # else:
        #     mobility = (
        #         self.fluid.reference_phase.density(domains)
        #         * self.phase_mobility(self.fluid.reference_phase, domains)
        #         * element.fluid_fraction(domains)
        #         * self.fluid.element_density_ratio(domains)
        #     )

        # element mobility is just a combination of component mobilities
        if self.fluid.num_fluid_phases > 1:
            raise NotImplementedError("Not implemented!")
        else:
            W = self.fluid.fluid_formula_matrix  # shape (E, C)
            species_names = self.fluid.fluid_species_names
            components = self.fluid.components

            # Map species name -> AD function
            z_funcs = {
                comp.name: self.component_mass_mobility(comp, domains)
                for comp in components
            }

            # Evaluate z_ξ(subdomains) to get a list of Operators
            try:
                z_ops = [z_funcs[name] for name in species_names]  # shape (C,)
            except KeyError as e:
                raise KeyError(
                    f"Species name '{e.args[0]}' not found in fluid components."
                )

            # Extract row for the element
            # find the row index according to element name
            try:
                element_index = self.fluid.element_names.index(element.name)
            except ValueError as e:
                raise ValueError(
                    f"Element name '{e.args[0]}' not found in fluid elements."
                )
            W_row = W[element_index, :]  # shape (C,)
            # Compute ∑_{e} ∑_{ξ} W[e, ξ] * z_ξ
            total_op = pp.ad.sum_operator_list(
                [pp.ad.Scalar(w) * z for w, z in zip(W_row, z_ops)]
            )


            # --- Ensure result is an AD operator ---
            if not isinstance(total_op, pp.ad.Operator):
                total_op = pp.ad.Scalar(total_op)

        total_op.set_name(f"element_mass_mobility_{element.name}")
        return total_op


class FluidMobilityReactiveTransport(FluidMobility):
    """Class for fluid mobility and its discretization in flow & transport equations."""

    relative_permeability: Callable[
        [pp.Phase, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """Provided by some mixin dealing with the porous medium (work in progress).

    Only relevant in the multi-phase case.

    """

    mobility_keyword: str
    """Keyword for the discretization of the mobility. Normally provided by a mixin of
    instance :class:`~porepy.models.SolutionStrategy`.

    """




    def component_mass_mobility(
        self, component: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Non-linear term in the advective flux in a component mass balance equation.

        It is obtained by summing :meth:`phase_mobility` weighed with
        :attr:`~porepy.compositional.base.Phase.partial_fraction_of` the component,
        and the phase :attr:`~porepy.compositional.base.Phase.density`,
        if the component is present in the phase.

        .. math::

                \sum_j x_{n, ij} \rho_j \frac{k_r(s_j)}{\mu_j},

        Note:
            In the single-phase, single-component case, this is reduced to
            :math:`\frac{\rho}{\mu}`.

        Parameters:
            component: A component in the fluid mixture.
            domains: A sequence of subdomains or boundary grids.

        Returns:
            Above expression in operator form.

        """
        if component in self.fluid.solid_components:
            # Solid components are immobile. Short-circuit their mobility before
            # evaluating solid-phase fractions or density: Both quantities may be
            # undefined where no mineral is present (in particular on boundaries),
            # even though the resulting advective mobility is identically zero.
            mobility = pp.ad.Scalar(0.0) * component.mineral_saturation(domains)
            mobility.set_name(f"component_mass_mobility_{component.name}")
            return mobility

        elif self.fluid.num_phases > 1 or self.fluid.num_components > 1:
            # NOTE: This method is kept as general as possible when typing the
            # signature. But the default fluid of the PorePyModel consists of
            # FluidComponent, not Component. Adding type:ignore for this reason.
            mobility = pp.ad.sum_operator_list(
                [
                    phase.partial_fraction_of[component](domains)
                    * phase.molar_density(domains)
                    * self.phase_mobility(phase, domains)
                    for phase in self.fluid.phases
                    if component in phase  # type:ignore[operator]
                ],
            )
        # This branch is for compatibility with single-phase or single component
        # models, which do not have the complete notion of fractions.
        else:
            assert component == self.fluid.reference_component
            mobility = self.fluid.reference_phase.molar_density(
                domains
            ) * self.phase_mobility(self.fluid.reference_phase, domains)

        mobility.set_name(f"component_mass_mobility_{component.name}")
        return mobility



    def total_element_mass_mobility(self, domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
        total_op = pp.ad.sum_operator_list(
            [self.element_mass_mobility(ele, domains) for ele in self.fluid.elements]
        )
        total_op.set_name("total_element_mass_mobility")
        return total_op


    def fractional_component_mass_mobility(
        self, component: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Returns the :meth:`component_mass_mobility` divided by the
        :meth:`total_mass_mobility` for a component :math:`\eta`.

        To be used in component mass balance equations in a fractional flow model, where
        the total mobility is part of the non-linear diffusive tensor in the Darcy flux.

        .. math::

            - \nabla \cdot \left(f_{\eta} D(x) \nabla p\right),

        where the tensor :math:`D(x)` contains the total mobility.

        Parameters:
            component: A component in the fluid mixture.
            domains: A sequence of subdomains or boundary grids.

        Returns:
            The term :math:`f_{\eta}` in above expession in operator form.

        """
        frac_mob = self.component_mass_mobility(
            component, domains
        ) / self.total_element_mass_mobility(domains)
        frac_mob.set_name(f"fractional_component_mass_mobility_{component.name}")
        return frac_mob


    def fractional_element_mass_mobility(
        self, element: pp.Element, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        r"""Returns the :meth:`element_mass_mobility` divided by the
        :meth:`total_element_mass_mobility` for an element :math:`E`.
        """
        frac_mob = self.element_mass_mobility(
            element, domains
        ) / self.total_element_mass_mobility(domains)
        frac_mob.set_name(f"fractional_element_mass_mobility_{element.name}")
        return frac_mob


class FluidBuoyancy(pp.PorePyModel):
    """
    Buoyancy terms and discretizations for multiphase, multicomponent flow.

    This class is based on the fixed-dimensional hybrid upwinding scheme presented in
    Bosma et al. (2022), "Smooth implicit hybrid upwinding for compositional multiphase
    flow in porous media" (CMA, 388, 114288). Here, we implement an alternate version of
    the scheme using a total mass formulation.

    The main difference in this implementation is the consistent treatment of the
    gravity term, following Starnoni et al. (2019),
    "Consistent MPFA Discretization for Flow in the Presence of Gravity"
    (WRR, 55(12), 10105–10118).

    This implementation is novel in three main aspects: non-isothermal compositional
    multiphase flow, mixed-dimensional formulation,
    and the fractional flow form of the equations.

    Mass, component mass, and energy conservation are tested in `test_buoyancy_flow.py`,
    and a benchmark against an analytical buoyancy solution is provided in
    `test_buoyancy_flow_benchmark.py`.
    """

    component_mass_mobility: Callable[
        [pp.Component, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`FluidMobility`."""

    fractional_phase_mass_mobility: Callable[
        [pp.Phase, pp.SubdomainsOrBoundaries], pp.ad.Operator
    ]
    """See :class:`FluidMobility`."""

    phase_mobility: Callable[[pp.Phase, pp.SubdomainsOrBoundaries], pp.ad.Operator]
    """See :class:`FluidMobility`."""

    darcy_flux_discretization: Callable[
        [list[pp.Grid]], pp.ad.MpfaAd
    ]  # because it contains the div(w(rho)) term
    """See :class:`~porepy.models.constitutive_laws.DarcysLaw`."""

    normal_permeability: Callable[[list[pp.MortarGrid]], pp.ad.Operator]
    """See :class:`~porepy.models.constitutive_laws.ConstantPermeability`."""

    def buoyancy_key(self, gamma: pp.Phase, delta: pp.Phase) -> str:
        """Key for subdomain buoyancy between phases gamma and delta.

        Parameters:
            gamma: The first phase.
            delta: The second phase.

        Returns:
            A unique key for the buoyancy term between the two phases. Can be used on
                subdomains.

        See also:
            :meth:`~porepy.models.fluid_property_library.FluidBuoyancy.buoyancy_intf_key`

        """
        return "buoyancy_" + gamma.name + "_" + delta.name

    def buoyant_flux_array_key(self, gamma: pp.Phase, delta: pp.Phase) -> str:
        """Key for stored buoyant flux array on subdomains.

        Parameters:
            gamma: The first phase.
            delta: The second phase.

        Returns:
            A unique key for the array of buoyancy flux between the two phases on
                subdomains.

        See also:
            :meth:`~porepy.models.fluid_property_library.FluidBuoyancy.buoyant_intf_flux_array_key`

        """
        return "buoyant_flux_" + gamma.name + "_" + delta.name

    def buoyancy_intf_key(self, gamma: pp.Phase, delta: pp.Phase) -> str:
        """Key for interface buoyancy between phases gamma and delta.

        Parameters:
            gamma: The first phase.
            delta: The second phase.

        Returns:
            A unique key for the buoyancy term between the two phases. Can be used on
                subdomains.

        See also:
            :meth:`~porepy.models.fluid_property_library.FluidBuoyancy.buoyancy_key`

        """
        return "buoyancy_intf_" + gamma.name + "_" + delta.name

    def buoyant_intf_flux_array_key(self, gamma: pp.Phase, delta: pp.Phase) -> str:
        """Key for stored buoyant flux array on interfaces.

        Parameters:
            gamma: The first phase.
            delta: The second phase.

        Returns:
            A unique key for the array of buoyancy flux between the two phases on
                interfaces.

        See also:
            :meth:`~porepy.models.fluid_property_library.FluidBuoyancy.buoyant_flux_array_key`

        """
        return "buoyant_intf_flux_" + gamma.name + "_" + delta.name

    def buoyancy_discretization(
        self, gamma: pp.Phase, delta: pp.Phase, subdomains: list[pp.Grid]
    ) -> pp.ad.UpwindAd:
        """Return upwind discretization for subdomain buoyancy term gamma↔delta.

        Parameters:
            gamma: The first phase.
            delta: The second phase.
            subdomains: The subdomains to consider for the discretization.

        Returns:
            An Upwind discretization for the buoyancy term between the two phases.

        """
        discr = pp.ad.UpwindAd(self.buoyancy_key(gamma, delta), subdomains)
        assert isinstance(discr._discretization, pp.Upwind)
        discr._discretization.flux_array_key = self.buoyant_flux_array_key(gamma, delta)
        return discr

    def interface_buoyancy_discretization(
        self, gamma: pp.Phase, delta: pp.Phase, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.UpwindCouplingAd:
        """Return upwind discretization for interface buoyancy term gamma-delta.

        Parameters:
            gamma: The first phase.
            delta: The second phase.
            interfaces: The interfaces to consider for the discretization.

        Returns:
            An Upwind discretization for the buoyancy term between the two phases.

        """
        discr = pp.ad.UpwindCouplingAd(self.buoyancy_intf_key(gamma, delta), interfaces)
        assert isinstance(discr._discretization, pp.UpwindCoupling)
        discr._discretization.flux_array_key = self.buoyant_intf_flux_array_key(
            gamma, delta
        )
        return discr

    def fractionally_weighted_density(
        self, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """Compute the fractional-flow-weighted density.

        The method computes the sum_j f_j rho_j where f_j is the fractional flow
        function for phase j.

        Parameters:
            domains: The domains to consider for the density computation.

        Returns:
            An operator representing the fractional-flow-weighted density.

        """
        overall_rho = pp.ad.sum_operator_list(
            [
                self.fractional_phase_mass_mobility(phase, domains)
                * phase.density(domains)
                for phase in self.fluid.phases
            ]
        )
        overall_rho.set_name("fractionally_weighted_density")
        return overall_rho

    def gravity_field(self, subdomains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
        """Return gravity magnitude.

        Parameters:
            subdomains: The subdomains to consider for the gravity field computation.
                Not used, but included for consistency.

        Returns:
            An operator representing the gravity field.

        """
        g_constant = pp.GRAVITY_ACCELERATION
        val = self.units.convert_units(g_constant, "m*s^-2")
        gravity_field = pp.ad.Scalar(val, domains=subdomains)
        gravity_field.set_name("gravity_field")
        return gravity_field

    def gravity_force(
        self,
        subdomains: Union[list[pp.Grid], list[pp.MortarGrid]],
        material: Literal["fluid", "solid", "bulk"],
    ) -> pp.ad.Operator:
        """Return gravity force term (fluid only if buoyancy enabled).

        Depending on the material type, the gravity force term is computed differently.
        If `material` is "fluid" and gravitational effects are not explicitly disabled
        (self.params["enable_buoyancy_effects"] is set to False), the method calculates
        the product of the fractionally weighted density with the gravity field, as a
        vector pointing in the negative third direction. If material is "solid" or
        "bulk", or gravitational effects are disabled, the method passes the calculation
        to a equally named super class.

        Parameters:
            subdomains: The domains to consider for the gravity force computation.
            material: The material for which to compute the gravity force.

        Raises:
            TypeError: If subdomains are instances of pp.MortarGrid.

        Returns:
            An Ad operator representing the gravitational force.

        """
        if material == "fluid" and self.params.get("enable_buoyancy_effects", True):
            # Narrow to list[pp.Grid] for calls needing subdomain grids, which is the
            # intended usage of this method. The listing of list[pp.MortarGrid] in the
            # method annotation is used for compatibility with equally named methods in
            # other parts of the code.
            if not all(isinstance(g, pp.Grid) for g in subdomains):
                raise TypeError(
                    "gravity_force expects only subdomain grids for "
                    "buoyancy computation."
                )
            subdomains_list = cast(list[pp.Grid], list(subdomains))

            fractionally_weighted_rho = self.fractionally_weighted_density(
                subdomains_list
            )
            e_n = self.e_i(
                subdomains_list,
                i=self.nd - 1,
                dim=self.nd,
                domain_type=pp.ad.DomainType.subdomains,
            )
            overall_gravity_flux = (
                pp.ad.Scalar(-1)
                * e_n
                @ (fractionally_weighted_rho * self.gravity_field(subdomains_list))
            )
            overall_gravity_flux.set_name("overall gravity flux")
            return overall_gravity_flux
        else:
            return super().gravity_force(subdomains, material)  # type:ignore

    def density_driven_flux(
        self, subdomains: pp.SubdomainsOrBoundaries, density_metric: pp.ad.Operator
    ) -> pp.ad.Operator:
        """Compute flux induced by density_metric * g along gravity direction.

        The density metric will be defined elsewhere, it can for instance be a measure
        of density difference between two phases.

        The gravitational flux is discretized by the vector source scheme of the Darcy
        flux discretization.

        Parameters:
            subdomains: The subdomains to consider for the density-driven flux
                computation.
            density_metric: The density metric to use in the flux computation.

        Raises:
            TypeError: If subdomains are not instances of pp.Grid.

        Returns:
            An Ad operator representing the density-driven flux.

        """
        if not all(isinstance(g, pp.Grid) for g in subdomains):
            raise TypeError("density_driven_flux expects only subdomain grids.")
        subdomains_list = cast(list[pp.Grid], list(subdomains))

        e_n = self.e_i(
            subdomains_list,
            i=self.nd - 1,
            dim=self.nd,
            domain_type=pp.ad.DomainType.subdomains,
        )
        gravity_flux = (
            pp.ad.Scalar(-1)
            * e_n
            @ (density_metric * self.gravity_field(subdomains_list))
        )

        discr: Union[pp.ad.TpfaAd, pp.ad.MpfaAd] = self.darcy_flux_discretization(
            subdomains_list
        )

        w_flux = discr.vector_source() @ gravity_flux
        w_flux.set_name("density_driven_flux_" + density_metric.name)
        return w_flux

    def interface_density_driven_flux(
        self, interfaces: list[pp.MortarGrid], density_metric: pp.ad.Operator
    ) -> pp.ad.Operator:
        """Compute interface flux induced by density_metric * g along gravity
        direction.

        The density metric is computed elsewhere and can for instance be a measure of
        density difference between two phases.

        Parameters:
            interfaces: Interfaces where the density metric is applied.
            density_metric: The density metric to use in the flux computation.

        Returns:
            An Ad operator representing the interface density-driven flux.

        """
        normals = self.outwards_internal_boundary_normals(interfaces, unitary=True)
        subdomain_neighbors = self.interfaces_to_subdomains(interfaces)

        projection = pp.ad.MortarProjections(
            self.mdg, subdomain_neighbors, interfaces, dim=self.nd
        )

        e_n = self.e_i(
            subdomain_neighbors,
            i=self.nd - 1,
            dim=self.nd,
            domain_type=pp.ad.DomainType.subdomains,
        )
        gravity_flux = (
            pp.ad.Scalar(-1)
            * e_n
            @ (density_metric * self.gravity_field(subdomain_neighbors))
        )

        intf_vector_source = projection.secondary_to_mortar_avg() @ gravity_flux

        normals_times_source = normals * intf_vector_source
        nd_to_scalar_sum = pp.ad.sum_projection_list(
            [
                e.T
                for e in self.basis(
                    interfaces, dim=self.nd, domain_type=pp.ad.DomainType.interfaces
                )
            ]
        )
        w_flux = self.volume_integral(
            self.normal_permeability(interfaces)
            * (nd_to_scalar_sum @ normals_times_source),
            interfaces,
            1,
        )
        w_flux.set_name("interface_density_driven_flux_" + density_metric.name)
        return w_flux

    @pp.ad.cached_method
    def __entity_buoyancy_flux(
        self,
        advected_gamma_quantity: pp.ad.Operator,
        gamma: pp.Phase,
        delta: pp.Phase,
        domains: pp.SubdomainsOrBoundaries,
    ) -> List[pp.ad.Operator]:
        """Helper function to compute the buoyancy flux on subdomains induced by gamma
        and delta, advecting a quantity associated to phase gamma.

        Parameters:
            advected_gamma_quantity: The quantity advected in phase gamma.
            gamma: The phase gamma.
            delta: The phase delta.
            domains: The domains over which the flux is computed.

        Raises:
            ValueError: If the domains are not subdomains.

        Returns:
            A list of Ad operators representing the buoyancy flux is phase gamma.

        """
        b_fluxes: List[pp.ad.Operator] = []
        rho_gamma = gamma.density(domains)
        rho_delta = delta.density(domains)
        w_flux_gamma_delta = self.density_driven_flux(domains, rho_gamma - rho_delta)
        f_gamma = self.fractional_phase_mass_mobility(gamma, domains)
        f_delta = self.fractional_phase_mass_mobility(delta, domains)

        # Verify that the domains are subdomains.
        if not all(isinstance(d, pp.Grid) for d in domains):
            raise ValueError("domains must consist entirely of subdomains.")
        domains = cast(list[pp.Grid], domains)

        # Discretization objects for the two phases.
        discr_gamma = self.buoyancy_discretization(gamma, delta, domains)
        discr_delta = self.buoyancy_discretization(delta, gamma, domains)

        f_gamma_upwind: pp.ad.Operator = discr_gamma.upwind() @ (
            advected_gamma_quantity * f_gamma
        )  # well-defined fractional flow on facets.
        f_delta_upwind: pp.ad.Operator = (
            discr_delta.upwind() @ f_delta
        )  # well-defined fractional flow on facets.

        b_flux_gamma_delta = (f_gamma_upwind * f_delta_upwind) * w_flux_gamma_delta
        b_fluxes.append(b_flux_gamma_delta)

        interfaces = self.subdomains_to_interfaces(domains, [1])

        if len(interfaces) != 0:
            # Get interface flux contribution.
            intf_w_flux_gamma_delta = self.interface_density_driven_flux(
                interfaces, rho_gamma - rho_delta
            )

            # Setup discretizations for interface coupling.
            intf_discr_gamma = self.interface_buoyancy_discretization(
                gamma, delta, interfaces
            )
            intf_discr_delta = self.interface_buoyancy_discretization(
                delta, gamma, interfaces
            )

            # Projections and trace operators
            mortar_projection = pp.ad.MortarProjections(
                self.mdg, domains, interfaces, dim=1
            )
            trace = pp.ad.Trace(domains)

            # Modified coupling that properly handles dimensional transition
            primary_trace = trace.trace
            mortar_avg = mortar_projection.primary_to_mortar_avg()
            secondary_to_mortar = mortar_projection.secondary_to_mortar_avg()

            # Project quantities to interface with proper upwinding for both
            # primary and secondary sides
            gamma_interface = (
                intf_discr_gamma.upwind_primary()
                @ mortar_avg
                @ primary_trace
                @ (advected_gamma_quantity * f_gamma)
                + intf_discr_gamma.upwind_secondary()
                @ secondary_to_mortar
                @ (advected_gamma_quantity * f_gamma)
            )
            delta_interface = (
                intf_discr_delta.upwind_primary() @ mortar_avg @ primary_trace @ f_delta
                + intf_discr_delta.upwind_secondary() @ secondary_to_mortar @ f_delta
            )

            # Compute interface contribution and project back to primary grid
            interface_coupling_intf = (
                gamma_interface * delta_interface
            ) * intf_w_flux_gamma_delta
            # discr_gamma.bound_transport_neu() and discr_delta.bound_transport_neu()
            # are equal, discr_gamma.bound_transport_neu() is selected to operate
            b_intf_flux_gamma_delta = (
                discr_gamma.bound_transport_neu()
                @ mortar_projection.mortar_to_primary_int()
                @ interface_coupling_intf
            )
            b_fluxes.append(b_intf_flux_gamma_delta)
        return b_fluxes

    @pp.ad.cached_method
    def __entity_buoyancy_jump(
        self,
        advected_gamma_quantity: pp.ad.Operator,
        gamma: pp.Phase,
        delta: pp.Phase,
        domains: pp.SubdomainsOrBoundaries,
    ) -> List[pp.ad.Operator]:
        """Helper function to compute the buoyancy flux jump on interfaces induced by
        gamma and delta, advecting a quantity associated to phase gamma.

        Parameters:
            advected_gamma_quantity: The quantity advected in phase gamma.
            gamma: The phase gamma.
            delta: The phase delta.
            domains: The domains over which the flux is computed.

        Raises:
            ValueError: If the domains are not subdomains.

        Returns:
            A list of Ad operators representing the buoyancy flux is phase gamma.

        """

        # Verify that the domains are subdomains.
        if not all(isinstance(d, pp.Grid) for d in domains):
            raise ValueError("domains must consist entirely of subdomains.")
        domains = cast(list[pp.Grid], domains)

        b_flux_jumps: List[pp.ad.Operator] = []
        size = sum(g.num_cells for g in domains)
        zero = pp.wrap_as_dense_ad_array(
            np.zeros(size), name="component_buoyancy_jump_zero", grids=domains
        )
        b_flux_jumps.append(zero)

        rho_gamma = gamma.density(domains)
        rho_delta = delta.density(domains)

        f_gamma = self.fractional_phase_mass_mobility(gamma, domains)
        f_delta = self.fractional_phase_mass_mobility(delta, domains)

        interfaces = self.subdomains_to_interfaces(domains, [1])
        if len(interfaces) != 0:
            # Get interface flux contribution
            intf_w_flux_gamma_delta = self.interface_density_driven_flux(
                interfaces, rho_gamma - rho_delta
            )

            # Setup discretizations for interface coupling
            intf_discr_gamma = self.interface_buoyancy_discretization(
                gamma, delta, interfaces
            )
            intf_discr_delta = self.interface_buoyancy_discretization(
                delta, gamma, interfaces
            )

            # Projections and trace operators
            mortar_projection = pp.ad.MortarProjections(
                self.mdg, domains, interfaces, dim=1
            )
            trace = pp.ad.Trace(domains)

            # Modified coupling that properly handles dimensional transition
            primary_trace = trace.trace
            mortar_avg = mortar_projection.primary_to_mortar_avg()
            secondary_to_mortar = mortar_projection.secondary_to_mortar_avg()

            # Project quantities to interface with proper upwinding for both
            # primary and secondary sides
            gamma_interface = (
                intf_discr_gamma.upwind_primary()
                @ mortar_avg
                @ primary_trace
                @ (advected_gamma_quantity * f_gamma)
                + intf_discr_gamma.upwind_secondary()
                @ secondary_to_mortar
                @ (advected_gamma_quantity * f_gamma)
            )
            delta_interface = (
                intf_discr_delta.upwind_primary() @ mortar_avg @ primary_trace @ f_delta
                + intf_discr_delta.upwind_secondary() @ secondary_to_mortar @ f_delta
            )

            # Compute interface contribution and project back to secondary grid
            interface_coupling_intf = (
                gamma_interface * delta_interface
            ) * intf_w_flux_gamma_delta
            b_flux_jump_gamma_delta = (
                mortar_projection.mortar_to_secondary_int() @ interface_coupling_intf
            )
            b_flux_jumps.append(b_flux_jump_gamma_delta)
        return b_flux_jumps

    def phase_pairs_for(self, phase: pp.Phase) -> list[tuple[pp.Phase, pp.Phase]]:
        """Get all phase pairs involving a specific phase.

        The pair is ordered so that the given phase is first.

        Parameters:
            phase: The phase for which to get the pairs.

        Returns:
            A list of ordered phase pairs (gamma, delta).

        """
        phases=[
        phase for phase in self.fluid.phases
        if phase.state != PhysicalState.solid
    ]
        if phase not in phases:
            return []
        combination_by_pairs = [
            pair for pair in list(combinations(phases, 2)) if phase in pair
        ]
        selected_pairs = []
        for pair in combination_by_pairs:
            idx = pair.index(phase)
            if idx == 0:
                phase_gamma, phase_delta = pair
            elif idx == 1:
                phase_delta, phase_gamma = pair
            else:
                continue
            selected_pairs.append((phase_gamma, phase_delta))
        return selected_pairs

    def component_buoyancy(
        self, component_xi: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """Get the buoyancy flux for a given component.

        Parameters:
            component_xi: The component for which to get the buoyancy flux.
            domains: The domains to consider for the buoyancy flux calculation.

        Returns:
            Ad operator representing the buoyancy flux for the component.

        """
        b_fluxes: List[pp.ad.Operator] = []
        b_fluxes.append(self.density_driven_flux(domains, pp.ad.Scalar(0.0)))
        for phase in self.fluid.phases:
            for pairs in self.phase_pairs_for(phase):
                gamma, delta = pairs
                chi_xi_gamma = gamma.partial_fraction_of[component_xi](domains)
                b_fluxes += self.__entity_buoyancy_flux(
                    chi_xi_gamma, gamma, delta, domains
                )
        b_flux = pp.ad.sum_operator_list(b_fluxes)
        b_flux.set_name("component_buoyancy_" + component_xi.name)
        return b_flux

    def enthalpy_buoyancy(self, domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
        """Get the buoyancy flux for specific enthalpy.

        Parameters:
            domains: The domains to consider for the buoyancy flux calculation.

        Returns:
            Ad operator representing the buoyancy flux for the specific enthalpy.

        """
        b_fluxes: List[pp.ad.Operator] = []
        b_fluxes.append(self.density_driven_flux(domains, pp.ad.Scalar(0.0)))
        for phase in self.fluid.phases:
            for pairs in self.phase_pairs_for(phase):
                gamma, delta = pairs
                h_gamma = gamma.specific_enthalpy(domains)
                b_fluxes += self.__entity_buoyancy_flux(h_gamma, gamma, delta, domains)
        b_flux = pp.ad.sum_operator_list(b_fluxes)
        b_flux.set_name("enthalpy_buoyancy")
        return b_flux

    def component_buoyancy_jump(
        self, component_xi: pp.Component, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """Get the interface jump term for component buoyancy.

        Parameters:
            component_xi: The component for which to get the interface jump term.
            domains: The domains to consider for the interface jump term calculation.

        Returns:
            Ad operator representing the interface jump term for the component.

        """
        b_fluxes: List[pp.ad.Operator] = []

        size = sum(g.num_cells for g in domains)
        zero = pp.wrap_as_dense_ad_array(
            np.zeros(size), name="component_buoyancy_jump_zero", grids=domains
        )
        b_fluxes.append(zero)
        for phase in self.fluid.phases:
            for pairs in self.phase_pairs_for(phase):
                gamma, delta = pairs
                chi_xi_gamma = gamma.partial_fraction_of[component_xi](domains)
                b_fluxes += self.__entity_buoyancy_jump(
                    chi_xi_gamma, gamma, delta, domains
                )
        b_flux = pp.ad.sum_operator_list(b_fluxes)
        b_flux.set_name("component_buoyancy_jump_" + component_xi.name)
        return b_flux

    def enthalpy_buoyancy_jump(
        self, domains: pp.SubdomainsOrBoundaries
    ) -> pp.ad.Operator:
        """Get the interface jump term for enthalpy buoyancy.

        Parameters:
            domains: The domains to consider for the interface jump term calculation.

        Returns:
            Ad operator representing the interface jump term for the enthalpy.

        """
        b_fluxes: List[pp.ad.Operator] = []
        size = sum(g.num_cells for g in domains)
        zero = pp.wrap_as_dense_ad_array(
            np.zeros(size), name="enthalpy_buoyancy_jump_zero", grids=domains
        )
        b_fluxes.append(zero)
        for phase in self.fluid.phases:
            for pairs in self.phase_pairs_for(phase):
                gamma, delta = pairs
                h_gamma = gamma.specific_enthalpy(domains)
                b_fluxes += self.__entity_buoyancy_jump(h_gamma, gamma, delta, domains)
        b_flux = pp.ad.sum_operator_list(b_fluxes)
        b_flux.set_name("enthalpy_buoyancy_jump")
        return b_flux

    def set_buoyancy_discretization_parameters(self):
        """Initialize parameter containers and zero flux arrays for buoyancy."""
        for phase_gamma in self.fluid.phases:
            for pairs in self.phase_pairs_for(phase_gamma):
                gamma, delta = pairs
                for sd, data in self.mdg.subdomains(return_data=True):
                    pp.initialize_data(data, self.buoyancy_key(gamma, delta))
                    pp.initialize_data(data, self.buoyancy_key(delta, gamma))
                    null_vals = np.zeros(sd.num_faces)
                    data[pp.PARAMETERS][self.buoyancy_key(gamma, delta)].update(
                        {self.buoyant_flux_array_key(gamma, delta): +null_vals}
                    )
                    data[pp.PARAMETERS][self.buoyancy_key(delta, gamma)].update(
                        {self.buoyant_flux_array_key(delta, gamma): -null_vals}
                    )
                for intf, data in self.mdg.interfaces(return_data=True):
                    null_vals = np.zeros(intf.num_cells)
                    pp.initialize_data(data, self.buoyancy_intf_key(gamma, delta))
                    pp.initialize_data(data, self.buoyancy_intf_key(delta, gamma))
                    data[pp.PARAMETERS][self.buoyancy_intf_key(gamma, delta)].update(
                        {self.buoyant_intf_flux_array_key(gamma, delta): +null_vals}
                    )
                    data[pp.PARAMETERS][self.buoyancy_intf_key(delta, gamma)].update(
                        {self.buoyant_intf_flux_array_key(delta, gamma): -null_vals}
                    )

    def set_nonlinear_buoyancy_discretization(self):
        """Register nonlinear upwind discretizations for buoyancy terms."""
        for phase_gamma in self.fluid.phases:
            for pairs in self.phase_pairs_for(phase_gamma):
                gamma, delta = pairs
                self.add_nonlinear_discretization(
                    self.buoyancy_discretization(
                        gamma, delta, self.mdg.subdomains()
                    ).upwind(),
                )
                self.add_nonlinear_discretization(
                    self.buoyancy_discretization(
                        delta, gamma, self.mdg.subdomains()
                    ).upwind(),
                )
                # Coupling discretizations are separated components from the subdomain
                # ones.
                self.add_nonlinear_discretization(
                    self.interface_buoyancy_discretization(
                        gamma, delta, self.mdg.interfaces(codim=1)
                    ).upwind_primary(),
                )
                self.add_nonlinear_discretization(
                    self.interface_buoyancy_discretization(
                        gamma, delta, self.mdg.interfaces(codim=1)
                    ).upwind_secondary(),
                )
                self.add_nonlinear_discretization(
                    self.interface_buoyancy_discretization(
                        delta, gamma, self.mdg.interfaces(codim=1)
                    ).upwind_primary(),
                )
                self.add_nonlinear_discretization(
                    self.interface_buoyancy_discretization(
                        delta, gamma, self.mdg.interfaces(codim=1)
                    ).upwind_secondary(),
                )

    def update_buoyancy_driven_fluxes(self):
        """Update stored buoyancy flux arrays (subdomains and interfaces)."""
        for phase_gamma in self.fluid.phases:
            for pairs in self.phase_pairs_for(phase_gamma):
                gamma, delta = pairs

                # Compute the values for all subdomains jointly, then distribute in a
                # for-loop. This is faster evaluation inside a loop over subdomains.
                subdomains = self.mdg.subdomains()

                rho_gamma_full = gamma.density(subdomains)
                rho_delta_full = delta.density(subdomains)
                subdomain_vals = self.equation_system.evaluate(
                    self.density_driven_flux(
                        subdomains, rho_gamma_full - rho_delta_full
                    )
                )
                # Offsets for the indices of individual subdomains.
                subdomain_offsets = np.cumsum([0] + [sd.num_faces for sd in subdomains])

                for id, (sd, data) in enumerate(self.mdg.subdomains(return_data=True)):
                    sd_offset = subdomain_offsets[id]
                    vals_loc = subdomain_vals[sd_offset : sd_offset + sd.num_faces]

                    data[pp.PARAMETERS][self.buoyancy_key(gamma, delta)].update(
                        {self.buoyant_flux_array_key(gamma, delta): +vals_loc}
                    )
                    data[pp.PARAMETERS][self.buoyancy_key(delta, gamma)].update(
                        {self.buoyant_flux_array_key(delta, gamma): -vals_loc}
                    )

                # Same procedure for interfaces.
                interfaces = self.subdomains_to_interfaces(subdomains, [1])

                if len(interfaces) < 1:
                    # Shortcut for fracture-less domains.
                    continue

                interface_values = self.equation_system.evaluate(
                    self.interface_density_driven_flux(
                        interfaces, rho_gamma_full - rho_delta_full
                    )
                )
                interface_offsets = np.cumsum(
                    [0] + [intf.num_cells for intf in interfaces]
                )

                for id, (intf, data) in enumerate(
                    self.mdg.interfaces(return_data=True, codim=1)
                ):
                    intf_offset = interface_offsets[id]
                    vals_loc = interface_values[
                        intf_offset : intf_offset + intf.num_cells
                    ]

                    data[pp.PARAMETERS][self.buoyancy_intf_key(gamma, delta)].update(
                        {self.buoyant_intf_flux_array_key(gamma, delta): +vals_loc}
                    )
                    data[pp.PARAMETERS][self.buoyancy_intf_key(delta, gamma)].update(
                        {self.buoyant_intf_flux_array_key(delta, gamma): -vals_loc}
                    )


class ConstantViscosity(pp.PorePyModel):
    """Constant viscosity for a single-phase fluid."""

    def viscosity_of_phase(self, phase: pp.Phase) -> ExtendedDomainFunctionType:
        """Mixin method for :class:`~porepy.compositional.compositional_mixins.
        FluidMixin` to provide a constant viscosity for the fluid's phase.

        Parameters:
            phase: The single fluid phase.

        Returns:
            A function representing representing the constant phase viscosity on some
            domains.

        """

        def mu(domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
            return Scalar(
                self.fluid.reference_component.viscosity, "viscosity", domains=domains
            )

        return mu


class ConstantFluidThermalConductivity(pp.PorePyModel):
    """Ïmplementation of a constant thermal conductivity for a single-phase fluid."""

    def thermal_conductivity_of_phase(
        self, phase: pp.Phase
    ) -> ExtendedDomainFunctionType:
        """Mixin method for :class:`~porepy.compositional.compositional_mixins.
        FluidMixin` to provide a constant thermal conductivity for the fluid's phase.

        Parameters:
            phase: The single fluid phase.

        Returns:
            A function representing the constant phase conductivity on some domains.

        """

        def kappa(domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
            return Scalar(
                self.fluid.reference_component.thermal_conductivity,
                "fluid_thermal_conductivity",
                domains=domains,
            )

        return kappa

    def normal_thermal_conductivity(
        self, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.Operator:
        """Constant normal thermal conductivity of the fluid given by the fluid
        constants stored in the fluid's reference component.

        Using the fluid value corresponds to assuming a fluid-filled fracture.

        Parameters:
            interfaces: List of interface grids.

        Returns:
            Operator representing normal thermal conductivity on the interfaces.

        """
        # NOTE this is not really a fluid-related const. law, it is more related to
        # mixed-dimensional problems.
        val = self.fluid.reference_component.normal_thermal_conductivity
        return Scalar(val, "normal_thermal_conductivity", domains=interfaces)


class FluidEnthalpyFromTemperature(pp.PorePyModel):
    """Implementation of a linearized fluid enthalpy :math:`c(T - T_{ref})` for a
    single-phase, single-component fluid.

    It uses the specific heat capacity of the fluid's reference component as :math:`c`,
    which is constant.

    """

    def fluid_specific_heat_capacity(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        """
        Parameters:
            subdomains: List of subdomains. Not used, but included for consistency with
                other implementations.

        Returns:
            Operator representing the fluid specific heat capacity  [J/kg/K]. The value
            is picked from the constants of the reference component.

        """
        return Scalar(
            self.fluid.reference_component.specific_heat_capacity,
            "fluid_specific_heat_capacity",
            domains=subdomains,
        )

    def specific_enthalpy_of_phase(self, phase: pp.Phase) -> ExtendedDomainFunctionType:
        """Mixin method for :class:`~porepy.compositional.compositional_mixins.
        FluidMixin` to provide a linear specific enthalpy for the fluid's phase.

        .. math::

            h = c \\left(T - T_0\\right)

        Parameters:
            phase: The single fluid phase.

        Returns:
            A function representing above expression on some domains.

        """

        def h(domains: pp.SubdomainsOrBoundaries) -> pp.ad.Operator:
            c = self.fluid_specific_heat_capacity(cast(list[pp.Grid], domains))
            enthalpy = c * self.perturbation_from_thermodynamic_state(
                "temperature", cast(list[pp.Grid], domains)
            )
            enthalpy.set_name("fluid_enthalpy")
            return enthalpy

        return h
