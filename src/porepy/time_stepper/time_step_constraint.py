"""Module defines constraints that adjust the simulation time step as a feedback to
simulation behavior. Provides the base class `TimeStepConstraint` and two
implementations:
- TargetNonlinearIterations
- CourantTimeStepConstraint


"""

from abc import ABC, abstractmethod

import numpy as np

import porepy as pp

__all__ = [
    "TimeStepConstraint",
    "TargetNonlinearIterations",
    "CourantTimeStepConstraint",
    "CannotRecomputeTimeStep",
]


class TimeStepConstraint(ABC):
    @abstractmethod
    def suggest_dt(self, dt: float, context: dict) -> float:
        """The constraint suggests the maximum dt permitted for the next time step.

        In other words, for the returned `dt_new` the permitted time step range is
        `(0, dt_new]`.

        Parameters:
            dt: The time step magnitude that was used for the current time step attempt.
            context: Simulation context to make the adjustment based on. Implementations
                define what they expect to see in this dictionary.

        Returns:
            `dt_new`.

        """


class CannotRecomputeTimeStep(Exception):
    """Exception thrown by TimeSchedulerBase.compute_next_time_step if it is impossible
    to adjust the time step and the simulation should be stopped.

    """


class TargetNonlinearIterations(TimeStepConstraint):
    """Increases / decreases dt if the number of nonlinear solver iterations is below
    `iter_min` / above `iter_max`, respectively.

    Expects "nonlinear_solver_status" (:class:`pp.solvers.NonlinearSolverStatus`),
    "t_snap" and "dt_min" in context.

    If dt is to be decreased due to failure and it is about to become smaller than
    `dt_min`, it will first decrease it to `dt_min`. If the attempt with dt = dt_min
    fails, it will decrease dt below `dt_min`, which will force the TimeScheduler to
    stop the simulation.

    Parameters:
        iter_min: Left bound of the nonlinear solver's desired iterations range.
        iter_max: Right bound of the nonlinear solver's desired iterations range.
        increase_factor: How much to increase dt if iterations are below `iter_min`.
        decrease_factor: How much to decrease dt if iterations are above `iter_max`.

    """

    def __init__(
        self,
        iter_min: int = 4,
        iter_max: int = 7,
        increase_factor: float = 1.3,
        decrease_factor: float = 0.7,
        retry_factor: float = 0.5,
    ) -> None:
        if iter_min > iter_max:
            raise ValueError(
                f"Incorrect optimal iteration range: [{iter_min, {iter_max}}]."
            )
        self.iter_min = iter_min
        """Left bound of the nonlinear solver's desired iterations range."""
        self.iter_max = iter_max
        """Right bound of the nonlinear solver's desired iterations range."""
        if (
            not (increase_factor >= 1)
            or not (0 < decrease_factor <= 1)
            or not (0 < retry_factor < 1)
        ):
            raise ValueError(
                f"Incorrect adjustment factors: {increase_factor = }, "
                f"{decrease_factor = }, {retry_factor = }."
            )
        self.increase_factor = increase_factor
        """How much to increase dt if iterations are below `iter_min`."""
        self.decrease_factor = decrease_factor
        """How much to decrease dt if iterations are above `iter_max`."""
        self.retry_factor = retry_factor
        """How much to decrease dt if the nonlinear solver failed."""

    def suggest_dt(self, dt: float, context: dict) -> float:
        status = context.get("nonlinear_solver_status")
        if not isinstance(status, pp.solvers.NonlinearSolverStatus):
            raise ValueError(
                "TargetNonlinearIterations requires 'nonlinear_solver_status' in "
                "context."
            )
        dt_min = context.get("dt_min")
        if not isinstance(dt_min, (int, float)):
            raise ValueError("TargetNonlinearIterations requires 'dt_min' in context.")
        t_snap = context.get("t_snap")
        if not isinstance(t_snap, (int, float)):
            raise ValueError("TargetNonlinearIterations requires 't_snap' in context.")

        if status.is_converged():
            num_iter = status.number_of_iterations()
            if num_iter <= self.iter_min:
                return dt * self.increase_factor
            elif num_iter >= self.iter_max:
                # Decrease dt, but not below dt_min.
                return max(dt * self.decrease_factor, dt_min)
            else:
                return dt
        else:
            # See the class docstring. It will first decrease to dt_min, and only if it
            # failed will decrease below it.
            if abs(dt - dt_min) < t_snap:
                # Dt equals to dt_min. Decrease below it.
                return dt * self.retry_factor
            # Decrease dt but not smaller than dt_min.
            return max(dt * self.retry_factor, dt_min)


class CourantTimeStepConstraint(TimeStepConstraint):
    """Adjust dt to follow the provided target CFL = max(v) * dt / min(x), where v is
    the fluid velocity and x is the cell diameter.

    Expects "model" (:class:`pp.PorePyModel`) in context.

    Developer note: This is experimental and was not tested in practical simulations.
    Use with caution. Among other potential issues, the current implementation assumes
    constant viscosity.

    Parameters:
        target_cfl: Target dimensionless value.
        atol: Velocity tolerance, below treated as zero.

    """

    def __init__(self, target_cfl: float = 1.0, atol: float = 1e-10) -> None:
        self.target_cfl = target_cfl
        """Target dimensionless value."""
        self.atol = atol
        """Velocity tolerance, below treated as zero."""

    def suggest_dt(self, dt: float, context: dict) -> float:
        model = context.get("model", None)
        if not isinstance(model, pp.SolutionStrategy):
            raise ValueError("CourantTimeStepConstraint requires 'model' in context.")

        if len(model.fluid.phases) != 1 or len(model.fluid.components) != 1:
            raise NotImplementedError(
                "CourantTimeStepConstraint is not thought through for multicomponent "
                "fluids. Ensure its implementation is correct before using it."
            )

        # The maxima below are taken over the local grids only.
        assert model.mdg.comm.size == 1, (
            "CourantTimeStepConstraint works only in the sequential case."
        )

        dt = float("inf")
        for subdomain in model.mdg.subdomains():
            domains = [subdomain]
            v_op = model.darcy_flux(domains)
            flux = abs(model.equation_system.evaluate(v_op))
            v = float(np.max(flux, initial=-np.inf))
            # As darcy_flux docstring suggests, its unit is [m^2 / s], because it is not
            # scaled by the mobility term. Dividing it by the fluid viscosity ensures
            # the right unit for a single-phase problem.
            v /= model.fluid.components[0].viscosity

            if v < self.atol:
                # Velocity is zero in this subdomain, not applying constraint.
                continue
            # The largest cell diameter of the subdomain.
            diameters = (
                subdomain.cell_diameters() if subdomain.num_cells else np.zeros(0)
            )
            x = float(np.max(diameters, initial=-np.inf))
            dt = min(dt, self.target_cfl * x / v)
        return dt
