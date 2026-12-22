# mypy: disable-error-code="override"
# Explained in the module docstring.
"""Collection of objects and functions related to convergence checking.

This includes:
- Status classes for simulation and convergence.
- Information classes for convergence.
- Base convergence criterion classes.
- Absolute and relative convergence criteria for nonlinear problems.
- Divergence criteria for detecting divergence.

Note on mypy ignore:

Criteria need different arguments: for example, ``MaxIterationsCriterion`` needs
``num_iterations``, and ``RelativeDivergenceCriterion`` needs ``reference``. Each
criterion declares the keyword-only arguments it requires and ignores the rest
through ``**kwargs``. The abstract base classes ``ConvergenceCriterion`` and
``DivergenceCriterion`` therefore accept arbitrary keyword arguments, which
deliberately breaks the Liskov Substitution Principle, and mypy's ``override``
check is disabled for this module for this reason.

The alternative is to pass a single dict or data structure and validate it by hand
in every criterion, raising errors for missing entries. That would behave the same
way, so we delegate the validation to the Python interpreter: a missing required
keyword raises a ``TypeError``.

"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from copy import copy
from enum import StrEnum
from typing import cast

import numpy as np

import porepy as pp

logger = logging.getLogger(__name__)

__all__ = [
    "ConvergenceStatus",
    "ConvergenceStatusCollection",
    "ConvergenceStatusHistory",
    "ConvergenceInfo",
    "ConvergenceInfoCollection",
    "ConvergenceInfoHistory",
    "ConvergenceCriterion",
    "DivergenceCriterion",
    "ConvergenceCriteria",
    "DivergenceCriteria",
    "NanDivergenceCriterion",
    "AbsoluteCriterion",
    "AbsoluteConvergenceCriterion",
    "AbsoluteDivergenceCriterion",
    "RelativeCriterion",
    "RelativeConvergenceCriterion",
    "RelativeDivergenceCriterion",
    "CombinedCriterion",
    "CombinedConvergenceCriterion",
    "CombinedDivergenceCriterion",
    "IncrementBasedNanCriterion",
    "ResidualBasedNanCriterion",
    "IncrementBasedAbsoluteDivergenceCriterion",
    "ResidualBasedAbsoluteDivergenceCriterion",
    "IncrementBasedRelativeDivergenceCriterion",
    "ResidualBasedRelativeDivergenceCriterion",
    "IncrementBasedAbsoluteCriterion",
    "IncrementBasedRelativeCriterion",
    "ResidualBasedAbsoluteCriterion",
    "ResidualBasedRelativeCriterion",
    "IncrementBasedCombinedCriterion",
    "ResidualBasedCombinedCriterion",
    "IncrementBasedCombinedDivergenceCriterion",
    "ResidualBasedCombinedDivergenceCriterion",
    "MaxIterationsCriterion",
    "assemble_default_convergence_criteria",
    "assemble_default_divergence_criteria",
]

# Status and info classes


class ConvergenceStatus(StrEnum):
    """Enumeration of potential convergence statuses."""

    CONVERGED = "converged"
    """Convergence criterion is satisfied."""
    CONTINUE_ITERATING = "continue_iterating"
    """We neither succeeded nor failed: should continue iterating."""
    FAILED = "failed"
    """Divergence criterion flags a failure: divergence, exception, iteration limit,
    etc.

    """

    def __str__(self):
        return self.value

    def is_converged(self) -> bool:
        """Check if the status indicates convergence."""
        return self == ConvergenceStatus.CONVERGED

    def is_iterating(self) -> bool:
        """Check if the status indicates neither converged nor failed."""
        return self == ConvergenceStatus.CONTINUE_ITERATING

    def is_failed(self) -> bool:
        """Check if the status indicates divergence."""
        return self == ConvergenceStatus.FAILED


class ConvergenceStatusCollection(dict[str, ConvergenceStatus]):
    """Collection of convergence statuses for a collection of criteria."""

    def is_converged(self) -> bool:
        """Check if all statuses indicate convergence."""
        return all(status.is_converged() for status in self.values())

    def is_iterating(self) -> bool:
        """Check if any status indicates not converged."""
        return any(status.is_iterating() for status in self.values())

    def is_failed(self) -> bool:
        """Check if any status indicates divergence."""
        return any(status.is_failed() for status in self.values())

    def union(
        self, other: "ConvergenceStatusCollection"
    ) -> "ConvergenceStatusCollection":
        """Union of two ConvergenceStatusCollection needing to be disjunct."""
        result = ConvergenceStatusCollection()
        assert len(set(self.keys()).intersection(other.keys())) == 0
        result.update(self)
        result.update(other)
        return result


def _make_leafs_to_list(d: dict) -> dict:
    """Auxiliary function to convert leafs of a dictionary to lists."""
    for key, value in d.items():
        if isinstance(value, dict):
            d[key] = _make_leafs_to_list(value)
        else:
            d[key] = [value]
    return d


def _recursive_append(d: dict, v: dict) -> dict:
    """Auxiliary function to recursively append dictionaries."""
    for key_v, value_v in v.items():
        if key_v not in d:
            if isinstance(value_v, dict):
                d[key_v] = _make_leafs_to_list(copy(value_v))
            else:
                d[key_v] = [copy(value_v)]
        else:
            if isinstance(d[key_v], dict):
                assert isinstance(value_v, dict)
                d[key_v] = _recursive_append(d[key_v], value_v)
            elif isinstance(d[key_v], list):
                d[key_v].append(value_v)
            else:
                assert type(d[key_v]) == type(value_v)
                d[key_v] = [d[key_v], value_v]

    return d


class ConvergenceStatusHistory(dict[str, list[ConvergenceStatus]]):
    """Collection of convergence statuses in form of nested dictionaries.

    The keys are the names of the criteria, and the values are lists of convergence
    statuses, e.g., recorded over iterations, as used in the
    :class:`pp.SolverStatistics`.

    """

    def to_str(self) -> dict:
        """Convert the convergence statuses to strings.

        Returns:
            dict[str, list[str]]: Convergence statuses as strings.

        """
        return {k: [str(s) for s in v] for k, v in self.items()}

    def append(self, status: ConvergenceStatusCollection) -> None:
        """Append another ConvergenceStatusCollection to this one.

        Parameters:
            status: Convergence statuses to append.

        """
        # Since this class inherits from dict, we should always be a dict
        # The recursive append modifies self in-place, so no reassignment needed
        _recursive_append(self, status)


ConvergenceInfo = dict[str, float]
"""Expected type for convergence information."""

ConvergenceInfoCollection = dict[str, ConvergenceInfo]
"""Collection of convergence information for a collection of criteria."""


class ConvergenceInfoHistory(dict[str, list[float] | dict[str, list[float]]]):
    """Collection of convergence information with list at the leafs."""

    def append(self, convergence_info: ConvergenceInfoCollection) -> None:
        """Append another ConvergenceInfoCollection to this one.

        Parameters:
            convergence_info: Convergence information to append.

        """
        _recursive_append(self, convergence_info)


# Base convergence criterion classes.


class ConvergenceCriterion(ABC):
    """Base class for convergence criteria."""

    @abstractmethod
    def check(self, **kwargs) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence.

        Parameters:
            **kwargs: Quantities to check for convergence. A criterion takes those that
                it needs and ignores the others.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.
            ConvergenceInfo: Information about the convergence check.

        """
        pass

    def reset(self) -> None:
        """Reset any internal state of the convergence criterion."""
        pass


class DivergenceCriterion(ABC):
    """Divergence criterion."""

    @abstractmethod
    def check(self, **kwargs) -> ConvergenceStatus:
        """Check convergence.

        Parameters:
            **kwargs: Quantities to check for convergence. A criterion takes those that
                it needs and ignores the others.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.
            float: Information about the convergence check.

        """
        pass

    def reset(self) -> None:
        """Reset any internal state of the divergence criterion."""
        pass

    def divergence_msg(self) -> str:
        """Return a message describing the divergence criterion."""
        return f"\033[91m{self.__class__.__name__} triggered divergence.\033[0m"


class ConvergenceCriteria(dict[str, ConvergenceCriterion]):
    """Collection of convergence criteria."""

    def check(
        self, **kwargs
    ) -> tuple[ConvergenceStatusCollection, ConvergenceInfoCollection]:
        """Check convergence using all criteria in the collection.

        Parameters:
            **kwargs: Quantities for the convergence checks.

        Returns:
            tuple[ConvergenceStatusCollection, dict]: Convergence statuses with the
                names of the criteria as keys, and information about the
                convergence checks (format of the values depends on used metrics).

        """
        status = ConvergenceStatusCollection()
        info = ConvergenceInfoCollection()
        for name, criterion in self.items():
            stat, inf = criterion.check(**kwargs)
            status[name] = stat
            info[name] = inf
        return status, info

    def reset(self) -> None:
        """Reset all convergence criteria in the collection."""
        for criterion in self.values():
            criterion.reset()


class DivergenceCriteria(dict[str, DivergenceCriterion]):
    """Collection of divergence criteria."""

    def check(self, **kwargs) -> ConvergenceStatusCollection:
        """Check convergence using all criteria in the collection.

        Parameters:
            **kwargs: Quantities for the divergence checks.

        Returns:
            ConvergenceStatusCollection: Divergence statuses of the non-linear iteration
                with the names of the criteria as keys.

        """
        status = ConvergenceStatusCollection()
        for name, criterion in self.items():
            status[name] = criterion.check(**kwargs)
        return status

    def reset(self) -> None:
        """Reset all divergence criteria in the collection."""
        for criterion in self.values():
            criterion.reset()


class NanDivergenceCriterion(DivergenceCriterion):
    """Divergence criterion, that checks for NaN values."""

    def check(
        self, *, model: pp.PorePyModel, value: np.ndarray, **kwargs
    ) -> ConvergenceStatus:
        """Check for NaN values in the nonlinear increment and residual.

        Parameters:
            model: The PorePy model.
            value: The value to check for NaN values.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        # MPI: All entries of the process are checked, ghosts too.
        if model.mdg.comm.any(bool(np.isnan(value).any())):
            logger.info(self.divergence_msg())
            return ConvergenceStatus.FAILED
        return ConvergenceStatus.CONVERGED


class AbsoluteCriterion:
    def __init__(
        self,
        tol: float,
        metric: pp.Metric,
    ) -> None:
        self.tol = tol
        """Tolerance for convergence - criterion in active if set to `np.inf`."""
        self.metric = metric
        """Metric to compute the convergence measure."""

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}(tol={self.tol}, "
        s += f"metric={self.metric.__class__.__name__})"
        return s


class AbsoluteConvergenceCriterion(AbsoluteCriterion, ConvergenceCriterion):
    """Absolute convergence criterion."""

    def check(
        self,
        *,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
        value: np.ndarray,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence.

        Parameters:
            model: The PorePy model.
            indexer: Describes the layout of ``value``.
            value: The value to check for convergence.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of
                the non-linear iteration and information about the convergence check.

        """
        metric_value = self.metric(value, model, indexer)
        status = (
            ConvergenceStatus.CONVERGED
            if all(v < self.tol for v in metric_value.values())
            else ConvergenceStatus.CONTINUE_ITERATING
        )
        return status, metric_value


class AbsoluteDivergenceCriterion(AbsoluteCriterion, DivergenceCriterion):
    def check(
        self,
        *,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
        value: np.ndarray,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check divergence.

        Parameters:
            model: The PorePy model.
            indexer: Describes the layout of ``value``.
            value: The value to check for divergence.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        status, _ = AbsoluteConvergenceCriterion.check(
            cast(AbsoluteConvergenceCriterion, self),
            model=model,
            indexer=indexer,
            value=value,
        )
        if status.is_iterating():
            status = ConvergenceStatus.FAILED
            logger.info(self.divergence_msg())
        elif status.is_converged():
            status = ConvergenceStatus.CONVERGED
        return status


class RelativeCriterion:
    def __init__(
        self,
        tol: float,
        metric: pp.Metric,
        reference_value: ConvergenceInfo | None = None,
    ) -> None:
        self.tol = tol
        """Tolerance for convergence - criterion in active if set to `np.inf`."""
        self.metric = metric
        """Metric to compute the convergence measure."""
        self.reference_value = reference_value
        """Reference value for relative convergence."""

    def reset(self) -> None:
        """Reset the reference value."""
        self.reference_value = None

    def set_reference_value(self, reference_value: ConvergenceInfo) -> None:
        """Set the reference value for relative convergence.

        The reference value is only set for entries of ``self.reference_value`` that are
        not already set and are non-zero in the provided reference value.

        Parameters:
            reference_value: Reference value to set.

        """
        self.reference_value = self.reference_value or {}
        assert isinstance(self.reference_value, dict)
        non_zero_reference_value = {}
        for key, val in reference_value.items():
            if self.reference_value.get(key) is None and not np.isclose(val, 0.0):
                non_zero_reference_value[key] = val
        self.reference_value.update(non_zero_reference_value)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}(tol={self.tol}, "
        s += f"metric={self.metric.__class__.__name__}, "
        if self.reference_value is not None:
            s += f"reference_value={self.reference_value})"
        else:
            s += "reference_value=None)"
        return s


class RelativeConvergenceCriterion(RelativeCriterion, ConvergenceCriterion):
    """Relative convergence criterion."""

    def check(
        self,
        *,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
        value: np.ndarray,
        reference: np.ndarray,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence.

        The criterion is checked for each entry of ``self.reference_value``
        separately, and the convergence is declared only if all entries satisfy the
        criterion.

        Parameters:
            model: The PorePy model.
            indexer: Describes the layout of ``value`` and ``reference``.
            value: The value to check for convergence.
            reference: The reference value, of the same layout as ``value``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
                non-linear iteration and information about the convergence check.

        """
        # Check if tol is np.inf - do not check convergence in this case.
        if self.tol == np.inf:
            return ConvergenceStatus.CONVERGED, {}

        # Always recompute the reference: set_reference_value only sets entries that
        # are not yet set, and skips those that are zero in the reference. Such an
        # entry must be allowed to be set later, once it becomes non-zero.
        reference_value = self.metric(reference, model, indexer)
        if reference_value is not None:
            self.set_reference_value(reference_value)

        metric_value = self.metric(value, model, indexer)
        assert isinstance(self.reference_value, dict)
        status = (
            ConvergenceStatus.CONVERGED
            if all(
                val < self.tol * (self.reference_value[key])
                for key, val in metric_value.items()
                if key in self.reference_value
            )
            else ConvergenceStatus.CONTINUE_ITERATING
        )
        relative_metric_value: ConvergenceInfo = {
            key: val / self.reference_value[key]
            for key, val in metric_value.items()
            if key in self.reference_value
        }

        return status, relative_metric_value


class RelativeDivergenceCriterion(RelativeCriterion, DivergenceCriterion):
    """Relative divergence criterion."""

    def check(
        self,
        *,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
        value: np.ndarray,
        reference: np.ndarray,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check divergence.

        If self.reference_value is a dictionary, the criterion is checked for each entry
        in this dictionary separately, and divergence is declared if any entry satisfy
        the criterion.

        Parameters:
            model: The PorePy model.
            indexer: Describes the layout of ``value`` and ``reference``.
            value: The value to check for divergence.
            reference: The reference value, of the same layout as ``value``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        status, _ = RelativeConvergenceCriterion.check(
            cast(RelativeConvergenceCriterion, self),
            model=model,
            indexer=indexer,
            value=value,
            reference=reference,
        )
        if status.is_iterating():
            status = ConvergenceStatus.FAILED
            logger.info(self.divergence_msg())
        return status


class CombinedCriterion:
    """Combined convergence criterion using both absolute and relative criteria.

    The criteria is on the form 'metric_value < atol + rtol * reference_value', where
    `atol` and `rtol` are absolute and relative tolerances, respectively.

    """

    def __init__(
        self,
        atol: float,
        rtol: float,
        metric: pp.Metric,
        reference_value: ConvergenceInfo | None = None,
    ) -> None:
        self.atol = atol
        """Absolute tolerance for convergence."""
        self.rtol = rtol
        """Relative tolerance for convergence."""
        self.metric = metric
        """Metric to compute the convergence measure."""
        self.reference_value = reference_value
        """Reference value for relative convergence."""

    def reset(self) -> None:
        """Reset the reference value."""
        self.reference_value = None

    def set_reference_value(self, reference_value: ConvergenceInfo) -> None:
        """Set the reference value for relative convergence."""
        if self.reference_value is not None:
            return
        self.reference_value = reference_value


class CombinedConvergenceCriterion(CombinedCriterion, ConvergenceCriterion):
    """Combined convergence criterion using both absolute and relative criteria.

    The criteria is on the form 'metric_value < atol + rtol * reference_value', where
    `atol` and `rtol` are absolute and relative tolerances, respectively.

    """

    def check(
        self,
        *,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
        value: np.ndarray,
        reference: np.ndarray,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence.

        The criterion is checked for each entry of ``self.reference_value``
        separately, and the convergence is declared only if all entries satisfy the
        criterion.

        Parameters:
            model: The PorePy model.
            indexer: Describes the layout of ``value`` and ``reference``.
            value: The value to check for convergence.
            reference: The reference value, of the same layout as ``value``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
                non-linear iteration and information about the convergence check.

        """
        reference_value = self.metric(reference, model, indexer)
        if reference_value is not None:
            self.set_reference_value(reference_value)

        metric_value = self.metric(value, model, indexer)
        assert isinstance(self.reference_value, dict)
        status = (
            ConvergenceStatus.CONVERGED
            if all(
                v < self.atol + self.rtol * self.reference_value[key]
                for key, v in metric_value.items()
                if key in self.reference_value
            )
            else ConvergenceStatus.CONTINUE_ITERATING
        )

        return status, metric_value


class CombinedDivergenceCriterion(CombinedCriterion, DivergenceCriterion):
    def check(
        self,
        *,
        model: pp.PorePyModel,
        indexer: pp.ad.Indexer,
        value: np.ndarray,
        reference: np.ndarray,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check divergence.

        If self.reference_value is a dictionary, the criterion is checked for each entry
        in this dictionary separately, and divergence is declared if any entry satisfy
        the criterion.

        Parameters:
            model: The PorePy model.
            indexer: Describes the layout of ``value`` and ``reference``.
            value: The value to check for divergence.
            reference: The reference value, of the same layout as ``value``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        status, _ = CombinedConvergenceCriterion.check(
            cast(CombinedConvergenceCriterion, self),
            model=model,
            indexer=indexer,
            value=value,
            reference=reference,
        )
        if status.is_iterating():
            status = ConvergenceStatus.FAILED
            logger.info(self.divergence_msg())
        return status


# Specific convergence and divergence criterion implementations.


class IncrementBasedNanCriterion(NanDivergenceCriterion):
    """NaN divergence criterion based on the increment."""

    def check(
        self,
        *,
        increment: np.ndarray,
        model: pp.PorePyModel,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check for NaN values in the increment.

        Parameters:
            increment: Nonlinear increment to check for NaN values.
            model: The PorePy model, for the communicator of its grid.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        return super().check(model=model, value=increment)


class ResidualBasedNanCriterion(NanDivergenceCriterion):
    """NaN divergence criterion based on the residual."""

    def check(
        self,
        *,
        residual: np.ndarray,
        model: pp.PorePyModel,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check for NaN values in the residual.

        Parameters:
            residual: Residual to check for NaN values.
            model: The PorePy model, for the communicator of its grid.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        return super().check(model=model, value=residual)


class IncrementBasedAbsoluteDivergenceCriterion(AbsoluteDivergenceCriterion):
    """Absolute divergence criterion based on the increment."""

    def check(
        self,
        *,
        increment: np.ndarray,
        model: pp.PorePyModel,
        increment_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check for divergence based on the increment.

        Parameters:
            increment: Nonlinear increment to check for divergence.
            model: The PorePy model.
            increment_indexer: Describes the layout of ``increment``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        return super().check(model=model, indexer=increment_indexer, value=increment)


class ResidualBasedAbsoluteDivergenceCriterion(AbsoluteDivergenceCriterion):
    """Absolute divergence criterion based on the residual."""

    def check(
        self,
        *,
        residual: np.ndarray,
        model: pp.PorePyModel,
        residual_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check for divergence based on the residual.

        Parameters:
            residual: Residual to check for divergence.
            model: The PorePy model.
            residual_indexer: Describes the layout of ``residual``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """

        return super().check(model=model, indexer=residual_indexer, value=residual)


class IncrementBasedRelativeDivergenceCriterion(RelativeDivergenceCriterion):
    """Relative divergence criterion based on the increment."""

    def check(
        self,
        *,
        increment: np.ndarray,
        reference_increment: np.ndarray,
        model: pp.PorePyModel,
        increment_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check divergence based on the increment.

        Parameters:
            increment: Nonlinear increment to check for divergence.
            reference_increment: Reference increment for relative divergence.
            model: The PorePy model.
            increment_indexer: Describes the layout of ``increment``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        return super().check(
            model=model,
            indexer=increment_indexer,
            value=increment,
            reference=reference_increment,
        )


class ResidualBasedRelativeDivergenceCriterion(RelativeDivergenceCriterion):
    """Relative divergence criterion based on the residual."""

    def check(
        self,
        *,
        residual: np.ndarray,
        reference_residual: np.ndarray,
        model: pp.PorePyModel,
        residual_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check divergence based on the residual.

        Parameters:
            residual: Residual to check for divergence.
            reference_residual: Reference residual for relative divergence.
            model: The PorePy model.
            residual_indexer: Describes the layout of ``residual``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        return super().check(
            model=model,
            indexer=residual_indexer,
            value=residual,
            reference=reference_residual,
        )


class IncrementBasedAbsoluteCriterion(AbsoluteConvergenceCriterion):
    """Absolute convergence criterion based on the increment."""

    def check(
        self,
        *,
        increment: np.ndarray,
        model: pp.PorePyModel,
        increment_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence based on the increment.

        Parameters:
            increment: Nonlinear increment to check for convergence.
            model: The PorePy model.
            increment_indexer: Describes the layout of ``increment``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
            non-linear iteration and information about the convergence check.

        """
        return super().check(model=model, indexer=increment_indexer, value=increment)


class IncrementBasedRelativeCriterion(RelativeConvergenceCriterion):
    """Relative convergence criterion based on the increment."""

    def check(
        self,
        *,
        increment: np.ndarray,
        reference_increment: np.ndarray,
        model: pp.PorePyModel,
        increment_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence based on the increment.

        Parameters:
            increment: Nonlinear increment to check for convergence.
            reference_increment: Reference increment for relative convergence.
            model: The PorePy model.
            increment_indexer: Describes the layout of ``increment``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
            non-linear iteration and information about the convergence check.

        """
        return super().check(
            model=model,
            indexer=increment_indexer,
            value=increment,
            reference=reference_increment,
        )


class ResidualBasedAbsoluteCriterion(AbsoluteConvergenceCriterion):
    """Absolute convergence criterion based on the residual."""

    def check(
        self,
        *,
        residual: np.ndarray,
        model: pp.PorePyModel,
        residual_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence based on the residual.

        Parameters:
            residual: Residual to check for convergence.
            model: The PorePy model.
            residual_indexer: Describes the layout of ``residual``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
                non-linear iteration.

        """
        return super().check(model=model, indexer=residual_indexer, value=residual)


class ResidualBasedRelativeCriterion(RelativeConvergenceCriterion):
    """Relative convergence criterion based on the residual."""

    def check(
        self,
        *,
        residual: np.ndarray,
        reference_residual: np.ndarray,
        model: pp.PorePyModel,
        residual_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence based on the residual.

        Parameters:
            residual: Residual to check for convergence.
            reference_residual: Reference residual for relative convergence.
            model: The PorePy model.
            residual_indexer: Describes the layout of ``residual``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
                non-linear iteration and information about the convergence check.

        """
        return super().check(
            model=model,
            indexer=residual_indexer,
            value=residual,
            reference=reference_residual,
        )


class IncrementBasedCombinedCriterion(CombinedConvergenceCriterion):
    """Combined convergence criterion based on the increment."""

    def check(
        self,
        *,
        increment: np.ndarray,
        reference_increment: np.ndarray,
        model: pp.PorePyModel,
        increment_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence based on the increment.

        Parameters:
            increment: Nonlinear increment to check for convergence.
            reference_increment: Reference increment for relative convergence.
            model: The PorePy model.
            increment_indexer: Describes the layout of ``increment``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
                non-linear iteration and information about the convergence check.

        """
        return super().check(
            model=model,
            indexer=increment_indexer,
            value=increment,
            reference=reference_increment,
        )


class ResidualBasedCombinedCriterion(CombinedConvergenceCriterion):
    """Combined convergence criterion based on the residual."""

    def check(
        self,
        *,
        residual: np.ndarray,
        reference_residual: np.ndarray,
        model: pp.PorePyModel,
        residual_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> tuple[ConvergenceStatus, ConvergenceInfo]:
        """Check convergence based on the residual.

        Parameters:
            residual: Residual to check for convergence.
            reference_residual: Reference residual for relative convergence.
            model: The PorePy model.
            residual_indexer: Describes the layout of ``residual``.
            **kwargs: Other quantities, not used.

        Returns:
            tuple[ConvergenceStatus, ConvergenceInfo]: Convergence status of the
                iteration and information about the convergence check.

        """
        return super().check(
            model=model,
            indexer=residual_indexer,
            value=residual,
            reference=reference_residual,
        )


class IncrementBasedCombinedDivergenceCriterion(CombinedDivergenceCriterion):
    """Combined divergence criterion based on the increment."""

    def check(
        self,
        *,
        increment: np.ndarray,
        reference_increment: np.ndarray,
        model: pp.PorePyModel,
        increment_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check divergence based on the increment.

        Parameters:
            increment: Nonlinear increment to check for divergence.
            reference_increment: Reference increment for relative divergence.
            model: The PorePy model.
            increment_indexer: Describes the layout of ``increment``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        return super().check(
            model=model,
            indexer=increment_indexer,
            value=increment,
            reference=reference_increment,
        )


class ResidualBasedCombinedDivergenceCriterion(CombinedDivergenceCriterion):
    """Combined divergence criterion based on the residual."""

    def check(
        self,
        *,
        residual: np.ndarray,
        reference_residual: np.ndarray,
        model: pp.PorePyModel,
        residual_indexer: pp.ad.Indexer,
        **kwargs,
    ) -> ConvergenceStatus:
        """Check divergence based on the residual.

        Parameters:
            residual: Residual to check for divergence.
            reference_residual: Reference residual for relative divergence.
            model: The PorePy model.
            residual_indexer: Describes the layout of ``residual``.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        return super().check(
            model=model,
            indexer=residual_indexer,
            value=residual,
            reference=reference_residual,
        )


class MaxIterationsCriterion(DivergenceCriterion):
    """Divergence criterion based on maximum number of iterations."""

    def __init__(self, max_iterations: int) -> None:
        self.max_iterations = max_iterations
        """Maximum allowed iterations (where counter starts at 0)."""

    def check(self, *, num_iterations: int, **kwargs) -> ConvergenceStatus:
        """Check if the maximum number of iterations has been reached.

        NOTE: Assume num_iterations is 1 for the first iteration, i.e.,
        it is increased at the start of the call of the iterative algorithm.

        Parameters:
            num_iterations: Current number of iterations.
            **kwargs: Other quantities, not used.

        Returns:
            ConvergenceStatus: Convergence status of the non-linear iteration.

        """
        if num_iterations >= self.max_iterations:
            logger.info(self.divergence_msg())
            return ConvergenceStatus.FAILED
        else:
            return ConvergenceStatus.CONVERGED


def check_convergence(
    convergence_criteria: ConvergenceCriteria,
    divergence_criteria: DivergenceCriteria,
    nonlinear_increment: np.ndarray,
    solution: np.ndarray,
    residual: np.ndarray,
    iteration_index: int,
    model: pp.PorePyModel,
    increment_indexer: pp.ad.Indexer,
    residual_indexer: pp.ad.Indexer,
) -> tuple[
    ConvergenceStatusCollection,
    ConvergenceStatusCollection,
    ConvergenceInfoCollection,
]:
    """A helper function that checks convergence and divergence of the model by passing
    all the parameters that convergence and divergence criteria may expect.

    Parameters:
        convergence_criteria: Convergence criteria.
        divergence_criteria: Divergence criteria.
        nonlinear_increment: Array of how much the solution values changed since the
            last convergence check.
        solution: Array of the solution values.
        residual: Array of residual values.
        iteration_index: The current iteration number of a nonlinear solver.
        model: The PorePy model.
        increment_indexer: Describes the layout of ``nonlinear_increment`` and
            ``solution``.
        residual_indexer: Describes the layout of ``residual``.

    Returns:
        Tuple containing:
            - ConvergenceStatusCollection: Status and info about convergence.
            - ConvergenceStatusCollection: Status and info about divergence.
            - ConvergenceInfoCollection: Detailed information about the
                convergence process.

    """
    # Check convergence status based on current iteration.
    convergence_status, convergence_info = convergence_criteria.check(
        increment=nonlinear_increment,
        reference_increment=solution,
        residual=residual,
        reference_residual=residual,
        model=model,
        increment_indexer=increment_indexer,
        residual_indexer=residual_indexer,
    )

    # Check divergence status based on current iteration.
    divergence_status = divergence_criteria.check(
        increment=nonlinear_increment,
        reference_increment=solution,
        residual=residual,
        reference_residual=residual,
        num_iterations=iteration_index,
        model=model,
        increment_indexer=increment_indexer,
        residual_indexer=residual_indexer,
    )

    return convergence_status, divergence_status, convergence_info


def assemble_default_divergence_criteria(
    is_nonlinear_problem: bool,
    max_iterations: int,
    inc_div_atol: float,
    res_div_atol: float,
    metric: pp.Metric,
) -> DivergenceCriteria:
    """A convenience factory for the default divergence criteria. Returns different
    criteria based on whether the problem is nonlinear.

    """
    if is_nonlinear_problem:
        return DivergenceCriteria(
            {
                "max_iter": pp.solvers.MaxIterationsCriterion(
                    max_iterations=max_iterations
                ),
                "inc_nan": pp.solvers.IncrementBasedNanCriterion(),
                "res_nan": pp.solvers.ResidualBasedNanCriterion(),
                "inc_max": pp.solvers.IncrementBasedAbsoluteDivergenceCriterion(
                    tol=inc_div_atol, metric=metric
                ),
                "res_max": pp.solvers.ResidualBasedAbsoluteDivergenceCriterion(
                    tol=res_div_atol, metric=metric
                ),
            }
        )
    else:
        return DivergenceCriteria(
            {
                "inc_nan": pp.solvers.IncrementBasedNanCriterion(),
                "res_nan": pp.solvers.ResidualBasedNanCriterion(),
            }
        )


def assemble_default_convergence_criteria(
    is_nonlinear_problem: bool,
    inc_atol: float,
    inc_rtol: float,
    res_atol: float,
    res_rtol: float,
    metric: pp.Metric,
) -> ConvergenceCriteria:
    """A convenience factory for the default convergence criteria. Returns different
    criteria based on whether the problem is nonlinear.

    """
    if is_nonlinear_problem:
        return ConvergenceCriteria(
            {
                "inc_abs": pp.solvers.IncrementBasedAbsoluteCriterion(
                    tol=inc_atol, metric=metric
                ),
                "inc_rel": pp.solvers.IncrementBasedRelativeCriterion(
                    tol=inc_rtol, metric=metric
                ),
                "res_abs": pp.solvers.ResidualBasedAbsoluteCriterion(
                    tol=res_atol, metric=metric
                ),
                "res_rel": pp.solvers.ResidualBasedRelativeCriterion(
                    tol=res_rtol, metric=metric
                ),
            }
        )
    else:
        return ConvergenceCriteria()
