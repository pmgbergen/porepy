"""This is a helper module for parsing and evaluating operators in automatic
differentiation.

Regarding testing, there are at the moment no tests explicitly for this module. However,
the functionality is thoroughly tested through the test suit for the models.
"""

from __future__ import annotations

import operator as _operator
from collections.abc import Mapping, Sequence
from typing import Any, Literal, overload

import numpy as np
import scipy.sparse as sps

import porepy as pp

from .operator_space import DomainType
from .operators import Operations

# Maps each binary Operations member to the callable that implements it, so
# _evaluate_single can dispatch directly instead of building and eval()-ing a source
# string per node (the latter is costly when repeated many times in a large operator
# tree).
_BINARY_OP = {
    Operations.add: _operator.add,
    Operations.sub: _operator.sub,
    Operations.mul: _operator.mul,
    Operations.rmul: _operator.mul,
    Operations.div: _operator.truediv,
    Operations.rdiv: _operator.truediv,
    Operations.pow: _operator.pow,
    Operations.rpow: _operator.pow,
    Operations.matmul: _operator.matmul,
    Operations.rmatmul: _operator.matmul,
}


class AdParser:
    """Helper class used for parsing and evaluating operators in automatic
    differentiation.

    This class is not meant to be accessed directly (for instance in a model), but
    rather invoked through the evaluation of an operator in an equation system.

    """

    def __init__(self, mdg: pp.MixedDimensionalGrid) -> None:
        self._mdg = mdg
        """MixedDimensionalGrid on which the operators are defined."""

        self._cache: dict[pp.ad.Operator, Any] = {}
        """Cache for parsed operators. This is used to avoid re-parsing the same
        operator multiple times. The cache is cleared after each evaluation.

        Efficient use of caching has turned out to be difficult to achieve, and the
        cache is at the moment used sparingly. This will be revisited in the future.
        """
        self._num_subdomains = len(mdg.subdomains())
        """Number of subdomains in the mixed-dimensional grid."""

        self._num_subdomain_cells = mdg.num_subdomain_cells()
        """Total number of cells in all subdomains of the mixed-dimensional grid."""

    def clear_cache(self) -> None:
        """Clear the cache of parsed operators."""
        self._cache = {}

    @overload
    def evaluate(
        self,
        op: pp.ad.Operator,
        equation_system: pp.ad.EquationSystem,
        derivative: Literal[False],
        state: np.ndarray | None,
        variable_indexer: pp.ad.VariableIndexer,
    ) -> float | np.ndarray | sps.spmatrix: ...

    @overload
    def evaluate(
        self,
        op: pp.ad.Operator,
        equation_system: pp.ad.EquationSystem,
        derivative: Literal[True],
        state: np.ndarray | None,
        variable_indexer: pp.ad.VariableIndexer,
    ) -> pp.ad.AdArrayBase: ...

    @overload
    def evaluate(
        self,
        op: list[pp.ad.Operator],
        equation_system: pp.ad.EquationSystem,
        derivative: Literal[True],
        state: np.ndarray | None,
        variable_indexer: pp.ad.VariableIndexer,
    ) -> list[pp.ad.AdArrayBase]: ...

    @overload
    def evaluate(
        self,
        op: list[pp.ad.Operator],
        equation_system: pp.ad.EquationSystem,
        derivative: Literal[False],
        state: np.ndarray | None,
        variable_indexer: pp.ad.VariableIndexer,
    ) -> list[float | np.ndarray | sps.spmatrix]: ...

    def evaluate(
        self,
        op: pp.ad.Operator | list[pp.ad.Operator],
        equation_system: pp.ad.EquationSystem,
        derivative: bool,
        state: np.ndarray | None,
        variable_indexer: pp.ad.VariableIndexer,
    ) -> (
        float
        | np.ndarray
        | sps.spmatrix
        | pp.ad.AdArrayBase
        | list[float | np.ndarray | sps.spmatrix]
        | list[pp.ad.AdArrayBase]
    ):
        """Evaluate the operator x and its derivative if requested.

        A forward mode automatic differentiation is used to evaluate the operator op.

        Parameters:
            op: The operator, or list of operators, to evaluate.
            derivative: If True, the value and the derivative of the operator is
                returned. If False, only the value of the operator is returned.
            equation_system: The EquationSystem wherein the system state is defined.
            state: The state of the system. If not provided, the state is taken from the
                variable values provided by equation_system.
            variable_indexer: The indexer that defines the arrangement in a vector of
                active variables. If both variable_indexer and state are provided, the
                state must conform to the variable indexer. I.e., if we want to evaluate
                the operator only with respect to the pressure variable and provide
                custom state, we need to pass the restricted variable_indexer (with only
                pressure) and the restricted state array (with only pressure values).

        Returns:
            The value, or value and Jacobian combined in an Ad array, of the operator
                op, or a list of values, or Ad arrays if op is a list. The Ad arrays can
                be in either representation, SparseJacAdArray or DiagonalJacAdArray.

        """
        # Get the state of the system, if not provided.
        if state is None:
            state = equation_system.get_variable_values(
                iterate_index=0, variables=list(variable_indexer.indices)
            )
        elif state.size != variable_indexer.size:
            raise ValueError(
                f"Passed state shape ({state.size}) does not conform to the variable "
                f"indexer size ({variable_indexer.size})."
            )

        # Map each variable in the operator tree to its representation: an Ad array
        # (SparseJacAdArray or DiagonalJacAdArray) if the derivative is requested, or a
        # numpy array if not.
        ad_base = self._initialize_variables(
            op if isinstance(op, list) else [op],
            state,
            variable_indexer,
            derivative,
        )
        # Evaluate the operators. A single operator is treated as a list to simplify the
        # post-processing below.
        if isinstance(op, list):
            result_list = [
                self._evaluate_single(o, ad_base, equation_system, variable_indexer)
                for o in op
            ]
        else:
            result_list = [
                self._evaluate_single(op, ad_base, equation_system, variable_indexer)
            ]

        # If the derivative is requested, the results should be Ad arrays. Enforce this
        # by converting scalars and numpy arrays to SparseJacAdArrays.
        if derivative:
            for index, res in enumerate(result_list):
                if isinstance(res, (int, float)):
                    # First convert scalars to numpy arrays. No need to update
                    # result_list, since res will also be operated on by the next if.
                    res = np.array([res])
                if isinstance(res, np.ndarray) and len(res.shape) == 1:
                    # Convert numpy arrays to SparseJacAdArrays and update result_list.
                    result_list[index] = pp.ad.SparseJacAdArray(
                        res, sps.csr_matrix((res.shape[0], variable_indexer.size))
                    )
                elif isinstance(res, (sps.spmatrix, sps.sparray, np.ndarray)):
                    # This will cover numpy arrays of higher dimensions (> 1) and sparse
                    # matrices.
                    #
                    # The Ad framework is not designed to handle multidimensional states
                    # (e.g., one represented by a 2-tensor, which would have a 3-tensor
                    # Jacobian). If evalutaion ends up here, it is most likely that the
                    # operator to be evaluated violates this assumption. However, it is
                    # also possible to arrive here by creating a pp.ad.SparseMatrix, and
                    # evaluting it and also requesting the Jacobian. Though this is in a
                    # sense a reasonable request, the SparseMatrix can also be evaluated
                    # by calling _parse() directly, and this is the recommended way to
                    # handle this case.
                    raise NotImplementedError(
                        f"The Jacobian of {type(res)} is not implemented because it is "
                        "multidimensional."
                    )

        # Clear the cache after each evaluation. For the moment, this seems like the
        # safest option, although it should be possible to safely cache some results
        # also between evaluations.
        self.clear_cache()

        if isinstance(op, list):
            return result_list
        else:
            return result_list[0]

    def _initialize_variables(
        self,
        op_list: list[pp.ad.Operator],
        state: np.ndarray,
        variable_indexer: pp.ad.VariableIndexer,
        derivative: bool = True,
    ) -> Mapping[pp.ad.Variable, np.ndarray | pp.ad.AdArrayBase]:
        """Create a mapping from  variables in op_list to a representation which is
        suitable for evaluation.

        If derivative is False, the variables are mapped to their values in state, as
        numpy arrays. If derivative is True, the variables are mapped to AdArrays:
        Variables that are suited for a diagonal representation (see
        :func:`pp.ad.initialize_diagonal_ad_arrays`) receive this more efficient
        representation. The remaining variables share a single SparseJacAdArray,
        covering the variables described by variable_indexer.

        Parameters:
            op_list: List of operators whose variables should be represented.
            state: State vector, ordered according to variable_indexer, used to look up
                variable values.
            variable_indexer: The indexer that defines the arrangement in state, and
                thereby also the columns of the Jacobians of the returned Ad arrays.
            derivative: If True, variables are represented as SparseJacAdArrays or
                DiagonalJacAdArrays, so that derivatives can be tracked. If False, only
                the values of the variables are returned, as numpy arrays.

        Returns:
            A mapping from each variable found in op_list (and its sub-tree) that is
            covered by variable_indexer to its representation: A numpy array if
            derivative is False, or a SparseJacAdArray or DiagonalJacAdArray if
            derivative is True.

        """
        if not derivative:
            # We don't need Ad arrays at all here, and thereby not the distinction
            # between the diagonal and sparse representation either.
            return self._values_without_derivatives(
                self._indexed_variables_in_operator_tree(op_list, variable_indexer),
                state,
            )

        diagonal_variables, sparse_variables = self._classify_variables(
            op_list, variable_indexer
        )
        array_map: dict[pp.ad.Variable, pp.ad.AdArrayBase] = {}
        array_map.update(
            self._diagonal_representation_map(
                diagonal_variables, state, variable_indexer.size
            )
        )
        array_map.update(self._sparse_representation_map(sparse_variables, state))
        return array_map

    def _classify_variables(
        self,
        op_list: list[pp.ad.Operator],
        variable_indexer: pp.ad.VariableIndexer,
    ) -> tuple[dict[pp.ad.Variable, np.ndarray], dict[pp.ad.Variable, np.ndarray]]:
        """Find the active variables in op_list, and split them into those suited for a
        diagonal representation and the rest.

        Parameters:
            op_list: List of operators whose variables should be classified.
            variable_indexer: The indexer that defines which variables are active, and
                their arrangement in vectors of active variables.

        Returns:
            Two dictionaries, for the variables suited for the diagonal and the sparse
            representation, respectively. Each dictionary maps the variables in its
            group to their respective indices in vectors ordered by variable_indexer.

        """
        diagonal_variables = {}
        sparse_variables = {}
        indexed_variables = self._indexed_variables_in_operator_tree(
            op_list, variable_indexer
        )
        for variable, indices in indexed_variables.items():
            if self._is_diagonal_representable(variable):
                diagonal_variables[variable] = indices
            else:
                sparse_variables[variable] = indices
        return diagonal_variables, sparse_variables

    def _indexed_variables_in_operator_tree(
        self,
        op_list: list[pp.ad.Operator],
        variable_indexer: pp.ad.VariableIndexer,
    ) -> dict[pp.ad.Variable, np.ndarray]:
        """Map the variables appearing anywhere in op_list to their indices in vectors
        ordered by variable_indexer.

        Only variables at the current time and iterate are included. Variables at a
        previous iterate or time step, or at the reference state, have no derivatives
        and are evaluated by their stored values when the operator tree is traversed.
        The same holds for variables outside variable_indexer.

        Parameters:
            op_list: List of operators whose variables should be found.
            variable_indexer: The indexer that defines the arrangement in a vector of
                active variables.

        Returns:
            A mapping from each active variable at the current time and iterate to its
            indices in vectors ordered by variable_indexer.

        """
        indexed_variables: dict[pp.ad.Variable, np.ndarray] = {}
        for op in self._flatten_operator_tree(op_list):
            if not isinstance(op, pp.ad.Variable) or op in indexed_variables:
                continue
            # Variables compare equal regardless of their time step, iterate and
            # reference status. Since only variables at the current time and iterate are
            # added, the above shortcut cannot hide such a variable behind its
            # counterpart at, e.g., the previous time step.
            if op.is_previous_iterate or op.is_previous_time or op.is_reference:
                continue
            indices = self._indices_of(op, variable_indexer)
            if indices is not None:
                indexed_variables[op] = indices
        return indexed_variables

    @staticmethod
    def _indices_of(
        variable: pp.ad.Variable, variable_indexer: pp.ad.VariableIndexer
    ) -> np.ndarray | None:
        """Find the indices of a variable in vectors ordered by variable_indexer.

        Parameters:
            variable: The variable, atomic or mixed-dimensional.
            variable_indexer: The indexer that defines the arrangement in a vector of
                active variables.

        Returns:
            The indices of the variable, or None if the variable is not covered by the
            indexer. A mixed-dimensional variable is only considered covered if all its
            sub-variables are covered.

        """
        if isinstance(variable, pp.ad.MixedDimensionalVariable):
            # Look up each sub-variable once; None signifies that it is not covered.
            sub_indices: list[np.ndarray] = []
            for sub_var in variable.sub_vars:
                ind = variable_indexer.indices.get(sub_var)
                if ind is None:
                    return None
                sub_indices.append(ind)
            if len(sub_indices) == 0:
                return np.zeros(0, dtype=int)
            return np.concatenate(sub_indices)
        return variable_indexer.indices.get(variable)

    def _is_diagonal_representable(self, variable: pp.ad.Variable) -> bool:
        """Check whether a variable at the current time and iterate is suited for a
        diagonal representation.

        By assumption of this implementation, this requires the variable to 1) be
        defined on subdomains (not on interfaces or boundary grids), 2) be defined on
        all subdomains, and 3) have a single degree of freedom per cell.

        Parameters:
            variable: The variable to check.

        Returns:
            True if the variable is suited for a diagonal representation.

        """
        source = variable.source
        if source.domain_type in [
            DomainType.interfaces,
            DomainType.boundary_grids,
        ]:
            # For now, we only support diagonal representations of variables defined on
            # subdomains.
            return False
        if len(source.grids) < self._num_subdomains:
            # This variable is not defined on all subdomains, so we cannot readily use a
            # diagonal representation. This can be improved, but does not seem worth the
            # effort at the moment.
            return False
        if variable.size != self._num_subdomain_cells:
            # The variable has more than one dof per cell, so we cannot use a diagonal
            # representation.
            return False
        return True

    @staticmethod
    def _values_without_derivatives(
        variables: dict[pp.ad.Variable, np.ndarray], state: np.ndarray
    ) -> dict[pp.ad.Variable, np.ndarray]:
        """Represent variables by their values only, without tracking derivatives.

        This is a cheap alternative to the Ad array representations, used when only the
        value (not the Jacobian) of an operator is needed.

        Parameters:
            variables: Mapping from each variable to its indices in state.
            state: State vector, ordered according to the variable indexer.

        Returns:
            A mapping from each variable to its values in state.

        """
        return {variable: state[indices] for variable, indices in variables.items()}

    @staticmethod
    def _diagonal_representation_map(
        variables: dict[pp.ad.Variable, np.ndarray],
        state: np.ndarray,
        num_derivatives: int,
    ) -> dict[pp.ad.Variable, pp.ad.DiagonalJacAdArray]:
        """Represent variables suited for the diagonal representation by
        DiagonalJacAdArrays.

        Parameters:
            variables: Mapping from each variable to its indices in state. All variables
                must be suited for the diagonal representation (see
                :meth:`_is_diagonal_representable`), and thus have the same size.
            state: State vector, ordered according to the variable indexer.
            num_derivatives: Number of columns in the Jacobians, that is, the size of
                the variable indexer.

        Returns:
            A mapping from each variable to a DiagonalJacAdArray with a unit derivative
            with respect to the variable's own indices.

        """
        indices = list(variables.values())
        diagonal_arrays = pp.ad.initialize_diagonal_ad_arrays(
            [state[ind] for ind in indices], indices, num_derivatives
        )
        return dict(zip(variables, diagonal_arrays))

    @staticmethod
    def _sparse_representation_map(
        variables: dict[pp.ad.Variable, np.ndarray], state: np.ndarray
    ) -> dict[pp.ad.Variable, pp.ad.SparseJacAdArray]:
        """Represent variables not suited for the diagonal representation by slices of
        a single, shared SparseJacAdArray.

        Parameters:
            variables: Mapping from each variable to its indices in state.
            state: State vector, ordered according to the variable indexer.

        Returns:
            A mapping from each variable to a SparseJacAdArray with a unit derivative
            with respect to the variable's own indices.

        """
        # Stack the per-variable indices to construct the shared array below. The
        # per-variable indices are kept to split the array again afterwards.
        variable_indices = list(variables.values())
        if len(variable_indices) == 0:
            all_indices = np.array([], dtype=int)
        else:
            all_indices = np.hstack(variable_indices)

        # Only the entries belonging to these variables are populated; the rest (covered
        # by the diagonal representation) are left at zero.
        sparse_state = np.zeros_like(state)
        sparse_state[all_indices] = state[all_indices]
        sparse_array = pp.ad.initialize_partial_ad_array(sparse_state, all_indices)

        # NOTE: In principle, the entries of sparse_array belonging to the diagonally
        # represented variables should be zero. This is not verified here, since a
        # variable can be present both in the diagonal form (covering all subdomains)
        # and in a form restricted to some subdomains, which does not qualify for the
        # diagonal representation; the latter then shows up here despite overlapping
        # with the former. As an example, consider poromechanics with fractures: The
        # mass balance uses the pressure on all subdomains, which receives the diagonal
        # representation, while the momentum balance uses the pressure in the matrix
        # only (through its gradient), which receives the sparse representation.

        return {
            variable: sparse_array[indices] for variable, indices in variables.items()
        }

    def _flatten_operator_tree(
        self, op_list: Sequence[pp.ad.Operator]
    ) -> list[pp.ad.Operator]:
        # Loop over the operator tree to flatten it into a list of operators. This is
        # used to simplify the parsing of the operators, and to enable caching of
        # results for sub-operators.

        flattened = []
        for op in op_list:
            flattened.extend(self._flatten_operator_tree(op.children))
            flattened.append(op)
        return flattened

    def _evaluate_single(
        self,
        op: pp.ad.Operator,
        ad_base: Mapping[pp.ad.Variable, np.ndarray | pp.ad.AdArrayBase],
        equation_system: pp.EquationSystem,
        variable_indexer: pp.ad.VariableIndexer,
    ) -> float | np.ndarray | sps.spmatrix | pp.ad.AdArrayBase:
        """Evaluate a single operator.

        Parameters:
            op: The operator to evaluate.
            ad_base: Mapping from each variable in the operator tree of op to its
                representation, as produced by :meth:`_initialize_variables`. Values
                are AdArrays if the derivative is requested, and numpy arrays if not.
            equation_system: The EquationSystem wherein the system state is defined.
            variable_indexer: The indexer that defines the arrangement in ad_base.

        Returns:
            A numpy array or an Ad array representation of the operator op, depending
                on whether the derivative is requested.

        """
        # If the operator is in the cache, return the cached value.
        if op in self._cache:
            cached = self._cache[op]
            return cached

        # The operator is not in the cache. Parse the operator by recursion:
        # 1. If the operator is a leaf (has no children), parse the leaf.
        # 2. If the operator is a composite operator, parse the children and combine
        #    them according to the operator.
        if op.is_leaf():
            if isinstance(op, pp.ad.MixedDimensionalVariable):
                # Check if the MDVariable is not active (not present in ad_base).
                not_active_variable = False
                num_not_in_indexer = sum(
                    sub_var not in variable_indexer.indices for sub_var in op.sub_vars
                )
                if num_not_in_indexer > 0:
                    not_active_variable = num_not_in_indexer == len(op.sub_vars)
                    # It is in principly possible to evaluate variable which is active
                    # on some domains and disabled on others, but we do not need this
                    # yet, so it is not implemented. If we ever need it, the change
                    # should be localized by restructuring the loops in this function.
                    if not not_active_variable:
                        raise NotImplementedError(
                            "Evaluating MDVariables partially disabled on some domains "
                            "is not supported yet."
                        )

                if (
                    op.is_previous_iterate
                    or op.is_previous_time
                    or op.is_reference
                    or not_active_variable
                ):
                    # This relies on an assumption, that the domains within a single
                    # MDVariable are ordered according to the MDG. If this assumption is
                    # broken, this will not be the failure point, because it will fail
                    # much earlier.
                    vals = [
                        sub_var.parse(equation_system.mdg) for sub_var in op.sub_vars
                    ]
                    return np.concatenate(vals) if len(vals) else np.array([])
                else:
                    # Fetch the representation built for this variable.
                    return ad_base[op]

            # Atomic variables.
            elif isinstance(op, pp.ad.Variable):
                not_active_variable = op not in variable_indexer.indices
                # If a variable represents a previous iteration or time, parse values.
                if (
                    op.is_previous_iterate
                    or op.is_previous_time
                    or op.is_reference
                    or not_active_variable
                ):
                    return op.parse(equation_system.mdg)
                # Otherwise use the current time and iteration values.
                else:
                    return ad_base[op]
            # All other leaves like discretizations or some wrapped data.
            else:
                # Mypy complains because the return type of parse is Any.
                res = op.parse(equation_system.mdg)  # type:ignore
                return res

        if isinstance(op, pp.ad.ProjectionList):
            # Special case for lists of projections. These are parsed into lists of the
            # underlying ArraySlicer. See also the handling of the resulting lists
            # below.
            res = [c.parse(equation_system.mdg) for c in op.children]
            return res

        # This is not a leaf, but a composite operator. Parse the children and combine
        # them according to the operator.
        child_values = [
            self._evaluate_single(child, ad_base, equation_system, variable_indexer)
            for child in op.children
        ]

        # Get the operation represented by op.
        operation = op.operation
        match operation:
            case Operations.add | Operations.sub:
                # Addition and subtraction can be handled rather straightforwardly,
                # though with some tweaks for subtraction.
                assert len(child_values) == 2  # These operations are binary

                # Take note of whether the operands are flipped.
                flipped = False
                if isinstance(child_values[0], np.ndarray):
                    # We should not do numpy_array {+,-,*} Ad_array, since numpy will
                    # interpret this in a strange way. Instead switch the order of the
                    # operands. For subtraction, we need to negate the result below.
                    child_values = child_values[::-1]
                    flipped = True
                try:
                    res = _BINARY_OP[operation](child_values[0], child_values[1])

                except ValueError as exc:
                    msg = self._get_error_message(
                        Operations.to_str(operation), op, child_values
                    )
                    raise ValueError(msg) from exc

                # Implementation note: If we in the future want to cache the result
                # based on some logic (e.g. type of operation or size of the arrays
                # involved), we should do it here.
                if operation == Operations.sub and flipped:
                    # We need to negate the result if we subtract two numpy arrays
                    # and switched the order of the operands in the above if.
                    return -res
                else:
                    return res

            case Operations.mul | Operations.div | Operations.pow | Operations.matmul:
                # Multiplication, division, power and matrix multiplication can in most
                # cases be handled in the same way. However, some special cases need to
                # be handled separately, see below.

                # Division, power, and matrix multiplication are binary operations
                assert len(child_values) == 2

                if operation == Operations.matmul and isinstance(child_values[0], list):
                    # This is a special case for dealing with pp.ad.ProjectionList.
                    if all(
                        [
                            isinstance(c, pp.matrix_operations.ArraySlicer)
                            for c in child_values[0]
                        ]
                    ):
                        # If the first operand is a list of sliced matrices, the
                        # operation should be performed on each of the matrices in the
                        # list. The sum is hardcoded here, corresponding to the
                        # assumptions underlying the use of the ProjectionList.
                        # Generalizations are possible, but not desirable at the moment
                        # (it risks complicating the code without clear benefits).
                        res = sum([c @ (child_values[1]) for c in child_values[0]])
                        return res
                    else:
                        raise ValueError(
                            "Matrix multiplication not supported for this input type."
                        )

                if isinstance(child_values[0], np.ndarray) and isinstance(
                    child_values[1], pp.ad.AdArrayBase
                ):
                    if operation == Operations.mul:
                        # In the implementation of multiplication between an Ad
                        # array and a numpy array (in the forward mode Ad), a * b and
                        # b * a do not commute. Flip the order of the results to
                        # get the expected behavior. This is permissible, since the
                        # elementwise product commutes.
                        child_values = child_values[::-1]

                    # Mypy does not understand that the above if ensures that the type
                    # of the second operand is not a float, so we need to assert it.
                    assert not isinstance(child_values[1], float)

                    # If the first operand is a numpy array and the second is an Ad
                    # array, numpy will make the operation in a strange way, using its
                    # broadcasting logic. Instead enforce the operation to be done by
                    # the Ad array, using the relevant right-operation method.
                    try:
                        if operation == Operations.div:
                            return child_values[1].__rtruediv__(child_values[0])
                        elif operation == Operations.pow:
                            return child_values[1].__rpow__(child_values[0])
                        elif operation == Operations.matmul:
                            return child_values[1].__rmatmul__(child_values[0])
                        # NOTE: Operations.mul will pass through this if-else and be
                        # evaluated together with the other standard cases in the next
                        # try-except.

                    except ValueError as exc:
                        msg = self._get_error_message(
                            Operations.to_str(operation), op, child_values
                        )
                        raise ValueError(msg) from exc
                try:
                    res = _BINARY_OP[operation](child_values[0], child_values[1])
                    return res
                except ValueError as exc:
                    msg = self._get_error_message(
                        Operations.to_str(operation), op, child_values
                    )
                    raise ValueError(msg) from exc

            case Operations.evaluate:
                # Operator functions should have at least 1 child (themselves).
                assert len(child_values) >= 1, (
                    "Operator functions must have at least 1 child."
                )
                assert hasattr(op, "func"), (
                    f"Operators with operation {operation} must have a functional"
                    + " representation `func` implemented as a callable member."
                )
                try:
                    res = op.func(*child_values)
                    return res
                except Exception as exc:
                    msg = "Error while parsing operator function:\n"
                    msg += self._parse_readable(op)
                    raise ValueError(msg) from exc

            case _:
                raise ValueError(f"Encountered unknown operation {operation}")

    def _get_error_message(
        self, operation: str, op: pp.ad.Operator, results: list
    ) -> str:
        """Get a human-readable error message related to a parsing error.

        Parameters:
            operation: The operation that failed.
            op: The operator that failed.
            results: The results of the parsing of the operator.

        Returns:
            A human-readable error message.

        """

        # Helper function to format error message
        msg_0 = self._parse_readable(op.children[0])
        msg_1 = self._parse_readable(op.children[1])

        nl = "\n"
        msg = f"Ad parsing: Error when {operation}\n\n"
        # First give name information. If the expression under evaluation is c = a + b,
        # the below code refers to c as the intended result, and a and b as the first
        # and second argument, respectively.
        msg += "Information on names given to the operators involved: \n"
        if len(op.name) > 0:
            msg += f"Name of the intended result: {op.name}\n"
        else:
            msg += "The intended result is not named\n"
        if len(op.children[0].name) > 0:
            msg += f"Name of the first argument: {op.children[0].name}\n"
        else:
            msg += "The first argument is not named\n"
        if len(op.children[1].name) > 0:
            msg += f"Name of the second argument: {op.children[1].name}\n"
        else:
            msg += "The second argument is not named\n"
        msg += nl

        # Information on how the terms a and b are defined
        msg += "The first argument represents the expression:\n " + msg_0 + nl + nl
        msg += "The second argument represents the expression:\n " + msg_1 + nl

        # Finally some information on sizes
        if isinstance(results[0], (sps.spmatrix, sps.sparray)):
            msg += f"First argument is a sparse matrix of size {results[0].shape}\n"
        elif isinstance(results[0], pp.ad.AdArrayBase):
            msg += (
                f"First argument is an Ad array of size {results[0].val.size} "
                f" and Jacobian of shape  {results[0].sparse_jac.shape} \n"
            )
        elif isinstance(results[0], np.ndarray):
            msg += f"First argument is a numpy array of size {results[0].size}\n"

        if isinstance(results[1], (sps.spmatrix, sps.sparray)):
            msg += f"Second argument is a sparse matrix of size {results[1].shape}\n"
        elif isinstance(results[1], pp.ad.AdArrayBase):
            msg += (
                f"Second argument is an Ad array of size {results[1].val.size} "
                f" and Jacobian of shape  {results[1].sparse_jac.shape} \n"
            )
        elif isinstance(results[1], np.ndarray):
            msg += f"Second argument is a numpy array of size {results[1].size}\n"

        msg += nl
        msg += "Note that a size mismatch may be caused by an error in the definition\n"
        msg += "of the intended result, or in the definition of one of the arguments."
        return msg

    def _parse_readable(self, op: pp.ad.Operator) -> str:
        """Make a human-readable error message related to an operator.

        Parameters:
            op: The operator to parse.

        Returns:
            A human-readable error message.

        """

        # There are three cases to consider: Either the operator is a leaf, it is a
        # composite operator with a name, or it is a general composite operator.
        if op.is_leaf():
            # Leafs are represented by their strings.
            return str(self)
        elif op._name is not None:
            # Composite operators that have been given a name (possibly with a goal of
            # simple identification of an error).
            return op._name

        # General operator. Split into its parts by recursion.
        child_str = [self._parse_readable(child) for child in op.children]

        if op.operation == Operations.evaluate:
            # Function evaluations have their own readable representation.
            msg = f"{child_str[0]}("
            msg += ", ".join([f"{child}" for child in child_str[1:]])
            msg += ")"
            return msg

        # String representation of the operator.
        operator_str = Operations.to_symbol(op.operation)
        # If operation is unknown, a new error will be raised to raise awareness.
        if operator_str == "unknown":
            msg = "UNKNOWN parsing of operation on: "
            msg += ", ".join([f"{child}" for child in child_str])
            raise NotImplementedError(msg)
        # Error message for known Operations.
        else:
            return f"({child_str[0]} {operator_str} {child_str[1]})"
