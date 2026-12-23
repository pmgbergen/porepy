# Changelog

All changes to PorePy are documented in this file. It is updated by
every pull request (PR) that changes user-facing behavior, and is used as the
basis for release notes.

Format: each entry is one line, `PR: Summary of the change.`
Keep summaries to 1-2 sentences and written for a PorePy user, not just the
author.

The lists are sorted on PR numbers.

A PR with breaking changes has an entry under both Changes (what changed) and
Breaking changes (what users must do when upgrading).

## Unreleased

### Changes
PR 1892: All MPI processes fail a nonlinear step if `model.after_nonlinear_iteration`
    raises.
PR 1891: Metrics and convergence criteria work with MPI.
PR 1890: Metrics and convergence criteria get the model and the indexer of the vector
    when applied. The tags of metrics are removed.
PR 1872: Introduced `Indexer.owned` method, a boolean mask for DoFs owned by a process.
PR 1871: Introduced `comm.assert_sequential` and `solver.supports_distributed`.
PR 1867: Introduced `pp.Communicator`, an abstraction layer for MPI collective work. 
PR 1866: Introduced new standard boundary face tag: `partition_faces`.
PR 1865: Grids and MDG get local-to-global mappings attributes.
PR 1863: Explicitly passing ids to grids. Default not changed.
PR 1862: Deduplicated grids in `outwards_internal_boundary_normals`, removed redundant method `NewtonSolver.check_convergence`.
PR 1858: MAINT: Maintenance of geothermal example and its tests.
PR 1853: MAINT: Bespoke time stepper for geothermal example.
PR 1852: MAINT: Apply lithostatic stress also at initial time.
PR 1850: TST: Second partial replace of assert np.allclose in tests.
PR 1848: SPEED: Vectorized Grid.cell_diameters, removing the loop over cells.
PR 1844: MAINT: Minor changes related to release of version 1.14.
PR 1843: MAINT: Improved documentation, typing fixes. Cleanup after the DiagonalJacAdArray project.
PR 1841: First partial replace of assert np.allclose in tests
PR 1840: BLD: Use Pypardiso in all GH actions.
PR 1839: CI: GH Actions workflow for automatic testing of downstream repositories.
PR 1836: TST: Add tests for arithmetics of DiagonalJacAdArray class.
PR 1835: MAINT: Refactor test of arithmetic test of Ad operators.
PR 1834: MAINT: Move arithmetic test of Ad operators to a dedicated module.
PR 1828: MAINT: Rename AdArray -> SparseJacAdArray to better reflect the difference with DiagonalJacAdArray.
PR 1826: MAINT: Sanity checks for arithmetic operations with DiagonalAdArrays.
PR 1825: MAINT: Improved security for surrogate operator construction.
PR 1816: SPEED: Faster manufactured-solution functional tests by compiling each sympy expression once (issue 1814).
PR 1812: Fixed `DarcysLawAd` and `FouriersLawAd` with a TPFA base discretization dropping the interface flux on fracture faces (issue 1811).
PR 1805: The tangential contact mechanics equation now defaults to the projection-based formulation of Alart and Curnier, replacing the scaled projection of Berge et al.
PR 1804: Fix RadialReturnTangentialContactMechanicsEquation for vanishing trial
    traction, which was treated as an open fracture instead of sticking. Elastoplastic
    momentum balance tests now also run with this formulation.
PR 1802: Introduced initialization pipeline.
PR 1801: prepare_simulation can be called multiple times to fully regenerate the model.
PR 1798: Restarting a model now converts the imported state from SI back to the model's
    units, restores the reference state (variables, stress, boundary values) and the
    time index, and exports interfaces of codimension two (wells).
PR 1797: Changed model physics to respect the reference state. Affected: shear dilation,
    porosity, stress. This change is non-breaking: by default the model should behave
    exactly like before.
PR 1795: Introduced EarlyStopCriterion in ModelRunner. Introduced
    SteadyStateEarlyStopCriterion.
PR 1794: Introduced typed interface pp.Metric for convergence metric instead of
    duck-typed pp.ConvergenceMetricType.
PR 1793: Fix bug related to wrong placement of enthalpy advection Ad operator naming.
PR 1786: The AdParser takes the DiagonalJacAdArray class into use: Variables defined on
    all subdomains with one degree of freedom per cell are represented by a DiagonalJacAdArray
    when derivatives are tracked. The function pp.ad.initAdArrays is removed.
PR 1785: Ad Operator functions, SurrogateOperator, EquationSystem and ArraySlicer
    accept DiagonalAdArray. SurrogateOperator assembles its Jacobian by the chain rule,
    and returns a DiagonalAdArray if all its arguments are diagonal.
PR 1784: Make forward-mode Ad functions compatible with DiagonalAdArray. Update the function test suite.
PR 1783: Introduce DiagonalAdArray class, with AdArrayBase as common parent of it and AdArray. Not yet used elsewhere in the code base.
PR 1782: Rename module containing AdArray class.
PR 1781: Add documentation for devcontainers to Readme.
PR 1776: SPEED: Faster geometry computation on 3d simplex grids.
PR 1772: SPEED: Faster construction of grid topologies on 3d simplex grids.
PR 1770: Simplify PR template by deferring to CONTRIBUTING.md for details on code style and conventions.
PR 1767: Bugfix in THM manufactured setup.
PR 1766: Fix bug in generation of Cartesian grids not anchored in the origin.
PR 1747: Ad Operators domain, range and dof info is specified by OperatorSpace objects.
PR 1732: Added support for evaluating restricted variable subsystems without evaluating
    the full Jacobian and then slicing columns.
PR 1748: Refactor time-step control with interval-based scheduling and extensible
    constraints, including nonlinear-iteration and Courant-number constraints.

### Breaking changes
PR 1890: Signatures of Metrics and ConvergenceCriteria changed with no backward
    compatibility. Metrics restricted by tags must instead be given the indexer of the
    restricted vector. VariableBasedEuclideanMetric and EquationBasedEuclideanMetric are
    replaced by one class, BlockEuclideanMetric, which serves both.
PR 1852: MAINT: Apply lithostatic stress at initial time. Breaks code using
    LithostaticBoundaryStressValues and relying on compaction from an unstressed state.
PR 1828: The class AdArray, used in forward-mode Ad, has been renamed SparseJacAdArray. Any
    production code which constructs objects of this class explicitly must be updated.
    There are no functional changes to the class.
PR 1805: Fractured models now use a different default tangential contact formulation,
    which may slightly change results. Preserve the old behavior by mixing in
    ScaledProjectionTangentialContactMechanicsEquation.
PR 1801: set_equation_system_manager always creates a new EquationSystem, instead of
    keeping the old one. subdomain_projections is cached with pp.ad.cached_method, so
    the private attribute model._subdomain_proj_of_dimension_{dim} no longer exists.
PR 1798:  Restart histories written by older versions raise a ValueError, unless the
    restart option `allow_missing_exported_files` is True.
PR 1794: All metrics return a dict. Previously it was float | dict. If the metric
    returned float before, use key "norm". Abstract class pp.LebesgueMetric is removed
    with no replacement. pp.ConvergenceMetricType are removed, use pp.Metric interface
    instead.
PR 1786: The result of evaluating an Ad operator with derivatives (e.g.,
    EquationSystem.evaluate, Operator.value_and_jacobian) can be a DiagonalJacAdArray
    instead of a SparseJacAdArray. For a DiagonalJacAdArray, the attribute jac is a dense
    2d array of the block diagonals, not a sparse matrix, so code that uses the result's
    jac can fail, or silently give wrong results. Use the attribute sparse_jac, which
    is a sparse matrix for all Ad arrays, instead. The function pp.ad.initAdArrays is
    removed; use pp.ad.initialize_partial_ad_array or pp.ad.initialize_diagonal_ad_arrays.
PR 1747: DenseAdArray, SparseAdArray must be initialized with OperatorSpace objects.
Other Ad Operators are by default treated as mapping from and to the same grid, with one
degree of freedom per cell. To change this default, explicit OperatorSpaces must be
assigned.

Changes to the front end (user-facing code: multiphysics models, solvers, grids, and
similar) that require users to update their own code when upgrading.

PR 1748: `time_manager.schedule` is not an array anymore, it's an object. Preserve the
    old behavior by replacing it with `time_manager.schedule.get_array()`.