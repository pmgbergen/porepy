"""This mixin class is used to save data from a model to file.

It is combined with a Model class and provides methods for saving data to file.

We provide basic Exporter functionality, but the user is free to override and extend
this class to suit their needs. This could include, e.g., saving data to a database,
or to a file format other than vtu.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, Union, cast

import numpy as np
from numpy.typing import NDArray

import porepy as pp
from porepy.viz.exporter import DataInput


class DataSavingMixin(pp.PorePyModel):
    """Class for saving data from a simulation model.

    Contract with other classes:
        The model should/may call save_data_time_step() at the end of each time step.

    """

    def save_data_time_step(self) -> None:
        """Export the model state at a given time step and log time.

        The options for exporting times can be given as ``params['times_to_export']``:

        - ``None``: All time steps are exported.
        - ``list``: Export if time is in the list. If the list is empty, then no
          times are exported.

        In addition, save the solver statistics to file if the option is set.

        Finally, :meth:`collect_data` is called and stored in :attr:`results` for
        data collection and verification in runtime.

        """

        # Fetching the desired times to export.
        times_to_export = self.params.get("times_to_export", None)
        if times_to_export is None:
            # Export all time steps if times are not specified.
            do_export = True
        else:
            # If times are specified, export should only occur if the current time is in
            # the list of times to export.
            do_export = bool(
                np.any(np.isclose(self.time_manager.time, times_to_export))
            )

        if do_export:
            self.write_pvd_and_vtu()

        # Collecting and storing data in runtime for analysis. If default value of None
        # is returned, nothing is stored to not burden memory.
        if not self._is_time_dependent():
            collected_data = self.collect_data()
            if collected_data is not None:
                self.results.append(collected_data)
        else:
            t = self.time_manager.time  # Current time.
            # Scheduled times except t_init.
            scheduled = self.time_manager.schedule.get_array()[1:]
            if any(np.isclose(t, scheduled)):
                collected_data = self.collect_data()
                if collected_data is not None:
                    self.results.append(collected_data)

    def save_statistics(self):
        """Save solver statistics to file."""
        self.nonlinear_solver_statistics.save()

    def collect_data(self) -> Any:
        """Collect relevant simulation data to be stored in attr:`results`.

        Override to collect data respectively. By default, this method returns None and
        nothing is stored.

        For stationary problems, this method is called in every iteration. For time
        dependent problems, it is called after convergence of a time step which is
        scheduled by the time manager.

        Returns:
            Any data structure relevant for future verification. By default, None.
            If it is not None, it is stored in :attr:`results`.

        """
        return None

    def write_pvd_and_vtu(self) -> None:
        """Helper function for writing the .vtu and .pvd files and time information."""
        self.time_manager.write_time_information(
            Path(self.params["folder_name"]) / "times.json"
        )

        # self.exporter.exported_time_steps is empty only before the first time step was
        # written, so saving the reference state only once.
        if not self.exporter.exported_time_steps and not self.restart_options.get(
            "restart", False
        ):
            self._save_reference_state(Path(self.params["folder_name"]))

        self.exporter.write_vtu(self.data_to_export(), time_dependent=True)
        # Both the time history and the exporter's time steps count the exports, so the
        # time of each written time step is found at its own index in the history. After
        # a restart, the exporter has written only the time steps since the restart,
        # while the history reaches back to the start.
        times = np.array(self.time_manager.exported_times)[
            self.exporter.exported_time_steps
        ]
        if self.restart_options.get("restart", False):
            # For a pvd file addressing all time steps (before and after restart
            # time), resume based on restart input pvd file through append.
            pvd_file = self.restart_options["pvd_file"]
            self.exporter.write_pvd(times=times, append=True, from_pvd_file=pvd_file)
        else:
            self.exporter.write_pvd(times=times)

    def data_to_export(self) -> list[DataInput]:
        """Return data to be exported.

        Return type should comply with pp.exporter.DataInput.

        Returns:
            List containing all (grid, name, scaled_values) tuples.

        """
        data = []
        variables = self.equation_system.variables
        for var in variables:
            scaled_values = self.equation_system.get_variable_values(
                variables=[var], iterate_index=0
            )
            units = var.tags["si_units"]
            values = self.units.convert_units(scaled_values, units, to_si=True)
            data.append((var.domain, var.name, values))

        # Add secondary variables/derived quantities.
        # All models are expected to have the dimension reduction methods for aperture
        # and specific volume. More methods may be added as needed, e.g. by overriding
        # this method as follows:
        #   def data_to_export(self):
        #       data = super().data_to_export()
        #       sds = self.mdg.subdomains()
        #       cell_offsets = np.cumsum([0] + [sd.num_cells for sd in sds])
        #       Add more derived quantities here:
        #       q = self.evaluate_and_scale(sds, "some_derived_quantity", "m^3")
        #       for id, sd in enumerate(sds):
        #           data.append(
        #               (
        #                   sd,
        #                   "some_derived_quantity",
        #                   q[cell_offsets[id] : cell_offsets[id + 1]],
        #               )
        #           )
        #       return data

        # We combine grids and mortar grids. This is supported by the exporter, but not
        # by the type hints in the exporter module. Hence, we ignore the type hints.
        return data  # type: ignore[return-value]

    def evaluate_and_scale(
        self,
        grids: Sequence[pp.Grid] | Sequence[pp.MortarGrid],
        method_name: str,
        units: str,
    ) -> np.ndarray:
        """Evaluate a method for a derived quantity and scale the result to SI units.

        Parameters:
            grids: Sequence of grids or mortar grids for which the method should be
                evaluated.
            method_name: Name of the method to be evaluated.
            units: Units of the quantity returned by the method. Should be parsable by
                :meth:`porepy.models.units.Units.convert_units`.

        Returns:
            Array of values for the quantity, scaled to SI units.

        """
        vals_scaled = cast(
            np.ndarray,
            self.equation_system.evaluate(getattr(self, method_name)(grids)),
        )
        vals = self.units.convert_units(vals_scaled, units, to_si=True)
        return vals

    def initialize_data_saving(self) -> None:
        """Initialize data saving.

        This method is called by
        :meth:`~porepy.models.solution_strategy.SolutionStrategy.prepare_simulation` to
        initialize the exporter, and any other data saving functionality
        (e.g., empty data containers to be appended in :meth:`save_data_time_step`).

        In addition, it sets the path for storing solver statistics data to file for
        each time step.

        """
        self.exporter = pp.Exporter(
            self.mdg,
            self.params["file_name"],
            folder_name=self.params["folder_name"],
            export_constants_separately=self.params.get(
                "export_constants_separately", False
            ),
            length_scale=self.units.m,
        )

        if (
            "solver_statistics_file_name" in self.params
            and self.params["solver_statistics_file_name"] is not None
        ):
            self.nonlinear_solver_statistics.path = (
                Path(self.params["folder_name"])
                / self.params["solver_statistics_file_name"]
            )

    _reference_state_folder_name: str = "reference"
    """Name of the sub-folder holding the reference state."""

    _reference_state_file_name: str = "reference_state.npz"
    """Name of the file, in the reference state folder, holding the reference values
    that are not cell data."""

    def _get_grids_and_data_from_md_grid(self) -> dict[str, tuple[pp.GridLike, dict]]:
        """Grids and their data dictionaries, keyed by position in the md-grid."""
        mdg = self.mdg
        groups: dict[str, Sequence[tuple[pp.GridLike, dict]]] = {
            "sd": mdg.subdomains(return_data=True),
            "intf": mdg.interfaces(return_data=True),
            "bg": mdg.boundaries(return_data=True),
        }
        return {
            f"{group}{i}": item
            for group, items in groups.items()
            for i, item in enumerate(items)
        }

    def _save_reference_state(self, folder: Path) -> None:
        """Write the reference values (variables, stress and boundary data) stored in
        the grid data to file.

        The reference values of the primary variables are cell data, and are written to
        vtu files. The remaining values (e.g., stress and boundary values) are written
        to a npz file. Both are placed in a sub-folder of ``folder``.

        The values are saved in the units of the model, without conversion to SI. Data
        of boundary grids and the stress are stored under arbitrary names, without any
        record of their units (unlike variables, which have the tag ``si_units``), so
        they cannot be converted automatically. For consistency, the same holds for the
        variables. A restart therefore requires the same :attr:`units` as the run that
        wrote the files.

        Parameters:
            folder: Folder to write the reference state sub-folder to.

        """
        folder = folder / self._reference_state_folder_name
        variable_names = {var.name for var in self.equation_system.variables}
        cell_data = []
        arrays = {}
        for key, (grid, data) in self._get_grids_and_data_from_md_grid().items():
            for name, values in data.get(pp.REFERENCE_SOLUTIONS, {}).items():
                if name in variable_names and isinstance(
                    grid, (pp.Grid, pp.MortarGrid)
                ):
                    # Cell-based data is saved in vtu.
                    cell_data.append((grid, name, values))
                else:
                    # The rest of the data (boundary grids data and stress) is saved in
                    # npz.
                    arrays[f"{key}::{name}"] = np.asarray(values)

        folder.mkdir(parents=True, exist_ok=True)
        pp.Exporter(
            self.mdg,
            Path(self._reference_state_folder_name),
            folder_name=folder,
            length_scale=self.units.m,
        ).write_vtu(cell_data)  # type: ignore[arg-type]
        np.savez(folder / self._reference_state_file_name, **arrays)  # type: ignore[arg-type]

    def _load_reference_state(
        self, folder: Path, allow_missing_exported_files: bool = False
    ) -> None:
        """Overwrite the reference values in the grid data by those saved to file.

        The values are read as they are, in the units of the model, since
        :meth:`_save_reference_state` does not convert them to SI. Hence, this must not
        be followed by :meth:`_convert_imported_state_from_si`.

        Parameters:
            folder: Folder containing the reference state sub-folder.
            allow_missing_exported_files: ``default=False``. If the reference files do
                not exist and this is ``True``, a warning is issued and the reference
                state is not modified.

        Raises:
            ValueError: If no reference files exist and ``allow_missing_exported_files``
                is ``False``.

        """
        folder = folder / self._reference_state_folder_name
        if not folder.exists():
            message = f"No reference state found at {folder}."
            if not allow_missing_exported_files:
                raise ValueError(
                    message + " Set the model parameter "
                    "'allow_missing_exported_files' to True to restart anyway."
                )
            warnings.warn(
                message + " The reference state of the model setup is kept, which may "
                "differ from the restarted simulation.",
                stacklevel=2,
            )
            return

        # Cell-based data is saved in vtu.
        self.exporter.import_state_from_vtu(
            sorted(folder.glob("*.vtu")),
            keys=[var.name for var in self.equation_system.variables],
            reference=True,
        )
        # The rest of the data (boundary grids data and stress) is saved in npz.
        data_of = self._get_grids_and_data_from_md_grid()
        with np.load(folder / self._reference_state_file_name) as saved:
            for entry in saved.files:
                key, name = entry.split("::", 1)
                data_of[key][1].setdefault(pp.REFERENCE_SOLUTIONS, {})[name] = saved[
                    entry
                ]

    def _convert_imported_state_from_si(self) -> None:
        """Undo the conversion to SI units that :meth:`data_to_export` applied.

        Exported values are written in SI units so that the files are meaningful on
        their own. The model, however, works in the scaled units given by
        :attr:`units`, so a state read back from those files has to be converted the
        other way before it can be used - otherwise a restart of a model with a
        non-trivial unit system silently resumes from the wrong numbers.

        """
        for variable in self.equation_system.variables:
            values_si = self.equation_system.get_variable_values(
                variables=[variable], time_step_index=0
            )
            self.equation_system.set_variable_values(
                self.units.convert_units(
                    values_si, variable.tags["si_units"], to_si=False
                ),
                variables=[variable],
                time_step_index=0,
            )

    def load_data_from_vtu(
        self,
        vtu_files: Union[Path, list[Path]],
        export_index: int,
        times_file: Optional[Path] = None,
        keys: Optional[Union[str, list[str]]] = None,
        **kwargs,
    ) -> None:
        """Initialize data in the model by reading from a pvd file.

        The model is assumed to be identical to the one that wrote the file: same grids
        in the same order, same equations and same units. This is not validated.

        Parameters:
            vtu_files: Path(s) to vtu file(s).
            export_index: Index of the time step to be loaded.
            times_file: Path to json file storing history of time and time step size. If
                ``None``, the same default path as in :meth:`write_pvd_and_vtu` is used.
            keys: Keywords addressing cell data to be transferred. If ``None``, the
                mixed-dimensional grid is checked for keywords corresponding to primary
                variables identified through ``pp.TIME_STEP_SOLUTIONS``.
            **kwargs: See documentation of
                :meth:`porepy.viz.exporter.Exporter.import_state_from_vtu`

        Raises:
            ValueError: If incompatible file types are provided.

        """
        # Sanity check
        if not (
            isinstance(vtu_files, list)
            and all([vtu_file.suffix == ".vtu" for vtu_file in vtu_files])
        ) and not (isinstance(vtu_files, Path) and vtu_files.suffix == ".vtu"):
            raise ValueError

        # Default path for times_file.
        if times_file is None:
            times_file = Path(self.params["folder_name"]) / "times.json"

        # Load states and read time index, connecting data and time history.
        self.exporter.import_state_from_vtu(vtu_files, keys, **kwargs)
        self._convert_imported_state_from_si()
        allow_missing = self.restart_options.get("allow_missing_exported_files", False)
        self._load_reference_state(times_file.parent, allow_missing)

        # Load time and time step size.
        self.time_manager.load_time_information(times_file, allow_missing)
        self.time_manager.set_time_and_dt_from_exported_steps(export_index)
        self.exporter._time_step_counter = export_index

    def load_data_from_pvd(
        self,
        pvd_file: Path,
        is_mdg_pvd: bool = False,
        times_file: Optional[Path] = None,
        keys: Optional[Union[str, list[str]]] = None,
    ) -> None:
        """Initialize data in the model by reading from a pvd file.

        Parameters:
            pvd_file: Path to pvd file with exported vtu files.
            is_mdg_pvd: Flag controlling whether pvd file is a mdg file, i.e., generated
                with ``Exporter._export_mdg_pvd()`` or ``Exporter.write_pvd()``.
            times_file: Path to json file storing history of time and time step size. If
                ``None``, the same default path as in :meth:`write_pvd_and_vtu` is used.
            keys: Keywords addressing cell data to be transferred. If ``None``, the
                mixed-dimensional grid is checked for keywords corresponding to primary
                variables identified through ``pp.TIME_STEP_SOLUTIONS``.

        Raises:
            ValueError: if incompatible file type provided.

        """
        # Sanity check
        if not pvd_file.suffix == ".pvd":
            raise ValueError

        # Default path for times_file.
        if times_file is None:
            times_file = Path(self.params["folder_name"]) / "times.json"

        # Import data and determine time index corresponding to the pvd file.
        time_index: int = self.exporter.import_from_pvd(pvd_file, is_mdg_pvd, keys)
        self._convert_imported_state_from_si()
        allow_missing = self.restart_options.get("allow_missing_exported_files", False)
        self._load_reference_state(times_file.parent, allow_missing)

        # Load time and time step size.
        self.time_manager.load_time_information(times_file, allow_missing)
        self.time_manager.set_time_and_dt_from_exported_steps(time_index)
        self.exporter._time_step_counter = time_index

    def evaluate_and_scale_compositional(
        self,
        grids: Sequence[pp.Grid] | Sequence[pp.MortarGrid],
        method_name: str,
        units: str,
        component: pp.Component,
    ) -> np.ndarray:
        """Evaluate a method for a derived quantity and scale the result to SI units.

        Parameters:
            grids: Sequence of grids or mortar grids for which the method should be
                evaluated.
            method_name: Name of the method to be evaluated.
            units: Units of the quantity returned by the method. Should be parsable by
                :meth:`porepy.models.units.Units.convert_units`.

        Returns:
            Array of values for the quantity, scaled to SI units.

        """
        vals_scaled = cast(
            np.ndarray,
            self.equation_system.evaluate(getattr(self, method_name)(component, grids)),
        )
        vals = self.units.convert_units(vals_scaled, units, to_si=True)
        return vals


class IterationExporting(pp.PorePyModel):
    if TYPE_CHECKING:
        data_to_export: Callable[[], Any]

    def initialize_data_saving(self):
        """Initialize iteration exporter."""
        super().initialize_data_saving()
        # Having a separate exporter for iterations avoids distinguishing between
        # iterations and time steps in the regular exporter's history.
        folder = Path(self.params["folder_name"])
        folder_iterations = folder.parent / (folder.name + "_iterations")
        self.iteration_exporter = pp.Exporter(
            self.mdg,
            file_name=self.params["file_name"],
            folder_name=folder_iterations,
            length_scale=self.units.m,
        )

    def data_to_export_iteration(self):
        """Returns data for iteration exporting.

        Override to customize data to be exported at each nonlinear iteration.

        Returns:
            Any type compatible with data argument of pp.Exporter().write_vtu().

        """
        return self.data_to_export()

    def save_data_iteration(self):
        """Export current solution to vtu files.

        This method is typically called by after_nonlinear_iteration.
        """
        # To make sure the nonlinear iteration index does not interfere with the time
        # part, we multiply the latter by the next power of ten above the maximum number
        # of nonlinear iterations. Default value set to 10 in accordance with the
        # default value used in NewtonSolver.
        n = self.params.get("nl_max_iterations", 10)
        r = np.ceil(np.log10(n + 1))
        self.iteration_exporter.write_vtu(
            self.data_to_export_iteration(),
            time_dependent=True,
            time_step=self.nonlinear_solver_statistics.num_iterations
            + 10**r * self.time_manager.time_index,
        )

    def after_nonlinear_iteration(
        self,
        nonlinear_increment: np.ndarray,
        updated_variables: Optional[list[pp.ad.Variable]] = None,
    ) -> None:
        """Integrate iteration export into simulation workflow.

        Order of operations is important, super call distributes the solution to
        iterate subdictionary.

        Parameters:
            nonlinear_increment: Newly computed solution increment.
            updated_variables: Variables updated by the nonlinear solver. If ``None``,
                all variables are updated.

        """
        super().after_nonlinear_iteration(  # type: ignore[safe-super]
            nonlinear_increment=nonlinear_increment,
            updated_variables=updated_variables,
        )
        self.save_data_iteration()
        self.iteration_exporter.write_pvd()

    def prepare_simulation(self):
        """Prepare simulation.

        This method is called before the simulation starts. It initializes the iteration
        exporter and writes the initial state to a vtu file.

        """
        super().prepare_simulation()
        self.save_data_iteration()
        self.iteration_exporter.write_pvd()


class ResidualExporting:
    """Class for exporting residuals of the equation system.

    Note: This class is primarily intended for debugging purposes in combination with
    the IterationExporting mixin. At the end of a time step, the residuals of
    accumulation terms may be non-zero due to time and iteration solution coinciding.
    """

    if TYPE_CHECKING:
        equation_system: pp.EquationSystem

    def data_to_export(self) -> list[DataInput]:
        """Return data to be exported, including residuals.

        Returns:
            List containing all (grid, name, values) tuples.

        """
        data = super().data_to_export()  # type: ignore[misc]

        # Add residuals. Loop over equations in the equation system.
        for name, operator in self.equation_system.equations.items():
            residuals = cast(NDArray, self.equation_system.evaluate(operator))

            # Number of equations the operator provides per grid entity.
            image_info = operator.target.dof_info
            dof_start, dof_end = 0, 0
            for g in operator.domains:
                # Add the number of dofs the operator has on the current grid.
                dof_end += pp.ad.OperatorSpace.from_domains((g,), image_info).num_dofs()
                # Append residuals for current grid.
                data.append(
                    (
                        g,
                        "residual_" + name,
                        residuals[dof_start:dof_end],
                    )
                )
                # Update dof_start for next grid.
                dof_start = dof_end
        return data


class FractureDeformationExporting(pp.PorePyModel):
    """Class for exporting fracture-specific quantities.

    Adds the fracture-specific secondary variables
    - displacement jump,
    - aperture,
    - rescaled traction,
    - slip tendency = -||shear_traction||/normal_traction
    """

    def data_to_export(self) -> list:
        """Returns data for exporting.

        Returns:
            A list of tuples (subdomain, variable name, variable values).
        """
        # Start with data from super class. This includes standard variables.
        data = super().data_to_export()  # type: ignore[misc]
        # Add the three fracture-specific vector quantities.
        sds = self.mdg.subdomains(dim=self.nd - 1)
        cell_offsets_nd = np.cumsum([0] + [sd.num_cells * self.nd for sd in sds])
        cell_offsets = np.cumsum([0] + [sd.num_cells for sd in sds])
        displacement_jump = self.evaluate_and_scale(sds, "displacement_jump", "m")
        char = self.evaluate_and_scale(sds, "characteristic_contact_traction", "Pa")
        friction_coefficient = self.evaluate_and_scale(sds, "friction_coefficient", "")

        # Both characteristic traction and friction coefficients are frequently floats.
        # Ensure they are arrays to allow element-wise operations below, thus covering
        # the case of spatially homogeneous quantities. Heterogeneous quantities are
        # at least possible for the friction coefficient.
        size = sum([sd.num_cells for sd in sds])

        def ensure_array(
            quantity: NDArray | float,
        ) -> NDArray:
            if isinstance(quantity, float):
                # Cast to cell-wise array.
                return quantity * np.ones(size)
            else:
                return quantity

        char = ensure_array(char)
        friction_coefficient = ensure_array(friction_coefficient)
        traction = self.evaluate_and_scale(sds, "contact_traction", "-").reshape(
            (self.nd, -1), order="F"
        )
        # Compute apertures, which are scalar quantities.
        cell_offsets = np.cumsum([0] + [sd.num_cells for sd in sds])
        apertures = self.evaluate_and_scale(sds, "aperture", "m")
        slip_tendency = self.compute_slip_tendency(traction, friction_coefficient)

        # Loop over the fracture subdomains.
        for id, sd in enumerate(sds):
            # Export the displacement jump.
            data.append(
                (
                    sd,
                    "displacement_jump",
                    displacement_jump[cell_offsets_nd[id] : cell_offsets_nd[id + 1]],
                )
            )
            # Export the slip tendency, defined as the ratio of the shear traction to
            # the normal traction.
            data.append(
                (
                    sd,
                    "slip_tendency",
                    slip_tendency[cell_offsets[id] : cell_offsets[id + 1]],
                )
            )
            # Rescale traction by characteristic contact traction.
            traction_loc = traction[:, cell_offsets[id] : cell_offsets[id + 1]]
            traction_loc *= char[cell_offsets[id] : cell_offsets[id + 1]]
            data.append((sd, "contact_traction_in_Pa", traction_loc.ravel("F")))

            data.append(
                (
                    sd,
                    "aperture",
                    apertures[cell_offsets[id] : cell_offsets[id + 1]],
                )
            )
        return data

    @staticmethod
    def compute_slip_tendency(
        traction: np.ndarray,
        friction_coefficient: np.ndarray,
        atol: float = 1e-8,
    ) -> np.ndarray:
        """Compute slip tendency as the ratio of shear traction to normal traction.

        For cells where normal traction is zero (open fractures), slip tendency is
        physically undefined and set to NaN.

        Parameters:
            traction: Array of shape (nd, num_cells) containing the traction vector for
                each cell.
            friction_coefficient: Array of shape (num_cells,) containing the friction
                coefficient for each cell.
            atol: Absolute tolerance for detecting zero normal traction. Defaults to
                1e-8, matching numpy's default.

            Returns:
                Array of shape (num_cells,) containing the slip tendency for each cell.
                NaN values indicate cells with zero normal traction (open fractures).

        Notes:
            Slip tendency convention:
            - Positive values indicate tendency to slip (shear traction exceeds
              friction limit).
            - Compressive normal traction is negative.
            - Regular values are positive for fractures in contact.
            - NaN indicates undefined slip tendency (zero normal traction).
        """
        # Compute slip tendency.
        # Minus to follow convention that positive slip tendency indicates slip and
        # compressive normal traction is negative.
        slip_tendency = -np.linalg.norm(traction[:-1], axis=0) / (
            traction[-1] * friction_coefficient
        )

        # Set to NaN where normal traction is zero (undefined).
        zero_inds = np.isclose(traction[-1], 0, atol=atol)
        slip_tendency[zero_inds] = np.nan

        return slip_tendency


class ExportingTemperatureAnomaly:
    def data_to_export(self) -> list[DataInput]:
        data = super().data_to_export()
        # sds=self.mdg.subdomains(dim=self.nd)
        sds = self.mdg.subdomains()

        for subdomain in sds:
            temperature = self.evaluate_and_scale([subdomain], "temperature", "K")
            initial_temperature = self.ic_values_temperature(subdomain)
            data.append(
                (subdomain, "temperature_anomaly", temperature - initial_temperature)
            )
        return data


class ExportingSpeciesConcentration:
    def data_to_export(self) -> list[DataInput]:
        data = super().data_to_export()
        # sds=self.mdg.subdomains(dim=self.nd)
        sds = self.mdg.subdomains()
        initial_time = self.time_manager.time_init
        is_initial_time = np.isclose(self.time_manager.time, initial_time)
        baseline_attr = "_initial_molar_bulk_concentration_for_export"
        if not hasattr(self, baseline_attr):
            setattr(self, baseline_attr, {})
        initial_concentrations = getattr(self, baseline_attr)

        for comp in self.fluid.components:
            if comp.name == "Li+":
                for subdomain in sds:
                    concentration = self.evaluate_and_scale_compositional(
                        [subdomain], "molar_bulk_concentration", "", component=comp
                    )
                    key = (comp.name, subdomain.id)
                    if is_initial_time:
                        initial_concentrations[key] = concentration.copy()
                    if key not in initial_concentrations:
                        raise RuntimeError(
                            "Initial molar_bulk_concentration has not been stored for "
                            f"{comp.name} on subdomain {subdomain.id}. Export the "
                            "initial time before exporting species concentration "
                            "anomalies."
                        )
                    initial_concentration = initial_concentrations[key]
                    data.append(
                        (
                            subdomain,
                            f"{comp.name}_bulk_concentration_anomaly",
                            concentration - initial_concentration,
                        )
                    )
        return data


class ExportingDataForMineralDissolution:
    def data_to_export(self) -> list[DataInput]:
        data = super().data_to_export()
        # sds=self.mdg.subdomains(dim=self.nd)
        sds = self.mdg.subdomains()

        for subdomain in sds:
            porosity = self.evaluate_and_scale([subdomain], "porosity", "-")
            data.append((subdomain, "porosity", porosity))

            for comp in self.fluid.components:
                concentration = self.evaluate_and_scale_compositional(
                    [subdomain], "molar_bulk_concentration", "", component=comp
                )
                data.append(
                    (subdomain, "bulk_concentration_" + comp.name, concentration)
                )
                if comp.name == "Li+":
                    lithium_concentration = concentration / porosity
                    data.append(
                        (subdomain, "lithium_concentration", lithium_concentration)
                    )

        return data


class ExportingCellDarcyFlux:
    @staticmethod
    def _reconstruct_cell_vectors(
        domain: pp.Grid, face_fluxes: np.ndarray
    ) -> np.ndarray:
        """Least-squares reconstruction of a cell-wise vector from face fluxes.

        For each cell, solves ``N.T @ q = f`` in the least-squares sense, where the rows
        of ``N.T`` are the outward, area-weighted face normals of the cell and ``f`` are
        the corresponding outward face fluxes. This is done for all cells at once via
        the per-cell normal equations ``(N @ N.T) q = N @ f``, using a pseudo-inverse
        (minimum-norm solution, as ``np.linalg.lstsq``) for rank-deficient cells.

        Parameters:
            domain: Grid on which the face fluxes are defined.
            face_fluxes: Face-wise fluxes, one per face of ``domain``.

        Returns:
            Array of shape ``(domain.dim, domain.num_cells)`` with the cell vectors.

        """
        dim = domain.dim
        num_cells = domain.num_cells

        # cell_faces is easier to access in CSC format: columns are cells, with the
        # faces of each cell in ``indices`` and the orientation signs in ``data``.
        cell_faces = domain.cell_faces.tocsc()
        faces = cell_faces.indices
        signs = cell_faces.data
        cells = np.repeat(np.arange(num_cells), np.diff(cell_faces.indptr))

        # Outward normals (integrated, i.e. normal * face area) and outward fluxes, one
        # entry per (cell, face) pair.
        normals = domain.face_normals[:dim, faces] * signs
        fluxes = face_fluxes[faces] * signs

        # Accumulate the normal equations per cell: A = sum n n.T, b = sum f n.
        lhs = np.zeros((num_cells, dim, dim), dtype=float)
        rhs = np.zeros((num_cells, dim), dtype=float)
        for i in range(dim):
            rhs[:, i] = np.bincount(
                cells, weights=fluxes * normals[i], minlength=num_cells
            )
            for j in range(dim):
                lhs[:, i, j] = np.bincount(
                    cells, weights=normals[i] * normals[j], minlength=num_cells
                )

        q = np.linalg.pinv(lhs) @ rhs[..., None]
        return q[..., 0].T

    def interpolate_darcy_flux(self):
        """Reconstruct the cell-centered volumetric Darcy velocity [m/s].

        The face-wise ``darcy_flux`` of the model is not a volumetric flux in general:

        - If ``params["fractional_flow"]`` is False, ``darcy_flux`` is :math:`K \\nabla
          p` (without any mobility). The volumetric velocity is obtained by
          multiplying with the phase mobility :math:`1/\\mu`.
        - If ``params["fractional_flow"]`` is True, the total (element) mass mobility
          is part of the permeability entering the Darcy flux discretization, i.e.
          ``darcy_flux`` is :math:`M K \\nabla p` with :math:`M` =
          ``total_element_mass_mobility``. The volumetric velocity is then obtained by
          multiplying with the phase mobility and dividing by :math:`M`.

        The conversion is applied cell-wise on the reconstructed cell vectors. It is
        therefore an approximation of the face-wise conversion, since the mobility
        entering a face flux is an average of the neighbouring cells.

        Returns:
            The highest-dimensional subdomain, the cell-wise velocity vectors of shape
            ``(domain.dim, domain.num_cells)``, and their magnitude.

        """

        # Use the highest-dimensional subdomain.
        # For a 3D matrix grid, this should be the 3D domain.
        domain = max(self.mdg.subdomains(), key=lambda sd: sd.dim)

        face_fluxes = self.equation_system.evaluate(
            self.darcy_flux(self.mdg.subdomains())
        )
        face_fluxes = np.asarray(face_fluxes).ravel()

        cell_fluxes = self._reconstruct_cell_vectors(domain, face_fluxes)

        # Convert to a volumetric velocity. The reference phase is the only fluid
        # phase in the single-phase models for which the mass mobility is defined.
        mobility_op = self.phase_mobility(self.fluid.reference_phase, [domain])
        if self.params.get("fractional_flow", False):
            mobility_op = mobility_op / self.total_element_mass_mobility([domain])
        scale = np.asarray(self.equation_system.evaluate(mobility_op), dtype=float)
        # Scalar results (e.g. constant viscosity) are broadcast to all cells.
        cell_fluxes = cell_fluxes * np.broadcast_to(scale.ravel(), (domain.num_cells,))


        darcy_flux_magnitude = np.linalg.norm(cell_fluxes, axis=0)

        return domain, cell_fluxes, darcy_flux_magnitude



    def Damkohler_number(self):
        """Compute the Damkohler number for each cell in the highest-dimensional subdomain.

        The Damkohler number is defined as the ratio of the reaction rate to the
        transport rate. It is a dimensionless number that characterizes the relative
        importance of reaction and transport processes in a system.

        Returns:
            damkohler_number: An array of Damkohler numbers for each cell in the
                  highest-dimensional subdomain.

        """
        domain, cell_fluxes, darcy_flux_magnitude = self.interpolate_darcy_flux()
        dim = domain.dim

        # Compute characteristic length scale for each cell (e.g., cell diameter).
        cell_diameters = np.power(domain.cell_volumes, 1 / dim)

        porosity = self.evaluate_and_scale([domain], "porosity", "-")



        if hasattr(self, "reactions"):
            # If reactions are defined, use them to compute the reaction rate.
            for reaction in self.reactions:
                if reaction.name == "LiX_dissolution":
                    k_0 = self.rate_constant(reaction)
                    # Compute Damkohler number: Da = (reaction_rate * characteristic_length) / (darcy_velocity)
                    damkohler_number = (k_0 * cell_diameters * porosity) / darcy_flux_magnitude
                    return damkohler_number
        else:
            # If no reactions are defined, use a default value.
            return np.zeros(domain.num_cells)










    def data_to_export(self) -> list[DataInput]:
        data = super().data_to_export()
        # sds=self.mdg.subdomains(dim=self.nd)
        sds = self.mdg.subdomains()

        domain, darcy_flux, darcy_flux_magnitude = self.interpolate_darcy_flux()
        damkohler_number = self.Damkohler_number()

        if domain.dim == 3:
            vertical_flux = darcy_flux[2, :]
        elif domain.dim == 2:
            vertical_flux = darcy_flux[1, :]
        else:
            vertical_flux = darcy_flux[0, :]

        for subdomain in sds:
            if subdomain.dim == domain.dim:
                data.append(
                    (
                        subdomain,
                        "darcy_flux",
                        darcy_flux,
                    )
                )

                data.append(
                    (
                        subdomain,
                        "darcy_flux_magnitude",
                        darcy_flux_magnitude,
                    )
                )

                data.append(
                    (
                        subdomain,
                        "vertical_darcy_flux",
                        vertical_flux,
                    )
                )

                data.append(
                    (
                        subdomain,
                        "damkohler_number",
                        damkohler_number,
                    )
                )


        return data
