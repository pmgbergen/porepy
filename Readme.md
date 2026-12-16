![Pytest](https://github.com/pmgbergen/porepy/actions/workflows/run-pytest.yml/badge.svg)
![Pytest including slow](https://github.com/pmgbergen/porepy/actions/workflows/run-pytest-all.yml/badge.svg)
![Mypy, ruff, isort](https://github.com/pmgbergen/porepy/actions/workflows/run-static-checks.yml/badge.svg)
![Tutorials](https://github.com/pmgbergen/porepy/actions/workflows/check_tutorials.yml/badge.svg)
[![DOI](https://zenodo.org/badge/89228838.svg)](https://zenodo.org/badge/latestdoi/89228838)
[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)


# PorePy: A Simulation Tool for Fractured and Deformable Porous Media written in Python.
PorePy is a simulation tool that targets multiphysics processes in fractured porous media. PorePy comes with:
* Functionality for automatic mesh generation for complex fracture networks in two and three dimensions.
* Numerical methods that allow for simulation of non-linearly coupled multiphysics processes.
* Ready-made simulation setups for coupled processes, including:
    * Thermo-poromechanics coupled with fracture deformation.
    * Multiphase flow and transport.

    The code design prioritizes easy adaptation of these setups to allow for rapid prototyping.

The video below showcases a fully coupled flow and heat transport simulation in a fractured porous medium with 52 fractures.
In the simulation, cold fluid is injected through an injection well in the top right of the domain and produced from a production well on the opposite side.

<p align="center">
    <img src='tutorials/img/showcase_thermohydro.gif' width=540>
</p>

# How do I get started?
The best place to start is the [tutorials]( https://github.com/pmgbergen/porepy/tree/develop/tutorials); we suggest looking at the Readme file for guidance on how to approach the tutorials.
The tutorials show how to use the code for various common cases and explain key PorePy functionality.
For additional inspiration, the [examples](https://github.com/pmgbergen/porepy/tree/develop/src/porepy/examples) folder contains a curated collection of simulation setups, including flow and poromechanics benchmarks, which can serve as starting points for your own simulations.

The code can be accessed in several ways:
*	The most immediate access is running PorePy in your web browser. If you have a GitHub account, use a GitHub codespace for PorePy following [these instructions]( https://docs.github.com/en/codespaces/developing-in-a-codespace/creating-a-codespace-for-a-repository#creating-a-codespace-for-a-repository). Note that the building time will be a few minutes.
*	If you want to run the code on your own machine, you have two options:
    *	We recommend the PorePy Docker images (requires [Docker](https://www.docker.com/)): `docker pull porepy/stable`, then `docker run -it porepy/stable`.
    *	For development, we recommend VS Code [Dev Containers](https://code.visualstudio.com/docs/devcontainers/containers) based on the image `porepy/dev:latest`.
    PorePy is installed in editable mode at `/workdir/porepy` in the container; add it to a [multi-root workspace](https://code.visualstudio.com/docs/editor/workspaces/multi-root-workspaces) to work on it alongside your project.
    Note that changes there are stored in the container only, so commit and push them before rebuilding.
    *	Working in the `dev` image (and in Codespaces):
        *	The container runs as the user `porepy`, who has `sudo` rights.
        *	Python packages are installed in the virtual environment `/workdir/.venv`, which is first on `PATH`, so `python`, `pytest`, `mypy` etc. work as usual. Install more packages with `uv pip install <package>` (or `pip install <package>`), without `sudo`.
        *	`uv run <command>` is the same as `<command>`. Do not use `uv sync` or `uv add` in the container; they create a separate environment.
        *	When sharing a directory with the container (`docker run -v ...`) from a Linux host, files are written as user ID 1000, which is the first user on most Linux and WSL installations. If your user ID differs and you cannot write to the shared directory, start the container with `--user root`.
        *	If the terminal reports that a locale is not available, run `export LANG=C.UTF-8`.
        *	The `stable` image keeps the previous setup (root user, packages installed with `pip` into the system Python) until the next release.
    *	If running large simulations, you may want to consider the image containing the [PETSc](https://www.mcs.anl.gov/petsc/) library and linear solvers for PorePy: `docker pull porepy/extended`. Please note that the included pp_solver library is somewhat experimental and has limited documentation.
    *	To install PorePy manually, follow the [install instructions]( https://github.com/pmgbergen/porepy/blob/develop/Install.md).

Documentation can be found [here](https://pmgbergen.github.io/porepy/html/docsrc/porepy/porepy.html) (still under construction).

# How can I get involved?
Please see the [guidelines]( https://github.com/pmgbergen/porepy/blob/develop/CONTRIBUTING.md) for contributing.

# Acknowledgements
PorePy is mainly developed by the [Porous Media Group](https://www4.uib.no/en/research/research-groups/porous-media-group) at the University of Bergen, Norway.
The software is developed under projects funded by the Research Council of Norway, the European Research Council and Equinor.


# Citing
If you use PorePy in your research, we ask you to cite the following publication

Keilegavlen, E., Berge, R., Fumagalli, A., Starnoni, M., Stefansson, I., Varela, J., & Berre, I. PorePy: an open-source software for simulation of multiphysics processes in fractured porous media. Computational Geosciences,  25, 243–265 (2021), [doi:10.1007/s10596-020-10002-5](https://doi.org/10.1007/s10596-020-10002-5)
