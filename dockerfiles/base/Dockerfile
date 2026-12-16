# This is the base Dockerfile for creating a PorePy installation. It is not intended for
# direct use, instead use the development or stable images (both available on
# DockerHub).
#
# The image is pushed as porepy/base:develop. The tag porepy/base:latest holds the older,
# pip-based base image, which the stable image uses until the next release.
#
# Python packages are installed with uv (https://docs.astral.sh/uv/) into one shared
# virtual environment, /workdir/.venv, which is first on PATH. Add packages with
# `uv pip install <package>` (or `pip install <package>`), without sudo. The container
# runs as the non-root user porepy (UID 1000), who has passwordless sudo.

# Base the Docker image on the official Python image.
FROM python:3.15-slim

# Keeps Python from generating .pyc files in the container
ENV PYTHONDONTWRITEBYTECODE=1
# Turns off buffering for easier container logging
ENV PYTHONUNBUFFERED=1
# Default locale. en_US.UTF-8 is also generated below, since editors and terminals often
# forward it from the host (see issue #1823).
ENV LANG=C.UTF-8

ENV HOME=/workdir
ENV POREPY_HOME=${HOME}/porepy

# Set during the build only: avoids debconf warnings from apt-get.
ARG DEBIAN_FRONTEND=noninteractive

# Install system packages. Most of these are needed for gmsh. sudo, tig and htop are for
# convenience, and locales is needed to generate en_US.UTF-8.
RUN apt-get update \
 && apt-get install -y build-essential \
                       vim \
                       git \
                       libglu1-mesa \
                       libxrender1 \
                       libxcursor1 \
                       libxft2 \
                       libxinerama1 \
                       ffmpeg \
                       libglx-mesa0 \
                       libgl1 \
                       libsm6 \
                       libxext6 \
                       python3-tk \
                       sudo \
                       tig \
                       htop \
                       locales \
 && sed -i 's/^# *en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen \
 && locale-gen

# Install uv, pinned to a fixed version.
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /usr/local/bin/

# Use LF line endings in all repositories: CRLF line endings are converted on commit.
RUN git config --system core.autocrlf input

# Create the non-root user porepy, with passwordless sudo and ${HOME} as home directory.
# UID 1000 matches the first user on most Linux and WSL hosts, which avoids permission
# problems with bind mounts.
RUN groupadd --gid 1000 porepy \
 && useradd --uid 1000 --gid 1000 --home-dir ${HOME} --no-create-home --shell /bin/bash porepy \
 && mkdir -p ${HOME} \
 && chown porepy:porepy ${HOME} \
 && echo "porepy ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/porepy \
 && chmod 0440 /etc/sudoers.d/porepy

# Everything below, and the container itself, runs as porepy.
USER porepy
WORKDIR ${HOME}

# The shared virtual environment, first on PATH. The uv settings:
#   UV_LINK_MODE=copy: copy files from uv's cache instead of linking to them.
#   UV_NO_PROJECT=1: `uv run <command>` runs <command> in this environment, instead of
#     creating a separate environment inside the repository. Set UV_NO_PROJECT=0 for your
#     own uv projects.
#   UV_PYTHON_PREFERENCE=system: `uv venv` uses the image's Python unless another
#     version is requested explicitly.
ENV VIRTUAL_ENV=${HOME}/.venv
ENV PATH=${VIRTUAL_ENV}/bin:${PATH} \
    UV_LINK_MODE=copy \
    UV_NO_PROJECT=1 \
    UV_PYTHON_PREFERENCE=system

# Create the environment from the image's Python, with pip included.
RUN uv venv --no-cache --seed ${VIRTUAL_ENV} --python /usr/local/bin/python

# Fetch PorePy from GitHub to code directory
RUN git clone https://github.com/pmgbergen/porepy.git ${POREPY_HOME}
# Move to PorePy sub-directory
WORKDIR ${POREPY_HOME}

# Install PorePy in editable mode, with the testing and development dependencies, and
# pypardiso. pypardiso also installs mkl and some other packages, all of which are useful
# for achieving good performance. --no-cache keeps uv's cache out of the image.
RUN uv pip install --no-cache -e ".[testing,development]" pypardiso

# List the installed packages in the build log.
RUN uv pip freeze

# Move back to code directory
WORKDIR ${HOME}
