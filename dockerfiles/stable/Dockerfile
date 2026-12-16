# Docker image to install the stable version of PorePy (e.g.,
# the latest push to the branch main).
#
# To access the docker image:
#
#    docker pull porepy/stable:latest
#
# To run (sharing the current directory with the container):
#
#    docker run -ti -v $(pwd):/workdir/shared porepy/stable:latest
#
# From the next release on, the container runs as the user porepy (UID 1000). If your
# user on the host has a different UID and you cannot write to the shared directory,
# add --user root.
#
# To save a modified container, from host:
#
#    docker commit porepy TAG_FOR_NEW_IMAGE
#    docker run -ti TAG_FOR_NEW_IMAGE  # will contain modifications.
#
# For more information, see the docker documentation.

# Use the base PorePy image; most of the heavy lifting is done from there.
# The stable image is built from main. Until the next release, main's copy of this file
# uses the older, pip-based porepy/base:latest; this version takes effect when develop
# is merged into main.
FROM porepy/base:develop

# Branch to check out. Defaults to main. Can be overridden at build time, e.g.,
# to build from a PR branch using --build-arg POREPY_BRANCH=<branch_name>.
ARG POREPY_BRANCH=main

## Download PorePy from github
# Make sure we are in the home directory
WORKDIR ${POREPY_HOME}
# Check out the specified branch (default: main)
RUN git fetch && git checkout ${POREPY_BRANCH} && git pull
# Install dependencies added to pyproject.toml since the base image was built.
RUN uv pip install --no-cache -e ".[testing,development]"

# Run tests to check that everything works.
# NOTE: When run as a GH action (presumably after a PR to the develop branch
# was accepted, e.g., when the tests have already been run on GH), this should
# only fail if the docker image itself is flawed.
# Run on a single thread to make results (e.g., from the pypardiso solver)
# deterministic. The variables are set for this command only, so that the image itself
# is not restricted to a single thread.
WORKDIR ${POREPY_HOME}/tests
RUN OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    pytest
WORKDIR ${POREPY_HOME}
