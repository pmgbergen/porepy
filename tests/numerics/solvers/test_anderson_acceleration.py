"""Tests for Anderson acceleration.

The tests check convergence on fixed-point problems with known solutions,
and ensure that reset and the cap on depth works.

"""

from typing import Callable

import numpy as np
import pytest

from porepy.numerics.solvers.anderson_acceleration import AndersonAcceleration

FixedPointMap = Callable[[np.ndarray], np.ndarray]


def _linear_problem(
    n: int = 6, rho: float = 0.9, seed: int = 42
) -> tuple[FixedPointMap, np.ndarray]:
    """FPI g(x) = A x + b with known fixed point."""
    np.random.seed(42)
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    A = rho * M / np.linalg.norm(M, 2)
    b = rng.standard_normal(n)
    x_exact = np.linalg.solve(np.eye(n) - A, b)

    def g(x: np.ndarray) -> np.ndarray:
        return A @ x + b

    return g, x_exact


def _fixed_point_iterate(
    g: FixedPointMap,
    x0: np.ndarray,
    accelerator: AndersonAcceleration | None = None,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> tuple[np.ndarray, int]:
    """Run FPI, optionally with Anderson acceleration.

    Returns the final iterate and the number of iterations used.

    """
    x = x0.copy()
    for k in range(max_iter):
        gx = g(x)
        fx = gx - x
        if np.linalg.norm(fx) < tol:
            return x, k
        x = gx if accelerator is None else accelerator.apply(gx, fx, k)
    return x, max_iter


@pytest.mark.parametrize(
    "depth, max_iter",
    [
        (1, 50),  # Observed: 35 iterations.
        (3, 25),  # Observed: 17 iterations.
        (6, 10),  # Observed: 7 = n + 1, expected since full-depth AA ~ GMRES.
    ],
)
def test_linear_convergence(depth: int, max_iter: int) -> None:
    """AA converges to the fixed point of a contractive FPI.

    The iteration bounds are based on observed counts, with a margin.

    """
    n = 6
    g, x_exact = _linear_problem(n)
    aa = AndersonAcceleration(dimension=n, depth=depth)
    x, num_iter = _fixed_point_iterate(g, np.zeros(n), aa)
    assert num_iter <= max_iter
    np.testing.assert_allclose(x, x_exact, rtol=0, atol=1e-8)


def test_full_depth_beats_plain_iteration() -> None:
    """With depth equal to the dimension, AA on a linear problem is like
    GMRES and should need fewer iterations than plain fixed-point iteration.

    """
    n = 6
    g, x_exact = _linear_problem(n)
    x0 = np.zeros(n)

    _, n_plain = _fixed_point_iterate(g, x0)
    x_aa, n_aa = _fixed_point_iterate(g, x0, AndersonAcceleration(n, n))

    np.testing.assert_allclose(x_aa, x_exact, rtol=0, atol=1e-8)
    assert n_aa < n_plain  # The assertion can be made stricter


def test_nonlinear_convergence() -> None:
    """AA converges for g(x) = cos(x)."""
    n = 4
    exact_FP = 0.7390851332151607  # Unique fixed point of cos.
    aa = AndersonAcceleration(dimension=n, depth=3)
    x, num_iter = _fixed_point_iterate(np.cos, np.linspace(0, 1, n), aa)
    assert num_iter < 1000
    np.testing.assert_allclose(x, exact_FP, rtol=0, atol=1e-8)


def test_iteration_zero_resets_history() -> None:
    """Calling ``apply`` with ``iteration=0`` resets history and returns gk.

    At iteration 0, ``apply`` calls ``reset`` (setting ``Fk`` and ``Gk`` to 0
    and resets the history depth ``mk`` to 0).
    The previous stored ``fk`` and ``gk`` are overwritten.
    Since ``_fixed_point_iterate`` passes ``iteration=0`` on its first call
    to ``apply``, every run starts from an empty history. Reusing the same
    ``AndersonAcceleration`` object for a second run should therefore give
    identical results.

    """
    n = 5
    g, _ = _linear_problem(n)
    aa = AndersonAcceleration(dimension=n, depth=3)

    x1, n1 = _fixed_point_iterate(g, np.zeros(n), aa)
    # The first run has built up a history, so the reset below is meaningful.
    assert aa._mk > 0
    x2, n2 = _fixed_point_iterate(g, np.zeros(n), aa)
    assert n1 == n2
    np.testing.assert_array_equal(x1, x2)

    # Calling apply directly with iteration=0 returns gk unchanged and empties
    # the history.
    assert aa._mk > 0
    gk = np.arange(n, dtype=float)
    out = aa.apply(gk, np.ones(n), iteration=0)
    np.testing.assert_array_equal(out, gk)
    assert aa._mk == 0
    np.testing.assert_array_equal(aa._Fk, 0)
    np.testing.assert_array_equal(aa._Gk, 0)


def test_depth_is_capped() -> None:
    """The history never grows beyond the requested depth."""
    n, depth = 5, 2
    np.random.seed(42)
    rng = np.random.default_rng(0)
    aa = AndersonAcceleration(dimension=n, depth=depth)
    for k in range(10):
        out = aa.apply(rng.standard_normal(n), rng.standard_normal(n), k)
        assert out.shape == (n,)
        assert aa._mk == min(k, depth)
