"""Tests for the telegraph-model schemes and the local T^4 step.

Run from the repository root:  pytest -q
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from telegraph_wb import operators, run  # noqa: E402
from t4_local_solve import random_trials  # noqa: E402

N = 100
DX = 1.0 / N


@pytest.mark.parametrize("eps", [1.0, 1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("dt_over_dx2", [1e-3, 0.45, 10.0, 1000.0])
def test_wb_implicit_matrix_structure(eps, dt_over_dx2):
    """Theorem 1: Z-matrix with unit row and column sums, nonnegative inverse."""
    A = operators(N, DX, dt_over_dx2 * DX**2, eps, 1.0, "wb_implicit")[0].toarray()
    off = A - np.diag(np.diag(A))
    assert off.max() <= 0.0
    assert np.abs(A.sum(axis=1) - 1).max() < 1e-8
    assert np.abs(A.sum(axis=0) - 1).max() < 1e-8
    assert np.linalg.inv(A).min() >= 0.0


@pytest.mark.parametrize("eps", [1.0, 1e-2, 1e-4])
@pytest.mark.parametrize("dt_over_dx2", [0.45, 1000.0])
def test_wb_implicit_realizable_for_any_dt(eps, dt_over_dx2):
    """Characteristic variables w+- stay nonnegative on discontinuous box data, even for huge dt."""
    r = run("wb_implicit", eps, init="box", dt=dt_over_dx2 * DX**2)
    assert r["wmin"] >= 0.0


def test_conservation_wb_implicit():
    """Unit column sums imply the total of w+ + w- is conserved."""
    from telegraph_wb import shift  # noqa: F401  (import check)
    import scipy.sparse.linalg as spla
    A, B = operators(N, DX, 0.45 * DX**2, 1e-3, 1.0, "wb_implicit")
    w = np.random.default_rng(1).random(2 * N)
    w1 = spla.spsolve(A.tocsc(), B @ w)
    assert abs(w1.sum() - w.sum()) < 1e-10 * w.sum()


def test_upwind_fails_but_wb_is_accurate_in_diffusive_regime():
    """At eps = 1e-3, upwind errors are ~98%; well-balanced errors are ~0.1% (N = 100)."""
    assert run("upwind_implicit", 1e-3)["relerr"] > 0.9
    assert run("upwind_explicit", 1e-3)["relerr"] > 0.9
    assert run("wb_implicit", 1e-3)["relerr"] < 2e-3
    assert run("wb_imex", 1e-3)["relerr"] < 2e-3


def test_step_counts_at_small_eps():
    """Explicit upwind needs ~50x more steps than the implicit WB scheme at eps = 1e-4."""
    assert run("upwind_explicit", 1e-4)["steps"] == 22223
    assert run("wb_implicit", 1e-4)["steps"] == 445


def test_worst_case_error_over_eps_is_first_order():
    """sup over eps of the error halves when N doubles (observed order ~1)."""
    eps_grid = np.logspace(-6, 0, 13)
    sup = [max(run("wb_implicit", e, N=n)["relerr"] for e in eps_grid) for n in (100, 200)]
    order = np.log2(sup[0] / sup[1])
    assert 0.9 < order < 1.2


def test_t4_local_step_is_realizable():
    r = random_trials(trials=2000, seed=0)
    assert r["violations"] == 0
    assert r["non_monotone"] == 0
