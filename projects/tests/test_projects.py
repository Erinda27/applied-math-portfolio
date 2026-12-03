"""Checks that each project still agrees with the theory it claims to reproduce.

Run from the repository root:  pytest projects/tests -q
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(folder, module):
    spec = importlib.util.spec_from_file_location(module, ROOT / folder / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


heat = load("heat-equation", "heat")
ode = load("ode-integrators", "integrators")
ts = load("time-series-forecasting", "forecast")
nn = load("parallel-neural-network", "mlp_parallel")


# ---------- heat equation ----------

def test_heat_schemes_are_second_order():
    h, err_ex, err_cn = heat.convergence()
    assert heat.observed_order(h, err_ex) == pytest.approx(2.0, abs=0.05)
    assert heat.observed_order(h, err_cn) == pytest.approx(2.0, abs=0.05)


def test_ftcs_blow_up_matches_von_neumann():
    measured, predicted, _ = heat.von_neumann()
    assert measured == pytest.approx(predicted, rel=1e-3)


def test_banded_solver_matches_dense_crank_nicolson():
    nx, dt = 30, 0.01
    x = np.linspace(0, 1, nx + 1); dx = 1 / nx; r = dt / dx**2; m = nx - 1
    A = np.diag((1 + r) * np.ones(m)) - np.diag(r / 2 * np.ones(m - 1), 1) - np.diag(r / 2 * np.ones(m - 1), -1)
    Bm = np.diag((1 - r) * np.ones(m)) + np.diag(r / 2 * np.ones(m - 1), 1) + np.diag(r / 2 * np.ones(m - 1), -1)
    u = np.sin(np.pi * x); u[1:-1] = np.linalg.solve(A, Bm @ u[1:-1])
    assert np.allclose(heat.crank_nicolson(np.sin(np.pi * x), dx, dt, 1), u, atol=1e-13)


def test_rannacher_removes_crank_nicolson_oscillations():
    _, ref, u_cn, u_ra, _ = heat.rough_data()
    assert np.max(np.abs(u_ra - ref)) < 0.05 * np.max(np.abs(u_cn - ref))


# ---------- ODE integrators ----------

def test_euler_and_rk4_orders():
    h, res = ode.convergence()
    assert ode.observed_order(h, res["Euler"]) == pytest.approx(1.0, abs=0.05)
    assert ode.observed_order(h, res["RK4"]) == pytest.approx(4.0, abs=0.1)


def test_verlet_conserves_shadow_energy_exactly():
    h = 0.1; t = np.arange(0, 500 + h / 2, h)
    y = ode.verlet([1.0, 0.0], t)
    shadow = ode.shadow_energy(y, h)
    assert np.max(np.abs(shadow - shadow[0])) < 1e-12
    assert np.max(np.abs(ode.energy(y) - 0.5)) == pytest.approx(h**2 / 8, rel=0.02)


def test_lotka_volterra_verlet_invariant_stays_bounded():
    h = 0.2; t = np.arange(0, 4000 + h / 2, h)
    out = ode.lv_verlet(10.0, 5.0, t)
    H = ode.lv_invariant(out[:, 0], out[:, 1])
    first, last = np.abs(H[: len(H) // 2] - H[0]).max(), np.abs(H[len(H) // 2:] - H[0]).max()
    assert last < 1.1 * first                      # no growth in the second half


# ---------- time series ----------

def test_bic_recovers_true_order_and_ci_covers_truth():
    y = ts.load_series(np.random.default_rng(42))[:-ts.H]
    p = ts.select_order(y)
    assert p == 2
    phi, _, se, *_ = ts.fit_joint(y, p)
    assert np.all(np.abs(phi - ts.PHI_TRUE) < 1.96 * se)


def test_psi_weights_of_ar1_are_powers():
    assert np.allclose(ts.psi_weights(np.array([0.5]), 5), 0.5 ** np.arange(5))


def test_seasonal_naive_repeats_last_year():
    train = np.arange(36.0)
    assert np.array_equal(ts.seasonal_naive(train), np.tile(np.arange(24.0, 36.0), 2))


def test_prediction_interval_coverage_is_close_to_nominal():
    _, _, covered = ts.monte_carlo(reps=200, seed=3)
    assert 0.92 < covered.mean() < 0.98


# ---------- neural network ----------

@pytest.fixture(scope="module")
def net():
    rng = np.random.default_rng(0)
    X, y = nn.make_spirals(600, rng)
    return nn.init(nn.SIZES, np.random.default_rng(1)), X, y


def test_backprop_matches_finite_differences(net):
    params, X, y = net
    assert nn.gradient_check(params, X[:200], y[:200]) < 1e-7


def test_weighted_shards_give_full_gradient(net):
    params, X, y = net
    weighted, plain = nn.shard_check(params, X, y, splits=(100, 250))
    assert weighted < 1e-14
    assert plain > 1e-6                            # the naive mean really is wrong
