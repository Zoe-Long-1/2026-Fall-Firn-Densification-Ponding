"""Verification of the heat solver against an analytical solution.

Homogeneous slab 0 < z < L, T = T0 on both faces, initial condition
T0 + A sin(pi z / L).  Exact solution:

    T(z, t) = T0 + A sin(pi z / L) exp(-kappa pi^2 t / L^2)
"""
import numpy as np
from firnmodel.heat import heat_step, thomas


def run_case(n, nt, theta):
    L, kappa, T0, A = 10.0, 1.0e-6, 260.0, 5.0
    t_end = 0.5 * L ** 2 / (np.pi ** 2 * kappa)
    dz = np.full(n, L / n)
    z = np.cumsum(dz) - 0.5 * dz
    k = np.full(n, 2.0)
    rho_c = k / kappa
    T = T0 + A * np.sin(np.pi * z / L)
    dt = t_end / nt
    for _ in range(nt):
        T = heat_step(T, dz, k, rho_c, dt, T0, T0, bottom="dirichlet",
                      T_bot_old=T0, T_bot_new=T0, theta=theta)
    exact = T0 + A * np.sin(np.pi * z / L) * np.exp(-kappa * np.pi ** 2 * t_end / L ** 2)
    return np.sqrt(np.mean((T - exact) ** 2))


def test_thomas_matches_dense_solve():
    rng = np.random.default_rng(0)
    n = 30
    a, c = rng.random(n), rng.random(n)
    b = 3.0 + rng.random(n)
    d = rng.random(n)
    M = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    assert np.allclose(thomas(a, b, c, d), np.linalg.solve(M, d))


def test_second_order_in_space():
    # Crank-Nicolson with many steps so the spatial error dominates
    e1, e2 = run_case(20, 2000, 0.5), run_case(40, 2000, 0.5)
    assert 1.8 < np.log2(e1 / e2) < 2.2


def test_first_order_in_time_backward_euler():
    e1, e2 = run_case(400, 20, 1.0), run_case(400, 40, 1.0)
    assert 0.8 < np.log2(e1 / e2) < 1.2


def test_steady_state_with_basal_heat_flux():
    """Fixed surface temperature Ts and heat flux q into the base.

    Steady state of rho c dT/dt = d/dz(k dT/dz) with T(0) = Ts and
    k dT/dz = q at the base (z positive downward, heat flowing upward):
        T(z) = Ts + q z / k
    The finite-volume scheme reproduces this linear profile exactly.
    """
    n, L, k0, Ts, q = 50, 20.0, 1.0, 250.0, 0.05
    dz = np.full(n, L / n)
    z = np.cumsum(dz) - 0.5 * dz
    k = np.full(n, k0)
    rho_c = np.full(n, 1.0e6)
    T = np.full(n, Ts)
    for _ in range(2000):                       # backward Euler, long steps
        T = heat_step(T, dz, k, rho_c, 1.0e7, Ts, Ts, bottom="neumann", q_bot=q)
    assert np.allclose(T, Ts + q * z / k0, atol=1e-8)


def test_backward_euler_never_overshoots_sudden_warming():
    """Surface jumps from -10 to 0 degC with a large step (kappa dt/dz^2 = 8.6):
    backward Euler must stay at or below 0 degC (discrete maximum principle)."""
    n = 100
    dz = np.full(n, 0.1); k = np.full(n, 2.0); rho_c = k / 1.0e-6
    T = np.full(n, 263.15)
    for _ in range(10):
        T = heat_step(T, dz, k, rho_c, 86400.0, 273.15, 273.15, bottom="neumann", theta=1.0)
        assert T.max() <= 273.15 + 1e-9 and T.min() >= 263.15 - 1e-9
