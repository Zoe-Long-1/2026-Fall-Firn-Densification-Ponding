"""Verification of the overburden (viscous) densification law.

For one layer at fixed temperature, no liquid water and constant stress,
    d rho/dt = rho sigma / eta,   eta = K rho exp(b rho),   K = eta0 e^{a(Tm-T)} / c
reduces to exp(b rho) d rho = (sigma / K) dt, so
    rho(t) = ln( exp(b rho0) + b sigma t / K ) / b
"""
import numpy as np
import firnmodel.densification as D
from firnmodel.constants import T_MELT, SEC_PER_DAY


def exact(rho0, sigma, T, t):
    K = D.ETA0 * np.exp(D.A_ETA * (T_MELT - T)) / D.C_ETA
    return np.log(np.exp(D.B_ETA * rho0) + D.B_ETA * sigma * t / K) / D.B_ETA


def run_single(rho0, pond, T, days, dt_days):
    rho = np.array([rho0]); dz = np.array([0.01]); lw = np.zeros(1)
    m = rho0 * dz[0]                       # layer mass stays fixed
    sigma = D.G * (pond + 0.5 * m)
    for _ in range(int(round(days / dt_days))):
        rho = D.densify_overburden(rho, np.array([T]), m / rho, lw, pond, dt_days * SEC_PER_DAY)
    return rho[0], sigma


def test_overburden_matches_analytical():
    rho_num, sigma = run_single(350.0, 2000.0, 263.15, 200, 1.0)
    rho_ex = exact(350.0, sigma, 263.15, 200 * SEC_PER_DAY)
    assert abs(rho_num - rho_ex) < 0.01 * (rho_ex - 350.0)


def test_stress_is_weight_above():
    rho = np.full(5, 400.0); dz = np.full(5, 0.5); lw = np.zeros(5)
    s = D.overburden_stress(rho, dz, lw, pond=100.0)
    assert np.allclose(s, D.G * (100.0 + 200.0 * (np.arange(5) + 0.5)))


def test_no_load_no_compaction():
    rho = D.densify_overburden(np.array([350.0]), np.array([260.0]), np.array([1e-12]),
                               np.zeros(1), 0.0, SEC_PER_DAY)
    assert abs(rho[0] - 350.0) < 1e-6
