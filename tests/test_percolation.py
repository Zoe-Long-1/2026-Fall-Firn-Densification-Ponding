"""Verification of the percolation (advection) scheme.

Firn at 0 degC (no refreezing), uniform density, constant meltwater input F
[kg m^-2 s^-1].  Behind the wetting front the mobile water content is F / v and
the pores also hold irreducible water theta_i = s_wi * porosity * rho_w, so by
mass balance the front moves at

    u = F / (F / v + theta_i)

(a kinematic shock).  With s_wi = 0 it moves at exactly v.
"""
import numpy as np
from firnmodel.hydrology import route_water, saturation_capacity
from firnmodel.constants import T_MELT, SEC_PER_DAY


def front_depth(dz_layer, s_wi, days=10.0, v_mpd=1.0, F_mmd=20.0, rho0=500.0):
    L = 30.0
    n = int(round(L / dz_layer))
    dz = np.full(n, dz_layer)
    rho = np.full(n, rho0)
    T = np.full(n, T_MELT)
    lw = np.zeros(n)
    dt = SEC_PER_DAY
    for _ in range(int(days)):
        route_water(T, rho, dz, lw, F_mmd, dt, v_mpd / SEC_PER_DAY, s_wi=s_wi,
                    scheme="advection")
    z = np.cumsum(dz) - 0.5 * dz
    # front = depth where the water content falls to half its value behind the front
    behind = F_mmd / v_mpd + s_wi * saturation_capacity(rho0, 1.0)  # kg m^-3
    wc = lw / dz
    # last layer still above half (the top layer is skipped: it has just
    # drained within the current sub-step), then interpolate to the next one
    i = np.nonzero(wc >= 0.5 * behind)[0][-1]
    return z[i] + (wc[i] - 0.5 * behind) * (z[i + 1] - z[i]) / (wc[i] - wc[i + 1])


def exact_front(s_wi, days=10.0, v_mpd=1.0, F_mmd=20.0, rho0=500.0):
    theta_i = s_wi * saturation_capacity(rho0, 1.0)
    return F_mmd / (F_mmd / v_mpd + theta_i) * days


def test_front_speed_no_retention():
    assert abs(front_depth(0.05, 0.0) - exact_front(0.0)) < 0.1


def test_front_speed_with_retention():
    assert abs(front_depth(0.05, 0.02) - exact_front(0.02)) < 0.1


import pytest


@pytest.mark.parametrize("scheme", ["bucket", "advection"])
def test_mass_conserved_in_routing(scheme):
    n = 100
    dz = np.full(n, 0.1); rho = np.full(n, 500.0); T = np.full(n, 260.0)
    rho[40:43] = 900.0                     # ice lens -> ponding
    lw = np.zeros(n)
    m0 = (rho * dz).sum()
    tot_pond = 0.0
    total_in = 0.0
    for _ in range(30):
        total_in += 30.0 + tot_pond
        out = route_water(T, rho, dz, lw, 30.0 + tot_pond, SEC_PER_DAY, 1.0 / SEC_PER_DAY,
                          scheme=scheme)
        tot_pond = out["pond"]
    stored = (rho * dz).sum() - m0 + lw.sum() + tot_pond
    assert abs(stored - 30 * 30.0) < 1e-8


def test_permeability_factor_ramp():
    from firnmodel.hydrology import permeability_factor
    f = permeability_factor(np.array([700.0, 780.0, 830.0, 880.0, 917.0]), 830.0, 100.0)
    assert np.allclose(f, [1.0, 1.0, 0.5, 0.0, 0.0])
    # width 0 recovers the hard threshold
    assert np.allclose(permeability_factor(np.array([829.0, 830.0]), 830.0, 0.0), [1.0, 0.0])


def test_bucket_drains_whole_column_in_one_step():
    # temperate (0 degC) permeable firn: nothing refreezes, all excess water
    # passes straight through within a single time step
    n = 50
    dz = np.full(n, 0.1); rho = np.full(n, 500.0); T = np.full(n, T_MELT); lw = np.zeros(n)
    out = route_water(T, rho, dz, lw, 50.0, SEC_PER_DAY, 0.0, s_wi=0.02, scheme="bucket")
    retained = 0.02 * saturation_capacity(rho, dz)
    assert np.allclose(lw, retained)
    assert abs(out["drainage"] - (50.0 - retained.sum())) < 1e-9


def test_refreezing_conserves_energy_however_water_arrives():
    """A cold layer must refreeze exactly its cold content, m * H(T) / L, whether the
    water arrives at once or over many sub-steps (H = heat to warm ice to 0 degC)."""
    from firnmodel.hydrology import refreeze
    from firnmodel.heat import cold_enthalpy
    from firnmodel.constants import L_FUSION
    exact = 500.0 * 0.05 * cold_enthalpy(T_MELT - 10.0) / L_FUSION
    for parts in (1, 7, 100):
        T = np.array([T_MELT - 10.0]); rho = np.array([500.0]); dz = np.array([0.05]); lw = np.zeros(1)
        total = 0.0
        for _ in range(parts):
            lw += 10.0 / parts
            total += refreeze(T, rho, dz, lw)
        assert abs(total - exact) < 1e-9 and abs(T[0] - T_MELT) < 1e-9
