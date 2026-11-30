"""
Dry firn densification, Herron & Langway (1980).

    d rho / dt = k0(T) * A      * (rho_ice - rho)     rho <  550 kg m^-3
    d rho / dt = k1(T) * A^0.5  * (rho_ice - rho)     rho >= 550 kg m^-3

    k0 = 11  exp(-10160 / (R T))      k1 = 575 exp(-21400 / (R T))

A is the mean accumulation rate in m w.e. per year; rates are per year.
"""
import numpy as np
from .constants import RHO_ICE, R_GAS, SEC_PER_YEAR


def hl_rate_constants(T, accum_mwe):
    """Return the two stage rate coefficients [yr^-1] at temperature T [K]."""
    k0 = 11.0 * np.exp(-10160.0 / (R_GAS * T)) * accum_mwe
    k1 = 575.0 * np.exp(-21400.0 / (R_GAS * T)) * np.sqrt(accum_mwe)
    return k0, k1


def densify(rho, T, accum_mwe, dt):
    """Advance layer densities by dt [s].  Returns the new densities.

    Because the rate is linear in (rho_ice - rho) the update over one step is
    integrated exactly:  rho_ice - rho_new = (rho_ice - rho) exp(-k dt).
    """
    k0, k1 = hl_rate_constants(T, accum_mwe)
    kk = np.where(rho < 550.0, k0, k1)
    dt_yr = dt / SEC_PER_YEAR
    return RHO_ICE - (RHO_ICE - rho) * np.exp(-kk * dt_yr)


def hl_steady_profile(z, T_mean, accum_mwe, rho_surface):
    """Analytical steady-state Herron-Langway density-depth profile [kg m^-3].

    Used to initialise the column.  z is depth [m], T_mean [K].
    """
    ri = RHO_ICE / 1000.0                      # H&L work in Mg m^-3
    r0 = rho_surface / 1000.0
    k0 = 11.0 * np.exp(-10160.0 / (R_GAS * T_mean))
    k1 = 575.0 * np.exp(-21400.0 / (R_GAS * T_mean))
    z = np.asarray(z, dtype=float)
    if r0 < 0.55:
        z550 = (np.log(0.55 / (ri - 0.55)) - np.log(r0 / (ri - r0))) / (ri * k0)
        Z0 = np.exp(ri * k0 * z + np.log(r0 / (ri - r0)))
        r_stage1 = ri * Z0 / (1.0 + Z0)
        r_ref = 0.55
    else:
        z550 = 0.0
        r_stage1 = np.full_like(z, r0)
        r_ref = r0
    Z1 = np.exp(ri * k1 * (z - z550) / np.sqrt(accum_mwe)
                + np.log(r_ref / (ri - r_ref)))
    r_stage2 = ri * Z1 / (1.0 + Z1)
    return 1000.0 * np.where(z < z550, r_stage1, r_stage2)


# ---------------------------------------------------------------------------
# Overburden (stress-based) viscous compaction, Vionnet et al. (2012), Crocus
#
#     (1/D) dD/dt = -sigma / eta      <=>      d rho / dt = rho * sigma / eta
#
#     eta = f1 * f2 * eta0 * (rho / c_eta) * exp(a_eta (T_melt - T) + b_eta rho)
#     f1  = 1 / (1 + 60 W_liq / (rho_w D))        (liquid water softens snow)
#     f2  = 1                                       (no grain-size information)
#
# sigma is the weight of everything above the middle of the layer, so loss of
# overburden by melt, extra load from refrozen ice and ponded water all change
# the compaction rate directly.
# ---------------------------------------------------------------------------
from .constants import RHO_WATER, T_MELT

G = 9.80665              # gravitational acceleration [m s^-2]
ETA0 = 7.62237e6         # [kg s^-1 m^-1]
A_ETA = 0.1              # [K^-1]
B_ETA = 0.023            # [m^3 kg^-1]
C_ETA = 250.0            # [kg m^-3]
MAX_STRAIN_PER_SUBSTEP = 0.01


def overburden_stress(rho, dz, lw, pond=0.0):
    """Vertical stress at the middle of each layer [Pa].

    Weight of all layers above (ice + liquid water), half of the layer's own
    weight, and any surface pond [kg m^-2].
    """
    m = rho * dz + lw
    above = np.concatenate(([0.0], np.cumsum(m)[:-1]))
    return G * (pond + above + 0.5 * m)


def snow_viscosity(rho, T, lw, dz):
    """Compactive viscosity [Pa s], Vionnet et al. (2012) eq. 7-8 with f2 = 1."""
    f1 = 1.0 / (1.0 + 60.0 * lw / (RHO_WATER * dz))
    return f1 * ETA0 * (rho / C_ETA) * np.exp(A_ETA * (T_MELT - T) + B_ETA * rho)


def densify_overburden(rho, T, dz, lw, pond, dt):
    """Advance densities by dt [s] with the overburden law.  Returns new rho.

    Over a sub-step with eta held fixed the strain is integrated exactly,
    rho_new = rho exp(sigma dt_s / eta); eta is re-evaluated each sub-step and
    sub-steps are chosen so no layer strains more than 1 % per sub-step.
    """
    sigma = overburden_stress(rho, dz, lw, pond)   # mass above does not change
    rho = rho.copy()
    eta = snow_viscosity(rho, T, lw, dz)
    n = max(1, int(np.ceil((sigma * dt / eta).max() / MAX_STRAIN_PER_SUBSTEP)))
    dts = dt / n
    for k in range(n):
        if k > 0:
            eta = snow_viscosity(rho, T, lw, dz)
        rho = np.minimum(rho * np.exp(sigma * dts / eta), RHO_ICE)
    return rho
