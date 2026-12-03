"""
Meltwater percolation, refreezing and ponding.

Two percolation schemes (FirnParams.percolation):

"bucket" (default) - water is routed through the whole column within one
time step, top to bottom.  In each layer:
  1. Refreezing until the layer's cold content is used up, the water runs
     out, or the pores are full of ice.  Latent heat warms the layer and the
     refrozen mass raises its density.
  2. Retention of irreducible water, S_wi * (pore capacity).
  3. The excess passes to the layer below, scaled by the permeability factor
     f(rho_below), which falls linearly from 1 to 0 across a band of width
     `perm_width` centred on rho_impermeable.  What is not passed stays.
  4. Water beyond full saturation backs up into the layers above (perched
     water table); water that reaches the surface is a surface pond.

"advection" - mobile water moves down at a finite speed v, i.e. the linear
advection equation  d(theta_m)/dt + v d(theta_m)/dz = -(refreezing),
solved with first-order upwind finite volumes and sub-steps that keep the
Courant number v dt_s / dz below 0.9.  Same refreezing, permeability and
ponding rules, applied every sub-step.

All water amounts are masses per unit area [kg m^-2] (= mm w.e.).
"""
import numpy as np
from .constants import RHO_ICE, RHO_WATER, T_MELT, L_FUSION
from .heat import cold_enthalpy, temperature_from_cold_enthalpy

COURANT_MAX = 0.9


def porosity(rho):
    return np.maximum(0.0, 1.0 - rho / RHO_ICE)


def saturation_capacity(rho, dz):
    """Water mass that completely fills the pore space [kg m^-2]."""
    return porosity(rho) * RHO_WATER * dz


def _backfill(lw, rho, dz, i_start, amount):
    """Fill layers i_start, i_start-1, ..., 0 to saturation with `amount`.

    Returns the water that did not fit (it reaches the surface).
    """
    for j in range(i_start, -1, -1):
        if amount <= 0.0:
            break
        room = saturation_capacity(rho[j], dz[j]) - lw[j]
        if room > 0.0:
            add = min(amount, room)
            lw[j] += add
            amount -= add
    return amount


def refreeze(T, rho, dz, lw):
    """Refreeze liquid water in every layer (arrays updated in place).

    Returns the refrozen mass [kg m^-2].
    """
    wet = lw > 0.0
    if not wet.any():
        return 0.0
    R, T_new = freeze_amount(T, rho * dz, lw, (RHO_ICE - rho) * dz)
    R[~wet] = 0.0
    T[wet] = T_new[wet]
    rho += R / dz
    lw -= R
    return float(R.sum())


def freeze_amount(T, m, water, pore_room):
    """Energy-conserving refreezing of liquid water (at 0 degC) in ice of mass m at T.

    Energy balance, with H(T) the heat needed to warm 1 kg of ice to 0 degC
    (heat capacity c(T) integrated exactly):
        m H(T) - L R = (m + R) H(T_new)
    i.e. the latent heat released warms both the firn and the newly frozen ice.
    The cold content m H(T) / L caps R (the layer then reaches 0 degC).
    The result does not depend on how the water arrives (all at once or in
    portions over several sub-steps).
    Returns (R, T_new).
    """
    H = cold_enthalpy(T)
    cold_content = m * H / L_FUSION                    # water the layer can freeze
    R = np.clip(np.minimum(np.minimum(water, cold_content), pore_room), 0.0, None)
    H_new = np.maximum((m * H - L_FUSION * R) / (m + R), 0.0)
    return R, np.minimum(temperature_from_cold_enthalpy(H_new), T_MELT)


def _overflow(rho, dz, lw):
    """Push water beyond full saturation up toward the surface.

    Returns water that reaches the surface [kg m^-2].
    """
    sat = saturation_capacity(rho, dz)
    over = lw - sat
    to_surface = 0.0
    for i in np.nonzero(over > 1e-12)[0][::-1]:
        excess = lw[i] - saturation_capacity(rho[i], dz[i])
        if excess <= 0.0:
            continue
        lw[i] -= excess
        to_surface += _backfill(lw, rho, dz, i - 1, excess)
    return to_surface


def permeability_factor(rho, rho_imp, width):
    """Fraction of mobile water a layer of density rho lets in [0-1].

    1 below rho_imp - width/2, 0 above rho_imp + width/2, linear in between.
    width = 0 gives the hard on/off threshold.
    """
    rho = np.asarray(rho, dtype=float)
    if width <= 0.0:
        return np.where(rho >= rho_imp, 0.0, 1.0)
    return np.clip((rho_imp + 0.5 * width - rho) / width, 0.0, 1.0)


def n_substeps(dz, dt, v):
    """Number of sub-steps that keeps v dt_s / dz <= COURANT_MAX in typical layers."""
    if v <= 0.0:
        return 1
    dz_ref = np.median(dz)
    return max(1, int(np.ceil(v * dt / (COURANT_MAX * dz_ref))))


def route_water_advection(T, rho, dz, lw, q_surface, dt, v_perc, s_wi=0.02,
                rho_imp=830.0, free_drainage=True, perm_width=100.0):
    """Percolate, refreeze and pond water for one model time step.

    Arrays T, rho, lw are updated in place.

    Parameters
    ----------
    T, rho, dz, lw : (n,) layer temperature [K], density [kg m^-3],
                     thickness [m], liquid water [kg m^-2]
    q_surface      : water arriving at the surface during this step [kg m^-2]
    dt             : model time step [s]
    v_perc         : percolation speed of mobile water [m s^-1]
    s_wi           : irreducible water saturation (fraction of pore volume)
    rho_imp        : centre of the permeable-to-impermeable transition [kg m^-3]
    perm_width     : width of that transition [kg m^-3]; 0 = hard threshold
    free_drainage  : water leaving the bottom layer drains out of the domain

    Returns
    -------
    dict with 'pond' (water on the surface at the end of the step),
    'refrozen', 'drainage' [kg m^-2], and 'substeps'
    """
    pond = 0.0
    refrozen = 0.0
    drainage = 0.0

    # Nothing can move: only refreeze what is already there.
    mobile0 = lw - s_wi * saturation_capacity(rho, dz)
    if q_surface <= 0.0 and not (mobile0 > 1e-12).any():
        refrozen = refreeze(T, rho, dz, lw)
        return {"pond": 0.0, "refrozen": refrozen, "drainage": 0.0,
                "substeps": 1}

    ns = n_substeps(dz, dt, v_perc)
    dts = dt / ns
    q_in = q_surface / ns
    courant = np.minimum(1.0, v_perc * dts / dz)

    for _ in range(ns):
        # 1. surface input (pond water waiting at the surface re-enters too)
        supply = q_in + pond
        pond = 0.0
        enter = supply * permeability_factor(rho[0], rho_imp, perm_width)
        lw[0] += enter
        pond = supply - enter

        # 2. refreezing
        refrozen += refreeze(T, rho, dz, lw)

        # 3. upwind transport of mobile water
        mobile = np.maximum(0.0, lw - s_wi * saturation_capacity(rho, dz))
        moved = courant * mobile
        moved[:-1] *= permeability_factor(rho[1:], rho_imp, perm_width)
        if not free_drainage:
            moved[-1] = 0.0
        lw -= moved
        lw[1:] += moved[:-1]
        drainage += moved[-1]

        # 4. saturation excess backs up; what reaches the top is a surface pond
        pond += _overflow(rho, dz, lw)

    return {"pond": pond, "refrozen": refrozen, "drainage": drainage,
            "substeps": ns}


def route_water_bucket(T, rho, dz, lw, q_surface, s_wi=0.02, rho_imp=830.0,
                       free_drainage=True, perm_width=100.0):
    """Route water through the whole column in one pass (arrays updated in place).

    Returns dict with 'pond', 'refrozen', 'drainage' [kg m^-2].
    """
    n = len(T)
    pond = 0.0
    refrozen = 0.0
    drainage = 0.0

    f_top = float(permeability_factor(rho[0], rho_imp, perm_width))
    q = q_surface * f_top                       # water entering the top layer
    pond += q_surface - q

    for i in range(n):
        w = lw[i] + q
        q = 0.0
        if w <= 0.0:
            continue

        # 1. refreezing
        R, T_new = freeze_amount(T[i], rho[i] * dz[i], w, (RHO_ICE - rho[i]) * dz[i])
        R = float(R)
        if R > 0.0:
            T[i] = float(T_new)
            rho[i] += R / dz[i]
            w -= R
            refrozen += R

        # 2. retention and 3. percolation (scaled by permeability below)
        sat = saturation_capacity(rho[i], dz[i])
        excess = max(0.0, w - s_wi * sat)
        if i == n - 1:
            if free_drainage:
                drainage += excess
                w -= excess
        else:
            q = excess * float(permeability_factor(rho[i + 1], rho_imp, perm_width))
            w -= q

        # 4. water beyond full saturation backs up toward the surface
        if w > sat:
            pond += _backfill(lw, rho, dz, i - 1, w - sat)
            w = sat
        lw[i] = w

    return {"pond": pond, "refrozen": refrozen, "drainage": drainage}


def route_water(T, rho, dz, lw, q_surface, dt, v_perc, s_wi=0.02,
                rho_imp=830.0, free_drainage=True, perm_width=100.0,
                scheme="bucket"):
    """Dispatch to the chosen percolation scheme ("bucket" or "advection")."""
    if scheme == "bucket":
        return route_water_bucket(T, rho, dz, lw, q_surface, s_wi, rho_imp,
                                  free_drainage, perm_width)
    if scheme == "advection":
        return route_water_advection(T, rho, dz, lw, q_surface, dt, v_perc,
                                     s_wi, rho_imp, free_drainage, perm_width)
    raise ValueError("scheme must be 'bucket' or 'advection'")


def lateral_runoff(rho, dz, lw, s_wi, dt, tau):
    """Drain ponded water (above irreducible) with e-folding time tau [s].

    A simple stand-in for lateral flow, which a 1-D column cannot resolve.
    Returns the mass removed [kg m^-2]; lw is updated in place.
    """
    if tau is None or tau <= 0.0:
        return 0.0
    irr = s_wi * saturation_capacity(rho, dz)
    mobile = np.maximum(0.0, lw - irr)
    out = mobile * (1.0 - np.exp(-dt / tau))
    lw -= out
    return float(out.sum())
