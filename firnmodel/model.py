"""
FirnColumn: 1-D firn model with densification, heat conduction, meltwater
percolation/refreezing, ponding inside the column and ponding on the surface.

The column is a stack of Lagrangian layers (each layer follows its own snow).
Layer 0 is at the surface; z is positive downward.

One time step (operator splitting):
    1. accumulation         - new snow added to the top layer
    2. heat conduction      - implicit finite-volume solve (heat.py)
    3. surface melt         - degree-day model, removes ice from the top
    4. water routing        - percolation, refreezing, ponding (hydrology.py)
    5. pond freezing        - surface pond freezes when the surface is cold
    6. densification        - Herron & Langway, or overburden-stress viscous
                              compaction (densification.py)
    7. layer bookkeeping    - split / merge layers
"""
from dataclasses import dataclass
import numpy as np

from .constants import (RHO_ICE, RHO_WATER, T_MELT, L_FUSION,
                        SEC_PER_DAY, SEC_PER_YEAR)
from .heat import heat_step, conductivity_calonne, heat_capacity_ice
from .densification import densify, densify_overburden, hl_steady_profile
RHO_MERGE_TOL = 50.0   # layers closer than this in density may be merged [kg m^-3]

from .hydrology import (route_water, lateral_runoff, saturation_capacity,
                        porosity)


@dataclass
class FirnParams:
    # --- domain and time stepping ---
    depth: float = 20.0              # initial column depth [m]
    dz: float = 0.1                  # initial / target layer thickness [m]
    dt_days: float = 1.0             # time step [days]
    years: float = 5.0               # simulation length [years]
    theta: float = 0.5               # heat solver time weighting (0.5 = Crank-Nicolson, 1 = backward Euler)
    # --- climate forcing ---
    T_mean_C: float = -15.0          # mean annual surface temperature [degC]
    T_amp_C: float = 18.0            # seasonal amplitude [degC]
    warming_C_per_yr: float = 0.0    # linear trend in mean temperature [degC yr^-1]
    accumulation: float = 300.0      # accumulation rate [kg m^-2 yr^-1 = mm w.e. yr^-1]
    rho_snow: float = 350.0          # density of new snow [kg m^-3]
    geothermal_flux: float = 0.0     # heat flux into the base of the column [W m^-2]; ~0.05 typical
    ddf: float = 5.0                 # degree-day factor [kg m^-2 day^-1 K^-1]
    # --- hydrology ---
    s_wi: float = 0.02               # irreducible water saturation [-]
    rho_impermeable: float = 830.0   # centre of permeable -> impermeable transition [kg m^-3]
    # --- densification law ---
    densification: str = "herron_langway"   # or "overburden" (Vionnet et al. 2012)
    perm_width: float = 100.0        # width of that transition [kg m^-3]; 0 = hard threshold
    free_drainage: bool = True       # water can leave through the bottom of the domain
    percolation: str = "bucket"      # "bucket" (instant) or "advection" (finite speed)
    percolation_speed: float = 1.0   # [m day^-1], used only by "advection"
    runoff_tau_days: float = 0.0     # lateral runoff time scale for ponded water [days]; 0 = off
    # --- optional pre-existing ice lens (to study perched ponding) ---
    ice_lens_depth: float = 0.0      # depth of the top of the lens [m]; 0 = none
    ice_lens_thickness: float = 0.3  # [m]
    # --- output ---
    out_every_days: float = 5.0      # output interval [days]
    out_dz: float = 0.1              # spacing of the regular output depth grid [m]


class FirnColumn:
    def __init__(self, params=None, surface_temperature=None):
        """surface_temperature: optional callable t_seconds -> T [K] that
        replaces the built-in sinusoidal forcing."""
        self.p = p = params or FirnParams()
        self._Ts_func = surface_temperature
        n = int(round(p.depth / p.dz))
        self.n_max = int(1.5 * n) + 10
        self.dz = np.full(n, p.dz)
        zc = self.z_centres()
        self.rho = hl_steady_profile(zc, p.T_mean_C + 273.15,
                                     p.accumulation / RHO_WATER, p.rho_snow)
        if p.ice_lens_depth > 0.0:
            # layers whose centre lies in the lens; always at least the layer
            # containing the lens top, so a lens thinner than dz is not lost
            lens = (zc >= p.ice_lens_depth) & \
                   (zc < p.ice_lens_depth + p.ice_lens_thickness)
            top = int(min(n - 1, np.floor(p.ice_lens_depth / p.dz + 1e-9)))
            lens[top] = True
            self.rho[lens] = RHO_ICE
        self.T = np.full(n, p.T_mean_C + 273.15)
        self.lw = np.zeros(n)            # liquid water [kg m^-2]
        self.pond = 0.0                  # surface pond [kg m^-2]
        self.t = 0.0                     # [s]
        self.Ts = self.surface_temperature(0.0)
        self.totals = dict(accumulation=0.0, melt=0.0, refrozen=0.0,
                           pond_frozen=0.0, runoff=0.0, drainage=0.0,
                           internal_melt=0.0)
        self.mass0 = self.total_mass()

    # ------------------------------------------------------------------ helpers
    def z_centres(self):
        return np.cumsum(self.dz) - 0.5 * self.dz

    def total_mass(self):
        """Ice + liquid water + surface pond [kg m^-2]."""
        return float((self.rho * self.dz).sum() + self.lw.sum() + self.pond)

    def mass_balance_error(self):
        """Mass not accounted for by the recorded fluxes [kg m^-2]."""
        tt = self.totals
        expected = self.mass0 + tt["accumulation"] - tt["runoff"] - tt["drainage"]
        return self.total_mass() - expected

    def surface_temperature(self, t):
        """Surface (air) temperature [K]; coldest at t = 0, warmest mid-year."""
        if self._Ts_func is not None:
            return float(self._Ts_func(t))
        p = self.p
        yr = t / SEC_PER_YEAR
        return (273.15 + p.T_mean_C + p.warming_C_per_yr * yr
                - p.T_amp_C * np.cos(2.0 * np.pi * yr))

    # --------------------------------------------------------------- processes
    def _accumulate(self, dt, Ts):
        """Add this step's snowfall at density rho_snow.

        New snow is added to the top layer only if that layer is itself
        fresh snow (similar density).  Otherwise it starts a new layer, so
        low-density snow is not averaged into dense firn or ice below it.
        """
        p = self.p
        dm = p.accumulation * dt / SEC_PER_YEAR
        if dm <= 0.0:
            return
        T_new = min(Ts, T_MELT)
        if abs(self.rho[0] - p.rho_snow) > RHO_MERGE_TOL:
            self.dz = np.insert(self.dz, 0, dm / p.rho_snow)
            self.rho = np.insert(self.rho, 0, p.rho_snow)
            self.T = np.insert(self.T, 0, T_new)
            self.lw = np.insert(self.lw, 0, 0.0)
        else:
            m0 = self.rho[0] * self.dz[0]
            self.T[0] = (m0 * self.T[0] + dm * T_new) / (m0 + dm)
            self.dz[0] += dm / p.rho_snow
            self.rho[0] = (m0 + dm) / self.dz[0]
        self.totals["accumulation"] += dm

    def _conduct(self, dt, Ts_old, Ts_new):
        # the surface cannot be warmer than melting; a pond keeps it at 0 degC
        top_old = min(Ts_old, T_MELT)
        top_new = T_MELT if self.pond > 0.0 else min(Ts_new, T_MELT)
        k = conductivity_calonne(self.rho)
        c = heat_capacity_ice(self.T)
        self.T = heat_step(self.T, self.dz, k, self.rho * c, dt, top_old, top_new,
                           bottom="neumann", q_bot=self.p.geothermal_flux,
                           theta=self.p.theta)
        # Firn cannot be warmer than 0 degC: heat that would raise a layer above
        # melting melts some of its ice instead (energy conserved). Crank-Nicolson
        # can overshoot next to sharp changes; backward Euler never does.
        over = self.T > T_MELT
        if over.any():
            m = self.rho * self.dz
            melt = np.where(over, np.minimum(m * c * (self.T - T_MELT) / L_FUSION, 0.999 * m), 0.0)
            self.rho -= melt / self.dz
            self.lw += melt
            self.T[over] = T_MELT
            self.totals["internal_melt"] += float(melt.sum())

    def _melt(self, dt, Ts):
        """Degree-day melt.  Returns water released at the surface [kg m^-2]."""
        M = self.p.ddf * max(Ts - T_MELT, 0.0) * dt / SEC_PER_DAY
        water = 0.0
        while M > 0.0:
            m0 = self.rho[0] * self.dz[0]
            if M >= m0 and len(self.dz) > 1:
                # whole top layer melts; its liquid water is released too
                water += m0 + self.lw[0]
                self.totals["melt"] += m0
                M -= m0
                self._delete(0)
            else:
                M = min(M, 0.999 * m0)
                self.dz[0] -= M / self.rho[0]
                water += M
                self.totals["melt"] += M
                M = 0.0
        return water

    def _freeze_pond(self, dt, Ts):
        """Surface pond freezes onto the top layer as ice when it is cold."""
        if self.pond <= 0.0:
            return
        # heat lost upward (degree-day analogue) + conducted into the firn below
        up = self.p.ddf * max(T_MELT - Ts, 0.0) * dt / SEC_PER_DAY
        k0 = conductivity_calonne(self.rho[0])
        down = 2.0 * k0 / self.dz[0] * (T_MELT - self.T[0]) * dt / L_FUSION
        F = min(self.pond, up + max(down, 0.0))
        if F <= 0.0:
            return
        m0 = self.rho[0] * self.dz[0]
        self.T[0] = (m0 * self.T[0] + F * T_MELT) / (m0 + F)
        self.dz[0] += F / RHO_ICE
        self.rho[0] = (m0 + F) / self.dz[0]
        self.pond -= F
        self.totals["pond_frozen"] += F

    def _delete(self, i):
        for name in ("dz", "rho", "T", "lw"):
            setattr(self, name, np.delete(getattr(self, name), i))

    def _merge(self, i):
        """Merge layer i+1 into layer i (mass- and energy-conserving)."""
        m_a, m_b = self.rho[i] * self.dz[i], self.rho[i + 1] * self.dz[i + 1]
        self.T[i] = (m_a * self.T[i] + m_b * self.T[i + 1]) / (m_a + m_b)
        self.dz[i] += self.dz[i + 1]
        self.rho[i] = (m_a + m_b) / self.dz[i]
        self.lw[i] += self.lw[i + 1]
        self._delete(i + 1)

    def _regrid(self):
        """Keep layers between 0.25 dz and 2 dz thick where possible.

        Thin layers are merged only with a neighbour of similar density
        (within RHO_MERGE_TOL), so distinct snow, firn and ice layers are not
        averaged together.
        """
        p = self.p
        if self.dz[0] > 2.0 * p.dz:                 # split a thick top layer
            for name in ("dz", "lw"):
                a = getattr(self, name)
                setattr(self, name, np.insert(a, 0, 0.5 * a[0]))
                getattr(self, name)[1] *= 0.5
            self.rho = np.insert(self.rho, 0, self.rho[0])
            self.T = np.insert(self.T, 0, self.T[0])
        thin = np.nonzero(self.dz[:-1] < 0.25 * p.dz)[0]
        for i in thin[::-1]:                        # deepest first keeps indices valid
            if i + 1 < len(self.dz) and \
                    abs(self.rho[i] - self.rho[i + 1]) < RHO_MERGE_TOL:
                self._merge(i)
        while len(self.dz) > self.n_max:            # keep the layer count bounded
            self._merge(len(self.dz) - 2)

    # --------------------------------------------------------------- time step
    def step(self, dt):
        p = self.p
        Ts_old = self.Ts
        Ts_new = self.surface_temperature(self.t + dt)

        self._accumulate(dt, Ts_new)
        self._conduct(dt, Ts_old, Ts_new)

        q_surface = self._melt(dt, Ts_new) + self.pond
        self.pond = 0.0
        if q_surface > 0.0 or self.lw.any():
            out = route_water(self.T, self.rho, self.dz, self.lw, q_surface,
                              dt, p.percolation_speed / SEC_PER_DAY,
                              s_wi=p.s_wi, rho_imp=p.rho_impermeable,
                              free_drainage=p.free_drainage,
                              perm_width=p.perm_width,
                              scheme=p.percolation)
            self.pond = out["pond"]
            self.totals["refrozen"] += out["refrozen"]
            self.totals["drainage"] += out["drainage"]
            tau = p.runoff_tau_days * SEC_PER_DAY
            if tau > 0.0:
                r = lateral_runoff(self.rho, self.dz, self.lw, p.s_wi, dt, tau)
                r_pond = self.pond * (1.0 - np.exp(-dt / tau))
                self.pond -= r_pond
                self.totals["runoff"] += r + r_pond

        self._freeze_pond(dt, Ts_new)
        # densification conserves each layer's ice mass: as rho rises, dz shrinks
        mass = self.rho * self.dz
        if p.densification == "herron_langway":
            new_rho = densify(self.rho, self.T, p.accumulation / RHO_WATER, dt)
        elif p.densification == "overburden":
            new_rho = densify_overburden(self.rho, self.T, self.dz, self.lw,
                                         self.pond, dt)
        else:
            raise ValueError("densification must be 'herron_langway' or 'overburden'")
        self.rho = np.minimum(new_rho, RHO_ICE)
        self.dz = mass / self.rho
        self._regrid()

        self.t += dt
        self.Ts = Ts_new

    # ------------------------------------------------------------------- run
    def run(self, progress=None, on_record=None):
        """Run the full simulation.  Returns a dict of numpy arrays (see keys).

        progress:  optional callable(fraction) for UI progress reporting.
        on_record: optional callable(column) called at every output time, e.g.
                   to save layer-by-layer profiles; it must not modify the column.
        """
        p = self.p
        dt = p.dt_days * SEC_PER_DAY
        nsteps = int(round(p.years * SEC_PER_YEAR / dt))
        every = max(1, int(round(p.out_every_days / p.dt_days)))
        z_out = np.arange(0.5 * p.out_dz, p.depth, p.out_dz)

        rec = {k: [] for k in ("t_days", "T_C", "rho", "saturation",
                               "T_surface_C", "pond_m", "liquid_water_mwe",
                               "firn_air_m", "cum_melt_mwe", "cum_refrozen_mwe",
                               "cum_runoff_mwe", "cum_drainage_mwe")}

        def record():
            zc = self.z_centres()
            cap = saturation_capacity(self.rho, self.dz)
            sat = np.divide(self.lw, cap, out=np.zeros_like(cap), where=cap > 0)
            below = z_out > zc[-1] + 0.5 * self.dz[-1]
            for key, val in (("T_C", self.T - 273.15), ("rho", self.rho),
                             ("saturation", sat)):
                prof = np.interp(z_out, zc, val)
                prof[below] = np.nan
                rec[key].append(prof)
            tt = self.totals
            rec["t_days"].append(self.t / SEC_PER_DAY)
            rec["T_surface_C"].append(self.Ts - 273.15)
            rec["pond_m"].append(self.pond / RHO_WATER)
            rec["liquid_water_mwe"].append(self.lw.sum() / RHO_WATER)
            rec["firn_air_m"].append(float((porosity(self.rho) * self.dz).sum()))
            rec["cum_melt_mwe"].append(tt["melt"] / RHO_WATER)
            # net refreezing: ice melted inside the firn by a heat-solver
            # overshoot and later refrozen is not counted as refreezing
            rec["cum_refrozen_mwe"].append(
                (tt["refrozen"] + tt["pond_frozen"] - tt["internal_melt"]) / RHO_WATER)
            rec["cum_runoff_mwe"].append(tt["runoff"] / RHO_WATER)
            rec["cum_drainage_mwe"].append(tt["drainage"] / RHO_WATER)

        record()
        if on_record is not None:
            on_record(self)
        for s in range(1, nsteps + 1):
            self.step(dt)
            if s % every == 0 or s == nsteps:
                record()
                if on_record is not None:
                    on_record(self)
                if progress is not None:
                    progress(s / nsteps)

        out = {k: np.array(v) for k, v in rec.items()}
        out["z_m"] = z_out
        out["mass_balance_error_kg_m2"] = self.mass_balance_error()
        # > 1 means summer melt removes more than a year's snowfall: the
        # low-density snow/firn at the top cannot survive
        acc = self.totals["accumulation"]
        out["melt_to_accumulation"] = self.totals["melt"] / acc if acc > 0 else np.inf
        return out


def run_model(**kwargs):
    """Convenience wrapper: run_model(T_mean_C=-10, years=3, ...) -> results dict."""
    return FirnColumn(FirnParams(**kwargs)).run()
