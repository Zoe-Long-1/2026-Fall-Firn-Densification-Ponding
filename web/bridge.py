"""
Bridge between the browser (Web Worker) and the firnmodel package.

User-interface glue only: turns JSON parameters from the page into FirnParams,
runs the same FirnColumn used by the tests and the verification notebook, and
packs the results into JSON for plotting. No physics lives here; quantities
below are only re-expressed (units, sums over layers) for display.
"""
import json
import time
import dataclasses
import numpy as np

from firnmodel import FirnColumn, FirnParams
from firnmodel.constants import RHO_WATER, T_MELT, SEC_PER_DAY

MAX_SNAPSHOTS = 800      # layer profiles kept for the time slider
UPPER_DEPTH = 10.0       # depth range for "ice in the upper 10 m" [m]


def default_params():
    return json.dumps(dataclasses.asdict(FirnParams()))


def _r(a, d):
    return [round(float(x), d) for x in a]


def _snapshot(col, t_days):
    edges = np.concatenate(([0.0], np.cumsum(col.dz)))
    return {
        "t_years": round(t_days / 365.0, 4),
        "z_edges": _r(edges, 3),
        "T": _r(col.T - T_MELT, 2),
        "rho": _r(col.rho, 1),
        # volumetric liquid water content [% of layer volume]
        "water_percent": _r(100.0 * col.lw / (RHO_WATER * col.dz), 2),
    }


def _ice_upper(col, rho_imp):
    """Thickness of layers in the top UPPER_DEPTH m at or above the impermeable density."""
    top = np.concatenate(([0.0], np.cumsum(col.dz)[:-1]))
    inside = np.clip(UPPER_DEPTH - top, 0.0, col.dz)
    return float(inside[col.rho >= rho_imp].sum())


def run(params_json, progress=None):
    t0 = time.perf_counter()
    kw = json.loads(params_json)
    valid = {f.name for f in dataclasses.fields(FirnParams)}
    unknown = set(kw) - valid
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    # record often enough for smooth series, but cap the number of snapshots
    kw.setdefault("out_every_days", max(kw.get("dt_days", 1.0),
                                        kw.get("years", 5.0) * 365.0 / MAX_SNAPSHOTS))
    p = FirnParams(**kw)

    col = FirnColumn(p)
    initial = _snapshot(col, 0.0)
    snaps = []
    extra = {"T_air": [], "T_surface": [], "ice_upper": []}

    def on_record(c):
        snaps.append(_snapshot(c, c.t / SEC_PER_DAY))
        extra["T_air"].append(c.Ts - T_MELT)
        extra["T_surface"].append(0.0 if c.pond > 0.0 else min(c.Ts, T_MELT) - T_MELT)
        extra["ice_upper"].append(_ice_upper(c, p.rho_impermeable))

    res = col.run(progress=progress, on_record=on_record)

    t = res["t_days"] / 365.0
    melt = 1000.0 * res["cum_melt_mwe"]                         # mm w.e.
    refrozen = 1000.0 * res["cum_refrozen_mwe"]                 # incl. frozen ponds
    runoff = 1000.0 * (res["cum_runoff_mwe"] + res["cum_drainage_mwe"])

    # annual totals from the cumulative series at whole years
    n_years = int(np.floor(t[-1] + 1e-9))
    yrs = np.arange(n_years + 1, dtype=float)
    annual = {
        "year": list(range(1, n_years + 1)),
        "melt": _r(np.diff(np.interp(yrs, t, melt)), 1),
        "refrozen": _r(np.diff(np.interp(yrs, t, refrozen)), 1),
        "runoff": _r(np.diff(np.interp(yrs, t, runoff)), 1),
    }

    pond = res["pond_m"]
    ponded = np.nonzero(pond > 1e-4)[0]
    total_melt = float(melt[-1])
    mass0 = col.mass0
    summary = {
        "total_melt": total_melt,
        "refrozen_fraction": float(refrozen[-1] / total_melt) if total_melt > 0 else 0.0,
        "runoff_fraction": float(runoff[-1] / total_melt) if total_melt > 0 else 0.0,
        "pond_max": float(pond.max()),
        "first_pond_year": float(t[ponded[0]]) if len(ponded) else None,
        "ice_upper_final": extra["ice_upper"][-1],
        "firn_air_content_initial": float(res["firn_air_m"][0]),
        "firn_air_content_final": float(res["firn_air_m"][-1]),
        "melt_to_accumulation": float(res["melt_to_accumulation"]),
        "mass_balance_relative_error": float(res["mass_balance_error_kg_m2"] / mass0),
        "n_steps": int(round(p.years * 365.0 / p.dt_days)),
        "runtime_seconds": time.perf_counter() - t0,
    }

    out = {
        "params": dataclasses.asdict(p),
        "initial": initial,
        "snapshots": snaps,
        "series": {
            "t_years": _r(t, 4),
            "pond_depth": _r(pond, 4),
            "liquid_water": _r(1000.0 * res["liquid_water_mwe"], 2),   # mm w.e.
            "firn_air_content": _r(res["firn_air_m"], 3),
            "ice_upper": _r(extra["ice_upper"], 3),
            "T_air": _r(extra["T_air"], 2),
            "T_surface": _r(extra["T_surface"], 2),
        },
        "annual": annual,
        "summary": summary,
    }
    return json.dumps(out)
