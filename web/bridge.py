"""
Bridge between the browser (Web Worker) and the firnmodel package.

This file is user-interface glue only: it turns JSON parameters from the page
into FirnParams, runs the same FirnColumn used by the tests and the
verification notebook, and packs the results into JSON for plotting.
No physics lives here.
"""
import json
import dataclasses
import numpy as np

from firnmodel import FirnColumn, FirnParams
from firnmodel.constants import RHO_WATER

MAX_TIME_COLUMNS = 400      # keep the payload to the page small


def _clean(a, decimals):
    """Round, and replace NaN with None so the result is valid JSON."""
    a = np.round(np.asarray(a, dtype=float), decimals)
    out = a.astype(object)
    out[np.isnan(a)] = None
    return out.tolist()


def default_params():
    return json.dumps(dataclasses.asdict(FirnParams()))


def run(params_json, progress=None):
    kw = json.loads(params_json)
    valid = {f.name for f in dataclasses.fields(FirnParams)}
    unknown = set(kw) - valid
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    p = FirnParams(**kw)

    col = FirnColumn(p)
    init_edges = np.concatenate(([0.0], np.cumsum(col.dz)))
    init_rho = col.rho.copy()
    init_T = col.T.copy()

    res = col.run(progress=progress)

    # decimate the time axis for display
    nt = len(res["t_days"])
    idx = np.unique(np.linspace(0, nt - 1, min(nt, MAX_TIME_COLUMNS)).astype(int))
    t_years = res["t_days"][idx] / 365.0

    final_edges = np.concatenate(([0.0], np.cumsum(col.dz)))
    acc = p.accumulation * p.years

    out = {
        "params": dataclasses.asdict(p),
        "t_years": _clean(t_years, 4),
        "z_m": _clean(res["z_m"], 3),
        # heatmaps as [depth][time]
        "T_C": _clean(res["T_C"][idx].T, 2),
        "rho": _clean(res["rho"][idx].T, 1),
        "saturation": _clean(res["saturation"][idx].T, 3),
        # time series (full resolution)
        "ts_years": _clean(res["t_days"] / 365.0, 4),
        "T_surface_C": _clean(res["T_surface_C"], 2),
        "pond_m": _clean(res["pond_m"], 4),
        "liquid_water_mwe": _clean(res["liquid_water_mwe"], 4),
        "firn_air_m": _clean(res["firn_air_m"], 3),
        "cum_melt_mwe": _clean(res["cum_melt_mwe"], 4),
        "cum_refrozen_mwe": _clean(res["cum_refrozen_mwe"], 4),
        "cum_runoff_mwe": _clean(res["cum_runoff_mwe"], 4),
        "cum_drainage_mwe": _clean(res["cum_drainage_mwe"], 4),
        # layer-by-layer profiles at start and end
        "init_edges": _clean(init_edges, 3),
        "init_rho": _clean(init_rho, 1),
        "init_T_C": _clean(init_T - 273.15, 2),
        "final_edges": _clean(final_edges, 3),
        "final_rho": _clean(col.rho, 1),
        "final_T_C": _clean(col.T - 273.15, 2),
        "summary": {
            "accumulation_mwe": acc / RHO_WATER,
            "melt_mwe": float(res["cum_melt_mwe"][-1]),
            "refrozen_mwe": float(res["cum_refrozen_mwe"][-1]),
            "runoff_mwe": float(res["cum_runoff_mwe"][-1]),
            "drainage_mwe": float(res["cum_drainage_mwe"][-1]),
            "melt_to_accumulation": float(res["melt_to_accumulation"]),
            "max_pond_m": float(np.max(res["pond_m"])),
            "max_liquid_mwe": float(np.max(res["liquid_water_mwe"])),
            "firn_air_start_m": float(res["firn_air_m"][0]),
            "firn_air_end_m": float(res["firn_air_m"][-1]),
            "column_thickness_m": float(final_edges[-1]),
            "n_layers": int(len(col.dz)),
            "mass_balance_error_kg_m2": float(res["mass_balance_error_kg_m2"]),
        },
    }
    return json.dumps(out)
