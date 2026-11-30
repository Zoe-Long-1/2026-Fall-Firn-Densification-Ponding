"""Working example: a warm firn site with a buried ice lens.

Run from the repository root:   python examples/run_example.py
Writes examples/example_output.png and prints summary numbers.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from firnmodel import FirnColumn, FirnParams

params = FirnParams(years=5, T_mean_C=-12.0, T_amp_C=14.0, warming_C_per_yr=0.4,
                    accumulation=300.0, ice_lens_depth=3.0,
                    ice_lens_thickness=0.3, runoff_tau_days=0.0)
col = FirnColumn(params)
res = col.run()

t = res["t_days"] / 365.0
z = res["z_m"]
print(f"cumulative melt      : {res['cum_melt_mwe'][-1]:.3f} m w.e.")
print(f"cumulative refrozen  : {res['cum_refrozen_mwe'][-1]:.3f} m w.e.")
print(f"cumulative drainage  : {res['cum_drainage_mwe'][-1]:.3f} m w.e.")
print(f"max surface pond     : {res['pond_m'].max():.3f} m")
print(f"max liquid in column : {res['liquid_water_mwe'].max():.3f} m w.e.")
print(f"firn air content     : {res['firn_air_m'][0]:.2f} -> {res['firn_air_m'][-1]:.2f} m")
print(f"mass balance error   : {res['mass_balance_error_kg_m2']:.2e} kg m^-2")

fig, ax = plt.subplots(5, 1, figsize=(9, 13), sharex=True, constrained_layout=True)
ax[0].plot(t, res["T_surface_C"], color="k", lw=0.8)
ax[0].axhline(0, color="0.6", lw=0.6)
ax[0].set_ylabel("Surface temperature (°C)")
panels = [("T_C", "Temperature (°C)", "RdBu_r", (-25, 0)),
          ("rho", "Density (kg m$^{-3}$)", "viridis", (350, 917)),
          ("saturation", "Liquid saturation (fraction of pore space)", "Blues", (0, 1))]
for a, (key, label, cmap, lim) in zip(ax[1:4], panels):
    im = a.pcolormesh(t, z, res[key].T, cmap=cmap, vmin=lim[0], vmax=lim[1],
                      shading="auto")
    a.set_ylim(10, 0)
    a.set_ylabel("Depth (m)")
    fig.colorbar(im, ax=a, label=label)
ax[4].plot(t, res["pond_m"], label="Surface pond depth (m)")
ax[4].plot(t, res["liquid_water_mwe"], label="Liquid water in column (m w.e.)")
ax[4].set_ylabel("Water (m)")
ax[4].set_xlabel("Time (years)")
ax[4].legend(frameon=False)
out = os.path.join(os.path.dirname(__file__), "example_output.png")
fig.savefig(out, dpi=130)
print("saved", out)
