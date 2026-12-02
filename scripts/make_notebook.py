"""Generate notebooks/verification.ipynb (run once, then execute with nbconvert)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Numerical verification of the firn column model

This notebook imports the **same `firnmodel` package that the web application runs** and checks it
against analytical solutions. No separate solver is written here.

| § | What is tested | Analytical solution | Code tested |
|---|---|---|---|
| 1 | Heat equation (parabolic PDE), interior and time stepping | decaying sine mode | `heat.heat_step`, `heat.thomas` |
| 2 | Heat equation, basal heat-flux boundary condition | linear steady state | `heat.heat_step` |
| 3 | Latent heat of refreezing | energy balance | `hydrology.route_water` |
| 4 | Full model: dry densification + accumulation + layers | Herron & Langway steady-state profile | `model.FirnColumn` |
| 5 | Overburden densification law | closed-form ODE solution | `densification.densify_overburden` |
| 6 | Meltwater advection option (hyperbolic PDE) | kinematic wetting-front speed | `hydrology.route_water` (advection) |
| 7 | Mass conservation with melt and ponding | exact budget | `model.FirnColumn` |

Error measure throughout: root-mean-square (RMS) error, and the observed order of convergence
$p = \log_2(e_{h}/e_{h/2})$ when the grid spacing or time step is halved.
""")

code(r"""
import sys, pathlib
# make `import firnmodel` work whether the notebook runs from notebooks/ or the repository root
for root in (pathlib.Path.cwd(), pathlib.Path.cwd().parent):
    if (root / "firnmodel").is_dir():
        sys.path.insert(0, str(root)); break
import numpy as np
import matplotlib.pyplot as plt
import firnmodel
from firnmodel.heat import heat_step
from firnmodel.constants import T_MELT, SEC_PER_DAY, SEC_PER_YEAR, L_FUSION, RHO_ICE
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

def rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

def order_table(hs, errs, label, err_label="RMS error"):
    print(f"{label:>12} {err_label:>12} {'order p':>8}")
    for i, (h, e) in enumerate(zip(hs, errs)):
        p = "" if i == 0 else f"{np.log(errs[i-1]/e)/np.log(hs[i-1]/h):8.2f}"
        print(f"{h:12.4g} {e:12.3e} {p:>8}")
print("firnmodel loaded from", firnmodel.__file__)
""")

md(r"""
## 1. Heat equation: decaying sine mode

**Problem.** Homogeneous slab $0<z<L$ with constant conductivity $k$ and volumetric heat capacity $\rho c$,
so the diffusivity is $\kappa = k/(\rho c)$:

$$\rho c\,\frac{\partial T}{\partial t} = \frac{\partial}{\partial z}\left(k\frac{\partial T}{\partial z}\right),\qquad
T(0,t) = T(L,t) = T_0,\qquad T(z,0) = T_0 + A\sin(\pi z/L).$$

**Analytical solution.** $T(z,t) = T_0 + A \sin(\pi z/L)\, e^{-\kappa\pi^2 t/L^2}$.

**Parameters.** $L = 10$ m, $k = 2$ W m⁻¹ K⁻¹, $\kappa = 10^{-6}$ m² s⁻¹ (ice-like), $T_0 = 260$ K, $A = 5$ K,
run to $t_{end} = 0.5\,L^2/(\pi^2\kappa)$ ≈ 59 days, when the amplitude has decayed to $e^{-1/2}$ (about 61 % of its starting value).

**Numerics under test.** Cell-centred finite volumes (on a uniform grid this is the course's central-difference
stencil), Crank–Nicolson in time (θ = ½, the model's default), tridiagonal Thomas solve, Dirichlet conditions applied
at the faces through half-cell conductances. Backward Euler (θ = 1), the model's alternative option, is tested too.
""")

code(r"""
L, kappa, kcond, T0, A = 10.0, 1.0e-6, 2.0, 260.0, 5.0
t_end = 0.5 * L**2 / (np.pi**2 * kappa)

def sine_case(n, nt, theta):
    dz = np.full(n, L / n)
    z = np.cumsum(dz) - 0.5 * dz
    k = np.full(n, kcond); rho_c = k / kappa
    T = T0 + A * np.sin(np.pi * z / L)
    dt = t_end / nt
    for _ in range(nt):
        T = heat_step(T, dz, k, rho_c, dt, T0, T0, bottom="dirichlet",
                      T_bot_old=T0, T_bot_new=T0, theta=theta)
    exact = T0 + A * np.sin(np.pi * z / L) * np.exp(-kappa * np.pi**2 * t_end / L**2)
    return z, T, exact

z, Tn, Te = sine_case(20, 200, 0.5)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(Te - 273.15, z, "k-", label="analytical")
ax[0].plot(Tn - 273.15, z, "o", ms=4, label="Crank–Nicolson (20 cells, 200 steps)")
ax[0].plot(T0 + A*np.sin(np.pi*z/L) - 273.15, z, ":", color="0.5", label="initial condition")
ax[0].invert_yaxis(); ax[0].set_xlabel("Temperature (°C)"); ax[0].set_ylabel("Depth z (m)")
ax[0].set_title(f"Profile at t = {t_end/SEC_PER_DAY:.0f} days"); ax[0].legend()
ax[1].plot(Tn - Te, z, "o-", ms=3); ax[1].invert_yaxis()
ax[1].set_xlabel("Numerical − analytical (K)"); ax[1].set_title(f"Error, RMS = {rms(Tn, Te):.2e} K")
plt.tight_layout(); plt.show()
""")

md(r"""
### Grid refinement (space) and time-step refinement

* **Space:** Crank–Nicolson with 4000 small steps, so the time error is negligible and only the spatial error remains.
  Expected order 2 (central differences on a uniform grid).
* **Time:** 2000 cells, so the spatial error is negligible. Expected order 1 for backward Euler, 2 for Crank–Nicolson.
""")

code(r"""
ns = [10, 20, 40, 80]
e_space = [rms(*sine_case(n, 4000, 0.5)[1:]) for n in ns]
dzs = [L / n for n in ns]
order_table(dzs, e_space, "dz (m)")

nts = [10, 20, 40, 80, 160]
dts = [t_end / nt / SEC_PER_DAY for nt in nts]
e_be = [rms(*sine_case(2000, nt, 1.0)[1:]) for nt in nts]
e_cn = [rms(*sine_case(2000, nt, 0.5)[1:]) for nt in nts]
print(); order_table(dts, e_be, "dt (days) BE")
print(); order_table(dts, e_cn, "dt (days) CN")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].loglog(dzs, e_space, "o-", label="numerical")
ax[0].loglog(dzs, e_space[0]*(np.array(dzs)/dzs[0])**2, "k--", label="slope 2")
ax[0].set_xlabel("Grid spacing Δz (m)"); ax[0].set_ylabel("RMS error (K)"); ax[0].set_title("Spatial convergence"); ax[0].legend()
ax[1].loglog(dts, e_be, "o-", label="backward Euler (θ = 1)")
ax[1].loglog(dts, e_cn, "s-", label="Crank–Nicolson (θ = ½)")
ax[1].loglog(dts, e_be[0]*(np.array(dts)/dts[0]), "k--", label="slope 1")
ax[1].loglog(dts, e_cn[0]*(np.array(dts)/dts[0])**2, "k:", label="slope 2")
ax[1].set_xlabel("Time step Δt (days)"); ax[1].set_ylabel("RMS error (K)"); ax[1].set_title("Temporal convergence"); ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
**Result.** The observed orders match theory: about 2 in space, 1 for backward Euler and 2 for Crank–Nicolson in time.
At the model's settings (Δz = 0.1 m, Δt = 1.5 days) these errors are far below the uncertainty of the physical
parameterisations. The model uses Crank–Nicolson by default: second order in both space and time, and
unconditionally stable. Its one weakness, near sudden changes, is tested below.
""")

md(r"""
### Error as the run goes on

The refinement study measures the error at one time. Here the same test runs for 5 years (1825 days, about
15.6 e-folding times of the mode, $\tau = L^2/(\pi^2\kappa)$ ≈ 117 days), recording the RMS error after every
step (40 cells).
The right panel divides by the RMS of the exact solution, $A e^{-t/\tau}/\sqrt{2}$, to give a relative error.
""")

code(r"""
tau = L**2 / (np.pi**2 * kappa)            # e-folding time of the mode [s]
t_run = 5 * 365 * SEC_PER_DAY              # 5 years

def sine_history(n, dt_days, theta, t_total):
    dz = np.full(n, L / n); z = np.cumsum(dz) - 0.5 * dz
    k = np.full(n, kcond); rho_c = k / kappa
    T = T0 + A * np.sin(np.pi * z / L)
    dt = dt_days * SEC_PER_DAY
    t, err, rel = [], [], []
    for s in range(1, int(round(t_total / dt)) + 1):
        T = heat_step(T, dz, k, rho_c, dt, T0, T0, bottom="dirichlet", T_bot_old=T0, T_bot_new=T0, theta=theta)
        amp = A * np.exp(-s * dt / tau)
        e = rms(T, T0 + amp * np.sin(np.pi * z / L))
        t.append(s * dt / SEC_PER_DAY); err.append(e); rel.append(100 * e / (amp / np.sqrt(2)))
    return np.array(t), np.array(err), np.array(rel)

runs = [(1.0, 4.0, "C0-", "backward Euler, Δt = 4 days"), (1.0, 1.0, "C0--", "backward Euler, Δt = 1 day"),
        (0.5, 4.0, "C3-", "Crank–Nicolson, Δt = 4 days"), (0.5, 1.0, "C3--", "Crank–Nicolson, Δt = 1 day")]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
print(f"{'run':30} {'peak error (K)':>15} {'at t (days)':>12} {'rel. error at 1 yr':>19} {'rel. error at 5 yr':>19}")
for theta, dtd, style, lab in runs:
    t, e, r = sine_history(40, dtd, theta, t_run)
    ax[0].plot(t / 365, e, style, label=lab); ax[1].plot(t / 365, r, style, label=lab)
    r1 = np.interp(365, t, r)
    print(f"{lab:30} {e.max():15.2e} {t[e.argmax()]:12.0f} {r1:17.3f} % {r[-1]:17.3f} %")
for a, ypos, va in ((ax[0], 0.03, "bottom"), (ax[1], 0.97, "top")):
    a.axvline(tau / SEC_PER_DAY / 365, color="0.5", ls=":", lw=1)
    a.text(tau / SEC_PER_DAY / 365, ypos, " t = τ", transform=a.get_xaxis_transform(), va=va, fontsize=8, color="0.4")
    a.set_xlabel("Time (years)")
ax[0].set_yscale("log"); ax[0].set_ylabel("RMS error (K)"); ax[0].set_title("Absolute error")
ax[1].set_ylabel("RMS error / RMS of exact solution (%)"); ax[1].set_title("Relative error")
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Result.**

* **Absolute error peaks at about one e-folding time** (t ≈ τ ≈ 117 days), then falls by about five orders of
  magnitude over 5 years, to 10⁻⁷–10⁻⁹ K. Each step adds a small error that grows roughly in proportion to elapsed
  time, while diffusion damps the solution and its error together by $e^{-t/\tau}$. The product
  $t\,e^{-t/\tau}$ peaks at $t = \tau$, and on the log axis the later decay is a straight line.
* **Relative error keeps growing.** Backward Euler multiplies the mode by $1/(1+\Delta t/\tau)$ each step instead of
  $e^{-\Delta t/\tau}$, so the numerical solution decays slightly too slowly, and the mismatch compounds over
  steps. After 5 years it reaches 31% with Δt = 4 days and 7.7% with Δt = 1 day: a 4.0× ratio for a 4× smaller
  step, exactly first order.
* **Absolute vs relative.** At 5 years the backward-Euler error is 31% of the solution but only 2 × 10⁻⁷ K, because
  the solution itself has decayed to almost nothing. Absolute error alone would hide this; relative error alone
  would exaggerate its practical importance.
* **Crank–Nicolson stays below 1% for the whole 5 years,** and its two curves nearly coincide. Its time error is
  so small that what remains is mostly the spatial error of the 40-cell grid, which a smaller Δt cannot remove.
* **In the firn model** the seasonal forcing keeps the temperature from decaying to zero, so the relative error does
  not grow like this: diffusion damps old errors while each new step adds a similar small one.
""")

md(r"""
### Crank–Nicolson near a sudden change: a sudden surface warming

The sine mode is smooth, so Crank–Nicolson's second-order accuracy shows fully. The firn model also has sudden
changes: the surface jumps to 0 °C when melt starts or a pond forms. This test checks that case.

**Problem.** Firn at a uniform −10 °C; at t = 0 the surface is suddenly held at 0 °C. For a deep column
(semi-infinite while the heat has penetrated only a couple of metres) the analytical solution is

$$T(z,t) = T_s + (T_0 - T_s)\,\mathrm{erf}\!\left(\frac{z}{2\sqrt{\kappa t}}\right).$$

**Parameters.** 10 m column of 0.1 m cells, κ = 10⁻⁶ m² s⁻¹, insulated base (far from the heat front over 10 days).
The key number is κΔt/Δz²: with Δt = 1 day it is 8.6, similar to the firn model's presets
(0.1 m layers, 1.5-day steps, firn diffusivity ≈ 6 × 10⁻⁷ m² s⁻¹ gives about 8). With Δt = 6 hours it is 2.2.
""")

code(r"""
from math import erf
Lw, nw, kap_w, Tc, Tw = 10.0, 100, 1.0e-6, 263.15, 273.15
dz_w = np.full(nw, Lw / nw); z_w = np.cumsum(dz_w) - 0.5 * dz_w
k_w = np.full(nw, 2.0); rc_w = k_w / kap_w
erf_v = np.vectorize(erf)
step_exact = lambda t: Tw + (Tc - Tw) * erf_v(z_w / (2 * np.sqrt(kap_w * t)))

def step_run(theta, dt_days, days=10):
    T = np.full(nw, Tc); dt = dt_days * SEC_PER_DAY
    hist = {"t": [], "T": [], "err": [], "Tmax": []}
    for s in range(1, int(round(days / dt_days)) + 1):
        T = heat_step(T, dz_w, k_w, rc_w, dt, Tw, Tw, bottom="neumann", theta=theta)
        t = s * dt
        hist["t"].append(t / SEC_PER_DAY); hist["T"].append(T.copy())
        hist["err"].append(rms(T[z_w < 2], step_exact(t)[z_w < 2])); hist["Tmax"].append(T.max() - 273.15)
    return hist

runs = {(th, dt): step_run(th, dt) for th in (1.0, 0.5) for dt in (1.0, 0.25)}
names = {1.0: "backward Euler", 0.5: "Crank–Nicolson"}
colors = {1.0: "C0", 0.5: "C3"}

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for a, day in zip(ax[:2], (1, 3)):
    zf = np.linspace(0.001, 1.5, 300)
    a.plot(Tw + (Tc - Tw) * erf_v(zf / (2 * np.sqrt(kap_w * day * SEC_PER_DAY))) - 273.15, zf, "k-", lw=2, label="analytical")
    for th in (1.0, 0.5):
        h = runs[(th, 1.0)]
        a.plot(h["T"][day - 1] - 273.15, z_w, "o-", color=colors[th], ms=3, lw=1, label=f"{names[th]}, Δt = 1 day")
    a.axvline(0, color="0.5", ls=":", lw=1)
    a.axvspan(0, 6, color="C3", alpha=0.07, lw=0)
    a.text(0.3, 1.45, "warmer than the\n0 °C surface:\nimpossible", fontsize=8, color="C3", va="bottom")
    a.set_xlim(-10.5, 6); a.set_ylim(1.5, 0); a.set_xlabel("Temperature (°C)"); a.set_ylabel("Depth (m)"); a.set_title(f"Day {day}")
ax[0].legend(fontsize=8, loc="lower left")
for th in (1.0, 0.5):
    for dt, ls in ((1.0, "-"), (0.25, "--")):
        h = runs[(th, dt)]
        ax[2].plot(h["t"], h["err"], ls, color=colors[th], label=f"{names[th]}, Δt = {'1 day' if dt == 1.0 else '6 h'}")
ax[2].set_yscale("log"); ax[2].set_xlabel("Time (days)"); ax[2].set_ylabel("RMS error, top 2 m (K)")
ax[2].set_title("Error vs time"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.show()

print(f"{'scheme':16} {'Δt':>6} {'κΔt/Δz²':>8} {'warmest layer, any step':>24} {'RMS error day 1':>16} {'RMS error day 10':>17}")
for (th, dt), h in runs.items():
    r = kap_w * dt * SEC_PER_DAY / dz_w[0] ** 2
    i1 = int(round(1 / dt)) - 1
    print(f"{names[th]:16} {('1 day' if dt == 1.0 else '6 h'):>6} {r:8.1f} {max(h['Tmax']):+21.2f} °C {h['err'][i1]:14.4f} K {h['err'][-1]:15.4f} K")
""")

md(r"""
**Result.**

* **With Δt = 1 day (κΔt/Δz² = 8.6), Crank–Nicolson oscillates.** On day 1 its top layer overshoots to +5.3 °C,
  which is impossible: the firn can never be warmer than the 0 °C surface that is heating it. Its error is about
  3× larger than backward Euler's for the whole 10 days, and the overshoot recurs on later days (+3.5 °C on day 3).
  The sudden jump contains sharp, small-scale temperature patterns. Crank–Nicolson does not damp these: it flips
  their sign every step. Backward Euler damps them as real diffusion does.
* **Backward Euler never goes above 0 °C at any step size.** It satisfies a discrete maximum principle: it cannot
  create a temperature outside the range set by the initial and boundary values.
* **With Δt = 6 hours (κΔt/Δz² = 2.2), Crank–Nicolson still overshoots** (to +1.3 °C in its first steps), then
  recovers and is more accurate than backward Euler after about the first day. So Crank–Nicolson is the better
  method only when κΔt/Δz² is small, and even then it mishandles the moment of a sudden change. The firn model's presets sit near 8, and its
  fresh-snow layers are only millimetres thick, which pushes the ratio far higher.
* **How the firn model handles this.** Firn cannot be warmer than 0 °C, so wherever the solver overshoots, the excess
  heat melts some of that layer's ice instead. Energy is conserved, and the temperature stays at or below 0 °C. In the
  model's presets this is rare: no overshoots in the Warming percolation zone preset; 11 layer-steps in 30 years
  (melting 0.2 kg m⁻² of ice, against about 9400 kg m⁻² refrozen) when the warming trend is tripled. Backward
  Euler, which never overshoots, is available as an option for runs with very thin layers or long time steps.
""")

md(r"""
## 2. Heat equation: basal heat flux (Neumann boundary)

**Problem.** Same equation, fixed surface temperature $T_s$, prescribed heat flux $q$ entering the base
(the model's geothermal-flux option). **Steady-state solution:** $T(z) = T_s + q z / k$.

Parameters: $L = 20$ m, $k = 1$ W m⁻¹ K⁻¹, $T_s = -23.15$ °C, $q = 0.05$ W m⁻². The scheme is started from a uniform
temperature and stepped with long backward-Euler steps until it is steady.
""")

code(r"""
n, Lb, k0, Ts, q = 50, 20.0, 1.0, 250.0, 0.05
dz = np.full(n, Lb / n); zb = np.cumsum(dz) - 0.5 * dz
T = np.full(n, Ts)
for _ in range(2000):
    T = heat_step(T, dz, np.full(n, k0), np.full(n, 1e6), 1e7, Ts, Ts, bottom="neumann", q_bot=q)
exact = Ts + q * zb / k0
plt.figure(figsize=(5, 4))
plt.plot(exact - 273.15, zb, "k-", label="analytical  T = Ts + q z / k")
plt.plot(T - 273.15, zb, "o", ms=3, label="numerical")
plt.gca().invert_yaxis(); plt.xlabel("Temperature (°C)"); plt.ylabel("Depth (m)"); plt.legend()
plt.title("Steady state with basal heat flux"); plt.show()
print(f"RMS error = {rms(T, exact):.2e} K,  max error = {np.abs(T-exact).max():.2e} K")
""")

md(r"""
**Result.** Agreement to rounding error. A linear profile is reproduced exactly by the finite-volume
flux discretisation, so this checks that the boundary flux enters with the right sign and magnitude.
""")

md(r"""
## 3. Latent heat of refreezing

**Problem.** A single cold firn layer (mass $M$ per unit area, temperature $T_0$) receives meltwater $W$ that is
less than its cold content. All of it must refreeze, and energy conservation gives the exact final state

$$T_1 = T_0 + \frac{L_f W}{c(T_0) M},\qquad \rho_1 = \rho_0 + \frac{W}{\Delta z}.$$

If instead the water exceeds the cold content, the layer must end at exactly 0 °C with the remainder liquid.
""")

code(r"""
from firnmodel.hydrology import route_water
from firnmodel.heat import heat_capacity_ice

rows = []
for W in [1.0, 5.0, 10.0, 40.0]:
    T = np.array([253.15]); rho = np.array([500.0]); dz = np.array([0.5]); lw = np.zeros(1)
    M = rho[0] * dz[0]; c = heat_capacity_ice(253.15)
    cold = c * M * (T_MELT - 253.15) / L_FUSION
    out = route_water(T, rho, dz, lw, W, SEC_PER_DAY, 0.0, s_wi=0.02, free_drainage=False)
    if W <= cold:
        T_ex, rho_ex = 253.15 + L_FUSION * W / (c * M), 500.0 + W / 0.5
    else:
        T_ex, rho_ex = T_MELT, 500.0 + cold / 0.5
    rows.append((W, cold, T[0]-273.15, T_ex-273.15, rho[0], rho_ex))
print(f"{'water W':>8} {'cold content':>12} {'T model':>9} {'T exact':>9} {'rho model':>10} {'rho exact':>10}")
print(f"{'kg m-2':>8} {'kg m-2':>12} {'°C':>9} {'°C':>9} {'kg m-3':>10} {'kg m-3':>10}")
for r in rows:
    print(f"{r[0]:8.1f} {r[1]:12.2f} {r[2]:9.4f} {r[3]:9.4f} {r[4]:10.3f} {r[5]:10.3f}")
""")

md(r"""
**Result.** Exact agreement, including the switch to "layer reaches 0 °C, the rest stays liquid" once the water
exceeds the cold content (here about 30 kg m⁻²). This is an algebraic update, so there is no discretisation error.
""")

md(r"""
## 4. Full model: dry firn densification (Herron & Langway steady state)

**Problem.** Run the complete model (accumulation, heat solve, densification, layer splitting and merging) at a
dry site with constant surface temperature (no seasonal cycle, so no melt) and constant accumulation.

**Analytical solution.** Herron & Langway (1980) give the steady-state density–depth profile in closed form
(implemented in `densification.hl_steady_profile`). The column starts on this profile; after 40 years the top
~20 m consists of snow deposited during the run, so the model must *reproduce* the profile through its own
time stepping, not just keep its initial condition.

Parameters: $T = -25$ °C, accumulation 300 kg m⁻² yr⁻¹, fresh-snow density 350 kg m⁻³, 40 m column, 40 years.
""")

code(r"""
from firnmodel import FirnColumn, FirnParams
from firnmodel.densification import hl_steady_profile

def hl_case(dz, dt_days):
    col = FirnColumn(FirnParams(depth=40, dz=dz, dt_days=dt_days, years=40, T_mean_C=-25, T_amp_C=0, out_dz=dz))
    col.run()
    zc = np.cumsum(col.dz) - 0.5 * col.dz
    ex = hl_steady_profile(zc, 248.15, 0.3, 350.0)
    m = zc < 35
    return zc[m], col.rho[m], ex[m]

zc, rho_n, rho_e = hl_case(0.1, 1.0)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(rho_e, zc, "k-", lw=2, label="analytical steady state")
ax[0].plot(rho_n, zc, "C1-", lw=1, label="model after 40 years")
ax[0].invert_yaxis(); ax[0].set_xlabel("Density (kg m$^{-3}$)"); ax[0].set_ylabel("Depth (m)"); ax[0].legend()
ax[1].plot(rho_n - rho_e, zc); ax[1].invert_yaxis()
ax[1].set_xlabel("Model − analytical (kg m$^{-3}$)"); ax[1].set_title(f"RMS = {rms(rho_n, rho_e):.3f} kg m$^{{-3}}$")
plt.tight_layout(); plt.show()

dzs = [0.4, 0.2, 0.1]
errs = [rms(*hl_case(d, 1.0)[1:]) for d in dzs]
order_table(dzs, errs, "dz (m)")
""")

md(r"""
**Result.** The model reproduces the analytical profile to well under 1 kg m⁻³ RMS, and the error decreases as
layers get thinner (observed order between 1 and 2). The largest local errors are (i) in the top layer, which is still being filled with new snow and so mixes
snow of different ages, and (ii) at about 23 m, where snow deposited during the run meets the layers of the
original column. Elsewhere the error is about 0.01 kg m⁻³.
Because the per-step density update integrates the rate law exactly, this test mostly checks the accumulation,
layer bookkeeping and coupling, which is the part with discretisation error.
""")

md(r"""
## 5. Overburden densification law

**Problem.** One layer at fixed temperature, no liquid water, under a constant stress $\sigma$ (here the weight of
a 2 m water pond plus half the layer). With the Vionnet et al. (2012) viscosity
$\eta = K\rho\,e^{b\rho}$, $K = \eta_0 e^{a(T_m - T)}/c_\eta$, the law $d\rho/dt = \rho\sigma/\eta$ separates to

$$\rho(t) = \frac{1}{b}\ln\!\left(e^{b\rho_0} + \frac{b\,\sigma\,t}{K}\right).$$

The model holds η fixed over each (sub-)step, so it should converge at first order in Δt.
""")

code(r"""
import firnmodel.densification as D

def ob_exact(rho0, sigma, T, t):
    K = D.ETA0 * np.exp(D.A_ETA * (T_MELT - T)) / D.C_ETA
    return np.log(np.exp(D.B_ETA * rho0) + D.B_ETA * sigma * t / K) / D.B_ETA

def ob_run(dt_days, days=200, rho0=350.0, pond=2000.0, T=263.15):
    rho = np.array([rho0]); m = rho0 * 0.01; out = [rho0]
    sigma = D.G * (pond + 0.5 * m)
    for _ in range(int(round(days / dt_days))):
        rho = D.densify_overburden(rho, np.array([T]), m / rho, np.zeros(1), pond, dt_days * SEC_PER_DAY)
        out.append(rho[0])
    return np.array(out), sigma

hist, sigma = ob_run(1.0)
t = np.arange(len(hist)) * SEC_PER_DAY
plt.figure(figsize=(5.5, 4))
plt.plot(t / SEC_PER_DAY, ob_exact(350.0, sigma, 263.15, t), "k-", lw=2, label="analytical")
plt.plot(t[::10] / SEC_PER_DAY, hist[::10], "o", ms=4, label="model, Δt = 1 day")
plt.xlabel("Time (days)"); plt.ylabel("Density (kg m$^{-3}$)"); plt.title(f"σ = {sigma/1000:.1f} kPa, T = −10 °C"); plt.legend(); plt.show()

dts = [4, 2, 1, 0.5, 0.25]
errs = [abs(ob_run(d)[0][-1] - ob_exact(350.0, sigma, 263.15, 200 * SEC_PER_DAY)) for d in dts]
order_table(dts, errs, "dt (days)", "abs. error")
""")

md(r"""
**Result.** The observed order approaches 1 as Δt shrinks, as expected for freezing η over each step. The error after
200 days at Δt = 1 day is about 0.4 kg m⁻³ out of a 150 kg m⁻³ change.
""")

md(r"""
## 6. Meltwater advection option: wetting-front speed

The default percolation scheme ("bucket") moves water through the column within one time step and has no
discretisation in space or time to test beyond mass and energy conservation (§3, §7). The optional
finite-speed scheme solves the hyperbolic equation

$$\frac{\partial \theta_m}{\partial t} + v\frac{\partial \theta_m}{\partial z} = -(\text{refreezing})$$

with first-order upwind finite volumes.

**Problem.** Firn at 0 °C (no refreezing), uniform density 500 kg m⁻³, constant meltwater input
$F = 20$ kg m⁻² day⁻¹, mobile-water speed $v = 1$ m day⁻¹. Behind the front the pores hold the mobile water
$F/v$ plus irreducible water $\theta_i = S_{wi}\,\phi\,\rho_w$, so mass balance gives a front speed

$$u = \frac{F}{F/v + \theta_i}.$$

The front position is taken where the water content falls to half its value behind the front.
""")

code(r"""
from firnmodel.hydrology import saturation_capacity

def front(dz_layer, s_wi, days=10, v=1.0, F=20.0, rho0=500.0):
    n = int(round(30 / dz_layer)); dz = np.full(n, dz_layer)
    rho = np.full(n, rho0); T = np.full(n, T_MELT); lw = np.zeros(n)
    for _ in range(days):
        route_water(T, rho, dz, lw, F, SEC_PER_DAY, v / SEC_PER_DAY, s_wi=s_wi, scheme="advection")
    z = np.cumsum(dz) - 0.5 * dz
    behind = F / v + s_wi * saturation_capacity(rho0, 1.0)
    wc = lw / dz
    i = np.nonzero(wc >= 0.5 * behind)[0][-1]
    zf = z[i] + (wc[i] - 0.5 * behind) * (z[i+1] - z[i]) / (wc[i] - wc[i+1])
    return zf, z, wc, behind

def front_exact(s_wi, days=10, v=1.0, F=20.0, rho0=500.0):
    return F / (F / v + s_wi * saturation_capacity(rho0, 1.0)) * days

zf, z, wc, behind = front(0.05, 0.02)
plt.figure(figsize=(5.5, 4))
plt.plot(wc, z, label="model water content")
plt.axhline(front_exact(0.02), color="k", ls="--", label=f"analytical front, {front_exact(0.02):.2f} m")
plt.gca().invert_yaxis(); plt.xlim(0, behind * 1.3); plt.ylim(12, 0)
plt.xlabel("Liquid water content (kg m$^{-3}$)"); plt.ylabel("Depth (m)"); plt.title("Wetting front after 10 days"); plt.legend(); plt.show()

dzs = [0.2, 0.1, 0.05, 0.025]
for s in (0.0, 0.02):
    print(f"S_wi = {s}: exact front depth {front_exact(s):.3f} m")
    order_table(dzs, [abs(front(d, s)[0] - front_exact(s)) for d in dzs], "dz (m)", "abs. error")
    print()
""")

md(r"""
**Result.** The front moves at the analytical speed, and the position error is close to first order in Δz, as expected for
upwind. Upwind's numerical diffusion smears the front over a few layers; that does not move its midpoint.
""")

md(r"""
## 7. Mass conservation in the full model

With melt, percolation, refreezing, ponding in the column, surface ponding and pond refreezing all active, the total
mass in the column (ice + liquid water + surface pond) must change only by accumulation, drainage and runoff.
""")

code(r"""
cases = {
    "percolation zone + ice lens": dict(T_mean_C=-12, T_amp_C=14, warming_C_per_yr=0.4, ice_lens_depth=3.0),
    "heavy melt, impermeable base": dict(T_mean_C=-9, T_amp_C=14, free_drainage=False),
    "heavy melt, lateral runoff": dict(T_mean_C=-9, T_amp_C=14, runoff_tau_days=30),
    "overburden law": dict(T_mean_C=-12, T_amp_C=14, densification="overburden"),
    "advection percolation": dict(T_mean_C=-12, T_amp_C=14, percolation="advection"),
}
print(f"{'case':32} {'melt (m w.e.)':>14} {'max pond (m)':>13} {'mass error (kg m-2)':>20}")
for name, kw in cases.items():
    col = FirnColumn(FirnParams(years=5, depth=20, **kw)); r = col.run()
    print(f"{name:32} {r['cum_melt_mwe'][-1]:14.3f} {r['pond_m'].max():13.3f} {r['mass_balance_error_kg_m2']:20.2e}")
""")

md(r"""
**Result.** Mass is conserved to rounding error (~10⁻¹⁰ kg m⁻² out of ~10⁴ kg m⁻²) in every configuration.

## Summary and limitations

* The **heat solver** (the core PDE) converges at the theoretical rates: 2nd order in space and, with the default
  Crank–Nicolson scheme, 2nd order in time (1st with the backward-Euler option); it handles the flux boundary
  condition exactly.
* **Refreezing** conserves energy exactly; **mass** is conserved to rounding error with all processes active.
* The **full model** reproduces the analytical Herron & Langway steady state when run as a dry site.
* The **overburden law** and the **advection** option converge at first order, as their schemes predict.

What these tests do **not** establish:
* The physical parameterisations themselves (degree-day melt, the bucket scheme, the linear permeability ramp,
  Herron & Langway for wet firn, the Vionnet viscosity at firn densities) are simplifications; there is no analytical
  solution for the coupled melt–refreeze–ponding problem, so only conservation is checked there.
* Operator splitting between heat conduction, water routing and densification introduces a first-order splitting
  error in time that the single-process tests above do not isolate.
* The heat solver treats each layer as homogeneous; conductivity from Calonne et al. (2011) and the neglect of the
  heat capacity of pore water are modelling choices, not numerical errors.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/verification.ipynb")
print("wrote notebooks/verification.ipynb")
