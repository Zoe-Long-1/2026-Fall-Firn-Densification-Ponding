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
| 1 | Heat equation (parabolic PDE): interior, time stepping, uneven layers, sudden change | decaying sine mode; erf step solution | `heat.heat_step`, `heat.thomas` |
| 2 | Heat equation, basal heat-flux boundary condition | linear steady state | `heat.heat_step` |
| 3 | Latent heat of refreezing | energy balance | `hydrology.route_water` |
| 4 | Full model: dry densification + accumulation + layers | Herron & Langway steady-state profile | `model.FirnColumn` |
| 5 | Overburden densification law | closed-form ODE solution | `densification.densify_overburden` |
| 6 | Meltwater advection (hyperbolic PDE): front speed, pulse translation, front into cold firn | kinematic front speed; exact translation and upwind spreading; front speed with refreezing | `hydrology.route_water` (advection) |
| 7 | Mass conservation with melt and ponding | exact budget | `model.FirnColumn` |
| 8 | Heat equation with seasonal surface forcing | damped, delayed temperature wave | `heat.heat_step` |
| 9 | Full coupled model (no analytical solution) | self-convergence under refinement | `model.FirnColumn` |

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

* **Space:** Δz from 1 m down to 1.6 cm, using Crank–Nicolson with 4000 small steps so the time error is negligible and
  only the spatial error remains. Expected order 2 (central differences).
* **Time:** Δt from about 6 days down to about 33 minutes. At very small Δt the time error would fall below the spatial
  error of any affordable grid, and the measured order would stall. To isolate the time error exactly, the time study
  compares against the exact solution of the *spatially discrete* equations. On a uniform grid the sine shape is an exact
  pattern (eigenvector) of the discrete operator too: it decays as $e^{-\lambda_h t}$ with
  $\lambda_h = \frac{4\kappa}{\Delta z^2}\sin^2\!\left(\frac{\pi\,\Delta z}{2L}\right)$, which tends to
  $\kappa\pi^2/L^2$ as Δz → 0. Any remaining difference is then purely the time-stepping error.
  Expected order 1 for backward Euler, 2 for Crank–Nicolson.
""")

code(r"""
ns = [10, 20, 40, 80, 160, 320, 640]
e_space = [rms(*sine_case(n, 4000, 0.5)[1:]) for n in ns]
dzs = [L / n for n in ns]
order_table(dzs, e_space, "dz (m)")

def sine_time_error(n, nt, theta):
    # error against the exact solution of the spatially discrete system (isolates the time error)
    z, T, _ = sine_case(n, nt, theta)
    lam_h = 4 * kappa / (L / n) ** 2 * np.sin(np.pi * (L / n) / (2 * L)) ** 2
    return rms(T, T0 + A * np.sin(np.pi * z / L) * np.exp(-lam_h * t_end))

nts = [10, 20, 40, 80, 160, 320, 640, 1280, 2560]
dts = [t_end / nt / SEC_PER_DAY for nt in nts]
e_be = [sine_time_error(40, nt, 1.0) for nt in nts]
e_cn = [sine_time_error(40, nt, 0.5) for nt in nts]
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
**Result.** The observed orders match theory at every level: 2.0 in space down to Δz = 1.6 cm, and in time 1.0 for
backward Euler and 2.0 for Crank–Nicolson down to Δt ≈ 33 minutes, where the Crank–Nicolson error is about 3 × 10⁻⁹ K.
At the model's settings (Δz = 0.1 m, Δt = 1.5 days) these errors are far below the uncertainty of the physical
parameterisations. The model uses Crank–Nicolson by default: second order in both space and time, and
unconditionally stable. Its one weakness, near sudden changes, is tested below.
""")

md(r"""
### Uneven layers

The model's layers move with the snow, so their thicknesses are uneven: thin fresh snow on top, compacted firn below,
and abrupt changes where layers merge. Finite-volume schemes can lose accuracy on irregular grids, so the sine-mode
test is repeated on two kinds of uneven layers with the same total thickness:

* **Stretched:** thicknesses change smoothly with depth, by a factor of about 7 from top to bottom.
* **Random:** each layer's thickness is scaled by a random factor between 0.5 and 1.5, so neighbouring layers can
  differ by a factor of up to 3.

Each refinement level uses a new grid with twice as many layers and the same kind of irregularity.
Crank–Nicolson with 4000 steps, as in the space study above.
""")

code(r"""
def uneven_grid(n, kind, seed=0):
    if kind == "uniform":
        w = np.ones(n)
    elif kind == "stretched":
        w = np.exp(-2.0 * np.linspace(0, 1, n))
    else:
        w = 1 + 0.5 * np.random.default_rng(seed).uniform(-1, 1, n)
    return L * w / w.sum()

def sine_case_grid(dz, nt=4000, theta=0.5):
    z = np.cumsum(dz) - 0.5 * dz
    k = np.full(len(dz), kcond); rho_c = k / kappa
    T = T0 + A * np.sin(np.pi * z / L); dt = t_end / nt
    for _ in range(nt):
        T = heat_step(T, dz, k, rho_c, dt, T0, T0, bottom="dirichlet", T_bot_old=T0, T_bot_new=T0, theta=theta)
    return z, T, T0 + A * np.sin(np.pi * z / L) * np.exp(-kappa * np.pi**2 * t_end / L**2)

ns_u = [10, 20, 40, 80, 160, 320]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for kind, style in (("uniform", "o-"), ("stretched", "s-"), ("random", "^-")):
    errs_u = [rms(*sine_case_grid(uneven_grid(n, kind))[1:]) for n in ns_u]
    print(kind); order_table([L / n for n in ns_u], errs_u, "mean dz (m)"); print()
    ax[1].loglog([L / n for n in ns_u], errs_u, style, label=kind)
dz_r = uneven_grid(40, "random")
z_r, T_r, ex_r = sine_case_grid(dz_r)
ax[0].plot(ex_r - 273.15, z_r, "k-", lw=2, label="analytical")
ax[0].plot(T_r - 273.15, z_r, "^", ms=4, color="C2", label="random layers (40)")
for e in np.cumsum(dz_r):
    ax[0].axhline(e, color="0.85", lw=0.5, zorder=0)
ax[0].invert_yaxis(); ax[0].set_xlabel("Temperature (°C)"); ax[0].set_ylabel("Depth (m)")
ax[0].set_title("Random layers (grey lines = layer boundaries)"); ax[0].legend()
ax[1].loglog([L / n for n in ns_u], 1e-2 * (np.array([L / n for n in ns_u]) / 1.0) ** 2, "k--", label="slope 2")
ax[1].set_xlabel("Mean layer thickness (m)"); ax[1].set_ylabel("RMS error (K)"); ax[1].set_title("Convergence on uneven layers")
ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
**Result.** Second-order convergence survives on both uneven grids: order 2.0 for the stretched layers and 1.9–2.2 for
the random ones, with errors only about twice those on uniform layers. The harmonic-mean conductance between unequal
neighbours keeps the heat flux consistent, so the scheme does not drop to first order as some finite-volume schemes
do on irregular grids. This matters because the model's moving layers are never uniform.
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

**Problem.** A single cold firn layer (mass $M$ per unit area, temperature $T_0$) receives meltwater $W$ at 0 °C.
The heat capacity of ice depends on temperature, $c(T) = 152.5 + 7.122\,T$ J kg⁻¹ K⁻¹ (Cuffey & Paterson, 2010), so
the heat needed to warm 1 kg of ice to 0 °C is $H(T) = \int_T^{T_m} c(T')\,dT'$. Energy conservation (the latent heat
released warms both the firn and the newly frozen ice) gives the exact final state:

$$M\,H(T_0) - L_f W = (M + W)\,H(T_1), \qquad \rho_1 = \rho_0 + \frac{W}{\Delta z},$$

as long as $W$ is less than the cold content $M\,H(T_0)/L_f$. If the water exceeds the cold content, exactly
$M\,H(T_0)/L_f$ refreezes and the layer ends at 0 °C with the rest liquid.

The reference values below are computed independently of the model: $H$ by numerical integration and $T_1$ by
root-finding. The model is also fed the same water in 50 small portions, as happens over the sub-steps of the
finite-speed percolation scheme; the result must not depend on how the water arrives.
""")

code(r"""
from scipy.integrate import quad
from scipy.optimize import brentq
from firnmodel.hydrology import route_water, refreeze

c_ice = lambda T: 152.5 + 7.122 * T
H_ref = lambda T: quad(c_ice, T, T_MELT)[0]                    # J/kg to warm ice from T to 0 °C
T0r, rho0r, dzr = 253.15, 500.0, 0.5
M = rho0r * dzr
cold = M * H_ref(T0r) / L_FUSION
print(f"cold content M H(T0) / L = {cold:.4f} kg m-2\n")
print(f"{'water W':>8} {'T exact':>9} {'T model':>9} {'T model, 50 portions':>21} {'rho exact':>10} {'rho model':>10}")
print(f"{'kg m-2':>8} {'°C':>9} {'°C':>9} {'°C':>21} {'kg m-3':>10} {'kg m-3':>10}")
for W in [1.0, 5.0, 10.0, 40.0]:
    T = np.array([T0r]); rho = np.array([rho0r]); dz = np.array([dzr]); lw = np.zeros(1)
    route_water(T, rho, dz, lw, W, SEC_PER_DAY, 0.0, s_wi=0.02, free_drainage=False)
    Tp = np.array([T0r]); rhop = np.array([rho0r]); lwp = np.zeros(1)
    for _ in range(50):
        lwp += W / 50; refreeze(Tp, rhop, dz, lwp)
    if W <= cold:
        target = (M * H_ref(T0r) - L_FUSION * W) / (M + W)
        T_ex = brentq(lambda T: H_ref(T) - target, 200.0, T_MELT); rho_ex = rho0r + W / dzr
    else:
        T_ex, rho_ex = T_MELT, rho0r + cold / dzr
    print(f"{W:8.1f} {T_ex-273.15:9.5f} {T[0]-273.15:9.5f} {Tp[0]-273.15:21.5f} {rho_ex:10.4f} {rho[0]:10.4f}")
""")

md(r"""
**Result.** Exact agreement (to the printed precision), whether the water arrives at once or in 50 portions, including
the switch to "layer reaches 0 °C, the rest stays liquid" once the water exceeds the cold content (about 30 kg m⁻²).

*Note on model development:* an earlier version used the heat capacity at the layer's starting temperature and ignored
the warming of newly frozen ice. It refroze 1.7% too little when water arrived at once and up to about 3% too much when
it arrived over many sub-steps. The front-into-cold-firn test in section 6 exposed this, and refreezing is now
energy-conserving.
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

dzs = [0.4, 0.2, 0.1, 0.05, 0.025]
errs = [rms(*hl_case(d, 1.0)[1:]) for d in dzs]
order_table(dzs, errs, "dz (m)")

# below the top layer, what limits the error at fine dz? repeat at dz = 0.05 m with smaller time steps
print("\nError between 1 and 20 m depth, dz = 0.05 m:")
for dtd in (1.0, 0.5, 0.25):
    zc_t, rho_t, ex_t = hl_case(0.05, dtd)
    sel = (zc_t > 1) & (zc_t < 20)
    print(f"   dt = {dtd:4} days: RMS error {rms(rho_t[sel], ex_t[sel]):.4f} kg m-3")
""")

md(r"""
**Result.** The model reproduces the analytical profile to well under 1 kg m⁻³ RMS, and the error decreases as
layers get thinner, from 0.41 kg m⁻³ at Δz = 0.4 m to 0.014 kg m⁻³ at 2.5 cm (observed order 1.8 falling to 0.5).
The order falls because, at fine Δz, a different error takes over: below the top layer the remaining error is set by
the time step, not the layer thickness. At Δz = 0.05 m it halves each time Δt is halved (about 0.017, 0.008 and
0.003 kg m⁻³ at 1, 0.5 and 0.25 days), so refining Δz alone cannot reduce it further. The largest local errors are (i) in the top layer, which is still being filled with new snow and so mixes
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

dts = [4, 2, 1, 0.5, 0.25, 0.125, 0.0625]
errs = [abs(ob_run(d)[0][-1] - ob_exact(350.0, sigma, 263.15, 200 * SEC_PER_DAY)) for d in dts]
order_table(dts, errs, "dt (days)", "abs. error")
""")

md(r"""
**Result.** The observed order rises from about 0.7 at large steps to exactly 1.0 below Δt = 0.25 days, as expected for
freezing η over each step; the coarse steps are simply not yet in the asymptotic range. The error after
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

dzs = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]
for s in (0.0, 0.02):
    print(f"S_wi = {s}: exact front depth {front_exact(s):.3f} m")
    order_table(dzs, [abs(front(d, s)[0] - front_exact(s)) for d in dzs], "dz (m)", "abs. error")
    print()
""")

md(r"""
**Result.** The front moves at the analytical speed, and the position error is first order in Δz down to 6 mm layers, as
expected for upwind (one level dips to 0.74 with retention, then the order returns to 1.0–1.1). Upwind's numerical diffusion smears the front over a few layers; that does not move its midpoint.
""")

md(r"""
### 6b. Pulse translation: speed and numerical diffusion of the upwind scheme

**Problem.** A Gaussian slug of mobile water (no retention, firn at 0 °C so nothing refreezes, no further input).
The PDE $\partial\theta/\partial t + v\,\partial\theta/\partial z = 0$ moves it down at speed v without changing shape.

**What theory predicts for the scheme.** First-order upwind,
$\theta_i^{n+1} = \theta_i^n - C(\theta_i^n - \theta_{i-1}^n)$ with $C = v\Delta t_s/\Delta z$, has two exact properties
on a uniform grid:

* it moves the centre of mass at exactly v (the first moment is exact), and
* it spreads the slug like a diffusion with coefficient $D_{num} = \tfrac12 v\Delta z(1 - C)$, so the variance grows by
  exactly $(1 - C)\,v\,\Delta z$ per unit time. This is the scheme's numerical diffusion (its "modified equation").

So the test checks the code against the analysis of the scheme itself, to rounding error.
""")

code(r"""
from firnmodel.hydrology import n_substeps
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
print(f"{'dz (m)':>7} {'C':>6} {'mass ratio':>14} {'centre moved (m)':>17} {'variance growth (m²)':>21} {'theory (1-C) v dz t':>20}")
for dz_l, col in ((0.1, "C0"), (0.05, "C1"), (0.025, "C2")):
    n = int(30 / dz_l); dz = np.full(n, dz_l); rho = np.full(n, 500.0); T = np.full(n, T_MELT)
    z = np.cumsum(dz) - 0.5 * dz
    lw = 20.0 * np.exp(-0.5 * ((z - 3.0) / 0.5) ** 2) * dz
    m0 = lw.sum(); z0 = (z * lw).sum() / m0; var0 = ((z - z0) ** 2 * lw).sum() / m0
    if dz_l == 0.1: ax[0].plot(lw / dz, z, "k--", lw=1, label="initial pulse")
    C = 1.0 / n_substeps(dz, SEC_PER_DAY, 1.0 / SEC_PER_DAY) / dz_l
    for _ in range(10):
        route_water(T, rho, dz, lw, 0.0, SEC_PER_DAY, 1.0 / SEC_PER_DAY, s_wi=0.0, scheme="advection")
    m1 = lw.sum(); z1 = (z * lw).sum() / m1; var1 = ((z - z1) ** 2 * lw).sum() / m1
    print(f"{dz_l:7.3f} {C:6.3f} {m1/m0:14.12f} {z1-z0:17.10f} {var1-var0:21.6f} {(1-C)*1.0*dz_l*10:20.6f}")
    ax[0].plot(lw / dz, z, "-", color=col, label=f"after 10 days, Δz = {dz_l} m")
    ax[1].bar(str(dz_l), var1 - var0, color=col, alpha=0.6)
    ax[1].plot(str(dz_l), (1 - C) * dz_l * 10, "kD")
zz = np.linspace(10, 16, 400)
ax[0].plot(20.0 * np.exp(-0.5 * ((zz - 13.0) / 0.5) ** 2), zz, "k:", lw=1.5, label="exact (pure translation)")
ax[0].set_ylim(16, 0); ax[0].set_xlabel("Water content (kg m$^{-3}$)"); ax[0].set_ylabel("Depth (m)")
ax[0].set_title("Pulse after 10 days at v = 1 m/day"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("Δz (m)"); ax[1].set_ylabel("Variance growth (m²)")
ax[1].set_title("Spreading: bars = model, diamonds = upwind theory")
plt.tight_layout(); plt.show()
""")

md(r"""
**Result.** Mass is conserved to 10⁻¹¹, the centre of mass moves exactly 10 m in 10 days (to 10 decimal places), and
the spreading matches the upwind theory exactly at every resolution. The exact PDE would not spread the pulse at all:
the spreading is the scheme's numerical diffusion, and it shrinks in proportion to Δz, which is why the method is first
order. This is the main cost of the upwind scheme, accepted because it is stable for C ≤ 1 and can never create
negative water.
""")

md(r"""
### 6c. Wetting front moving into cold firn (percolation and refreezing together)

**Problem.** As in section 6, but the firn starts at −10 °C. Water now refreezes as it arrives, and a layer passes
water on only after its whole cold content has been used and it has reached 0 °C.

**Analytical solution.** Per cubic metre, the wetted firn must hold the mobile water $F/v$, the irreducible water
$\theta_i$ (computed with the porosity after refreezing), and the refrozen water that warmed the firn to 0 °C,
$\rho_0 H(T_0)/L_f$. Mass balance across the front gives its speed:

$$u = \frac{F}{F/v + \theta_i + \rho_0 H(T_0)/L_f},$$

and behind the front the firn is at 0 °C with density $\rho_0 + \rho_0 H(T_0)/L_f$. With F = 20 kg m⁻² day⁻¹,
v = 1 m day⁻¹, 2% retention, 500 kg m⁻³ firn at −10 °C, the front moves at about 0.34 m/day, half the speed of the 0 °C
case, because about 31 kg m⁻³ of water must refreeze to warm each cubic metre of firn.
""")

code(r"""
from firnmodel.heat import cold_enthalpy
F_c, v_c, s_c, rho_c0, T_c0, days_c = 20.0, 1.0, 0.02, 500.0, T_MELT - 10.0, 10
cold_c = rho_c0 * H_ref(T_c0) / L_FUSION                    # independent: numerical integral
rho_c1 = rho_c0 + cold_c
behind_c = F_c / v_c + s_c * saturation_capacity(rho_c1, 1.0)
u_c = F_c / (behind_c + cold_c)
print(f"refrozen water per m³ {cold_c:.3f} kg, front speed {u_c:.5f} m/day, front after {days_c} days {u_c*days_c:.4f} m")
print(f"density behind the front (exact) {rho_c1:.4f} kg m-3\n")

def cold_front(dz_l):
    n = int(8 / dz_l); dz = np.full(n, dz_l); rho = np.full(n, rho_c0); T = np.full(n, T_c0); lw = np.zeros(n)
    for _ in range(days_c):
        route_water(T, rho, dz, lw, F_c, SEC_PER_DAY, v_c / SEC_PER_DAY, s_wi=s_c, scheme="advection")
    z = np.cumsum(dz) - 0.5 * dz; wc = lw / dz
    i = np.nonzero(wc >= 0.5 * behind_c)[0][-1]
    zf = z[i] + (wc[i] - 0.5 * behind_c) * (z[i + 1] - z[i]) / (wc[i] - wc[i + 1])
    return zf, z, wc, rho, T

dzs_c = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]
fronts = [cold_front(d) for d in dzs_c]
order_table(dzs_c, [abs(f[0] - u_c * days_c) for f in fronts], "dz (m)", "abs. error")
zf, z, wc, rho, T = fronts[2]
mid = int(0.5 / 0.05)
print(f"\nΔz = 0.05 m, behind the front: density {rho[mid]:.4f} kg m-3, temperature {T[mid]-273.15:+.6f} °C")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(wc, z, label="model"); ax[0].axhline(u_c * days_c, color="k", ls="--", label=f"analytical front, {u_c*days_c:.2f} m")
ax[0].set_ylim(6, 0); ax[0].set_xlabel("Liquid water content (kg m$^{-3}$)"); ax[0].set_ylabel("Depth (m)")
ax[0].set_title("Water after 10 days (Δz = 5 cm)"); ax[0].legend(fontsize=8)
ax[1].plot(rho, z, color="C1", label="model"); ax[1].axhline(u_c * days_c, color="k", ls="--")
ax[1].axvline(rho_c1, color="0.5", ls=":", label=f"exact {rho_c1:.1f} kg m$^{{-3}}$")
ax[1].set_ylim(6, 0); ax[1].set_xlabel("Density (kg m$^{-3}$)"); ax[1].set_title("Refrozen density"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Result.** Behind the front the model has exactly the analytical density and is at 0 °C: all the energy needed to warm
the firn came from latent heat of refreezing. The front position agrees within 2.3% with 0.2 m layers, within 1% for 0.1 m or thinner,
and within 0.06% on the finest grid. The error falls at an observed order of about 1.4, but with one irregular step: each layer must
refreeze completely before it passes water on, so the front advances one whole layer at a time and its position is
only defined to within about one layer. This test couples the hyperbolic transport with the latent-heat (energy)
balance, so it checks the meltwater physics as a whole rather than the transport alone.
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
""")

md(r"""
## 8. Heat equation: seasonal surface forcing

**Problem.** The model's own forcing: surface temperature $T_s(t) = T_{mean} + A\cos(\omega t)$ with
ω = 2π / 1 year, over a deep uniform column with an insulated base.

**Analytical solution.** Once the start-up has died away, the temperature is a wave that weakens and arrives later
with depth:

$$T(z,t) = T_{mean} + A\,e^{-z/d}\cos\!\left(\omega t - \frac{z}{d}\right), \qquad d = \sqrt{\frac{2\kappa}{\omega}}$$

The amplitude falls by a factor e every damping depth d, and the wave is delayed by $z/(d\,\omega)$: half a year at
z = πd. With κ = 10⁻⁶ m² s⁻¹ (dense firn and ice), d ≈ 3.2 m, so the seasonal signal is about 1% of its surface value
by 15 m. This is why winter cold reaches only the top several metres in the firn model.

**Set-up.** T_mean = −20 °C, A = 15 °C, 30 m column, starting on the analytical solution so no warm-up period is needed;
one year is simulated. Error = RMS over the top 15 m and over every step of the year.
""")

code(r"""
YEAR = 365.0 * SEC_PER_DAY
kap_s, Tm_s, A_s = 1.0e-6, 253.15, 15.0
omega = 2 * np.pi / YEAR
d_s = np.sqrt(2 * kap_s / omega)
seasonal_exact = lambda z, t: Tm_s + A_s * np.exp(-z / d_s) * np.cos(omega * t - z / d_s)

def seasonal_run(dz, dt_days, theta=0.5, depth=30.0, keep=False):
    n = int(round(depth / dz)); dzv = np.full(n, dz); z = np.cumsum(dzv) - 0.5 * dzv
    k = np.full(n, 2.0); rho_c = k / kap_s
    T = seasonal_exact(z, 0.0); dt = dt_days * SEC_PER_DAY; top = z < 15
    errs, snaps, t = [], [], 0.0
    for _ in range(int(round(YEAR / dt))):
        Ts0, Ts1 = Tm_s + A_s * np.cos(omega * t), Tm_s + A_s * np.cos(omega * (t + dt))
        T = heat_step(T, dzv, k, rho_c, dt, Ts0, Ts1, bottom="neumann", theta=theta); t += dt
        errs.append(rms(T[top], seasonal_exact(z[top], t)))
        if keep: snaps.append((t, T.copy()))
    return np.sqrt(np.mean(np.square(errs))), z, snaps

print(f"damping depth d = {d_s:.2f} m")
_, z_s, snaps = seasonal_run(0.1, 1.0, keep=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for frac, col in zip((0.0, 0.25, 0.5, 0.75), ("C0", "C1", "C3", "C2")):
    t_k, T_k = min(snaps, key=lambda s: abs(s[0] / YEAR - frac - 1/365))
    ax[0].plot(seasonal_exact(z_s, t_k) - 273.15, z_s, "-", color=col, lw=2, alpha=0.5)
    ax[0].plot(T_k[::4] - 273.15, z_s[::4], "o", color=col, ms=3, label=f"{frac * 12:.0f} months after the coldest day")
ax[0].plot(Tm_s - 273.15 + A_s * np.exp(-z_s / d_s), z_s, "k:", lw=1, label="envelope  T_mean ± A e^(−z/d)")
ax[0].plot(Tm_s - 273.15 - A_s * np.exp(-z_s / d_s), z_s, "k:", lw=1)
ax[0].set_ylim(15, 0); ax[0].set_xlabel("Temperature (°C)"); ax[0].set_ylabel("Depth (m)")
ax[0].set_title("Profiles: lines = analytical, dots = model (Δz = 0.1 m, Δt = 1 day)"); ax[0].legend(fontsize=8)

dzs_s = [0.4, 0.2, 0.1, 0.05, 0.025]
e_sz = [seasonal_run(h, 0.125)[0] for h in dzs_s]
dts_be = [8, 4, 2, 1, 0.5, 0.25]
e_sbe = [seasonal_run(0.05, h, theta=1.0)[0] for h in dts_be]
dts_cn = [16, 8, 4, 2, 1]
e_scn = [seasonal_run(0.00625, h, theta=0.5)[0] for h in dts_cn]
order_table(dzs_s, e_sz, "dz (m)"); print()
order_table(dts_be, e_sbe, "dt BE (days)"); print()
order_table(dts_cn, e_scn, "dt CN (days)")
ax[1].loglog(dzs_s, e_sz, "o-", label="space, Δz (m): Crank–Nicolson, Δt = 3 h")
ax[1].loglog(dts_be, e_sbe, "s-", label="time, Δt (days): backward Euler, Δz = 5 cm")
ax[1].loglog(dts_cn, e_scn, "^-", label="time, Δt (days): Crank–Nicolson, Δz = 6 mm")
ax[1].set_xlabel("Δz (m)  or  Δt (days)"); ax[1].set_ylabel("RMS error over one year (K)")
ax[1].set_title("Refinement"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Result.** The model reproduces the weakening, delayed seasonal wave: the dots sit on the analytical profiles, inside
the $e^{-z/d}$ envelope, and the cold arrives later with depth: the coldest temperatures reach about 5 m roughly three months after the
coldest surface day, and about 10 m (πd) half a year after it, in midsummer. Refinement gives
order 2.0 in space down to Δz = 2.5 cm, 1.0 for backward Euler in time down to 6 hours, and 2.0 for Crank–Nicolson down
to Δt = 2 days, falling to 1.95 at 1 day. Below that the Crank–Nicolson time error becomes comparable to the spatial
error even of 6 mm layers (about 10⁻⁵ K), so further Δt refinement would need still thinner layers.
""")

md(r"""
## 9. Full coupled model: self-convergence

The coupled model (heat, melt, percolation, refreezing, ponding, densification, moving layers) has no analytical
solution. The standard check is **self-convergence**: run the same case with successively smaller time steps or
thinner layers and check that the answers settle down. The differences between successive levels play the role of
the error; their ratio gives an observed order.

**Case.** The web app's *Warming percolation zone* preset (30 years, Crank–Nicolson, finite-speed percolation).
Quantities compared: total refreezing, total runoff (lateral + through the base), final firn air content, and the
mean temperature at 10 m over the last year.
""")

code(r"""
import time as _time
preset = dict(T_mean_C=-15, T_amp_C=15, warming_C_per_yr=0.05, accumulation=400, rho_snow=350, ddf=5,
              percolation="advection", percolation_speed=1.0, runoff_tau_days=10, s_wi=0.05, years=30, depth=30)
QUANT = [("refrozen", "Total refreezing (m w.e.)"), ("runoff", "Total runoff (m w.e.)"),
         ("fac", "Final firn air content (m)"), ("T10", "Mean T at 10 m, last year (°C)")]

def preset_run(dz, dt_days):
    r = FirnColumn(FirnParams(dz=dz, dt_days=dt_days, out_dz=0.05, **preset)).run()
    last = r["t_days"] > r["t_days"][-1] - 365
    i10 = np.argmin(abs(r["z_m"] - 10))
    return dict(refrozen=r["cum_refrozen_mwe"][-1], runoff=r["cum_runoff_mwe"][-1] + r["cum_drainage_mwe"][-1],
                fac=r["firn_air_m"][-1], T10=np.nanmean(r["T_C"][last, i10]))

def self_convergence(label, hs, results):
    print(label)
    print(f"{'step':>8} " + " ".join(f"{q:>10}" for q, _ in QUANT))
    for h, res in zip(hs, results):
        print(f"{h:8.4f} " + " ".join(f"{res[q]:10.4f}" for q, _ in QUANT))
    for q, _ in QUANT:
        diffs = [abs(results[i][q] - results[i + 1][q]) for i in range(len(hs) - 1)]
        orders = ["" if i == 0 else f"{np.log2(diffs[i - 1] / diffs[i]):.2f}" for i in range(len(diffs))]
        print(f"   {q:9} successive differences " + ", ".join(f"{d:.1e}" for d in diffs) + "   orders " + ", ".join(o for o in orders if o))
    print()

_t0 = _time.time()
dts_f = [3.0, 1.5, 0.75, 0.375, 0.1875]
res_t = [preset_run(0.1, h) for h in dts_f]
self_convergence("Time step Δt (days), layers 0.1 m", dts_f, res_t)
dzs_f = [0.2, 0.1, 0.05, 0.025]
res_z = [preset_run(h, 1.5) for h in dzs_f]
self_convergence("Layer thickness Δz (m), Δt = 1.5 days", dzs_f, res_z)
print(f"(runtime {_time.time() - _t0:.0f} s)")

fig, ax = plt.subplots(2, 4, figsize=(15, 6))
for j, (q, lab) in enumerate(QUANT):
    for a, hs, res, style, col, mark, xl in ((ax[0, j], dts_f, res_t, "o-", "C0", 1.5, "Δt (days)"),
                                             (ax[1, j], dzs_f, res_z, "s-", "C1", 0.1, "Δz (m)")):
        a.semilogx(hs, [r[q] for r in res], style, color=col); a.axvline(mark, color="0.7", ls=":")
        a.minorticks_off(); a.set_xticks(hs); a.set_xticklabels([f"{h:g}" for h in hs], fontsize=8)
        a.invert_xaxis(); a.set_xlabel(xl)
    ax[0, j].set_title(lab, fontsize=9)
fig.suptitle("Warming percolation zone preset under refinement (dotted line = the preset's setting)", fontsize=11)
plt.tight_layout(); plt.show()
""")

md(r"""
**Result.** Every quantity changes by only small amounts under refinement, and the preset's settings (Δz = 0.1 m,
Δt = 1.5 days) are within about 1% of the finest runs for total refreezing, 0.6% for firn air content and 0.09 K for
the 10 m temperature. Runoff is a small quantity (about 0.35 m w.e.), so its differences of 0.02–0.03 m w.e. are
5–10% of it. The convergence is not clean, though:

* **Time step:** differences shrink, but slowly. Firn air content approaches first order and the 10 m temperature changes by less than 0.02 K
  between the finest levels; total refreezing and runoff converge at an order of only about 0.5. First order is the best possible here, because the
  processes are applied one after another (operator splitting). Switch-like rules in the model, such as "refreeze up
  to the cold content" and the permeability cut-off, likely lower it further, though this was not isolated.
* **Layer thickness:** firn air content settles (it changes by less than 0.01 m between the finest levels), but refreezing and runoff keep drifting by about
  0.015 m w.e. per halving (0.5% of refreezing), with thinner layers giving slightly more runoff, and the 10 m temperature changes by about
  0.04 K per halving without settling. The most likely reason: ice layers form layer by layer, so how quickly a layer
  seals off depends on its thickness, and the resolution partly sets how thick the ice layers are.

So the heat solver itself converges at its theoretical rates (sections 1, 2 and 8), while the coupled melt–refreeze
model converges more slowly and has a mild dependence on layer thickness. That dependence is small compared with the
uncertainty in the physical parameters (degree-day factor, percolation speed, permeability).

## Summary and limitations

* The **heat solver** (the core PDE) converges at the theoretical rates: 2nd order in space (on uniform and uneven
  layers) and, with the default Crank–Nicolson scheme, 2nd order in time (1st with the backward-Euler option), down to
  Δz ≈ 1.6 cm and Δt ≈ 33 minutes; it handles the flux boundary condition exactly and reproduces the damped, delayed
  seasonal temperature wave.
* **Refreezing** conserves energy exactly, however the water arrives; **mass** is conserved to rounding error with all
  processes active.
* The **meltwater advection** scheme moves water at exactly the right speed, spreads it exactly as upwind theory
  predicts, and reproduces the analytical speed of a front that refreezes into cold firn.
* The **full model** reproduces the analytical Herron & Langway steady state when run as a dry site.
* The **overburden law** and the **advection** option converge at first order, as their schemes predict.
* The **full coupled model** settles down under refinement (refreezing within about 1% at the preset's settings) but converges
  slowly, at an order of about 0.5 for the water budget, and depends mildly on layer thickness.

What these tests do **not** establish:
* The physical parameterisations themselves (degree-day melt, the bucket scheme, the linear permeability ramp,
  Herron & Langway for wet firn, the Vionnet viscosity at firn densities) are simplifications; there is no analytical
  solution for the coupled melt–refreeze–ponding problem, so only conservation is checked there.
* Operator splitting between heat conduction, water routing and densification introduces a time error of at most first
  order; section 9 shows its combined effect but does not separate the contributions.
* The heat solver treats each layer as homogeneous; conductivity from Calonne et al. (2011) and the neglect of the
  heat capacity of pore water are modelling choices, not numerical errors.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/verification.ipynb")
print("wrote notebooks/verification.ipynb")
