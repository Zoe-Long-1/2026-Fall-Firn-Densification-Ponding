"""
1-D heat conduction in the firn column (parabolic PDE).

    rho c dT/dt = d/dz ( k dT/dz )

Discretisation
--------------
* Space: cell-centred finite volumes on a (possibly non-uniform) stack of
  layers.  T[i] is the temperature at the centre of layer i, z is positive
  downward, layer 0 is at the surface.
* Time: theta scheme.  theta = 0.5 is Crank-Nicolson (default: implicit,
  unconditionally stable, 2nd order in time); theta = 0 is the explicit FTCS
  scheme (stable only for kappa dt / dz^2 <= 1/2); theta = 1 is backward Euler
  (1st order, never overshoots).
* The resulting tridiagonal system is solved with the Thomas algorithm.

Boundary conditions
-------------------
* Top:    Dirichlet (prescribed surface temperature), applied at the top face.
* Bottom: zero-flux Neumann (default), a prescribed flux, or Dirichlet.

Only numpy is used so the module runs unchanged in Pyodide.
"""
import numpy as np


def thomas(a, b, c, d):
    """Solve a tridiagonal system  a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i].

    a[0] and c[-1] are ignored.  Inputs are not modified.
    """
    n = len(d)
    cp = np.empty(n)
    dp = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):                      # forward elimination
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):             # back substitution
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def interface_conductance(dz, k):
    """Thermal conductance [W m^-2 K^-1] between the centres of adjacent layers.

    Two half-layers in series (harmonic mean), which keeps the heat flux
    continuous across layers with different conductivity.
    Returns an array of length n-1; G[i] couples layer i and i+1.
    """
    return 1.0 / (0.5 * dz[:-1] / k[:-1] + 0.5 * dz[1:] / k[1:])


def heat_step(T, dz, k, rho_c, dt, T_top_old, T_top_new,
              bottom="neumann", T_bot_old=None, T_bot_new=None,
              q_bot=0.0, theta=0.5):
    """Advance layer temperatures by one time step.

    Parameters
    ----------
    T        : (n,) layer temperatures at time level n [K]
    dz       : (n,) layer thicknesses [m]
    k        : (n,) thermal conductivity [W m^-1 K^-1]
    rho_c    : (n,) volumetric heat capacity rho*c [J m^-3 K^-1]
    dt       : time step [s]
    T_top_old, T_top_new : surface temperature at time levels n and n+1 [K]
    bottom   : "neumann" (flux q_bot into the column from below [W m^-2],
               0 = insulated) or "dirichlet" (T_bot_old / T_bot_new)
    theta    : time weighting (0.5 = Crank-Nicolson, 0 = FTCS, 1 = backward Euler)

    Returns
    -------
    (n,) temperatures at time level n+1 [K]
    """
    T = np.asarray(T, dtype=float)
    n = len(T)
    C = rho_c * dz                       # heat capacity per unit area [J m^-2 K^-1]
    G = interface_conductance(dz, k)     # interior faces
    G_top = 2.0 * k[0] / dz[0]           # half layer between surface and centre 0
    G_bot = 2.0 * k[-1] / dz[-1] if bottom == "dirichlet" else 0.0

    # Spatial operator L T = lower*T[i-1] + diag*T[i] + upper*T[i+1]  [W m^-2]
    lower = np.zeros(n)
    upper = np.zeros(n)
    lower[1:] = G
    upper[:-1] = G
    diag = -(lower + upper)
    diag[0] -= G_top
    diag[-1] -= G_bot

    # Boundary source terms at the old and new time levels
    s_old = np.zeros(n)
    s_new = np.zeros(n)
    s_old[0] = G_top * T_top_old
    s_new[0] = G_top * T_top_new
    if bottom == "dirichlet":
        s_old[-1] += G_bot * T_bot_old
        s_new[-1] += G_bot * T_bot_new
    elif bottom == "neumann":
        s_old[-1] += q_bot
        s_new[-1] += q_bot
    else:
        raise ValueError("bottom must be 'neumann' or 'dirichlet'")

    # C (T_new - T_old)/dt = theta (L T_new + s_new) + (1-theta)(L T_old + s_old)
    LT_old = diag * T
    LT_old[1:] += lower[1:] * T[:-1]
    LT_old[:-1] += upper[:-1] * T[1:]
    rhs = C * T / dt + (1.0 - theta) * (LT_old + s_old) + theta * s_new

    if theta == 0.0:
        return rhs * dt / C

    a = -theta * lower
    b = C / dt - theta * diag
    c = -theta * upper
    return thomas(a, b, c, rhs)


def conductivity_calonne(rho):
    """Snow/firn thermal conductivity, Calonne et al. (2011) [W m^-1 K^-1]."""
    return 0.024 - 1.23e-4 * rho + 2.5e-6 * rho ** 2


def heat_capacity_ice(T):
    """Specific heat capacity of ice, Cuffey & Paterson (2010) [J kg^-1 K^-1]."""
    return 152.5 + 7.122 * T


# c(T) = C_A + C_B * T is linear, so the heat needed to warm ice to the melting
# point has a closed form and can be inverted exactly.
C_A, C_B = 152.5, 7.122
T_M = 273.15


def cold_enthalpy(T):
    """Heat needed to warm 1 kg of ice from T to 0 degC [J kg^-1]: the integral of c(T') from T to T_melt."""
    return C_A * (T_M - T) + 0.5 * C_B * (T_M ** 2 - T ** 2)


def temperature_from_cold_enthalpy(H):
    """Inverse of cold_enthalpy: the ice temperature [K] whose cold enthalpy is H >= 0."""
    disc = (C_A + C_B * T_M) ** 2 - 2.0 * C_B * H
    return (-C_A + np.sqrt(disc)) / C_B
