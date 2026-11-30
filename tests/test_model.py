import numpy as np
from firnmodel import FirnColumn, FirnParams
from firnmodel.densification import hl_steady_profile


def test_mass_is_conserved_with_melt_and_ponding():
    p = FirnParams(years=3, T_mean_C=-6, T_amp_C=12, ice_lens_depth=2.0,
                   runoff_tau_days=20)
    col = FirnColumn(p)
    res = col.run()
    assert abs(res["mass_balance_error_kg_m2"]) < 1e-6 * col.mass0
    assert res["cum_melt_mwe"][-1] > 0


def test_cold_dry_site_has_no_water():
    res = FirnColumn(FirnParams(years=2, T_mean_C=-30, T_amp_C=15)).run()
    assert res["cum_melt_mwe"][-1] == 0
    assert res["liquid_water_mwe"].max() == 0
    assert res["pond_m"].max() == 0


def test_water_perches_on_ice_lens():
    p = FirnParams(years=1, T_mean_C=-12, T_amp_C=14, ice_lens_depth=1.5,
                   ice_lens_thickness=0.5, free_drainage=True)
    res = FirnColumn(p).run()
    z = res["z_m"]
    below = z > 4.0          # the lens is buried a little by new snow
    assert np.nanmax(res["saturation"][:, ~below]) > 0.9   # ponded above lens
    assert np.nanmax(res["saturation"][:, below]) == 0     # nothing gets through


def test_temperature_never_exceeds_melting():
    res = FirnColumn(FirnParams(years=2, T_mean_C=-3, T_amp_C=12)).run()
    assert np.nanmax(res["T_C"]) <= 1e-9


def test_initial_density_profile_is_monotonic():
    z = np.linspace(0, 100, 500)
    rho = hl_steady_profile(z, 250.0, 0.3, 350.0)
    assert np.all(np.diff(rho) > 0) and rho[0] == 350.0 and rho[-1] < 917.0


def test_thin_ice_lens_is_not_lost():
    # a lens thinner than the layer thickness still makes one ice layer
    col = FirnColumn(FirnParams(dz=0.2, ice_lens_depth=3.0, ice_lens_thickness=0.1))
    assert (col.rho == 917.0).sum() == 1
    zc = col.z_centres()[col.rho == 917.0][0]
    assert zc - 0.1 - 1e-9 <= 3.0 <= zc + 0.1 + 1e-9   # that layer contains 3.0 m
