"""Which DR4 non-single stars may anchor a plate (docs/calibration.md)."""

from pathlib import Path

import numpy as np
import pytest

from picklefgs import crossmatch as cm
from picklefgs import fitdata as fd
from picklefgs import science as sc

from test_science import _synthetic_field

ORIGINS = np.array(["all_source_astrometry", "nss_two_body_orbit", "nss_two_body_orbit",
                    "nss_acceleration_astro", "gaia_source_environment"])


def _catalog():
    n, nan = len(ORIGINS), np.nan
    motion = np.array([1.0, 1.0, nan, nan, 1.0])
    return dict(source_id=np.arange(1, n + 1), ra=np.full(n, 92.0), dec=np.full(n, 24.0),
                parallax=motion.copy(), pmra=motion.copy(), pmdec=motion.copy(),
                ref_epoch=np.full(n, 2017.5), astrometry_origin=ORIGINS)


def test_only_orbit_solutions_with_motion_get_a_wide_prior():
    wide = cm.wide_priors(_catalog())
    assert wide[1] == cm.ORBIT_PRIOR_MAS
    assert np.isnan(wide[[0, 2, 3, 4]]).all()


def test_accelerating_star_admitted_on_its_tangent_line():
    table = dict(source_id=np.array([4]), ra=np.array([92.1]), dec=np.array([24.1]),
                 parallax=np.array([1.5]), pmra=np.array([3.0]), pmdec=np.array([-2.0]),
                 acceleration_ra=np.array([0.03]), acceleration_dec=np.array([0.04]))
    gaia = _catalog()
    out = cm.admit_accelerating(gaia, table, [4], 2003.5)
    assert out["ra"][3] == 92.1 and out["pmdec"][3] == -2.0
    # |a| = 0.05 mas/yr^2 over 14 yr: 4.9 mas of curvature, half of it priced
    assert np.isclose(out["wide_prior_mas"][3], np.hypot(2.0, 0.5 * 0.5 * 14**2 * 0.05))
    assert np.isnan(gaia["parallax"][3]) and "wide_prior_mas" not in gaia  # input untouched


def test_missing_ruwe_alone_never_qualifies():
    ds = _synthetic_field(rolls=[0.0, 180.0], witness=False)[0].ds
    ds.ruwe[:] = 1.0
    ds.ruwe[0] = ds.ruwe[1] = np.nan
    ds.wide_prior_mas[1] = 4.0
    ds.ruwe[2] = 2.0
    ok = fd.reference_ok(ds, 1.4)
    assert not ok[0] and ok[1] and not ok[2] and ok[3:].all()


def test_wide_prior_widens_that_star_only():
    field = _synthetic_field(rolls=[0.0, 180.0, 90.0, 270.0], witness=False)[0]
    ds = field.ds
    jac = sc._sky_offset_jacobian(ds, ds.use, field.ra_v1, field.dec_v1, field.roll_v3)
    _, base = sc._fit_plates_with_offsets(ds, ds.use, 0, jac, 2.0)
    star = ds.source_id[ds.use][0]
    ds.wide_prior_mas[ds.source_id == star] = 50.0
    _, wide = sc._fit_plates_with_offsets(ds, ds.use, 0, jac, 2.0)
    k = np.flatnonzero(wide.source_id == star)[0]
    assert (wide.sigma_mas[k] > base.sigma_mas[k]).all()


def test_close_pairs_flag_both_components_and_nothing_else():
    # separations in arcsec along RA at dec 60, where a degree of RA is half as wide
    ra = 10.0 + np.array([0.0, 0.5, 30.0, 31.5]) / 3600.0 / np.cos(np.radians(60.0))
    gaia = dict(ra=ra, dec=np.full(4, 60.0))
    assert cm.close_pairs(gaia).tolist() == [True, True, False, False]
    assert cm.close_pairs(gaia, max_sep_arcsec=2.0).all()
    assert not cm.close_pairs(dict(ra=ra[:1], dec=np.array([60.0]))).any()


@pytest.mark.parametrize("field, source_id", [
    ("zeta_gem", 3366754219714547968),  # 0.35", FGS locked on the other component
    ("ff_aql", 4514145460039289088),  # 0.57"
    ("w_sgr", 4050308611452915456),  # 0.58"
])
def test_known_close_pairs_pass_the_ruwe_cut_but_not_the_pair_rule(field, source_id):
    products = Path(__file__).resolve().parents[1] / "products"
    gaia = cm.load_gaia_catalog(products / f"gaia_dr4_{field}.fits")
    i = int(np.flatnonzero(gaia["source_id"] == source_id)[0])
    assert gaia["ruwe"][i] <= 2.5
    assert cm.close_pairs(gaia)[i]
