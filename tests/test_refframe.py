"""Tests for picklefgs.refframe: apparent-place chain.

Acceptance: apparent positions of a test field vs astropy/erfa
apparent-place computations to << 0.1 mas.  The reference implementations
here are pyerfa's pmsafe (space motion), ab (aberration), ldsun (deflection),
apcs+atciq (full ICRS->GCRS apparent chain for a space observer), and
tpxes/tpsts (tangent plane) -- assembled independently of the package code.
"""

from pathlib import Path

import erfa
import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

from picklefgs import refframe as rf

MINI = Path(__file__).parent / "data" / "gaia_m35_mini.npz"
FULL = Path(__file__).parent.parent / "products" / "gaia_dr4_m35.fits"

# Observation epochs spanning both FITS-layout eras (TDB Julian years).
EPOCHS = (1993.35, 2000.98)
# Late-December OFAD-like epoch and a quadrature epoch (max parallax factor).
T_DEC = Time("2000-12-25T12:00:00", scale="utc")
T_SEP = Time("2000-09-25T12:00:00", scale="utc")
# HST-like geocentric offset (km, km/s), spec/01 magnitudes.
HST_POS = np.array([5163.0, -4266.0, 1655.0])
HST_VEL = np.array([3.1, 5.2, -4.4])


def ang_mas(a, b):
    """Angle between unit vectors in mas, precision-safe for small angles."""
    return np.linalg.norm(np.cross(a, b), axis=-1) / rf.MAS_TO_RAD


def mini_catalog():
    with np.load(MINI) as f:
        return {k: f[k] for k in f.files}


def full_catalog():
    with fits.open(FULL) as hdul:
        data = hdul[1].data
        return {c.name: np.asarray(data[c.name]) for c in hdul[1].columns}


def jd_of_jyear(jy):
    return 2451545.0 + (jy - 2000.0) * 365.25


def erfa_propagate(cat, jy_from, jy_to):
    """Reference space motion via erfa.pmsafe (radians out)."""
    plx, pmra, pmdec, rv = rf._sanitize(
        cat["parallax"], cat["pmra"], cat["pmdec"], cat.get("radial_velocity")
    )
    return erfa.pmsafe(
        np.radians(cat["ra"]),
        np.radians(cat["dec"]),
        np.radians(pmra / 3.6e6) / np.cos(np.radians(cat["dec"])),
        np.radians(pmdec / 3.6e6),
        plx / 1000.0,
        rv,
        2400000.5,
        jd_of_jyear(jy_from) - 2400000.5,
        2400000.5,
        jd_of_jyear(jy_to) - 2400000.5,
    )


# ---------------------------------------------------------------------------
# Epoch propagation (spec/04 §4)
# ---------------------------------------------------------------------------

def test_propagation_roundtrip():
    cat = mini_catalog()
    for epoch in EPOCHS:
        f = rf.propagate_astrometry(
            cat["ra"], cat["dec"], cat["parallax"], cat["pmra"], cat["pmdec"],
            cat["radial_velocity"], rf.GAIA_EPOCH, epoch,
        )
        b = rf.propagate_astrometry(
            f["ra_deg"], f["dec_deg"], f["parallax_mas"], f["pmra_mas_yr"],
            f["pmdec_mas_yr"], f["rv_km_s"], epoch, rf.GAIA_EPOCH,
        )
        err = ang_mas(
            rf.unit_vectors(b["ra_deg"], b["dec_deg"]),
            rf.unit_vectors(cat["ra"], cat["dec"]),
        )
        assert err.max() < 1e-6  # mas


@pytest.mark.parametrize("epoch", EPOCHS)
def test_propagation_vs_erfa_pmsafe(epoch):
    cat = mini_catalog()
    r2, d2, *_ = erfa_propagate(cat, rf.GAIA_EPOCH, epoch)
    p = rf.propagate_astrometry(
        cat["ra"], cat["dec"], cat["parallax"], cat["pmra"], cat["pmdec"],
        cat["radial_velocity"], rf.GAIA_EPOCH, epoch,
    )
    err = ang_mas(
        rf.unit_vectors(p["ra_deg"], p["dec_deg"]),
        rf.unit_vectors(np.degrees(r2) % 360.0, np.degrees(d2)),
    )
    # M35-field stars: light-time convention differences are negligible.
    assert err.max() < 1e-3  # 1 uas


def test_propagation_extreme_star_convention():
    # a nearby star with extreme proper motion and radial velocity: ours (Gaia/B&L standard model, no
    # light-time terms) vs erfa.starpm (light-time iteration) differ by
    # ~0.06 mas -- a documented convention gap, not an error.
    cat = {
        "ra": np.array([269.45]), "dec": np.array([4.66]),
        "parallax": np.array([547.45]), "pmra": np.array([-801.55]),
        "pmdec": np.array([10362.39]), "radial_velocity": np.array([-110.5]),
    }
    r2, d2, *_ = erfa_propagate(cat, 2016.0, 1993.35)
    p = rf.propagate_astrometry(
        cat["ra"], cat["dec"], cat["parallax"], cat["pmra"], cat["pmdec"],
        cat["radial_velocity"], 2016.0, 1993.35,
    )
    err = ang_mas(
        rf.unit_vectors(p["ra_deg"], p["dec_deg"]),
        rf.unit_vectors(np.degrees(r2) % 360.0, np.degrees(d2)),
    )
    assert err.max() < 0.1  # mas


def test_propagation_nan_handling():
    # Synthesized 2-parameter solution: NaN plx/pm/rv must yield finite
    # output equal to a zero-motion star at the parallax floor.
    p = rf.propagate_astrometry(92.0, 24.0, np.nan, np.nan, np.nan, np.nan,
                                2016.0, 1993.35)
    assert np.isfinite(p["ra_deg"]) and np.isfinite(p["dec_deg"])
    assert abs(p["ra_deg"] - 92.0) < 1e-12 and abs(p["dec_deg"] - 24.0) < 1e-12


# ---------------------------------------------------------------------------
# Aberration and deflection (spec/04 §2, §6 step 4)
# ---------------------------------------------------------------------------

def test_aberration_vs_erfa_ab():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(500, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v = rng.normal(scale=15.0, size=(500, 3)) + [0.0, 25.0, 0.0]  # ~30 km/s
    bm1 = np.sqrt(1.0 - np.sum((v / rf.C_KM_S) ** 2, axis=-1))
    ref = erfa.ab(u, v / rf.C_KM_S, np.full(500, 1.0), bm1)
    ours = rf.aberrate(u, v, sun_distance_au=np.ones(500))
    assert ang_mas(ours, ref).max() < 1e-6  # mas
    # Without the solar-potential term the gap is the ~1 uas erfa w2 term.
    assert ang_mas(rf.aberrate(u, v), ref).max() < 2e-3


def test_aberration_roundtrip_and_magnitude():
    rng = np.random.default_rng(2)
    u = rng.normal(size=(100, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v = rng.normal(scale=12.0, size=(100, 3)) + [0.0, 29.8, 0.0]
    back = rf.deaberrate(rf.aberrate(u, v), v)
    assert np.abs(back - u).max() < 1e-14
    # Annual aberration magnitude ~ (v/c) rad: 29.8 km/s -> ~20.5 arcsec.
    shift = ang_mas(rf.aberrate(u, np.array([0.0, 29.8, 0.0])), u) / 1000.0
    assert shift.max() == pytest.approx(20.5, abs=0.1)  # arcsec


# ---------------------------------------------------------------------------
# Parallactic displacement (spec/04 §5)
# ---------------------------------------------------------------------------

def test_parallactic_displacement_first_order():
    # Exact vector construction vs the spec/04 §5 first-order formula
    # dxi = -plx (b.p), deta = -plx (b.q); and magnitude = plx * |b_perp|.
    obs = rf.observer_state(T_SEP)
    ra, dec = 92.2, 24.3
    u = rf.unit_vectors(ra, dec)
    p, q = rf.tangent_basis(ra, dec)
    for plx in (1.15, 5.0):
        ut = rf.topocentric_direction(u, plx, obs.pos_au)
        shift_xi = np.sum((ut - u) * p) / rf.MAS_TO_RAD
        shift_eta = np.sum((ut - u) * q) / rf.MAS_TO_RAD
        assert shift_xi == pytest.approx(-plx * np.sum(obs.pos_au * p), abs=1e-4)
        assert shift_eta == pytest.approx(-plx * np.sum(obs.pos_au * q), abs=1e-4)
        b_perp = np.linalg.norm(np.cross(obs.pos_au, u))
        assert ang_mas(ut, u) == pytest.approx(plx * b_perp, rel=1e-6)


def test_parallactic_displacement_differential():
    # A 5 mas foreground star vs the 1.15 mas cluster: differential apparent
    # shift ~ (5 - 1.15) mas * |b_perp| -- unabsorbable by plate terms
    # (AUDIT ~1750-1765 estimate, spec/04 §5).
    obs = rf.observer_state(T_SEP)
    u = rf.unit_vectors(92.2, 24.3)
    d_fore = rf.topocentric_direction(u, 5.0, obs.pos_au)
    d_clus = rf.topocentric_direction(u, 1.15, obs.pos_au)
    b_perp = np.linalg.norm(np.cross(obs.pos_au, u))
    assert ang_mas(d_fore, d_clus) == pytest.approx((5.0 - 1.15) * b_perp, rel=1e-6)
    assert ang_mas(d_fore, d_clus) > 3.0  # mas: material at quadrature


# ---------------------------------------------------------------------------
# Full apparent chain vs erfa apcs+atciq (the acceptance comparison)
# ---------------------------------------------------------------------------

def _apparent_chain_max_error(cat, time, hst=False):
    """Max |ours - erfa| over the catalog, in mas."""
    t = Time(time)
    plx, pmra, pmdec, rv = rf._sanitize(
        cat["parallax"], cat["pmra"], cat["pmdec"], cat.get("radial_velocity")
    )
    # erfa.pmsafe silently *overrides the distance* for near-zero parallaxes
    # (Note 6), which perturbs its parallactic displacement by up to ~uas.
    # Clip to 0.1 mas on BOTH sides so the comparison tests the chain, not
    # the two libraries' different tiny-parallax guards.
    plx = np.maximum(plx, 0.1)
    cat = dict(cat, parallax=plx, pmra=pmra, pmdec=pmdec, radial_velocity=rv)
    # erfa reference: catalog -> J2000 via pmsafe, then apcs+atciq to the
    # observation date (atciq applies pm from J2000, parallax, deflection,
    # aberration for the space observer).
    r0, d0, pr0, pd0, px0, rv0 = erfa_propagate(cat, rf.GAIA_EPOCH, 2000.0)
    pvh, pvb = erfa.epv00(t.tdb.jd1, t.tdb.jd2)
    pv = np.zeros((), dtype=erfa.dt_pv)
    if hst:
        pv["p"], pv["v"] = HST_POS * 1e3, HST_VEL * 1e3  # m, m/s
    astrom = erfa.apcs(t.tdb.jd1, t.tdb.jd2, pv, pvb, pvh["p"])
    ri, di = erfa.atciq(r0, d0, pr0, pd0, px0, rv0, astrom)
    ref = rf.unit_vectors(np.degrees(ri) % 360.0, np.degrees(di))
    # ours: the user-facing wrapper (propagation incl. Roemer term + chain).
    ra_a, dec_a = rf.apparent_place(
        cat["ra"], cat["dec"], plx, pmra, pmdec, t, rv,
        hst_pos_km=HST_POS if hst else None,
        hst_vel_km_s=HST_VEL if hst else None,
    )
    return ang_mas(rf.unit_vectors(ra_a, dec_a), ref).max()


@pytest.mark.parametrize("hst", [False, True], ids=["earth", "hst-offset"])
@pytest.mark.parametrize("time", ["1993-05-08T06:00:00", "2000-12-25T12:00:00"])
def test_apparent_chain_vs_erfa(time, hst):
    err = _apparent_chain_max_error(mini_catalog(), time, hst)
    # acceptance: << 0.1 mas.  Measured ~1e-6 mas; assert with margin.
    assert err < 1e-3, f"max apparent-place error {err} mas"


@pytest.mark.skipif(not FULL.exists(), reason="full Gaia catalog symlink absent")
@pytest.mark.parametrize("time", ["1993-05-08T06:00:00", "2000-12-25T12:00:00"])
def test_apparent_chain_vs_erfa_full_catalog(time):
    err = _apparent_chain_max_error(full_catalog(), time, hst=True)
    print(f"\nfull-catalog (3522 stars) apparent-place max error: {err:.3e} mas")
    assert err < 1e-3, f"max apparent-place error {err} mas"


def test_apparent_place_wrapper():
    cat = mini_catalog()
    ra, dec = rf.apparent_place(
        cat["ra"], cat["dec"], cat["parallax"], cat["pmra"], cat["pmdec"],
        T_DEC, cat["radial_velocity"], hst_pos_km=HST_POS, hst_vel_km_s=HST_VEL,
    )
    assert np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))
    obs = rf.observer_state(T_DEC, HST_POS, HST_VEL)
    roemer = np.sum(rf.unit_vectors(cat["ra"], cat["dec"]) * obs.pos_au, axis=-1)
    prop = rf.propagate_astrometry(
        cat["ra"], cat["dec"], cat["parallax"], cat["pmra"], cat["pmdec"],
        cat["radial_velocity"], rf.GAIA_EPOCH,
        rf.jyear_tdb(T_DEC) + roemer * rf.AU_LIGHT_YR,
    )
    manual = rf.apparent_unit_vectors(
        prop["ra_deg"], prop["dec_deg"], prop["parallax_mas"], obs
    )
    # 1e-6 mas ~ 50x the double-precision noise of the deg->vector round trip
    assert ang_mas(rf.unit_vectors(ra, dec), manual).max() < 1e-6


# ---------------------------------------------------------------------------
# Gnomonic projection (spec/04 §6 step 5)
# ---------------------------------------------------------------------------

def test_gnomonic_vs_erfa_tpxes_and_roundtrip():
    rng = np.random.default_rng(3)
    ra0, dec0 = 92.2, 24.3
    ra = ra0 + rng.uniform(-0.3, 0.3, 200) / np.cos(np.radians(dec0))
    dec = dec0 + rng.uniform(-0.3, 0.3, 200)
    xi, eta = rf.sky_to_tangent(ra, dec, ra0, dec0)
    xi_e, eta_e = erfa.tpxes(
        np.radians(ra), np.radians(dec), np.radians(ra0), np.radians(dec0)
    )
    assert np.abs(xi - xi_e * rf.RAD_TO_ARCSEC).max() < 1e-8  # arcsec
    assert np.abs(eta - eta_e * rf.RAD_TO_ARCSEC).max() < 1e-8
    ra_b, dec_b = rf.tangent_to_sky(xi, eta, ra0, dec0)
    assert ang_mas(rf.unit_vectors(ra_b, dec_b), rf.unit_vectors(ra, dec)).max() < 1e-6


# ---------------------------------------------------------------------------
# Covariance propagation (spec/06 R2)
# ---------------------------------------------------------------------------

def _mc_check(ra, dec, epoch_to, n=400_000, seed=4):
    """Monte-Carlo referee for propagate_covariance at one star."""
    plx, pmra, pmdec, rv = 1.15, 2.3, -2.9, -8.0
    sig = np.array([0.02, 0.02, 0.03, 0.04, 0.04])  # mas, mas/yr
    R = np.eye(5)
    for (i, j), c in {(0, 1): 0.3, (0, 3): -0.4, (1, 4): 0.5, (2, 3): 0.2}.items():
        R[i, j] = R[j, i] = c
    cov = np.outer(sig, sig) * R
    got = rf.propagate_covariance(ra, dec, plx, pmra, pmdec, cov,
                                  rv, rf.GAIA_EPOCH, epoch_to)
    rng = np.random.default_rng(seed)
    d = rng.multivariate_normal(np.zeros(5), cov, size=n)  # (n, 5)
    cosd = np.cos(np.radians(dec))
    prop = rf.propagate_astrometry(
        ra + d[:, 0] / 3.6e6 / cosd, dec + d[:, 1] / 3.6e6, plx + d[:, 2],
        pmra + d[:, 3], pmdec + d[:, 4], rv, rf.GAIA_EPOCH, epoch_to,
    )
    dra = (prop["ra_deg"] - np.mean(prop["ra_deg"])) * 3.6e6 * np.cos(
        np.radians(np.mean(prop["dec_deg"]))
    )
    samples = np.stack(
        [
            dra,
            (prop["dec_deg"] - np.mean(prop["dec_deg"])) * 3.6e6,
            prop["parallax_mas"] - np.mean(prop["parallax_mas"]),
            prop["pmra_mas_yr"] - np.mean(prop["pmra_mas_yr"]),
            prop["pmdec_mas_yr"] - np.mean(prop["pmdec_mas_yr"]),
        ],
        axis=-1,
    )
    mc = samples.T @ samples / (n - 1)
    return got, mc


@pytest.mark.parametrize("dec", [24.0, 70.0])
def test_covariance_propagation_vs_monte_carlo(dec):
    got, mc = _mc_check(92.0, dec, 1993.35)
    sd_got, sd_mc = np.sqrt(np.diag(got)), np.sqrt(np.diag(mc))
    assert np.allclose(sd_got, sd_mc, rtol=0.01)
    corr_got = got / np.outer(sd_got, sd_got)
    corr_mc = mc / np.outer(sd_mc, sd_mc)
    assert np.abs(corr_got - corr_mc).max() < 0.01
    # Position errors must have grown by ~sigma_pm * dt over 22.65 yr; the
    # dec=70 case would fail here if alpha/alpha* bases were mixed.
    dt = rf.GAIA_EPOCH - 1993.35
    assert sd_got[0] == pytest.approx(np.sqrt(0.02**2 + (0.04 * dt) ** 2), rel=0.02)


def test_build_covariance_mini():
    cat = mini_catalog()
    ok = np.isfinite(cat["parallax"])  # sources without a 5-parameter solution carry NaN
    cat = {k: v[ok] for k, v in cat.items()}
    cov = rf.build_covariance(cat)
    assert cov.shape == (len(cat["ra"]), 5, 5)
    assert np.allclose(cov, np.swapaxes(cov, -1, -2))
    eig = np.linalg.eigvalsh(cov)
    assert eig.min() > -1e-12  # positive semidefinite
    i = int(np.argmax(cat["parallax"]))
    assert cov[i, 2, 2] == pytest.approx(cat["parallax_error"][i] ** 2, rel=1e-6)
    assert cov[i, 0, 1] == pytest.approx(
        cat["ra_error"][i] * cat["dec_error"][i] * cat["ra_dec_corr"][i], rel=1e-5
    )


def test_tangent_plane_covariance_parallax_term():
    # With only parallax variance, the (xi, eta) sigmas must equal
    # sigma_plx * |b.p| and sigma_plx * |b.q| (spec/04 §5 sensitivity).
    obs = rf.observer_state(T_SEP)
    ra, dec, plx = 92.2, 24.3, 1.15
    sig_plx = 0.5  # mas
    cov5 = np.zeros((5, 5))
    cov5[2, 2] = sig_plx**2
    cov2 = rf.tangent_plane_covariance(cov5, ra, dec, plx, obs, 92.2, 24.3)
    p, q = rf.tangent_basis(ra, dec)
    assert np.sqrt(cov2[0, 0]) == pytest.approx(
        sig_plx * abs(np.sum(obs.pos_au * p)), rel=1e-3
    )
    assert np.sqrt(cov2[1, 1]) == pytest.approx(
        sig_plx * abs(np.sum(obs.pos_au * q)), rel=1e-3
    )


def test_tangent_plane_covariance_position_block():
    # With only position variance and the tangent point AT the star, the
    # tangent-plane covariance ~ the same 2x2 (chain + projection are locally
    # near-isometric there; away from the tangent point, meridian convergence
    # rotates the basis by ~ dRA sin(dec) and this would not hold).
    obs = rf.observer_state(T_DEC)
    cov5 = np.zeros((5, 5))
    cov5[0, 0], cov5[1, 1], cov5[0, 1] = 4.0, 1.0, 0.8
    cov5[1, 0] = 0.8
    cov2 = rf.tangent_plane_covariance(cov5, 92.2, 24.3, 1.15, obs, 92.2, 24.3)
    assert np.allclose(cov2, cov5[:2, :2], rtol=2e-3, atol=2e-3)


def test_negative_parallax_is_kept_and_still_has_an_ellipse():
    """A small parallax measured negative must neither vanish nor blow up the propagation."""
    out = rf.propagate_astrometry(100.0, 10.0, -1.6, 5.0, -3.0, 20.0, 2017.5, 2003.0)
    ref = rf.propagate_astrometry(100.0, 10.0, 0.01, 5.0, -3.0, 20.0, 2017.5, 2003.0)
    assert float(np.ravel(out["parallax_mas"])[0]) == -1.6
    assert float(np.ravel(out["ra_deg"])[0]) == pytest.approx(float(np.ravel(ref["ra_deg"])[0]), abs=1e-9)
    assert float(np.ravel(out["pmra_mas_yr"])[0]) == pytest.approx(5.0, abs=1e-3)
    u, obs = rf.unit_vectors(100.0, 10.0), np.array([0.6, -0.7, -0.3])
    d = [rf.topocentric_direction(u, p, obs) - u for p in (-1.6, 1.6, np.nan)]
    np.testing.assert_allclose(d[0], -d[1], atol=1e-15)
    assert np.abs(d[1]).max() > 1e-9 and np.abs(d[2]).max() < 1e-15
