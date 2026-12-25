"""Octofitter epoch-astrometry export (spec/09): synthetic truth round-trip.

The synthetic test drives the full export path -- build, covariance
factorization identity, FITS write/read round-trip, and the reference
consumer-side re-fit in BOTH nuisance modes (analytic marginalization vs
explicit offset parameters), which must agree to numerical precision
(linear-Gaussian equivalence; this is the check the Octofitter loader
replicates).  The last test checks the shipped example product.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from picklefgs import export as ex
from picklefgs import science as sc
from picklefgs.crossfilter import WedgeModel

from test_science import _synthetic_field

REPO = Path(__file__).resolve().parents[1]


def _stub_wedge_model(wx, wy, sig=0.5):
    """Constant-in-field WedgeModel with known mean and uncertainty."""
    return WedgeModel(
        terms_x=("1",), terms_y=("1",),
        coef_x=np.array([wx]), coef_y=np.array([wy]),
        cov_x=np.array([[sig**2 / 2]]), cov_y=np.array([[sig**2 / 2]]),
        scatter_x_mas=sig / np.sqrt(2), scatter_y_mas=sig / np.sqrt(2),
        chi2_x=1.0, chi2_y=1.0, n_samples=4,
        provenance={"star": np.array(["A", "B", "C", "D"]),
                    "x_arcsec": np.array([-100.0, 0.0, 100.0, 200.0])},
    )


def test_export_synthetic_roundtrip(tmp_path):
    """Build -> write -> read -> re-fit on a known-truth synthetic field with
    per-star offsets: factorization identity, round-trip fidelity, truth
    recovery, and marginalized-vs-explicit-nuisance equivalence."""
    rng = np.random.default_rng(11)
    inj = rng.normal(0, 1.5, (5, 2))  # injected per-ref catalog errors [mas]
    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 180.0, 90.0, 270.0, 45.0, 225.0, 135.0, 315.0],
        wedge_mas=(6.0, -3.0), plx=5.0, pm=(3.0, -2.0), witness=False,
        ref_sky_offsets_mas=inj, star_offset_prior_mas=1.5,
    )
    wm = _stub_wedge_model(*wedge)
    # reference solution deliberately offset from truth: the re-fit must
    # recover the injected parallax/PM through the exported linearization
    ref_solution = dict(
        source_id=-1,
        ra=cat["ra"][0] + 2.0 / 3.6e6 / np.cos(np.radians(cat["dec"][0])),
        dec=cat["dec"][0] - 1.5 / 3.6e6,
        parallax=cat["parallax"][0] - 1.0,
        pmra=cat["pmra"][0] + 0.5,
        pmdec=cat["pmdec"][0] - 0.4,
        rv_kms=0.0, epoch_jyear=2016.0,
    )
    prod = ex.build_epoch_astrometry(field, wm, ref_solution)

    m = len(prod.time_mjd_utc)
    assert m == 8 and prod.is_f5nd.all()
    k = prod.offset_design.shape[1]
    assert k == 10  # 5 refs x 2 axes
    # factorization identity in the exported (sky, mas) frame
    recon = prod.cov_cond + prod.offset_design @ prod.offset_cov @ prod.offset_design.T
    assert np.allclose(recon, prod.cov_marg, rtol=1e-9, atol=1e-12)
    # conditional covariance is a valid covariance
    assert np.linalg.eigvalsh(prod.cov_cond).min() > 0
    # the offset posterior is informative (sigma < prior) and its point-by-
    # point recovery of the injection is *not* asserted: with 5 refs vs 4
    # plate params/axis/orbit most of the pattern is plate-absorbable by
    # design -- the identity above guarantees whatever the solve attributed
    # to the offsets is exported losslessly (offset calibration itself is
    # locked by test_science.test_synthetic_star_offsets_priced)
    assert np.sqrt(np.diagonal(prod.offset_cov)).max() < prod.offset_prior_mas
    assert np.corrcoef(prod.offset_mean, inj.ravel())[0, 1] > 0.0

    # FITS round-trip: every array reproduces
    path = tmp_path / "synthetic_epochastrom.fits"
    ex.write_product(prod, path)
    back = ex.read_product(path)
    for attr in ("time_mjd_utc", "jyear_tdb", "dxy_mas", "ideal_to_sky",
                 "plx_factor", "cov_marg", "cov_cond", "offset_design",
                 "offset_mean", "offset_cov", "xi_ideal_arcsec"):
        assert np.allclose(getattr(back, attr), getattr(prod, attr),
                           rtol=1e-12, atol=1e-15), attr
    assert list(back.offset_source_id) == list(prod.offset_source_id)
    assert np.allclose(back.wedge_prior_mean, prod.wedge_prior_mean)
    assert back.meta["chi2red_5p"] == pytest.approx(prod.meta["chi2red_5p"])
    assert back.wedge_model_info["coef_x"][0] == pytest.approx(wedge[0])
    assert len(back.wedge_model_info["provenance"]["star"]) == 4

    # consumer-side re-fit recovers the truth ...
    fit_m = ex.refit_from_product(back, marginalize=True)
    assert fit_m["parallax_mas"] == pytest.approx(cat["parallax"][0], abs=0.6)
    assert fit_m["pmra_mas_yr"] == pytest.approx(cat["pmra"][0], abs=0.6)
    assert fit_m["pmdec_mas_yr"] == pytest.approx(cat["pmdec"][0], abs=0.6)
    assert np.all(np.abs(fit_m["wedge_mas"] - wedge) < 1.0)
    # ... and matches the in-repo Gauss-Newton fit through the full forward
    # model (linearization check: the two share data, not implementation)
    af = sc.fit_target_astrometry(
        field, wedge="prior",
        wedge_prior=(prod.wedge_prior_mean, prod.wedge_prior_sigma),
    )
    i = af.param_names.index("parallax_mas")
    assert fit_m["parallax_mas"] == pytest.approx(af.params[i], abs=0.05)
    assert fit_m["sigma"][2] == pytest.approx(np.sqrt(af.cov[i, i]), rel=0.1)

    # marginalized and explicit-nuisance modes are the same posterior
    fit_e = ex.refit_from_product(back, marginalize=False)
    for key in ("parallax_mas", "pmra_mas_yr", "pmdec_mas_yr"):
        assert fit_e[key] == pytest.approx(fit_m[key], abs=1e-8)
    assert np.allclose(fit_e["cov"], fit_m["cov"], rtol=1e-6, atol=1e-12)
    assert fit_e["offsets_mas"] is not None and fit_e["offsets_mas"].size == k


def test_export_v2_lock_block_synthetic(tmp_path):
    """Format v2: a synthetic target with one wrong-locked orbit
    (+30 mas ideal-frame x, exposure-constant) exported WITH its lock-state
    block -- FITS round-trip of the block, consumer re-fit recovering both
    the truth astrometry and the injected crossing offset, and marginalized
    vs explicit-nuisance equivalence with the lock columns in play."""
    from picklefgs import lockstate as lk

    inj_lock = 30.0  # injected crossing [mas, ideal x]
    rng = np.random.default_rng(5)
    inj = rng.normal(0, 1.0, (5, 2))
    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 180.0, 90.0, 270.0, 45.0, 225.0, 135.0, 315.0],
        wedge_mas=(6.0, -3.0), plx=5.0, pm=(3.0, -2.0), witness=False,
        ref_sky_offsets_mas=inj, star_offset_prior_mas=1.5,
    )
    # displace every target exposure of one orbit (the measured wrong-lock
    # signature: constant within the orbit, ideal frame) -- on the *measured*
    # detector positions, which is where target normal points come from
    ds = field.ds
    orb = np.unique(ds.orbit[field.role == "target"])[2]
    hit = (field.role == "target") & (ds.orbit == orb)
    assert hit.any()
    ds.x[hit] += inj_lock * 1e-3

    wm = _stub_wedge_model(*wedge)
    # hand-built converged mixture state (the mixture EM itself is locked by
    # tests/test_lockstate.py; here we exercise the export contract)
    npts = sc.target_normal_points(field)
    m = npts.time_mjd_utc.size
    assign = np.full(m, -1)
    # normal points iterate np.unique(ds.orbit[target rows]) -> position 2
    k_orb = int(np.flatnonzero(np.unique(ds.orbit[field.role == "target"]) == orb)[0])
    assign[k_orb] = 0
    af_lock = sc.fit_target_astrometry(
        field, wedge="prior",
        wedge_prior=(np.array(wedge), np.array([0.5, 0.5])),
        lock_assign=assign, lock_axes=[(0,)],
    )
    j = af_lock.param_names.index("lock0_dx_mas")
    p_flip = np.zeros(m)
    p_flip[k_orb] = 1.0
    lock_fit = lk.LockMixtureFit(
        af=af_lock, orbit_id=np.asarray(npts.orbit_id).astype(str),
        roll_v3=npts.roll_v3, time_mjd_utc=npts.time_mjd_utc,
        p_flip=p_flip, r_clean_mas=np.zeros((m, 2)), assign=assign,
        clusters=[dict(
            orbit_ids=[str(npts.orbit_id[k_orb])], axes="x", n_orbits=1,
            delta_x_mas=float(af_lock.params[j]),
            sigma_x_mas=float(np.sqrt(af_lock.cov[j, j])),
        )],
        n_sweeps=1, converged=True,
    )
    assert lock_fit.clusters[0]["delta_x_mas"] == pytest.approx(inj_lock, abs=1.0)

    ref_solution = dict(
        source_id=-1, ra=cat["ra"][0], dec=cat["dec"][0],
        parallax=cat["parallax"][0], pmra=cat["pmra"][0],
        pmdec=cat["pmdec"][0], rv_kms=0.0, epoch_jyear=2016.0,
    )
    prod = ex.build_epoch_astrometry(field, wm, ref_solution, lock_fit=lock_fit)
    assert prod.lock_cluster is not None and (prod.lock_cluster >= 0).sum() == 1
    assert len(prod.lock_cols) == 1 and prod.lock_cols[0]["axis"] == "x"

    path = tmp_path / "v2_lock.fits"
    ex.write_product(prod, path)
    back = ex.read_product(path)
    assert np.array_equal(back.lock_cluster, prod.lock_cluster)
    assert np.allclose(back.lock_p_flip, prod.lock_p_flip)
    assert back.lock_cols[0]["delta_mas"] == pytest.approx(
        prod.lock_cols[0]["delta_mas"])
    assert back.lock_prior_mas == prod.lock_prior_mas

    # consumer re-fit: truth recovery with the displaced orbit IN the data,
    # and the crossing offset recovered as the lock nuisance
    fit_m = ex.refit_from_product(back, marginalize=True)
    assert fit_m["parallax_mas"] == pytest.approx(cat["parallax"][0], abs=0.6)
    assert fit_m["lock_mas"][0] == pytest.approx(inj_lock, abs=1.0)
    # in-repo lock-aware GN fit and the file-only linear re-fit agree
    i = af_lock.param_names.index("parallax_mas")
    assert fit_m["parallax_mas"] == pytest.approx(af_lock.params[i], abs=0.05)
    fit_e = ex.refit_from_product(back, marginalize=False)
    assert fit_e["parallax_mas"] == pytest.approx(fit_m["parallax_mas"], abs=1e-8)
    assert np.allclose(fit_e["cov"], fit_m["cov"], rtol=1e-6, atol=1e-12)

    # without the lock block the displaced orbit poisons the same re-fit --
    # the block is load-bearing, not decorative
    prod_nolock = ex.build_epoch_astrometry(field, wm, ref_solution)
    fit_nolock = ex.refit_from_product(prod_nolock, marginalize=True)
    assert abs(fit_nolock["parallax_mas"] - cat["parallax"][0]) > abs(
        fit_m["parallax_mas"] - cat["parallax"][0])


def test_export_v3_drift_block_synthetic(tmp_path):
    """Format v3: a synthetic target with an injected ideal-frame
    linear drift exported WITH its drift block -- FITS round-trip, consumer
    re-fit recovering both the truth astrometry and the injected rates as
    free nuisances, marginalized vs explicit equivalence, and the no-block
    control showing the drift is load-bearing."""
    inj_drift = (1.5, -1.0)  # mas/yr, ideal frame
    rng = np.random.default_rng(9)
    inj = rng.normal(0, 1.0, (5, 2))  # per-ref catalog errors: the dual
    # nuisance modes must stay equivalent with drift AND offsets in play
    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 180.0, 90.0, 270.0, 45.0, 225.0, 135.0, 315.0],
        wedge_mas=(6.0, -3.0), plx=5.0, pm=(3.0, -2.0), witness=False,
        ref_sky_offsets_mas=inj, star_offset_prior_mas=1.5,
    )
    # displace the target exposures linearly in time (the detector-frame drift
    # signature: ideal-frame, linear, target-vs-references differential) -- on the
    # measured detector positions, where target normal points come from
    ds = field.ds
    tgt = field.role == "target"
    tn = (ds.time_mjd_utc - ds.time_mjd_utc[tgt].mean()) / 365.25
    ds.x[tgt] += inj_drift[0] * tn[tgt] * 1e-3
    ds.y[tgt] += inj_drift[1] * tn[tgt] * 1e-3

    wm = _stub_wedge_model(*wedge)
    ref_solution = dict(
        source_id=-1, ra=cat["ra"][0], dec=cat["dec"][0],
        parallax=cat["parallax"][0], pmra=cat["pmra"][0],
        pmdec=cat["pmdec"][0], rv_kms=0.0, epoch_jyear=2016.0,
    )
    prod = ex.build_epoch_astrometry(field, wm, ref_solution, fit_drift=True)
    assert [c["axis"] for c in prod.drift_cols] == ["x", "y"]
    rates = {c["axis"]: c["rate_mas_yr"] for c in prod.drift_cols}
    assert rates["x"] == pytest.approx(inj_drift[0], abs=0.5)
    assert rates["y"] == pytest.approx(inj_drift[1], abs=0.5)
    assert prod.drift_epoch_jyear is not None
    assert prod.meta["drift_x_mas_yr"] == rates["x"]

    # FITS round-trip of the block
    path = tmp_path / "v3_drift.fits"
    ex.write_product(prod, path)
    back = ex.read_product(path)
    assert back.drift_epoch_jyear == pytest.approx(prod.drift_epoch_jyear, abs=1e-9)
    assert back.drift_prior_mas_yr == prod.drift_prior_mas_yr
    for bc, pc in zip(back.drift_cols, prod.drift_cols):
        assert bc["axis"] == pc["axis"]
        assert bc["rate_mas_yr"] == pytest.approx(pc["rate_mas_yr"])
        assert bc["sigma_mas_yr"] == pytest.approx(pc["sigma_mas_yr"])

    # consumer re-fit: truth recovery with the drifting data IN, the rates
    # recovered as free nuisances, both nuisance modes identical
    fit_m = ex.refit_from_product(back, marginalize=True)
    assert fit_m["parallax_mas"] == pytest.approx(cat["parallax"][0], abs=0.6)
    assert fit_m["pmra_mas_yr"] == pytest.approx(cat["pmra"][0], abs=0.6)
    assert fit_m["drift_mas_yr"][0] == pytest.approx(rates["x"], abs=0.05)
    assert fit_m["drift_mas_yr"][1] == pytest.approx(rates["y"], abs=0.05)
    # in-repo drift-aware GN fit and the file-only linear re-fit agree
    af = sc.fit_target_astrometry(
        field, wedge="prior",
        wedge_prior=(prod.wedge_prior_mean, prod.wedge_prior_sigma),
        ideal_drift=True,
    )
    i = af.param_names.index("parallax_mas")
    assert fit_m["parallax_mas"] == pytest.approx(af.params[i], abs=0.05)
    fit_e = ex.refit_from_product(back, marginalize=False)
    assert fit_e["parallax_mas"] == pytest.approx(fit_m["parallax_mas"], abs=1e-8)
    assert np.allclose(fit_e["cov"], fit_m["cov"], rtol=1e-6, atol=1e-12)
    assert fit_e["drift_mas_yr"][0] == pytest.approx(fit_m["drift_mas_yr"][0], abs=1e-8)

    # without the drift block the same re-fit must misfit -- load-bearing
    # (the synthetic 2 mas error floors soften the ratio; measured 1.7x)
    prod_nodrift = ex.build_epoch_astrometry(field, wm, ref_solution)
    fit_nd = ex.refit_from_product(prod_nodrift, marginalize=True)
    assert fit_nd["chi2red"] > 1.4 * fit_m["chi2red"]


def test_export_rejects_wrong_format(tmp_path):
    """The reader hard-fails on foreign or version-bumped files."""
    from astropy.io import fits

    path = tmp_path / "bogus.fits"
    fits.PrimaryHDU().writeto(path)
    with pytest.raises(ValueError, match="not a"):
        ex.read_product(path)


PRODUCT = REPO / "products/epoch_astrometry/ru_peg_fgs1r.fits"


@pytest.mark.skipif(not PRODUCT.is_file(), reason="example product absent")
def test_shipped_example_product():
    """The shipped RU Peg file reads back, refits to its own stated parallax and
    names the calibration files in this checkout."""
    prod = ex.read_product(PRODUCT)
    fit = ex.refit_from_product(prod)
    assert abs(fit["parallax_mas"] - prod.meta["plx_check_mas"]) < 0.1
    with fits.open(PRODUCT) as h:
        assert h[0].header["FVERS"] == 4
        assert h["REFSOL"].data["EPOCH_JYEAR"][0] == 2017.5
        for name, sha in (("MODELFIL", "MODELSHA"), ("GAIAFIL", "GAIASHA")):
            f = REPO / "products" / h[0].header[name]
            assert ex._sha256(f) == h[0].header[sha]
