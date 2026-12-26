"""Cross-filter differential pairs + frozen wedge model.

Fast synthetic tests of picklefgs.crossfilter (offline), data-gated tests
locking the wedge measurements from the fetched calibration tree
(proposal 10012 visit 02, the UPGREN69 alternation epochs 8833/8890/8946/
8995/9530*/f9j703, the lateral-color-series witnesses; scripts/fetch_mast_fgs.py +
scripts/reduce_cross_filter.py), and product-gated tests locking the frozen
field model products/fgs1r_crossfilter_wedge.npz
(scripts/build_crossfilter_wedge.py, spec/05 (f)).  The science-field
verification lives in tests/test_science.py::test_frozen_wedge_breaks_degeneracy.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time

from picklefgs.crossfilter import (
    WedgeModel,
    WedgeSample,
    fit_wedge_model,
    measure_wedge_blocks,
)
from picklefgs.crossmatch import ExposureMedian
from picklefgs.science import FieldExposure

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data/cross_filter/raw/mastDownload/HST"

needs_data = pytest.mark.skipif(
    not RAW.is_dir(), reason="cross-filter calibration data not fetched"
)


# --- synthetic ----------------------------------------------------------------


def _exposure(t_min, filt, x, y, targ="STAR", roll=100.0, rootname="synth01"):
    med = ExposureMedian(
        rootname=rootname,
        target_id=targ,
        fgs=1,
        x_arcsec=x,
        y_arcsec=y,
        mad_x_arcsec=1e-3,
        mad_y_arcsec=1e-3,
        n_finelock=100,
        time=Time(52000.0 + t_min / 1440.0, format="mjd", scale="utc"),
        ra_v1_deg=90.0,
        dec_v1_deg=20.0,
        roll_v3_deg=roll,
        ra_targ_deg=None,
        dec_targ_deg=None,
        hst_pos_km=np.zeros(3),
        hst_vel_km_s=np.zeros(3),
    )
    return FieldExposure(median=med, targname=targ, filter=filt, role="ref")


def _alternation(t0=0.0, wedge=(8e-3, -1e-3), drift=(2e-4, -1e-4), quad=(0.0, 0.0),
                 targ="STAR", roll=100.0):
    """W-5-W-5-W-5-W alternation with exact linear(+quadratic) drift + wedge."""
    out = []
    for i, filt in enumerate(["F583W", "F5ND"] * 3 + ["F583W"]):
        t = t0 + 1.5 * i
        w = np.asarray(wedge) * (filt == "F5ND")
        out.append(
            _exposure(
                t,
                filt,
                10.0 + drift[0] * t + quad[0] * t**2 + w[0],
                700.0 + drift[1] * t + quad[1] * t**2 + w[1],
                targ=targ,
                roll=roll,
            )
        )
    return out


def test_synthetic_wedge_recovery():
    """Exact recovery of an injected wedge under linear and quadratic drift."""
    exps = _alternation()
    (s,) = measure_wedge_blocks(exps, apply_dva=False)
    assert s.n_f583w == 4 and s.n_f5nd == 3 and s.drift_deg == 1
    assert abs(s.wx_mas - 8.0) < 1e-8 and abs(s.wy_mas - (-1.0)) < 1e-8
    assert s.sx_mas < 1e-6 and s.rms_x_mas < 1e-9  # exact model, zero residuals

    # quadratic drift needs deg 2: deg 1 is biased, deg 2 exact
    exps_q = _alternation(quad=(5e-5, -3e-5))
    (s1,) = measure_wedge_blocks(exps_q, apply_dva=False, drift_deg=1)
    (s2,) = measure_wedge_blocks(exps_q, apply_dva=False, drift_deg=2)
    assert abs(s2.wx_mas - 8.0) < 1e-8 and abs(s2.wy_mas - (-1.0)) < 1e-8
    assert s1.rms_x_mas > 0.1  # the deg-1 misfit is visible in the block rms


def test_synthetic_guards():
    """Blocks split on gaps; unbracketed / undersized blocks skipped; mixed roll raises."""
    # two valid blocks 30 min apart -> two independent samples
    exps = _alternation(t0=0.0) + _alternation(t0=30.0)
    out = measure_wedge_blocks(exps, apply_dva=False)
    assert len(out) == 2 and {s.n_f583w for s in out} == {4}

    # F5ND outside the F583W span: trimmed, the bracketed interior survives
    # (the lateral-color-series alternations start/end on F5ND -- 5W5W5W5 etc.)
    tail = _alternation()[:-1]  # W5W5W5: ends on F5ND
    (s,) = measure_wedge_blocks(tail, apply_dva=False)
    assert (s.n_f583w, s.n_f5nd) == (3, 2)
    assert s.rootnames == tuple(e.median.rootname for e in tail[:-1])
    assert abs(s.wx_mas - 8.0) < 1e-8  # trimmed block still exact
    # 5W5W5W: leading F5ND trimmed
    (s,) = measure_wedge_blocks(_alternation(t0=-1.5)[1:], apply_dva=False)
    assert (s.n_f583w, s.n_f5nd) == (3, 2) and abs(s.wy_mas + 1.0) < 1e-8

    # too few F583W brackets -> skipped
    assert measure_wedge_blocks(_alternation()[:4], apply_dva=False) == []

    # a block spanning two rolls is a data error
    bad = _alternation()
    bad[3] = _exposure(4.5, bad[3].filter, bad[3].median.x_arcsec,
                       bad[3].median.y_arcsec, roll=200.0)
    with pytest.raises(ValueError, match="rolls"):
        measure_wedge_blocks(bad, apply_dva=False)

    # different stars never share a block (each too small alone -> no output)
    mixed = [
        _exposure(1.5 * i, filt, 10.0, 700.0, targ=t)
        for i, (filt, t) in enumerate(zip(["F583W", "F5ND"] * 4, ["A", "B"] * 4))
    ]
    assert measure_wedge_blocks(mixed, apply_dva=False) == []


def _sample(x, y, wx, wy, sx=0.5, sy=0.3, targ="S", orbit="orb", t=52500.0, roll=100.0):
    return WedgeSample(targ, orbit, ("r",), t, roll, x, y, 5, 4, 1,
                       wx, wy, sx, sy, 1.0, 1.0)


def test_synthetic_wedge_model():
    """fit_wedge_model: recovery, scatter floor to chi2 = dof, save/load, at()."""
    rng = np.random.default_rng(7)
    # exact linear field, errors honest -> floor 0, coefficients recovered
    exact = [
        _sample(x, y, 7.5 - 4e-3 * x + rng.normal(0, 0.5), -0.7 + rng.normal(0, 0.3))
        for x, y in zip(rng.uniform(-300, 300, 12), rng.uniform(600, 760, 12))
    ]
    m = fit_wedge_model(exact)
    assert abs(m.coef_x[0] - 7.5) < 0.5 and abs(m.coef_x[1] + 4e-3) < 1e-3
    assert abs(m.coef_y[0] + 0.7) < 0.3
    mu, sig = m.at(0.0, 700.0)
    assert abs(mu[0] - m.coef_x[0]) < 1e-12 and abs(mu[1] - m.coef_y[0]) < 1e-12
    assert 0.05 < sig[0] < 1.0

    # under-dispersed errors -> intrinsic floor bisected to chi2 = dof, and
    # at() carries it in quadrature (a target epoch sees the full scatter)
    noisy = [
        _sample(x, 700.0, 7.5 + rng.normal(0, 1.5), 0.0, sx=0.2)
        for x in rng.uniform(-300, 300, 10)
    ]
    mn = fit_wedge_model(noisy, terms_x=("1",))
    assert mn.scatter_x_mas > 0.8
    assert abs(mn.chi2_x - (len(noisy) - 1)) < 0.01
    assert mn.at(0.0, 700.0)[1][0] > mn.scatter_x_mas

    # save/load round trip preserves prediction, terms, and provenance
    path = "/tmp/picklefgs_wedge_model_test.npz"
    m.save(path)
    m2 = WedgeModel.load(path)
    assert m2.terms_x == ("1", "x") and m2.terms_y == ("1",)
    assert np.allclose(m2.at(-150.0, 650.0)[0], m.at(-150.0, 650.0)[0])
    assert np.allclose(m2.at(-150.0, 650.0)[1], m.at(-150.0, 650.0)[1])
    assert list(m2.provenance["targname"]) == ["S"] * 12


def test_wedge_model_prior_plumbing():
    """fit_target_astrometry(wedge='model') == wedge='prior' at the target spot."""
    import picklefgs.science as sc
    from test_science import _synthetic_field

    field, cat, wedge = _synthetic_field(
        rolls=[0.0, 180.0, 90.0, 270.0, 0.0, 180.0, 90.0, 270.0], seed=3, noise_mas=0.3
    )

    class Stub:
        def __init__(self):
            self.seen = None

        def at(self, x, y):
            self.seen = (x, y)
            return np.array([wedge[0], wedge[1]]), np.array([0.4, 0.4])

    stub = Stub()
    af_m = sc.fit_target_astrometry(field, wedge="model", wedge_model=stub)
    af_p = sc.fit_target_astrometry(
        field, wedge="prior",
        wedge_prior=(np.array([wedge[0], wedge[1]]), np.array([0.4, 0.4])),
    )
    assert np.allclose(af_m.params, af_p.params, atol=1e-9)
    assert np.allclose(af_m.cov, af_p.cov)
    rows = field.role == "target"
    assert abs(stub.seen[0] - np.mean(field.ds.x[rows])) < 1e-9
    assert abs(stub.seen[1] - np.mean(field.ds.y[rows])) < 1e-9
    with pytest.raises(ValueError, match="wedge_model"):
        sc.fit_target_astrometry(field, wedge="model")


# --- acceptance on the fetched calibration data --------------------------------


@pytest.fixture(scope="module")
def samples():
    from picklefgs.science import census_field

    exposures = census_field(RAW, target_names=set())
    # >= 55: 31 (10012 v02) + 12 + 12 (UPGREN69 POS-mode) plus the
    # witness-extension visits in the tree
    assert len(exposures) >= 55
    return {
        deg: {(s.targname, s.orbit_id): s for s in
              measure_wedge_blocks(exposures, drift_deg=deg)}
        for deg in (1, 2)
    }


# (targname, orbit): roll, x, y, n_f583w/n_f5nd, wx, wy, sx, sy  (2026-07-10)
LOCKED = {
    ("XFILTER-2", "f8v902"): (322.09, -192.71, 751.18, 5, 4, 8.43, -0.25, 0.62, 0.87),
    ("XFILTER-1", "f8v902"): (322.09, -287.40, 648.34, 5, 4, 8.62, -0.68, 0.45, 0.72),
    ("M185", "f8v902"): (322.09, 278.34, 614.97, 7, 6, 6.49, -0.64, 0.65, 0.32),
    ("UPGREN69", "f6gv21"): (92.80, -2.20, 727.50, 6, 5, 6.66, -0.70, 0.59, 0.30),
    # 8.71 before the unsettled starts of two of its F5ND exposures were left out
    ("UPGREN69", "f8ai22"): (213.41, -1.79, 727.19, 6, 5, 9.15, -0.46, 1.22, 0.82),
}


@needs_data
def test_cross_filter_wedge_samples(samples):
    """Five wedge samples at four pickle positions, sub-mas errors, locked values."""
    deg1 = samples[1]
    assert set(LOCKED) <= set(deg1)
    for key, (roll, x, y, nw, n5, wx, wy, sx, sy) in LOCKED.items():
        s = deg1[key]
        assert abs(s.roll_v3_deg - roll) < 0.05
        assert abs(s.x_arcsec - x) < 0.1 and abs(s.y_arcsec - y) < 0.1
        assert s.n_f583w == nw and s.n_f5nd == n5
        assert abs(s.wx_mas - wx) < 0.05 and abs(s.wy_mas - wy) < 0.05
        assert abs(s.sx_mas - sx) < 0.1 and abs(s.sy_mas - sy) < 0.1
        # drift-corrected per-exposure rms at the ~1 mas level throughout
        assert s.rms_x_mas < 1.75 and s.rms_y_mas < 1.5
        # drift-order robustness: deg 2 moves no wedge by more than 0.35 mas
        s2 = samples[2][key]
        assert abs(s2.wx_mas - s.wx_mas) < 0.35 and abs(s2.wy_mas - s.wy_mas) < 0.35


@needs_data
def test_fiducial_wedge_from_pairs(samples):
    """The prior-free fiducial wedge.

    UPGREN69 sits at the pickle-center F5ND fiducial (x ~ -2", y ~ 727" --
    the same detector spot as zeta Gem / FF Aql): its two epochs
    are *direct* measurements of the fiducial wedge, independent of plates,
    catalogs, priors, and roll-season geometry.
    """
    u = [samples[1]["UPGREN69", o] for o in ("f6gv21", "f8ai22")]
    assert all(abs(s.x_arcsec + 2) < 1 and abs(s.y_arcsec - 727.4) < 1 for s in u)
    w = np.array([s.wx_mas for s in u])
    sig = np.array([s.sx_mas for s in u])
    wt = 1 / sig**2
    wx = float((w * wt).sum() / wt.sum())
    se = float(wt.sum() ** -0.5)
    chi2 = float((((w - wx) / sig) ** 2).sum())
    assert abs(wx - 7.14) < 0.05 and abs(se - 0.53) < 0.05 and abs(chi2 - 3.38) < 0.3

    # wedge_y is small on the calibration set, as every science fit found
    calib = [samples[1][k] for k in LOCKED]
    assert all(abs(s.wy_mas) < 1.0 for s in calib)

    # field dependence across the pickle (x from -287" to +278") is ~2 mas --
    # present (M185 vs XFILTER-1 differ at >2 sigma) but far gentler than the
    # DHB's FGS3 "up to 7 mas"; a linear-in-x model captures it
    allx = np.array([s.x_arcsec for s in calib])
    allw = np.array([s.wx_mas for s in calib])
    alls = np.array([s.sx_mas for s in calib])
    a = np.column_stack([np.ones_like(allx), allx])
    coef, *_ = np.linalg.lstsq(a / alls[:, None], allw / alls, rcond=None)
    r = (allw - a @ coef) / alls
    assert abs(coef[0] - 7.45) < 0.1  # mas at x = 0
    assert abs(coef[1] * 1e3 + 4.04) < 0.3  # -4.0e-3 mas per arcsec of x
    assert float((r**2).sum()) < 9.0  # chi2 on 3 dof: linear model adequate


# --- the frozen wedge model (scripts/build_crossfilter_wedge.py) --

FROZEN = REPO / "products/fgs1r_crossfilter_wedge.npz"

needs_frozen = pytest.mark.skipif(
    not FROZEN.is_file(), reason="frozen wedge model not built"
)


@needs_frozen
def test_frozen_wedge_model_product():
    """The committed calibration product: form, coefficients, floors, provenance.

    Values from the 24-sample fit set (7 stars, 4 fields,
    x in (-396, +405), 2000.89-2005.97, 16 rolls, BP-RP 0.05-1.88; LATCOL-A/B
    color extremes and the single post-2007.0 sample class excluded -- see the
    build script and spec/05 (f)).
    """
    m = WedgeModel.load(FROZEN)
    assert m.terms_x == ("1", "x") and m.terms_y == ("1", "x")
    assert m.n_samples == 24 and len(m.provenance["targname"]) == 24
    # 7.50 as measured; 7.92 without the brightness term of the calibration stars, which look
    # like G 13-15 behind the filter
    assert abs(m.coef_x[0] - 7.92) < 0.1  # mas at x = 0
    assert abs(m.coef_x[1] * 1e3 + 2.04) < 0.1  # mas per arcsec of x
    assert abs(m.coef_y[0] + 0.69) < 0.05
    assert abs(m.coef_y[1] * 1e3 + 3.01) < 0.1
    # intrinsic per-sample scatter floors (epoch/spot repeatability, priced)
    assert abs(m.scatter_x_mas - 0.66) < 0.05 and abs(m.scatter_y_mas - 0.31) < 0.05
    # the science-fiducial prediction every science target consumes
    mu, sig = m.at(-2.0, 727.4)
    assert abs(mu[0] - 7.93) < 0.1 and abs(mu[1] + 0.69) < 0.05
    assert abs(sig[0] - 0.68) < 0.05 and abs(sig[1] - 0.33) < 0.05
    # provenance carries the fiducial series (8 UPGREN69 epochs) and the
    # calibration-visit stars
    targs = set(str(t) for t in m.provenance["targname"])
    assert {"UPGREN69", "XFILTER-1", "XFILTER-2", "M185", "LATCOL-REF10",
            "HD233877", "SAO185689"} <= targs
    assert (np.asarray(m.provenance["targname"]) == "UPGREN69").sum() == 8


@needs_data
@needs_frozen
def test_frozen_wedge_model_reproduces(samples):
    """Refit from the raw tree reproduces the frozen product; adjudications hold."""
    fit_set = [s for s in samples[1].values()
               if s.targname not in ("LATCOL-A", "LATCOL-B")
               and s.t_mjd_utc <= 54101.0]
    assert len(fit_set) == 24
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    from build_crossfilter_wedge import without_brightness

    m = fit_wedge_model([without_brightness(s) for s in fit_set], terms_x=("1", "x"), terms_y=("1", "x"))
    frozen = WedgeModel.load(FROZEN)
    assert np.allclose(m.coef_x, frozen.coef_x, atol=1e-6)
    assert np.allclose(m.coef_y, frozen.coef_y, atol=1e-6)
    assert np.allclose(m.scatter_x_mas, frozen.scatter_x_mas, atol=1e-6)

    # wedge stability at the fiducial: 8 UPGREN69 POS-mode epochs 2000.89-2005.82
    # scatter like noise about a constant (chi2red ~ 1.2) -- ordinary scatter
    # (no POS-mode alternation exists past 2005.82; the 2007.4 visit is TRANSFER)
    u = [s for s in fit_set if s.targname == "UPGREN69"]
    assert len(u) == 8
    w = np.array([s.wx_mas for s in u])
    sig = np.array([s.sx_mas for s in u])
    wm = float((w / sig**2).sum() / (1 / sig**2).sum())
    chi2 = float((((w - wm) / sig) ** 2).sum())
    assert abs(wm - 7.47) < 0.1 and chi2 < 14.1  # p > 0.05 on 7 dof

    # the wy x-slope is a real detection: dropping it inflates the y scatter
    # floor from ~0.31 to ~0.70 mas
    m_const = fit_wedge_model(fit_set, terms_x=("1", "x"), terms_y=("1",))
    assert m_const.scatter_y_mas > frozen.scatter_y_mas + 0.25
    zy = frozen.coef_y[1] / np.sqrt(frozen.cov_y[1, 1])
    assert zy < -4.0  # measured -6.6 sigma

    # color independence at the fiducial (BP-RP 0.64 / 1.42 / 1.88 agree):
    # a geometric filter wedge, not a chromatic term
    fid = [s for s in fit_set
           if abs(s.x_arcsec + 2) < 2 and abs(s.y_arcsec - 727.5) < 3]
    assert {s.targname for s in fid} >= {"UPGREN69", "HD233877", "SAO185689"}
    for t in ("HD233877", "SAO185689"):
        ws = [s.wx_mas for s in fid if s.targname == t]
        assert all(abs(v - wm) < 2.0 for v in ws)
