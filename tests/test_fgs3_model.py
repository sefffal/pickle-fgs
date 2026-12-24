"""The frozen FGS3 instrument model (products/fgs3_model.npz).

Offline tests check the file contract and that its contents are physically sane.
The data-gated tests rebuild the model from data/fgs3_ltstab and check the fit and
held-out numbers of docs/calibration.md (bounds sit ~15-30 % wide).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from picklefgs import fitdata as fd
from picklefgs import geometry

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "products/fgs3_model.npz"
LTSTAB = REPO / "data/fgs3_ltstab/raw/mastDownload/HST"
GAIA = REPO / "products/gaia_dr4_m35.fits"

needs_ltstab = pytest.mark.skipif(
    not (LTSTAB.is_dir() and GAIA.is_file()),
    reason="FGS3 LTSTAB series / M35 Gaia catalog not available",
)


def _rms(a):
    return float(np.sqrt(np.nanmean(np.square(a))))


def _build_module():
    spec = importlib.util.spec_from_file_location("bf3", REPO / "scripts/build_fgs3_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- offline: the committed product ------------------------------------------


@pytest.fixture(scope="module")
def model():
    if not MODEL.is_file():
        pytest.skip("products/fgs3_model.npz not built")
    with np.load(MODEL, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def test_npz_contract_keys_and_shapes(model):
    """The exact key/shape contract the FrozenModel FGS3 loader consumes."""
    required = {
        "coeffs", "rnorm", "sse_mode", "sse_epoch_jyear", "sse_offsets_deg",
        "sse_era_index", "ofad_era_bounds_jyear", "floor_labels",
        "sigma_sys_arcsec", "sigma_star_arcsec", "n_exposures", "n_orbits",
        "n_stars", "fit_rms_mas", "built", "apply_dva",
    }
    assert required <= set(model)
    # the FGS1r *linear-trend* keys must be absent: the FGS3 SSE history is
    # not linear, and ss_at refuses to extrapolate one
    assert not any(k.startswith("sse_trend") for k in model)
    assert str(model["sse_mode"]) == "interp"

    n_ep = model["sse_epoch_jyear"].size
    n_era = model["ofad_era_bounds_jyear"].size - 1
    assert n_era >= 1
    assert model["coeffs"].shape == (n_era, 2, 13)
    assert model["sse_offsets_deg"].shape == (n_ep, 2)
    assert model["sse_era_index"].shape == (n_ep,)
    assert model["sse_era_index"].dtype.kind == "i"
    assert model["fit_rms_mas"].shape == (n_era, 2)
    n_grp = model["floor_labels"].size
    assert model["sigma_sys_arcsec"].shape == (n_grp, 2)
    assert model["sigma_star_arcsec"].shape == (n_grp, 2)


def test_npz_values_sane(model):
    t = model["sse_epoch_jyear"]
    assert np.all(np.diff(t) > 0)                     # strictly increasing
    assert 1993.0 < t[0] < 1993.1 and 2000.0 < t[-1] < 2000.1
    assert t.size == 48                               # visit-epochs with enough references

    bounds = model["ofad_era_bounds_jyear"]
    assert np.all(np.diff(bounds) > 0)
    assert bounds[0] <= t[0] and bounds[-1] >= t[-1]
    era = model["sse_era_index"]
    assert era.min() == 0 and era.max() == len(bounds) - 2
    assert np.all(np.diff(era) >= 0)                  # eras are chronological
    # each epoch's era index agrees with the bounds it falls in
    assert np.array_equal(era, np.searchsorted(bounds, t, side="right") - 1)

    assert float(model["rnorm"]) == fd.RNORM
    assert np.isfinite(model["coeffs"]).all()
    # coefficient scale comparable to the FGS1r model (max |c| 12.7 arcsec)
    assert np.abs(model["coeffs"]).max() < 40.0        # measured 24.8
    # evaluated over the FGS3 M35 footprint (x -497..502, y 503..815 arcsec)
    gx, gy = np.meshgrid(np.linspace(-500, 500, 41), np.linspace(505, 815, 32))
    r = np.hypot(gx, gy)
    inside = (r > 620) & (r < 830)
    basis = fd.ofad_basis(gx[inside], gy[inside])
    for era_c in model["coeffs"]:
        assert np.abs(basis @ era_c.T).max() < 20.0    # measured 8.1 / 4.6 arcsec

    # the eras' distortion functions genuinely differ (affine removed): the
    # 1995.913 break is a real field change, not a fitting nicety
    if model["coeffs"].shape[0] > 1:
        aff = np.stack([np.ones(inside.sum()), gx[inside] / fd.RNORM, gy[inside] / fd.RNORM], -1)
        delta = basis @ (model["coeffs"][1] - model["coeffs"][0]).T
        for axis in range(2):
            coef, *_ = np.linalg.lstsq(aff, delta[:, axis], rcond=None)
            assert _rms(delta[:, axis] - aff @ coef) * 1e3 > 8.0   # measured 30/19 mas

    ssys = model["sigma_sys_arcsec"] * 1e3
    sstar = model["sigma_star_arcsec"] * 1e3
    assert model["floor_labels"].size == 15           # 15 proposals
    assert np.all(np.isfinite(ssys))
    assert (ssys > 0.5).all() and (ssys < 8.0).all()  # measured 1.25-4.18 mas
    fin = np.isfinite(sstar)
    assert (sstar[fin] >= 0.0).all() and (sstar[fin] < 8.0).all()
    # chronological floor labels: science.py reads the last rows as "recent"
    assert model["floor_labels"][0] == "4765" and model["floor_labels"][-1] == "8526"

    assert int(model["n_exposures"]) > 1500
    assert int(model["n_orbits"]) == 85
    assert 40 < int(model["n_stars"]) < 120
    assert "True" in str(model["apply_dva"])


def test_sse_series_matches_mca02_and_absorbs_the_1997_switch(model):
    """Absolute (rho_A, kappa_A) vs the McA02 LTSTAB history (spec/03 §4-5).

    The fitted deltas are offsets from ``geometry.params_for_epoch``, whose
    FGS3 constants step at the *provisional* 1997.0 PMDB boundary.
    kappa_A is identifiable and its absolute value must therefore be
    continuous across that step; rho_A is degenerate with the per-orbit plate
    scale at the constant level, so only its epoch-to-epoch structure is.
    """
    t = model["sse_epoch_jyear"]
    off = model["sse_offsets_deg"]
    rho = np.array([geometry.params_for_epoch(3, float(ti)).theta_a_dev_deg + o[0]
                    for ti, o in zip(t, off)])
    kap = np.array([geometry.params_for_epoch(3, float(ti)).theta_a_offset_deg + o[1]
                    for ti, o in zip(t, off)])

    # ranges vs McA02 Figs 3-6 (spec/03 §4-5)
    assert -0.69 < kap.min() and kap.max() < -0.60          # measured -0.684..-0.65
    post = t >= geometry.EPOCH_PMDB_JYEAR
    assert 6.900 < rho[post].min() and rho[post].max() < 6.912  # measured 6.9040-6.9051

    i = int(np.searchsorted(t, geometry.EPOCH_PMDB_JYEAR))
    const_jump = (geometry.PMDB_MARCH_2000[3].theta_a_offset_deg
                  - geometry.POST_1993_OFAD[3].theta_a_offset_deg)
    assert abs(const_jump - 0.0887) < 1e-3
    # the delta series swallows that jump: absolute kappa_A stays continuous
    assert abs(kap[i] - kap[i - 1]) < 0.01              # measured +0.0012 deg
    assert abs(kap[i] - kap[i - 1]) < 0.2 * abs(const_jump)
    # ... while rho_A's does not, because rho_A has no leverage (plate-degenerate)
    same_era = model["sse_era_index"][1:] == model["sse_era_index"][:-1]
    step_rho = float(np.median(np.abs(np.diff(rho)[same_era])))
    step_kap = float(np.median(np.abs(np.diff(kap)[same_era])))
    assert step_rho < 1e-3 and step_kap > 3 * step_rho  # measured 1.8e-4 vs 1.4e-3

    # the history is *not* a linear trend (the FGS1r shape): kappa_A climbs
    # ~+0.03 deg to 1995.9 then flattens -- the desorption shape of McA02
    early = kap[t < 1995.913]
    assert early[-1] - early[0] > 0.02
    lin = np.polyval(np.polyfit(t, kap, 1), t)
    assert _rms(kap - lin) * 1e3 > 2.0  # mdeg; a line misses by far more than the epoch-to-epoch step


# --- data-gated: rebuild the accepted recipe ---------------------------------


@pytest.fixture(scope="module")
def built():
    mod = _build_module()
    joint, meta = mod.prep(REPO / "products/cache", max_matched_sep=3.0, ruwe_max=1.4)
    return mod, joint, meta


@needs_ltstab
def test_selection_and_gates(built):
    """Exposure accounting: what the archive holds vs what the model uses."""
    mod, joint, meta = built
    sel, gates = meta["select"], meta["gates"]
    assert sel["total"] == 2752
    assert sel["kept"] == 2681
    assert sel["cut_unreadable"] == 10      # header-only aborts (ACQRESLT='M')
    assert sel["cut_short"] == 2            # truncated TMFMT='AN' in 6174
    assert sel["cut_not_fgs3"] == 44        # 8526 obsets 02/03 are FGS1r
    assert sel["cut_not_m35"] == 7          # UPGREN69 visit f60506, Dec +85
    assert gates["n"] == 2629               # exposures with a FineLock median
    assert gates["gate_id_disagree"] == 39  # commanded vs measured identification
    assert gates["gate_gaia_orphan"] == 0
    assert gates["gate_no_motion"] == 221
    assert 450 < gates["gate_ruwe"] < 580   # RUWE > 1.4, or an environment solution
    assert gates["used"] == 1856


@needs_ltstab
def test_dva_must_be_applied_to_the_1990s_fgs3_series(built):
    """The pre-2001 apply_dva=False rule is wrong here (measured on 4765)."""
    from picklefgs import crossmatch as cm

    mod, _, _ = built
    gaia = cm.load_gaia_catalog(GAIA)
    rows, _ = mod.select(mod.survey(mod.RAW))
    recs, _ = mod.visit_records([r for r in rows if r["obs"][:4] == "f18y"], gaia)
    out = {}
    for dva in (False, True):
        ds = fd.build_fit_dataset(recs, gaia, apply_dva=dva)
        msep = np.array([np.inf if r.matched_sep is None else r.matched_sep for r in recs])
        ds.use &= (msep <= 3.0) & fd.reference_ok(ds, 1.4)
        cur, groups = mod.clip_and_compact(ds, drift=1)
        kw = dict(drift=1, ss_params=True, ss_groups=groups)
        fit = fd.fit_instrument(cur, mask=np.ones(len(cur), bool), **kw)
        cvx, cvy = fd.cross_validate_by_star(cur, **kw)
        ok = np.isfinite(cvx)
        out[dva] = (fit.rms_mas, (_rms(cvx[ok]) * 1e3, _rms(cvy[ok]) * 1e3))
    # measured fit 4.52/3.01 -> 3.15/2.47, CV 6.23/4.45 -> 4.22/3.66
    for axis in range(2):
        assert out[True][0][axis] < 0.9 * out[False][0][axis]
        assert out[True][1][axis] < 0.9 * out[False][1][axis]
    assert out[True][1][0] < 5.0 and out[True][1][1] < 4.3


@pytest.fixture(scope="module")
def eras(built):
    mod, joint, _ = built
    out = []
    for e in range(len(mod.ERA_BOUNDS) - 1):
        cur, groups = mod.clip_and_compact(mod.era_dataset(joint, e), drift=1)
        out.append(mod.fit_era(cur, groups, drift=1) | {"ds": cur, "groups": groups})
    return mod, out


@needs_ltstab
def test_era_fits_and_held_out_calibration(eras):
    """The accepted two-era model: fit rms, CV and the held-out chi2red."""
    mod, res = eras
    assert mod.ERA_BOUNDS == (1993.0, 1995.9130, 2001.0)

    shape = [(932, 46, 64, 23), (777, 39, 53, 25)]
    fit_b = [(2.57, 2.25), (2.87, 1.83)]
    cv_b = [(3.96, 3.60), (5.03, 3.04)]
    chi2_b = [((1.0, 1.65), (1.2, 1.95)), ((1.25, 2.1), (1.1, 1.8))]
    for e, r in enumerate(res):
        ds = r["ds"]
        n, n_orb, n_star, n_grp = shape[e]
        assert abs(len(ds) - n) <= 15
        assert ds.n_orbits == n_orb and ds.n_stars == n_star
        assert int(r["groups"].max()) + 1 == n_grp
        for axis in range(2):
            assert r["fit"].rms_mas[axis] < 1.25 * fit_b[e][axis]
        ok = np.isfinite(r["cvx"])
        cv = (_rms(r["cvx"][ok]) * 1e3, _rms(r["cvy"][ok]) * 1e3)
        for axis in range(2):
            assert cv[axis] < 1.2 * cv_b[e][axis]
        chi2 = (float(np.mean((r["cvx"][ok] / r["sgx"][ok]) ** 2)),
                float(np.mean((r["cvy"][ok] / r["sgy"][ok]) ** 2)))
        for axis in range(2):
            lo, hi = chi2_b[e][axis]
            assert lo < chi2[axis] < hi, (e, axis, chi2)


@needs_ltstab
def test_the_excess_is_the_outer_pickle_edge(eras):
    """Era 1's x chi2red > 1.45 is a radial extrapolation effect, not a tail.

    Leave-one-star-out removes the only sampler of the field near r ~ 800",
    where the quintic OFAD is then extrapolated; inside r < 780" both eras
    are calibrated.  Locking this makes the limitation explicit for consumers.
    """
    _, res = eras
    for r in res:
        ok = np.isfinite(r["cvx"])
        rr = np.hypot(r["ds"].x, r["ds"].y)
        inner = ok & (rr < 780.0)
        outer = ok & (rr >= 780.0)
        c_in = float(np.mean((r["cvx"][inner] / r["sgx"][inner]) ** 2))
        c_out = float(np.mean((r["cvx"][outer] / r["sgx"][outer]) ** 2))
        assert 0.85 < c_in < 1.75
        assert c_out > c_in                  # measured 2.0-2.6 / 2.2-3.0


@needs_ltstab
def test_sm2_is_not_an_ofad_breakpoint(eras):
    """Splitting era 1 at SM2 (1997.13) buys no held-out accuracy.

    McA02's own verdict (spec/03 §5: FGS3 stable across SM2 at 0.965 mas);
    the split adds 26 parameters for no real gain.
    """
    mod, res = eras
    ds = res[1]["ds"]
    ok = np.isfinite(res[1]["cvx"])
    whole = _rms(res[1]["cvx"][ok]) * 1e3

    parts, ns = [], []
    for lo, hi in ((0.0, 1997.13), (1997.13, 9999.0)):
        orbs, oj = mod.orbit_jyear(ds)
        keep = set(orbs[(oj >= lo) & (oj < hi)])
        sub = fd.subset_dataset(ds, np.array([o in keep for o in ds.orbit_id]))
        groups = mod.epoch_groups(mod.orbit_jyear(sub)[1])
        cvx, _ = fd.cross_validate_by_star(sub, drift=1, ss_params=True, ss_groups=groups)
        ok_s = np.isfinite(cvx)
        parts.append(_rms(cvx[ok_s]) * 1e3)
        ns.append(int(ok_s.sum()))
    split = float(np.sqrt(np.average(np.square(parts), weights=ns)))
    # the extra breakpoint buys no held-out accuracy worth its 26 parameters
    assert split > 0.95 * whole, (whole, parts)
