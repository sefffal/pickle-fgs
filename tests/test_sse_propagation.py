"""SSE calibration-uncertainty propagation.

* sse_gp reproduces the measured hyperparameters and calibrated LOO.
* science.sse_design (the analytic linear response of target normal points
  to per-orbit SSE errors) matches an end-to-end re-reduction with the SSE
  bumped in one orbit (frozen masks: clip off), on a real field.
"""

import dataclasses
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

from picklefgs import science as sc
from picklefgs import sse_gp
from picklefgs.crossmatch import load_gaia_catalog

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "products/fgs1r_model.npz"


@pytest.mark.skipif(not MODEL.is_file(), reason="model not built")
def test_gp_hyper_and_loo():
    m = sc.FrozenModel.load(MODEL)
    t = np.asarray(m.sse_epoch_jyear)
    y = np.asarray(m.sse_offsets_deg) * 1e3
    inner = (t > t.min()) & (t < t.max())
    for ax, (amp_lo, amp_hi, w_lo, w_hi, rms_max) in enumerate(
            ((0.08, 0.3, 0.06, 0.13, 0.13), (1.0, 8.0, 0.5, 0.8, 0.80))):
        hyp = sse_gp.fit_hyper(t, y[:, ax])
        assert amp_lo < hyp[0] < amp_hi and w_lo < hyp[2] < w_hi
        e, z = [], []
        for i in range(t.size):
            k = np.arange(t.size) != i
            mu, v = sse_gp.posterior(t[k], y[k, ax], hyp, t[i])
            e.append(y[i, ax] - mu[0])
            z.append(e[-1] / np.sqrt(v[0, 0] + hyp[2] ** 2))
        e, z = np.array(e)[inner], np.array(z)[inner]
        assert np.sqrt(np.mean(e**2)) < rms_max
        assert 0.8 < z.std() < 1.25
    g = dataclasses.replace(m, sse_mode="gp", sse_propagate=True)
    c = g.ss_cov([2004.5, 2004.6, 2012.0])
    assert c.shape == (2, 3, 3) and np.all(np.linalg.eigvalsh(c) > -1e-15)
    assert c[1, 2, 2] > 10 * c[1, 0, 0]  # extrapolation inflates


class _Bumped(sc.FrozenModel):
    """FrozenModel with +eps [deg] on one SSE axis inside one time window."""

    def ss_at(self, jyear_tdb, allow_extrapolation=False):
        out = super().ss_at(jyear_tdb, allow_extrapolation)
        t = np.atleast_1d(np.asarray(jyear_tdb, float))
        lo, hi, ax, eps = self._bump
        out[(t >= lo) & (t <= hi), ax] += eps
        return out


def _load_harness():
    spec = importlib.util.spec_from_file_location("vf", REPO / "scripts/validate_field.py")
    vf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vf)
    return vf


@pytest.mark.skipif(not MODEL.is_file(), reason="model not built")
def test_sse_design_matches_rereduction():
    vf = _load_harness()
    cfg = vf.load_config()
    entry = next(e for e in cfg["entries"] if e["field"] == "ru_peg")
    raw = vf.raw_dir(entry)
    if not raw.is_dir():
        pytest.skip("RU Peg raw data not present")
    warnings.simplefilter("ignore")
    gaia = load_gaia_catalog(REPO / "products/gaia_dr4_ru_peg.fits")
    exps = vf.census(entry["field"], raw)
    exps, _ = vf.assign_roles(exps, entry, cfg)
    model = dataclasses.replace(sc.FrozenModel.load(MODEL), sse_mode="gp")
    kw = dict(drift=1, ruwe_max=2.5, clip_nsigma=None, star_offset_prior_mas=2.0)
    f0 = sc.reduce_field(exps, gaia, model, **kw)
    rows = f0.role == "target"
    white2, _ = sc._error_components(f0, rows)
    d, orbs, t_orb = sc.sse_design(f0, rows, white2)
    from astropy.time import Time

    from picklefgs import refframe

    ds = f0.ds
    eps = 1e-3  # deg = 1 mdeg (~50 mas row displacement, ~99% plate-absorbed)
    # hold the white-noise weights at the reference solve's (fixed-weight
    # linear response, which is what sse_design computes)
    orig = sc._fit_plates_with_offsets
    sw0 = f0.star_offsets.sigma_w_cov.copy()

    def fixed(*a, **k):
        k["sigma_w_fixed"] = sw0
        return orig(*a, **k)

    checked = 0
    for k in (0, orbs.size // 2):
        o = orbs[k]
        jy = refframe.jyear_tdb(Time(ds.time_mjd_utc[ds.orbit == o], format="mjd", scale="utc"))
        for ax in (0, 1):
            fields = {f.name: getattr(model, f.name) for f in dataclasses.fields(model)}
            bm = _Bumped(**fields)
            object.__setattr__(bm, "_bump", (jy.min() - 1e-6, jy.max() + 1e-6, ax, eps))
            sc._fit_plates_with_offsets = fixed
            try:
                f1 = sc.reduce_field(exps, gaia, bm, **kw)
                fz = sc.reduce_field(exps, gaia, model, **kw)  # same weights, no bump
            finally:
                sc._fit_plates_with_offsets = orig
            assert np.array_equal(f1.ds.use, f0.ds.use)
            np1 = sc.target_normal_points(f1, f1.role == "target")
            npz = sc.target_normal_points(fz, fz.role == "target")
            got = (np1.xi - npz.xi).ravel()  # arcsec
            want = d[:, 2 * k + ax] * eps
            scale = np.abs(want).max()
            assert scale > 1e-7  # the column is not trivially zero
            assert np.allclose(got, want, rtol=0, atol=1e-3 * scale), (k, ax, scale)
            checked += 1
    assert checked == 4


@pytest.mark.skipif(not MODEL.is_file(), reason="model not built")
def test_gp_grid_marginalization():
    """Length-scale-marginalized posterior (sse_gp_grid pinned in the model file):
    weights normalized; mixture sd >= the ML-point sd in the 2002.3-2003.9
    LTSTAB gap (hyperparameter uncertainty only adds), and the production
    loader (fgs1r_select) uses the mixture with propagation on."""
    from picklefgs import fgs1r_select as fs

    m = sc.FrozenModel.load(MODEL)
    assert m.sse_gp_grid is not None and m.sse_gp_grid.shape[0] == 2
    assert np.allclose(m.sse_gp_grid[:, :, 0].sum(axis=1), 1.0)
    mix = dataclasses.replace(m, sse_mode="gp")
    pt = dataclasses.replace(m, sse_mode="gp", sse_gp_grid=None)
    tq = np.array([2002.8, 2003.3])
    s_mix = np.sqrt(np.diagonal(mix.ss_cov(tq), axis1=1, axis2=2))
    s_pt = np.sqrt(np.diagonal(pt.ss_cov(tq), axis1=1, axis2=2))
    assert np.all(s_mix >= 0.99 * s_pt) and s_mix[1].max() > 1.1 * s_pt[1].max()
    import os

    old = {k: os.environ.get(k) for k in ("PICKLEFGS_SSE_MODE",
                                          "PICKLEFGS_SSE_PROPAGATE")}
    try:
        os.environ.update(PICKLEFGS_SSE_MODE="gp",
                          PICKLEFGS_SSE_PROPAGATE="1")
        d = fs.load()
        assert d.sse_mode == "gp" and d.sse_propagate and d.sse_gp_grid is not None
        assert fs.label() == "gp" and fs.tag().startswith("_gp_")
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
