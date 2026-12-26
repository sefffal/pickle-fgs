"""Proposal-8897 end-to-end acceptance: the second M35 proposal, a
generalization of the plate-solve and dejitter chain to multi-epoch data.

8897 is a four-epoch LTSTAB series (2001-08-16, 2001-10-18, 2001-12-20,
2002-04-20; one ~39-min orbit of ~35 POS exposures each), FGS1r astrometer,
F583W, 7-channel Layout A, PCS-era flag words -- same instrument/filter/mode
as 8469 but multi-epoch, and with one guider *parked* (0x30480000) in every
orbit (the single-FineLock-guider mode 8469 showed only in 3/12 orbits).
Epochs 1-3 repeat the same pointing (roll ~269 deg); epoch 4 is flipped
(roll 90.8 deg, stars land at different pickle positions).

Measured verdicts locked below (bounds sit ~30% above measured values):

* cross-match: 141/141 exposures, 32 unique targets (31 shared with 8469's
  65), alignment offset (-10.08, +6.61)" vs 8469's (-9.66, +7.19)";
* DVA is *present* in 8897 (all four epochs, including pre-Sept-2001 Aug
  2001): regressing the no-DVA drift=2 residuals on the model-orthogonal
  component of the predicted DVA shift gives slope -0.82 +/- 0.08 (x, ~-1 =
  fully present) -- unlike Dec-2000 8469 where applying DVA degrades the
  solve.  The onboard-compensation change therefore falls between Dec 2000
  and Aug 2001, i.e. *earlier* than calfgsA's post-Sept-2001 rule
  (spec/04 section 2.1); ``apply_dva=True`` is the 8897 default;
* solve (RUWE < 1.4 -> 119 exposures, zero 4-sigma outliers, drift=2,
  33 params/axis): fit rms 1.85/1.57 mas, leave-one-star-out CV
  3.67/3.67 mas, sigma_sys 2.16/1.84 mas;
* sigma_sys generalization: 8469's per-acquisition x floor (3.28 mas) is
  NOT an instrument constant -- 8897 sits at 2.16 mas;
* held-out chi2red 1.48/1.78: the white per-exposure error model
  under-covers on multi-epoch data.  Cause is a star-level systematic
  (between-star 2.69/3.24 mas vs 1.02/0.81 noise-predicted) that
  *anticorrelates in x* (-0.44) between the flipped epoch 4 and epochs 1-3
  -- odd-parity unmodeled field structure, not star-intrinsic effects
  (the spec/06 R6 correlated component, deferred to the joint fit);
* intra-orbit drift terms are essential here: without them y CV is
  13.1 mas (vs 3.67); drift=1 vs 2 is a wash (x 3.55/3.67, y 3.69/3.67);
* orbit jackknife: epoch 4 pulls the shared OFAD by 1.73/1.47 mas (others
  0.26-0.44) -- OFAD/geometry temporal evolution over the 8-month span;
* the x-only Fourier term remains unidentifiable even with the 180-deg
  flip (two distinct orientations): CV x 3.67 -> 8.57 mas, |coeffs| up to
  ~1900"; per-epoch delta-rho_A/delta-kappa_A still worsen CV
  (3.67/3.67 -> 4.02/4.74) at ~30 exposures/epoch.
"""

import numpy as np
import pytest

from picklefgs import fitdata as fd

from conftest import needs_8897

pytestmark = needs_8897

EPOCHS = ["f6iy01", "f6iy02", "f6iy03", "f6iy04"]


def _rms(a):
    return float(np.sqrt(np.nanmean(np.square(a))))


@pytest.fixture(scope="module")
def solve8897(match8897):
    gaia, pass2 = match8897
    ds = fd.build_fit_dataset(pass2, gaia, apply_dva=True)
    ds.use &= fd.reference_ok(ds, 1.4)
    mask = fd.clip_outliers(ds, nsigma=4.0, drift=2)
    ds.use = mask.copy()
    return gaia, pass2, ds, mask


def test_8897_crossmatch_and_census(match8897):
    gaia, pass2 = match8897
    assert len(pass2) == 138  # three more never settle on their star
    orbits = {r.median.rootname[:6].lower() for r in pass2}
    assert orbits == set(EPOCHS)
    assert all(r.median.fgs == 1 for r in pass2)

    # every target maps to exactly one Gaia source and no source is shared
    targ2src, src2targ = {}, {}
    for r in pass2:
        idx = r.matched_index if r.matched_index is not None else r.nn_index
        sid = int(gaia["source_id"][idx])
        t = r.median.target_id
        assert targ2src.setdefault(t, sid) == sid
        assert src2targ.setdefault(sid, t) == t
    assert len(targ2src) == 32

    # first-cut FGS1r alignment offset, consistent with 8469's (-9.66, +7.19)
    dx = np.median([r.dx_arcsec for r in pass2])
    dy = np.median([r.dy_arcsec for r in pass2])
    assert abs(dx - (-10.08)) < 0.5 and abs(dy - 6.61) < 0.5


def test_8897_dva_signal_present(match8897, solve8897):
    """The measured DVA-era determination (module docstring): the predicted
    differential-aberration shift is present in the no-DVA residuals of all
    four epochs -- including Aug 2001, before calfgsA's Sept-2001 cutover."""
    gaia, pass2 = match8897
    ds0 = fd.build_fit_dataset(pass2, gaia, apply_dva=False)
    ds1 = fd.build_fit_dataset(pass2, gaia, apply_dva=True)
    ds0.use &= fd.reference_ok(ds0, 1.4)
    mask = fd.clip_outliers(ds0, nsigma=4.0, drift=2)

    dc = ds0.x - ds1.x  # predicted DVA shift, x [arcsec]
    fit0 = fd.fit_instrument(ds0, mask=mask, drift=2)
    xh, _ = fd.predict(fit0, ds0, mask)
    res = ds0.xi[mask] - xh
    rows = fd._fit_design_rows(fit0, ds0, mask)

    coef, *_ = np.linalg.lstsq(rows[0], dc[mask], rcond=None)
    dperp = dc[mask] - rows[0] @ coef
    assert dperp.std() * 1e3 > 1.5  # model-orthogonal shift is testable (2.15 mas)
    slope = (dperp @ res) / (dperp @ dperp)
    se = np.sqrt(
        ((res - slope * dperp) @ (res - slope * dperp))
        / (res.size - 2)
        / (dperp @ dperp)
    )
    assert slope < -0.5 and abs(slope) < 1.3  # measured -0.82 +/- 0.08
    assert se < 0.15

    # per-epoch: present in the pre-Sept-2001 epoch too (measured -0.71 +/- 0.16)
    oid = ds0.orbit_id[mask]
    d1, r1 = dperp[oid == "f6iy01"], res[oid == "f6iy01"]
    assert (d1 @ r1) / (d1 @ d1) < -0.3

    # and the DVA solve wins where it counts: x fit + CV
    fit1 = fd.fit_instrument(ds1, mask=mask, drift=2)
    assert fit1.rms_mas[0] < fit0.rms_mas[0] - 0.3  # measured 1.85 vs 2.52


def test_8897_solve_and_error_model(solve8897):
    gaia, pass2, ds, mask = solve8897
    assert int(mask.sum()) == 112  # of 141: the reference rule of docs/calibration.md

    fit = fd.fit_instrument(ds, mask=mask, drift=2)
    assert fit.rms_mas[0] < 2.4 and fit.rms_mas[1] < 2.1  # measured 1.85/1.57

    ssys = fd.sigma_sys(fit, ds) * 1e3
    # x floor well below 8469's 3.28 mas -- the per-acquisition x excess is
    # not an instrument constant
    assert 1.6 < ssys[0] < 2.8 and 1.3 < ssys[1] < 2.4  # measured 2.16/1.84

    cvx, cvy, sgx, sgy = fd.cross_validate_by_star(ds, drift=2, errors=True)
    ok = np.isfinite(cvx)
    cv = (_rms(cvx[ok]) * 1e3, _rms(cvy[ok]) * 1e3)
    assert cv[0] < 4.8 and cv[1] < 6.2  # measured 3.62/4.90

    # held-out chi2: the white model under-covers on multi-epoch data
    chi2x = float(np.mean((cvx[ok] / sgx[ok]) ** 2))
    chi2y = float(np.mean((cvy[ok] / sgy[ok]) ** 2))
    assert 1.0 < chi2x < 2.3 and 1.2 < chi2y < 3.0

    # cause: star-level systematic beyond noise (between-star decomposition)
    bx, by, wx, wy, npers = [], [], [], [], []
    for s in np.unique(ds.star[ok]):
        sel = ok & (ds.star == s)
        if sel.sum() < 2:
            continue
        bx.append(cvx[sel].mean())
        by.append(cvy[sel].mean())
        wx.extend(cvx[sel] - cvx[sel].mean())
        wy.extend(cvy[sel] - cvy[sel].mean())
        npers.append(sel.sum())
    nbar = np.mean(npers)
    for b, w in ((bx, wx), (by, wy)):
        assert np.std(b) > 1.8 * np.std(w) / np.sqrt(nbar)  # measured 2.6-4.0x

    # orbit jackknife: the flipped Apr-2002 epoch dominates the OFAD pull
    jk = fd.jackknife_orbits(ds, mask=mask, drift=2) * 1e3
    assert jk.shape == (4, 2)
    assert int(np.argmax(jk.max(axis=1))) == 3  # epoch f6iy04
    assert 1.0 < jk.max() < 2.6  # measured 1.73
    assert np.median(jk) < 0.8  # measured ~0.34


def test_8897_model_variants(solve8897):
    """Drift terms are essential; Fourier and per-epoch SSE offsets still lose."""
    gaia, pass2, ds, mask = solve8897

    cvx, cvy = fd.cross_validate_by_star(ds, drift=2)
    ok = np.isfinite(cvx)
    cv = (_rms(cvx[ok]) * 1e3, _rms(cvy[ok]) * 1e3)

    cvx0, cvy0 = fd.cross_validate_by_star(ds)
    ok0 = np.isfinite(cvx0)
    assert _rms(cvy0[ok0]) * 1e3 > 2.5 * cv[1]  # measured 13.08 vs 3.67

    cvxf, _ = fd.cross_validate_by_star(ds, drift=2, fourier=True)
    okf = np.isfinite(cvxf)
    assert _rms(cvxf[okf]) * 1e3 > cv[0] + 2.0  # measured 8.57 vs 3.67

    cvxs, cvys = fd.cross_validate_by_star(ds, drift=2, ss_params=True)
    oks = np.isfinite(cvxs)
    # no consistent gain: x improves a little, y gets worse
    assert _rms(cvxs[oks]) * 1e3 > cv[0] - 1.0
    assert _rms(cvys[oks]) * 1e3 > cv[1] - 0.1
