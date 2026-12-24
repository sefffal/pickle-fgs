"""K1/WalkDown S-curve centroid-shift correction (picklefgs.walkdown).

Fast tests exercise the phase mask and the full shift machinery on a
synthetic acquisition with an injected S-curve, PMT imbalance (DIFF) and a
known achieved-null offset.  The data-gated acceptance test computes the
correction for all of proposal 8469 from each exposure's own telemetry and
locks the measured verdict.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from conftest import OFAD_RAW, needs_ofad

from picklefgs import dejitter as dj
from picklefgs import fitdata as fd
from picklefgs import geometry, io
from picklefgs import walkdown as wk

TRACK = dj.TRACKING_BITS | dj.FLAG_PCS  # 0x30880000
WD_WORD = dj.FLAG_FL | dj.FLAG_SP | dj.FLAG_PCS  # FL without DV = WalkDown
SLEW_WORD = dj.FLAG_SSM | dj.FLAG_PCS


def test_walkdown_mask_semantics():
    """FL & ~DV, era-independent, sentinel-safe."""
    words = [
        WD_WORD,                        # WalkDown (2000-era)
        dj.FLAG_FL | dj.FLAG_SP,        # WalkDown (1993-era, no PCS)
        TRACK,                          # FineLock tracking: DV set -> excluded
        SLEW_WORD,                      # slew: no FL
        io.FILL_SENTINEL,
        io.END_OF_DATA_SENTINEL,
    ]
    n = 6 * len(words)
    flags = np.full(n, io.FILL_SENTINEL, dtype=np.int64)
    flags[: len(words)] = words
    ch = np.full(n, 100, dtype=np.int64)
    f = io.FgsFile(
        path=Path("<synthetic>"), rootname="fsyn0101m", fgs_no=1,
        astrometer_fgs=1, mode="POSITION", header=fits.Header(),
        channels={"PMTXA": ch, "PMTXB": ch, "PMTYA": ch, "PMTYB": ch,
                  "SSENCA": ch, "SSENCB": ch, "FLAGS": flags},
        time_sec=0.025 * np.arange(n),
    )
    expect = np.repeat([True, True, False, False, False, False], 6)
    assert np.array_equal(wk.walkdown_mask(f), expect)


def _scurve(d, s, dpk=0.025, dzero=0.060):
    """Synthetic S-curve: slope ``s`` inside |d|<=dpk, linear decay to 0 at
    dzero, 0 beyond (plateau)."""
    d = np.asarray(d, dtype=float)
    lobe = s * dpk * np.sign(d) * np.clip((dzero - np.abs(d)) / (dzero - dpk), 0.0, 1.0)
    return np.where(np.abs(d) <= dpk, s * d, lobe)


def synth_acquisition(
    delta_x=0.002,
    delta_y=-0.0015,
    slope_x=-15.0,
    slope_y=-25.0,
    diff_x=0.02,
    diff_y=-0.09,
    total=20000.0,
    n_slew=4,
    n_wd=40,
    n_fl=20,
):
    """Synthetic FGS1 astrometer file with a full acquisition ladder.

    The WalkDown approaches the fringe null (xn, yn) linearly from
    (+0.4, +0.5) arcsec with a -0.025 arcsec overshoot; FineLock then locks
    at (xn + delta_x, yn + delta_y) -- the achieved-null offset the K1
    machinery must recover.  PMT counts realize frac = DIFF + S(d) about the
    background-subtracted total, evaluated at the positions actually
    encoded (counts are rounded), so the machinery's inputs are exactly
    self-consistent.
    """
    xn, yn = (float(v) for v in geometry.ss_to_xy(1_000_000, 1_200_000, 1))
    words = [SLEW_WORD] * n_slew + [WD_WORD] * n_wd + [TRACK] * n_fl
    n = 6 * len(words)
    i_wd = np.arange(6 * n_slew, 6 * (n_slew + n_wd))
    i_fl = np.arange(6 * (n_slew + n_wd), n)

    x = np.full(n, xn + 1.0)  # slew: parked far off the fringe
    y = np.full(n, yn + 1.0)
    frac_path = np.linspace(0.0, 1.0, i_wd.size)
    x[i_wd] = xn + 0.4 + (-0.025 - 0.4) * frac_path
    y[i_wd] = yn + 0.5 + (-0.025 - 0.5) * frac_path
    x[i_fl] = xn + delta_x
    y[i_fl] = yn + delta_y

    ca, cb = geometry.xy_to_ss(x, y, 1)
    ca = np.round(ca).astype(np.int64)
    cb = np.round(cb).astype(np.int64)
    xr, yr = geometry.ss_to_xy(ca, cb, 1)  # positions as actually encoded

    bg = wk.BACKGROUND_DEFAULTS[1]
    fx = diff_x + _scurve(xr - xn, slope_x)
    fy = diff_y + _scurve(yr - yn, slope_y)
    pmtxa = np.round(total * (1 + fx) / 2 + bg[0]).astype(np.int64)
    pmtxb = np.round(total * (1 - fx) / 2 + bg[1]).astype(np.int64)
    pmtya = np.round(total * (1 + fy) / 2 + bg[2]).astype(np.int64)
    pmtyb = np.round(total * (1 - fy) / 2 + bg[3]).astype(np.int64)

    flags = np.full(n, io.FILL_SENTINEL, dtype=np.int64)
    flags[: len(words)] = words
    ast = io.FgsFile(
        path=Path("<synthetic>"), rootname="fsyn0101m", fgs_no=1,
        astrometer_fgs=1, mode="POSITION", header=fits.Header(),
        channels={"PMTXA": pmtxa, "PMTXB": pmtxb, "PMTYA": pmtya,
                  "PMTYB": pmtyb, "SSENCA": ca, "SSENCB": cb, "FLAGS": flags},
        time_sec=0.025 * np.arange(n),
    )
    # the offsets as actually encoded (count rounding quantizes the lock
    # position at the ~0.3-0.6 mas/count level) -- the machinery's truth
    return ast, float(xr[i_fl[0]] - xn), float(yr[i_fl[0]] - yn)


def test_synthetic_shift_recovery():
    """End-to-end: injected slope, DIFF bias and achieved-null offset are
    recovered from the telemetry alone (no knowledge of the true null)."""
    ast, delta_x, delta_y = synth_acquisition(delta_x=0.002, delta_y=-0.0015)
    # count rounding keeps the realized lock offset near the commanded one
    assert delta_x == pytest.approx(0.002, abs=1e-3)
    assert delta_y == pytest.approx(-0.0015, abs=1e-3)
    ws = wk.exposure_walkdown_shift(ast, min_samples=50)
    assert ws is not None
    assert ws.n_fl == 120 and ws.n_wd == 240
    assert ws.n_far_x >= 100 and ws.n_far_y >= 100

    # plateau fractions = the injected PMT imbalance (count-rounding noise
    # ~1/total per sample, averaged down over the far samples)
    assert ws.frac_wd_x == pytest.approx(0.02, abs=3e-4)
    assert ws.frac_wd_y == pytest.approx(-0.09, abs=3e-4)
    # achieved-null fractions sit slope*delta above the plateau
    assert ws.dfrac_x == pytest.approx(-15.0 * delta_x, rel=0.02)
    assert ws.dfrac_y == pytest.approx(-25.0 * delta_y, rel=0.02)
    # own-WalkDown slopes recovered inside the linear region
    assert ws.slope_x == pytest.approx(-15.0, rel=0.05)
    assert ws.slope_y == pytest.approx(-25.0, rel=0.05)
    # the point of it all: shift == realized achieved-null offset, both axes
    assert ws.shift_x == pytest.approx(delta_x, abs=2e-5)
    assert ws.shift_y == pytest.approx(delta_y, abs=2e-5)
    assert 0 < ws.shift_err_x < 0.001 and 0 < ws.shift_err_y < 0.001
    # brightness diagnostic: background-subtracted total
    assert ws.sum_x == pytest.approx(20000.0, rel=0.001)

    # zero injected offset -> zero shift (machinery introduces no bias
    # beyond the encoder quantization of the lock point itself)
    ast0, dx0, dy0 = synth_acquisition(delta_x=0.0, delta_y=0.0)
    ws0 = wk.exposure_walkdown_shift(ast0, min_samples=50)
    assert ws0.shift_x == pytest.approx(dx0, abs=2e-5)
    assert ws0.shift_y == pytest.approx(dy0, abs=2e-5)


def test_pooled_slope_and_fill():
    """Pooled per-exposure-intercept slope fit + fallback shift filling."""
    rng = np.random.default_rng(11)
    s_true = -20.0
    chunks = []
    for k in range(30):
        d = rng.uniform(0.003, 0.020, size=4) * rng.choice([-1, 1], size=4)
        f = 0.05 * k + s_true * d + rng.normal(0, 1e-3, size=4)  # per-exposure offset
        chunks.append((d, f))
    s, err, n = wk._pooled_slope(chunks)
    assert n == 120
    assert s == pytest.approx(s_true, rel=0.02)
    assert 0 < err < 1.0

    # fill_slopes: own slope wins where finite, pooled slope elsewhere
    def _ws(dfrac_x, dfrac_y, slope_x, slope_y):
        nan = float("nan")
        return wk.WalkdownShift(
            rootname="r", frac_fl_x=nan, frac_fl_y=nan, frac_wd_x=nan,
            frac_wd_y=nan, dfrac_x=dfrac_x, dfrac_y=dfrac_y, dfrac_err_x=nan,
            dfrac_err_y=nan, slope_x=slope_x, slope_y=slope_y,
            slope_err_x=nan, slope_err_y=nan, shift_x=nan, shift_y=nan,
            shift_err_x=nan, shift_err_y=nan, sum_x=nan, sum_y=nan,
            n_fl=0, n_wd=0, n_far_x=0, n_far_y=0, n_slope_x=0, n_slope_y=0,
        )

    wt = wk.WalkdownTable(
        shifts={
            "a": _ws(-0.01, 0.02, -10.0, float("nan")),
            "b": _ws(0.03, float("nan"), float("nan"), float("nan")),
        },
        pooled_slope=np.array([-20.0, -25.0]),
        pooled_slope_err=np.array([0.1, 0.5]),
        pooled_n=np.array([100, 50]),
    )
    filled = wk.fill_slopes(wt)
    assert filled["a"][0] == pytest.approx(-0.01 / -10.0)  # own slope
    assert filled["a"][1] == pytest.approx(0.02 / -25.0)  # pooled fallback
    assert filled["b"][0] == pytest.approx(0.03 / -20.0)
    assert np.isnan(filled["b"][1])  # no dfrac -> no shift

    al = wk.align_walkdown(np.array(["a", "zzz"]), wt)
    assert al["dfrac_x"][0] == pytest.approx(-0.01)
    assert al["shift_filled_y"][0] == pytest.approx(0.02 / -25.0)
    assert np.isnan(al["dfrac_x"][1]) and np.isnan(al["shift_filled_x"][1])


@needs_ofad
def test_8469_walkdown_shift_verdict(match8469):
    """The K1/WalkDown correction measured from each
    exposure's own telemetry, and its verdict against the 3.3 mas
    per-acquisition white x floor (spec/05 (d))."""
    import copy

    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    ds.use &= fd.reference_ok(ds, 1.4)
    mask = fd.clip_outliers(ds, nsigma=4.0, drift=2)

    wt = wk.walkdown_table(OFAD_RAW)
    assert len(wt.shifts) == 420  # every exposure has FL + WalkDown phases

    # the S-curve is real and measurable: pooled slopes are sharp, negative,
    # and |K1| = |1/slope| sits in the calfgsA table ballpark (0.02-0.04
    # arcsec; ours are jitter-smeared, so shallower slope / larger K1)
    print(f"\npooled slope x {wt.pooled_slope[0]:+.2f}+-{wt.pooled_slope_err[0]:.2f}"
          f" (n={wt.pooled_n[0]}), y {wt.pooled_slope[1]:+.2f}+-"
          f"{wt.pooled_slope_err[1]:.2f} (n={wt.pooled_n[1]})")
    assert -21.0 < wt.pooled_slope[0] < -14.0  # measured -17.60 +- 0.15
    assert -32.0 < wt.pooled_slope[1] < -20.0  # measured -26.16 +- 0.80
    assert wt.pooled_slope_err[0] < 0.3 and wt.pooled_slope_err[1] < 1.5
    assert wt.pooled_n[0] > 20000  # x approach is slow: rich slope coverage
    assert 500 < wt.pooled_n[1] < 2000  # y approach is fast: sparse

    # per-exposure slope coverage: x nearly always own-fittable, y never
    # (3-5 near-null samples per exposure -> pooled fallback is the y path)
    sx = np.array([w.slope_x for w in wt.shifts.values()])
    sy = np.array([w.slope_y for w in wt.shifts.values()])
    assert np.isfinite(sx).sum() > 350  # measured 402/420
    assert np.isfinite(sy).sum() < 20  # measured 3/420

    al = wk.align_walkdown(ds.rootname, wt)
    shx, shy = al["shift_filled_x"], al["shift_filled_y"]
    rows = mask & np.isfinite(shx) & np.isfinite(shy)
    assert int(rows.sum()) == int(mask.sum()) == 298  # full coverage

    # the correction is sub-mas: an order of magnitude below the validated
    # sigma_sys = 3.28/1.98 mas white floor it was hypothesized to explain
    dfx = al["dfrac_x"][rows]
    dex = al["dfrac_err_x"][rows]
    stats = {
        "dfrac_x_med": float(np.median(dfx)),
        "dfrac_x_rms": float(np.std(dfx)),
        "dfrac_x_err": float(np.median(dex)),
        "shx_med": float(np.median(shx[rows])) * 1e3,
        "shx_rms": float(np.std(shx[rows])) * 1e3,
        "shy_med": float(np.median(shy[rows])) * 1e3,
        "shy_rms": float(np.std(shy[rows])) * 1e3,
    }
    print("shift stats:", {k: round(v, 4) for k, v in stats.items()})
    assert -0.02 < stats["dfrac_x_med"] < -0.005  # measured -0.0104
    assert stats["dfrac_x_rms"] < 0.02  # measured 0.0129 (err 0.0066)
    assert 0.2 < stats["shx_med"] < 0.9 and stats["shx_rms"] < 1.2  # +0.52, 0.79
    assert -0.7 < stats["shy_med"] < -0.2 and stats["shy_rms"] < 0.8  # -0.41, 0.48

    # verdict 1 -- residual regression: if achieved-null offsets propagated
    # into the medians, res = predict - Gaia would track shift with unit
    # coefficient (~0.77 after in-sample parameter absorption, 73/319
    # params/axis); measured +0.089 +- 0.205 -> excluded
    sub = fd.subset_dataset(ds, rows)
    shx_s, shy_s = shx[rows], shy[rows]
    fit = fd.fit_instrument(sub, drift=2)
    px, py = fd.predict(fit, sub)
    res_x, res_y = px - sub.xi, py - sub.eta
    coefs = {}
    for name, res, pred in (
        ("shift_x", res_x, shx_s),
        ("shift_y", res_y, shy_s),
        ("dfrac_x", res_x, al["dfrac_x"][rows]),
        ("dfrac_y", res_y, al["dfrac_y"][rows]),
    ):
        a = np.column_stack([np.ones(res.size), pred])
        c, *_ = np.linalg.lstsq(a, res, rcond=None)
        r = res - a @ c
        se = float(np.sqrt(
            (np.linalg.inv(a.T @ a) * np.sum(r**2) / (res.size - 2))[1, 1]
        ))
        coefs[name] = (float(c[1]), se)
        print(f"res ~ {name}: coef {c[1]:+.4f} +- {se:.4f}")
    assert abs(coefs["shift_x"][0]) < 0.6  # measured +0.089 +- 0.205
    assert abs(coefs["shift_y"][0]) < 0.8  # measured +0.255
    # dfrac form (slope-noise-free): effective K1 consistent with zero and
    # far from the physical -0.057 arcsec (= 1/pooled slope_x)
    assert abs(coefs["dfrac_x"][0]) < 0.04  # measured -0.0055 +- 0.0130

    # verdict 2 -- applying the correction (either sign) does not improve
    # the held-out CV: measured baseline 3.938/2.387, corrected
    # 3.992/2.423 (-shift) and 4.099/2.456 (+shift)
    out = {}
    for name, sgn in (("baseline", 0.0), ("minus", -1.0), ("plus", +1.0)):
        d = copy.deepcopy(sub)
        d.x = d.x + sgn * shx_s
        d.y = d.y + sgn * shy_s
        f = fd.fit_instrument(d, drift=2)
        cvx, cvy = fd.cross_validate_by_star(d, drift=2)
        out[name] = (
            f.rms_mas[0], f.rms_mas[1],
            float(np.sqrt(np.nanmean(cvx**2))) * 1e3,
            float(np.sqrt(np.nanmean(cvy**2))) * 1e3,
        )
        print(f"{name}: fit {out[name][0]:.3f}/{out[name][1]:.3f}, "
              f"CV {out[name][2]:.3f}/{out[name][3]:.3f} mas")
    assert out["baseline"][2] == pytest.approx(3.938, abs=0.20)
    assert out["baseline"][3] == pytest.approx(2.387, abs=0.20)
    assert out["minus"][2] > out["baseline"][2] - 0.02  # no x CV win
    assert out["plus"][2] > out["baseline"][2] - 0.02
    assert out["minus"][3] > out["baseline"][3] - 0.02  # no y CV win
    assert out["plus"][3] > out["baseline"][3] - 0.02
