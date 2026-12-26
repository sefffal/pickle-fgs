"""Guide-star telemetry + dejitter groundwork (picklefgs.dejitter).

Fast tests exercise the flag decode, tracking masks, window alignment and the
per-orbit detrend/autocorrelation helpers on synthetic FgsFiles with known
truth.  The data-gated acceptance test extracts the full proposal-8469 guider
series and locks the measured guider-vs-astrometer residual diagnostics.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from conftest import OFAD_RAW, needs_ofad

from picklefgs import dejitter as dj
from picklefgs import fitdata as fd
from picklefgs import geometry, io

TRACK_2000 = dj.TRACKING_BITS | dj.FLAG_PCS  # 0x30880000, the observed word
TRACK_1993 = dj.TRACKING_BITS  # 0x30800000 (no PCS in pre-Nov-2000 products)


# --- synthetic FgsFile machinery ------------------------------------------------


def synth_file(fgs_no, astrometer_fgs, flag_words, ss_a, ss_b, t0=0.0):
    """In-memory FgsFile: 40 Hz channels + per-slot 6.67 Hz flag words."""
    n = 6 * len(flag_words)
    ss_a = np.broadcast_to(np.asarray(ss_a), (n,)).astype(np.int64)
    ss_b = np.broadcast_to(np.asarray(ss_b), (n,)).astype(np.int64)
    flags = np.full(n, io.FILL_SENTINEL, dtype=np.int64)
    flags[: len(flag_words)] = flag_words
    pmt = np.full(n, 100, dtype=np.int64)
    return io.FgsFile(
        path=Path("<synthetic>"),
        rootname="fsyn0101m",
        fgs_no=fgs_no,
        astrometer_fgs=astrometer_fgs,
        mode="POSITION",
        header=fits.Header(),
        channels={
            "PMTXA": pmt, "PMTXB": pmt, "PMTYA": pmt, "PMTYB": pmt,
            "SSENCA": ss_a, "SSENCB": ss_b, "FLAGS": flags,
        },
        time_sec=t0 + 0.025 * np.arange(n),
    )


def test_flag_word_decode():
    """The empirically decoded bits reproduce every oracle-validated word
    (spec/01 §4): astrometer FineLock+DV tracking words for both product
    eras are exactly FL|DV|SP (+PCS post-Nov-2000)."""
    assert TRACK_2000 == io.FINELOCK_DV_WORDS[io.POST_PCS_ERA] == 0x30880000
    assert TRACK_1993 == io.FINELOCK_DV_WORDS[io.PRE_PCS_ERA] == 0x30800000
    assert dj.FLAG_FL | dj.FLAG_DV | dj.FLAG_SP == dj.TRACKING_BITS


def test_tracking_mask_synthetic():
    words = [
        TRACK_2000,                       # tracking, 2000-era product
        TRACK_1993,                       # tracking, 1993-era product (no PCS)
        dj.FLAG_FL | dj.FLAG_SP | dj.FLAG_PCS,  # WalkDown: FL, DV=0
        dj.FLAG_SSM | dj.FLAG_DV | dj.FLAG_SP | dj.FLAG_PCS,  # IFOV slew
        io.FILL_SENTINEL,                 # raw sentinel in the FLAGS channel
        io.END_OF_DATA_SENTINEL,
    ]
    f = synth_file(2, 1, words, 1_000_000, 1_200_000)
    m = dj.tracking_mask(f)
    expect = np.repeat([True, True, False, False, False, False], 6)
    assert np.array_equal(m, expect)


def test_exposure_guider_medians_synthetic():
    """Medians come out over astrometer-window ∩ guider-tracking ∩ valid
    samples, in each guider's own object-space frame."""
    n_slots = 10
    # astrometer (FGS1): tracking only in slots 2..7 (samples 12..48)
    ast_words = [TRACK_2000 if 2 <= i < 8 else dj.FLAG_SSM | dj.FLAG_PCS for i in range(n_slots)]
    ast = synth_file(1, 1, ast_words, 1_000_000, 1_200_000)
    # guider FGS2 tracks throughout at counts (ca2, cb2)
    ca2, cb2 = 900_000, 1_400_000
    g2 = synth_file(2, 1, [TRACK_2000] * n_slots, ca2, cb2)
    # guider FGS3 drops to WalkDown inside the window -> only 24 usable samples
    g3_words = [TRACK_2000 if i < 6 else dj.FLAG_FL | dj.FLAG_PCS for i in range(n_slots)]
    g3 = synth_file(3, 1, g3_words, 1_100_000, 1_300_000)
    obs = io.FgsObservation(rootname="fsyn0101m", files={1: ast, 2: g2, 3: g3})

    meds = dj.exposure_guider_medians(obs, min_samples=30)
    assert set(meds) == {2}  # FGS3 has 4 tracking slots in-window = 24 < 30
    x2, y2 = geometry.ss_to_xy(ca2, cb2, 2)
    assert meds[2].n == 36  # 6 window slots x 6 samples
    assert meds[2].x_arcsec == pytest.approx(float(x2), abs=1e-12)
    assert meds[2].y_arcsec == pytest.approx(float(y2), abs=1e-12)
    assert meds[2].mad_x_arcsec == 0.0  # constant counts

    # lowering the bar admits FGS3 (24 samples over its 4 tracking slots)
    meds = dj.exposure_guider_medians(obs, min_samples=20)
    assert set(meds) == {2, 3} and meds[3].n == 24

    # a guider on a different sample grid is omitted, not misaligned
    g2_shift = synth_file(2, 1, [TRACK_2000] * n_slots, ca2, cb2, t0=5.0)
    obs2 = io.FgsObservation(rootname="fsyn0101m", files={1: ast, 2: g2_shift})
    assert dj.exposure_guider_medians(obs2, min_samples=30) == {}


def test_detrend_per_orbit_removes_polynomial():
    rng = np.random.default_rng(7)
    n = 120
    orbit = np.repeat(np.arange(3), n // 3)
    t = np.concatenate([np.linspace(0, 0.025, n // 3)] * 3) + orbit * 0.07
    white = rng.normal(0, 1e-3, n)
    smooth = 0.05 * (t - 0.05) + 12.0 * (t - 0.05) ** 2
    mask = np.ones(n, dtype=bool)
    mask[::17] = False
    out = dj.detrend_per_orbit(smooth + white, t, orbit, mask, order=2)
    assert np.all(np.isnan(out[~mask])) and np.all(np.isfinite(out[mask]))
    # the quadratic is gone; the white part survives (demeaned per orbit)
    assert np.std(out[mask]) < 2e-3
    resid = out[mask] - dj.detrend_per_orbit(white, t, orbit, mask, order=2)[mask]
    assert np.max(np.abs(resid)) < 1e-9

    # order=0 demeans only: quadratic bow survives
    out0 = dj.detrend_per_orbit(smooth + white, t, orbit, mask, order=0)
    assert np.std(out0[mask]) > 5 * np.std(out[mask])


def test_lag1_autocorr_limits():
    n = 400
    orbit = np.repeat(np.arange(4), n // 4)
    t = np.tile(np.arange(n // 4, dtype=float), 4)
    mask = np.ones(n, dtype=bool)
    ramp = t / 100.0
    assert dj.lag1_autocorr(ramp, t, orbit, mask) > 0.95
    alt = np.where(t.astype(int) % 2 == 0, 1.0, -1.0)
    assert dj.lag1_autocorr(alt, t, orbit, mask) < -0.95
    rng = np.random.default_rng(11)
    white = rng.normal(size=n)
    assert abs(dj.lag1_autocorr(white, t, orbit, mask)) < 0.15


def test_detrend_linear():
    t = np.linspace(0.0, 30.0, 101)
    rng = np.random.default_rng(3)
    white = rng.normal(0, 1e-3, t.size)
    v = 0.4 - 2.5e-3 * t + white
    v[7] = np.nan
    out = dj.detrend_linear(t, v)
    assert np.isnan(out[7]) and np.all(np.isfinite(np.delete(out, 7)))
    # the line is gone exactly; the white part survives (its own detrend)
    m = np.isfinite(v)
    resid = out[m] - dj.detrend_linear(t, np.where(m, white, np.nan))[m]
    assert np.max(np.abs(resid)) < 1e-12
    # <3 finite rows: demean only
    two = np.full(t.size, np.nan)
    two[[10, 60]] = [1.0, 3.0]
    out2 = dj.detrend_linear(t, two)
    assert out2[10] == pytest.approx(-1.0) and out2[60] == pytest.approx(1.0)


def test_exposure_sample_series_synthetic():
    """Rows are the astrometer window; guider columns go NaN outside their
    own tracking samples; positions match ss_to_xy of the raw counts."""
    n_slots = 10
    ast_words = [TRACK_2000 if 2 <= i < 8 else dj.FLAG_SSM | dj.FLAG_PCS for i in range(n_slots)]
    ast = synth_file(1, 1, ast_words, 1_000_000, 1_200_000)
    ca2, cb2 = 900_000, 1_400_000
    g2 = synth_file(2, 1, [TRACK_2000] * n_slots, ca2, cb2)
    # FGS3 tracks only the first 6 slots -> 4 in-window slots = 24 samples
    g3_words = [TRACK_2000 if i < 6 else dj.FLAG_FL | dj.FLAG_PCS for i in range(n_slots)]
    g3 = synth_file(3, 1, g3_words, 1_100_000, 1_300_000)
    obs = io.FgsObservation(rootname="fsyn0101m", files={1: ast, 2: g2, 3: g3})

    s = dj.exposure_sample_series(obs, min_samples=20)
    assert s is not None and s.units == (2, 3) and len(s) == 36
    assert s.t_sec[0] == 0.0 and s.t_sec[-1] == pytest.approx(35 * 0.025)
    ax, ay = geometry.ss_to_xy(1_000_000, 1_200_000, 1)
    x2, y2 = geometry.ss_to_xy(ca2, cb2, 2)
    x3, y3 = geometry.ss_to_xy(1_100_000, 1_300_000, 3)
    assert np.allclose(s.ast_x, float(ax)) and np.allclose(s.ast_y, float(ay))
    assert np.allclose(s.gx[:, 0], float(x2)) and np.allclose(s.gy[:, 0], float(y2))
    # FGS3: finite exactly on the first 24 rows (window slots 2..5)
    assert np.all(np.isfinite(s.gx[:24, 1])) and np.all(np.isnan(s.gx[24:, 1]))
    assert np.allclose(s.gx[:24, 1], float(x3)) and np.allclose(s.gy[:24, 1], float(y3))
    assert int(s.complete_rows().sum()) == 24

    # min_samples gating drops FGS3 entirely; misaligned grid drops a guider
    s30 = dj.exposure_sample_series(obs, min_samples=30)
    assert s30.units == (2,)
    g2_shift = synth_file(2, 1, [TRACK_2000] * n_slots, ca2, cb2, t0=5.0)
    obs2 = io.FgsObservation(rootname="fsyn0101m", files={1: ast, 2: g2_shift})
    assert dj.exposure_sample_series(obs2, min_samples=30).units == ()


def _synth_series(rng, n_exp=40, n=240, jitter_scale=1e-2, noise=5e-4):
    """Synthetic SampleSeries with a latent common jitter both guiders
    witness (plus independent guider noise) and the astrometer sees 1:1 on
    each axis, plus white astrometer noise.  Returns (series_list, jitters
    per exposure)."""
    series, jitters = [], []
    t = 0.025 * np.arange(n)
    for k in range(n_exp):
        # random-walk jitter: strong sub-exposure power
        jx = jitter_scale * np.cumsum(rng.normal(size=n)) / np.sqrt(n)
        jy = jitter_scale * np.cumsum(rng.normal(size=n)) / np.sqrt(n)
        sx, sy = rng.normal(0, 0.1, 2)  # true exposure-level position
        ast_x = sx + jx + rng.normal(0, noise, n)
        ast_y = sy + jy + rng.normal(0, noise, n)
        gx = np.column_stack(
            [10.0 + jx + rng.normal(0, noise, n), -20.0 + jx + rng.normal(0, noise, n)]
        )
        gy = np.column_stack(
            [5.0 + jy + rng.normal(0, noise, n), 30.0 + jy + rng.normal(0, noise, n)]
        )
        series.append(
            dj.SampleSeries(
                rootname=f"fsyn{k:04d}m", t_sec=t, ast_x=ast_x, ast_y=ast_y,
                units=(2, 3), gx=gx, gy=gy,
            )
        )
        jitters.append((jx, jy))
    return series, jitters


def test_sample_dejitter_recovery():
    """The pooled fit recovers the injected sub-exposure coherence at the
    sample level, and the dejittered medians equal the medians one would get
    by removing the true (detrended) jitter."""
    rng = np.random.default_rng(42)
    series, jitters = _synth_series(rng)
    beta, stats = dj.sample_dejitter_fit(series, min_samples=30)
    # each axis: total jitter coefficient ~1, split between the two guiders
    # witnessing it (each with equal noise); cross-axis terms ~0
    assert beta[0, 0] + beta[0, 2] == pytest.approx(1.0, abs=0.05)
    assert beta[1, 1] + beta[1, 3] == pytest.approx(1.0, abs=0.05)
    assert abs(beta[0, 1]) + abs(beta[0, 3]) < 0.05
    assert abs(beta[1, 0]) + abs(beta[1, 2]) < 0.05
    assert stats["n_exposures"] == len(series) and stats["n_skipped"] == 0
    # jitter dominates the detrended sample variance -> most of it explained
    assert np.all(stats["var_explained"] > 0.5)

    noise = 5e-4
    for s, (jx, jy) in zip(series, jitters):
        xm, ym, n_used = dj.sample_dejitter_medians(s, beta, min_samples=30)
        assert n_used == len(s)
        # sample-level recovery: the fitted correction is the detrended jitter
        _, p, _ = dj._detrended_design(s)
        djx = dj.detrend_linear(s.t_sec, jx)
        djy = dj.detrend_linear(s.t_sec, jy)
        assert np.sqrt(np.mean((p @ beta[0] - djx) ** 2)) < 3 * noise
        assert np.sqrt(np.mean((p @ beta[1] - djy) ** 2)) < 3 * noise
        # median-level: corrected median == median with the true detrended
        # jitter removed (the correction is mean-free by construction --
        # exposure-level jitter belongs to the median-level model)
        assert xm == pytest.approx(float(np.median(s.ast_x - djx)), abs=3 * noise)
        assert ym == pytest.approx(float(np.median(s.ast_y - djy)), abs=3 * noise)

    # unit-mismatch and empty-input guards
    odd = dj.SampleSeries(
        rootname="fodd0101m", t_sec=series[0].t_sec, ast_x=series[0].ast_x,
        ast_y=series[0].ast_y, units=(2,), gx=series[0].gx[:, :1],
        gy=series[0].gy[:, :1],
    )
    with pytest.raises(ValueError):
        dj.sample_dejitter_fit([series[0], odd], min_samples=30)
    with pytest.raises(ValueError):
        dj.sample_dejitter_fit([], min_samples=30)


# --- proposal-8469 acceptance ----------------------------------------------------


def _regress(res, pred):
    """OLS of res on predictors (+intercept): residual and coefficients."""
    a = np.column_stack([np.ones(pred.shape[0]), pred])
    coef, *_ = np.linalg.lstsq(a, res, rcond=None)
    return res - a @ coef, coef


@needs_ofad
def test_8469_sample_level_dejitter(match8469):
    """40 Hz sample-level astrometer-guider coherence.

    Measures (i) the astrometer's within-exposure sample statistics and the
    half-median split (is the white per-exposure excess a within-exposure
    process or a per-acquisition constant?), (ii) the sample-level coherence
    with the guiders, and (iii) whether sample-level dejittered medians beat
    the exposure-median dejitter null in the drift=2 fit/CV.
    """
    import copy

    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    ds.use &= fd.reference_ok(ds, 1.4)
    mask = fd.clip_outliers(ds, nsigma=4.0, drift=2)

    series = {}
    for sub in sorted(
        p for p in OFAD_RAW.iterdir() if p.is_dir() and not p.name.startswith(".")
    ):
        s = dj.exposure_sample_series(io.read_observation(sub))
        if s is not None:
            series[s.rootname] = s

    # the raw series median IS the crossmatch exposure median (same window), except where the
    # sensor was still settling and the crossmatch leaves those samples out
    dev = [
        abs(np.median(series[str(ds.rootname[i])].ast_x) - ds.x[i])
        for i in np.flatnonzero(mask)
        if str(ds.rootname[i]) in series
    ]
    dev = np.array(dev)
    assert (dev > 1e-12).sum() <= 14 and dev.max() < 2.5e-3  # 14 of all 417 exposures

    # (i) per-sample statistics + half-median split on the fitted rows
    sr = {"x": [], "y": []}
    dh = {"x": [], "y": []}
    zh = {"x": [], "y": []}
    ac1 = {"x": [], "y": []}
    for i in np.flatnonzero(mask):
        s = series.get(str(ds.rootname[i]))
        if s is None:
            continue
        n = len(s)
        h = n // 2
        for axis, v in (("x", s.ast_x), ("y", s.ast_y)):
            r = dj.detrend_linear(s.t_sec, v)
            sig = np.std(r)
            d = np.median(v[:h]) - np.median(v[h:])
            sr[axis].append(sig)
            dh[axis].append(d)
            # white-noise expectation for the difference of two half-medians
            zh[axis].append(d / (np.sqrt(2.0) * 1.2533 * sig / np.sqrt(h)))
            ac1[axis].append(np.corrcoef(r[:-1], r[1:])[0, 1])
    stats_i = {}
    for axis in ("x", "y"):
        stats_i[axis] = (
            float(np.median(sr[axis])) * 1e3,
            float(np.sqrt(np.mean(np.array(dh[axis]) ** 2))) * 1e3,
            float(np.sqrt(np.mean(np.array(zh[axis]) ** 2))),
            float(np.mean(ac1[axis])),
        )
        print(f"\nast {axis}: per-sample detrended rms {stats_i[axis][0]:.2f} mas, "
              f"half-median diff rms {stats_i[axis][1]:.3f} mas "
              f"(z rms {stats_i[axis][2]:.2f} vs white=1), "
              f"sample lag-1 autocorr {stats_i[axis][3]:+.3f}")

    # (ii) sample-level coherence on the dual-guider fitted exposures
    dual_idx = [
        i
        for i in np.flatnonzero(mask)
        if (s := series.get(str(ds.rootname[i]))) is not None
        and s.units == (2, 3)
        and int(s.complete_rows().sum()) >= dj.MIN_FINELOCK
    ]
    dual_series = [series[str(ds.rootname[i])] for i in dual_idx]
    beta, stats = dj.sample_dejitter_fit(dual_series)
    print(f"dual-guider fitted exposures: {len(dual_idx)}; pooled samples "
          f"{stats['n_samples']}; var explained {np.round(stats['var_explained'], 3)}")
    print(f"beta x: {np.round(beta[0], 3)}\nbeta y: {np.round(beta[1], 3)}")

    # robust (median per-exposure) correlation structure ax,ay,gx2,gy2,gx3,gy3
    per_exp = []
    for s in dual_series:
        _, p, a = dj._detrended_design(s)
        per_exp.append(np.corrcoef(np.hstack([a, p]).T))
    cc = np.median(np.array(per_exp), axis=0)
    pairs = {
        "ax-gy2": cc[0, 3], "ax-gx3": cc[0, 4],
        "ay-gx2": cc[1, 2], "ay-gy3": cc[1, 5],
        "gx2-gy3": cc[2, 5], "gy2-gx3": cc[3, 4],
        "gx2-gx3": cc[2, 4], "gy2-gy3": cc[3, 5],
        "ax-ay": cc[0, 1],
    }
    print("median per-exposure correlations:",
          {k: round(v, 3) for k, v in pairs.items()})

    # (iii) dejittered medians -> same-rows drift=2 fit + CV comparison
    rows = np.zeros(len(ds), dtype=bool)
    rows[dual_idx] = True
    sub = fd.subset_dataset(ds, rows)
    sub_dej = copy.deepcopy(sub)
    for j, i in enumerate(dual_idx):
        s = series[str(ds.rootname[i])]
        xm, ym, _ = dj.sample_dejitter_medians(s, beta)
        sub_dej.x[j], sub_dej.y[j] = xm, ym
    shift = (
        float(np.sqrt(np.mean((sub_dej.x - sub.x) ** 2))) * 1e3,
        float(np.sqrt(np.mean((sub_dej.y - sub.y) ** 2))) * 1e3,
    )
    out = {}
    for name, d in (("baseline", sub), ("dejittered", sub_dej)):
        fit = fd.fit_instrument(d, drift=2)
        cvx, cvy = fd.cross_validate_by_star(d, drift=2)
        out[name] = (
            fit.rms_mas[0], fit.rms_mas[1],
            float(np.sqrt(np.nanmean(cvx**2))) * 1e3,
            float(np.sqrt(np.nanmean(cvy**2))) * 1e3,
        )
        print(f"{name}: fit {out[name][0]:.3f}/{out[name][1]:.3f} mas, "
              f"CV {out[name][2]:.3f}/{out[name][3]:.3f} mas "
              f"(median shift rms {shift[0]:.3f}/{shift[1]:.3f} mas)")

    # ---- locked numbers ----
    # (i) per-sample noise: x and y comparable (~2.7 mas detrended rms) --
    # no gross FGS1r x-axis 40 Hz noise excess; samples are autocorrelated
    # at lag 1 (servo bandwidth), x +0.52 / y +0.72
    assert 2.2 < stats_i["x"][0] < 3.3 and 2.2 < stats_i["y"][0] < 3.3
    assert 0.40 < stats_i["x"][3] < 0.65 and 0.60 < stats_i["y"][3] < 0.85
    # half-median split (the decisive number): within-exposure
    # processes contribute rms(d)/2 = 0.80 (x) / 0.48 (y) mas to the
    # exposure median -- far below the 3.28/1.98 mas white floor: the white
    # x excess is CONSTANT within an exposure (per-acquisition offset), not
    # accumulated during it (measured 1.601/0.950 mas, z 3.84/3.99)
    assert 1.3 < stats_i["x"][1] < 2.0 and 0.7 < stats_i["y"][1] < 1.3
    assert stats_i["x"][1] / 2.0 < 1.1  # x median contribution < 1.1 mas
    assert stats_i["x"][2] > 2.0 and stats_i["y"][2] > 2.0  # real, not white
    # (ii) sample-level common motion is real and big (unlike the
    # exposure-median level): ~half the detrended sample variance is
    # guider-witnessed (measured 0.585/0.525), with a roll-like cross-axis
    # signature (ax couples to gy2/gx3, ay to gx2/gy3; like axes ~0)
    assert 218 <= len(dual_idx) <= 258  # measured 238
    assert np.all(stats["var_explained"] > 0.40)
    assert np.all(stats["var_explained"] < 0.70)
    assert pairs["ax-gy2"] > 0.25 and pairs["ax-gx3"] < -0.20
    assert pairs["ay-gx2"] < -0.40 and pairs["ay-gy3"] < -0.45
    assert pairs["gx2-gy3"] > 0.45 and pairs["gy2-gx3"] < -0.30
    assert abs(pairs["gx2-gx3"]) < 0.20 and abs(pairs["gy2-gy3"]) < 0.20
    # (iii) the verdict: sample-level dejitter does NOT beat the median-level
    # null -- x CV degrades slightly (guider sample noise leaks through the
    # 40 Hz coefficients), y is a wash (measured CV x 4.014 -> 4.114,
    # y 2.435 -> 2.418; median shifts 1.10/0.32 mas rms)
    assert 0.7 < shift[0] < 1.5 and 0.15 < shift[1] < 0.6
    assert out["dejittered"][2] > out["baseline"][2] - 0.1  # x: no meaningful CV win
    assert abs(out["dejittered"][3] - out["baseline"][3]) < 0.10  # y: a wash
    assert out["baseline"][0] == pytest.approx(2.614, abs=0.15)
    assert out["baseline"][1] == pytest.approx(1.566, abs=0.15)
    assert out["baseline"][2] == pytest.approx(4.014, abs=0.20)
    assert out["baseline"][3] == pytest.approx(2.435, abs=0.20)


@needs_ofad
def test_8469_guider_series_and_residual_regression(match8469):
    """Measured guider-series diagnostics on the Winter-2000 OFAD proposal."""
    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    ds.use &= fd.reference_ok(ds, 1.4)
    mask = fd.clip_outliers(ds, nsigma=4.0, drift=2)

    table = dj.guider_table(OFAD_RAW)
    off = dj.align_guider_offsets(ds.rootname, table)
    assert off.units == (2, 3)

    # guiding-mode census: 9 orbits guide with both FGSs in FineLock; in
    # f6at02/08/10 one guider is parked (SSM word 0x30480000, frozen servo)
    # -> single-FineLock-guider orbits, roll presumably on gyros.
    have_dual = np.all(np.isfinite(off.x), axis=1) & np.all(np.isfinite(off.y), axis=1)
    have_any = np.any(np.isfinite(off.x), axis=1)
    cov_dual = float(have_dual[mask].mean())
    assert float(have_any[mask].mean()) == 1.0  # every exposure has >=1 FL guider
    single_orbits = sorted(set(ds.orbit_id[mask & ~have_dual]))
    print(f"\ndual-FineLock-guider coverage: {cov_dual:.3f}; "
          f"single-guider orbits: {single_orbits}")
    assert single_orbits == ["f6at02", "f6at08", "f6at10"]
    assert 0.70 < cov_dual < 0.80  # measured 0.746

    # does guiding mode show in the blind drift model? (per-orbit drift rms)
    fit2_full = fd.fit_instrument(ds, mask=mask, drift=2)
    drift_amp = np.zeros((ds.n_orbits, 2))
    for o in range(ds.n_orbits):
        rows_o = mask & (ds.orbit == o)
        dt = (ds.time_mjd_utc[rows_o] - fit2_full.drift_t0[o]) * 1440.0 / fd.DRIFT_TSCALE_MIN
        for ax in range(2):
            m_o = fit2_full.drift[o, ax, 0] * dt + fit2_full.drift[o, ax, 1] * dt**2
            drift_amp[o, ax] = np.sqrt(np.mean(m_o**2)) * 1e3
    is_single = np.isin(np.unique(ds.orbit_id), single_orbits)
    amp_single = drift_amp[is_single].mean()
    amp_dual = drift_amp[~is_single].mean()
    print(f"blind drift-model rms amplitude: single-guider orbits {amp_single:.2f} mas, "
          f"dual {amp_dual:.2f} mas")

    # regressions live on the dual-guider orbits (guider predictors complete)
    rows = mask & have_dual
    sub = fd.subset_dataset(ds, rows)
    ok = np.ones(len(sub), dtype=bool)
    gx, gy = off.x[rows], off.y[rows]

    # raw wander (per-orbit demeaned) and quadratic-detrended remainders
    stats = {}
    demeaned = {}
    detrended = {}
    for j, u in enumerate(off.units):
        for axis, arr in (("x", gx[:, j]), ("y", gy[:, j])):
            raw = dj.detrend_per_orbit(arr, sub.time_mjd_utc, sub.orbit, ok, order=0)
            det = dj.detrend_per_orbit(arr, sub.time_mjd_utc, sub.orbit, ok, order=2)
            demeaned[u, axis] = raw
            detrended[u, axis] = det
            stats[u, axis] = (np.nanstd(raw) * 1e3, np.nanstd(det) * 1e3)
            print(f"guider FGS{u} {axis}: raw wander {stats[u, axis][0]:.2f} mas, "
                  f"quad-detrended {stats[u, axis][1]:.2f} mas")
    # common-mode check: is the wander shared between the two guiders
    # (spacecraft pointing/breathing) or per-FGS (internal thermal drift)?
    # NB smooth (demeaned) series correlate trivially (any two intra-orbit
    # ramps do); the detrended correlation is the honest common-mode test.
    for label, series in (("raw", demeaned), ("detrended", detrended)):
        cx = float(np.corrcoef(series[2, "x"], series[3, "x"])[0, 1])
        cy = float(np.corrcoef(series[2, "y"], series[3, "y"])[0, 1])
        print(f"inter-guider {label} correlation: x {cx:+.3f}, y {cy:+.3f}")
        if label == "detrended":
            cm_white = (cx, cy)

    # (1) smooth: do guider offsets predict the astrometer's intra-orbit drift?
    fit0 = fd.fit_instrument(sub, mask=ok)
    fit2 = fd.fit_instrument(sub, mask=ok, drift=2)
    pred0 = np.column_stack(
        [dj.detrend_per_orbit(v, sub.time_mjd_utc, sub.orbit, ok, order=0)
         for v in (gx[:, 0], gy[:, 0], gx[:, 1], gy[:, 1])]
    )
    print("(1) smooth intra-orbit component (plate+OFAD residuals):")
    smooth = {}
    ac0 = {}
    for axis, res in (("x", fit0.res_x), ("y", fit0.res_y)):
        r, coef = _regress(res, pred0)
        smooth[axis] = (np.sqrt(np.mean(res**2)) * 1e3, np.sqrt(np.mean(r**2)) * 1e3)
        ac0[axis] = dj.lag1_autocorr(res, sub.time_mjd_utc, sub.orbit, ok)
        print(f"  {axis}: rms {smooth[axis][0]:.2f} -> guider-regressed "
              f"{smooth[axis][1]:.2f} mas, pre-drift lag-1 autocorr {ac0[axis]:+.3f} "
              f"(coef {np.round(coef[1:], 3)})")
    print(f"  blind drift=2 reference: rms {fit2.rms_mas[0]:.2f}/{fit2.rms_mas[1]:.2f} mas")

    # (2) white: does the detrended guider jitter explain the drift=2 residual?
    pred2 = np.column_stack(
        [dj.detrend_per_orbit(v, sub.time_mjd_utc, sub.orbit, ok, order=2)
         for v in (gx[:, 0], gy[:, 0], gx[:, 1], gy[:, 1])]
    )
    print("(2) white per-exposure component (drift=2 residuals):")
    white = {}
    for axis, res in (("x", fit2.res_x), ("y", fit2.res_y)):
        r, coef = _regress(res, pred2)
        ac_b = dj.lag1_autocorr(res, sub.time_mjd_utc, sub.orbit, ok)
        ac_a = dj.lag1_autocorr(r, sub.time_mjd_utc, sub.orbit, ok)
        white[axis] = (np.sqrt(np.mean(res**2)) * 1e3, np.sqrt(np.mean(r**2)) * 1e3,
                       ac_b, ac_a)
        print(f"  {axis}: rms {white[axis][0]:.2f} -> {white[axis][1]:.2f} mas, "
              f"lag-1 autocorr {ac_b:+.3f} -> {ac_a:+.3f} (coef {np.round(coef[1:], 3)})")

    # ---- locked numbers ----
    # guider smooth wander is real and big: 4.2-18.3 mas rms per axis, with a
    # ~1 mas white remainder after the per-orbit quadratic
    assert all(v[0] > 2.0 for v in stats.values())
    assert all(0.4 < v[1] < 3.0 for v in stats.values())
    # single-FL-guider (gyro-roll) orbits drift no more than dual orbits in
    # the blind model (measured 2.00 vs 1.92 mas) -- a null worth locking
    assert 1.0 < amp_dual < 3.0 and 1.0 < amp_single < 3.0
    assert amp_single < 1.5 * amp_dual
    # white common-mode: real shared y jitter (0.55), none in x (0.004) --
    # the astrometer's white *x* excess is not spacecraft pointing jitter
    assert abs(cm_white[0]) < 0.25 and cm_white[1] > 0.30
    # pre-drift residual autocorrelation reproduces the plate-solve statistic
    assert all(0.05 < v < 0.40 for v in ac0.values())  # measured +0.204/+0.248
    # smooth: guider translation offsets do NOT replace the blind drift terms
    # (guider-regressed 3.29/2.04 vs drift=2 at 2.86/1.72 mas)
    for i, axis in enumerate(("x", "y")):
        assert smooth[axis][1] < smooth[axis][0]  # helps a little...
        assert smooth[axis][1] > fit2.rms_mas[i] + 0.15  # ...but drift wins
    # white: detrended guider jitter explains only ~6% of the residual
    # variance on either axis, and the (already ~zero) drift-residual
    # autocorrelation stays ~zero -- the x excess survives dejitter
    for axis in ("x", "y"):
        var_explained = 1.0 - (white[axis][1] / white[axis][0]) ** 2
        assert 0.02 < var_explained < 0.12  # measured 0.062 (x) / 0.057 (y)
        assert abs(white[axis][3]) < 0.27
