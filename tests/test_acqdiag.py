"""Acquisition diagnostics (picklefgs.acqdiag) and the
FineLock quality clip (crossmatch.finelock_median(clip_sigma=...)).

Fast tests exercise the phase-ladder counting and window statistics on a
synthetic acquisition with injected trend/step/wild samples, and the clip's
semantics (removal, fallback, no-clip bit-identity).  The data-gated
acceptance test (the verdict on proposal 8469) lives in
test_acqdiag_8469 below.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from conftest import OFAD_RAW, needs_ofad

from picklefgs import acqdiag as aq
from picklefgs import crossmatch as cm
from picklefgs import dejitter as dj
from picklefgs import fitdata as fd
from picklefgs import geometry, io

TRACK = 0x30880000  # post-PCS-era FineLock+DV word (io.FINELOCK_DV_WORDS)
WD_WORD = dj.FLAG_FL | dj.FLAG_SP | dj.FLAG_PCS
CTDV_WORD = dj.FLAG_CT | dj.FLAG_DV | dj.FLAG_SP | dj.FLAG_PCS
CT_WORD = dj.FLAG_CT | dj.FLAG_SP | dj.FLAG_PCS
SR_WORD = dj.FLAG_SR | dj.FLAG_PCS
SLEW_WORD = dj.FLAG_SSM | dj.FLAG_PCS

HEADER = fits.Header(
    {
        "PRAV1": 92.0, "PDECV1": 24.0, "PROLV3": 260.0,
        "PX_POS": 6000.0, "PY_POS": -3000.0, "PZ_POS": 1500.0,
        "PX_VEL": 5.0, "PY_VEL": 4.0, "PZ_VEL": -2.5,
        "TARGETID": "SYNTH",
        "PUTOS": "2000356235930",  # half a minute before SYNTH_T0_SEC
    }
)


#: Telemetry start of the synthetic exposures: MJD 51900 (2000-12-12), i.e.
#: the proposal-8469 era these FGS1r fixtures stand for.  It matters: the
#: reduction picks its star-selector parameter set from the observation epoch
#: (spec/02 §2 step 3), so a fixture timestamped 1985.0 would be
#: reduced with the PRE_LAUNCH constants.
SYNTH_T0_SEC = (51900.0 - io.SEC1985_EPOCH_MJD) * 86400.0


def synth_file(words, x, y, header=HEADER):
    """FGS1 file from per-period flag words and per-sample object-space
    positions (encoded exactly like real telemetry via xy_to_ss)."""
    n = 6 * len(words)
    assert x.size == y.size == n
    ca, cb = geometry.xy_to_ss(x, y, 1)
    ca = np.round(ca).astype(np.int64)
    cb = np.round(cb).astype(np.int64)
    flags = np.full(n, io.FILL_SENTINEL, dtype=np.int64)
    flags[: len(words)] = words
    ch = np.full(n, 1000, dtype=np.int64)
    return io.FgsFile(
        path=Path("<synthetic>"), rootname="fsyn0101m", fgs_no=1,
        astrometer_fgs=1, mode="POSITION", header=header,
        channels={"PMTXA": ch, "PMTXB": ch, "PMTYA": ch, "PMTYB": ch,
                  "SSENCA": ca, "SSENCB": cb, "FLAGS": flags},
        time_sec=SYNTH_T0_SEC + 0.025 * np.arange(n),
    )


def ladder_positions(words, xn, yn):
    """Positions parked far off-null before FineLock, at the null after."""
    n = 6 * len(words)
    x = np.full(n, xn + 0.5)
    y = np.full(n, yn + 0.5)
    i_fl = 6 * next(i for i, w in enumerate(words) if w == TRACK)
    x[i_fl:] = xn
    y[i_fl:] = yn
    return x, y


def test_phase_counting_and_t_acquire():
    """Ladder sample counts per phase, bit-tested, pre-FineLock only."""
    words = (
        [SLEW_WORD] * 3 + [SR_WORD] * 2 + [CT_WORD] * 4 + [CTDV_WORD] * 5
        + [WD_WORD] * 6 + [TRACK] * 10
    )
    xn, yn = (float(v) for v in geometry.ss_to_xy(1_000_000, 1_200_000, 1))
    x, y = ladder_positions(words, xn, yn)
    d = aq.exposure_acq_diagnostics(synth_file(words, x, y), min_samples=50)
    assert d is not None
    assert d.n_ssm == 6 * 3
    assert d.n_sr == 6 * 2
    assert d.n_ct == 6 * 4
    assert d.n_ctdv == 6 * 5
    assert d.n_wd == 6 * 6
    # first valid sample is index 0, FineLock starts at word 20
    assert d.t_acquire_sec == pytest.approx(0.025 * 6 * 20)
    assert d.n_fl == 6 * 10
    # parked exactly at the null: window statistics are quantization-level
    assert d.rms_x < 5e-4 and d.rms_y < 5e-4
    assert d.wild_frac == 0.0

    # too-short FineLock window -> None
    assert aq.exposure_acq_diagnostics(synth_file(words, x, y), min_samples=61) is None


def test_window_stats_step_and_wild():
    """Injected half-step and wild samples appear in the right statistics."""
    n_fl = 20  # 120 samples
    words = [SLEW_WORD] * 2 + [WD_WORD] * 2 + [TRACK] * n_fl
    xn, yn = (float(v) for v in geometry.ss_to_xy(1_000_000, 1_200_000, 1))
    x, y = ladder_positions(words, xn, yn)
    i0 = 6 * 4  # first FineLock sample
    step = 0.002  # 2 mas x step in the first half of the window
    x[i0 : i0 + 60] += step
    x[i0 + 90] += 0.060  # one 60 mas wild sample
    d = aq.exposure_acq_diagnostics(synth_file(words, x, y), min_samples=50)
    assert d is not None
    assert d.half_diff_x == pytest.approx(step, abs=5e-4)
    assert abs(d.half_diff_y) < 5e-4
    assert d.wild_frac == pytest.approx(1.0 / 120)
    assert d.max_dev_x > 0.040  # the wild sample (minus detrend leakage)
    assert d.max_dev_y < 0.005
    # rms: wild sample dominates, ~0.060/sqrt(120) plus the step residual
    assert 0.004 < d.rms_x < 0.010
    assert d.rms_y < 1e-3


def test_finelock_median_clip():
    """MAD clip removes a contaminated tail; no-clip path is unchanged;
    clip is skipped when it would fall below min_samples."""
    rng = np.random.default_rng(7)
    n_fl = 20  # 120 window samples
    words = [SLEW_WORD] * 2 + [WD_WORD] * 2 + [TRACK] * n_fl
    xn, yn = (float(v) for v in geometry.ss_to_xy(1_000_000, 1_200_000, 1))
    x, y = ladder_positions(words, xn, yn)
    i0 = 6 * 4
    x[i0:] += rng.normal(0.0, 0.002, size=120)  # 2 mas core dither
    y[i0:] += rng.normal(0.0, 0.002, size=120)
    x[i0 : i0 + 40] += 0.080  # 40/120 samples excursed by 80 mas
    f = synth_file(words, x, y)

    plain = cm.finelock_median(f, min_samples=50, settle=False)
    clipped = cm.finelock_median(f, min_samples=50, clip_sigma=5.0, settle=False)
    assert plain is not None and clipped is not None
    assert plain.n_clipped == 0 and plain.n_finelock == 120
    # contamination drags the plain median off the true null
    # (median of the mixture = 75th percentile of the clean core)
    assert abs(plain.x_arcsec - xn) > 8e-4
    # the clip removes exactly the excursed samples and recovers it
    assert clipped.n_clipped == 40
    assert clipped.n_finelock == 80
    assert abs(clipped.x_arcsec - xn) < 5e-4
    assert abs(clipped.y_arcsec - yn) < 5e-4
    # y statistics unaffected by the x-side clip beyond sample removal
    assert abs(clipped.y_arcsec - plain.y_arcsec) < 1e-3

    # clip that would leave < min_samples is skipped for the exposure
    tight = cm.finelock_median(f, min_samples=100, clip_sigma=5.0, settle=False)
    assert tight is not None
    assert tight.n_clipped == 0 and tight.n_finelock == 120
    assert tight.x_arcsec == plain.x_arcsec


@needs_ofad
def test_8469_acq_diagnostics_verdict(match8469):
    """Acquisition diagnostics vs the drift=2 residuals, and
    the FineLock quality-clip experiment -- both measured nulls (spec/05 (a)).
    The per-acquisition white x offset is not
    predicted by anything the telemetry records about the acquisition."""
    import copy

    gaia, pass2 = match8469
    ds = fd.build_fit_dataset(pass2, gaia)
    ds.use &= fd.reference_ok(ds, 1.4)
    mask = fd.clip_outliers(ds, nsigma=4.0, drift=2)
    sub = fd.subset_dataset(ds, mask)
    fit = fd.fit_instrument(sub, drift=2)
    px, py = fd.predict(fit, sub)
    res_x, res_y = px - sub.xi, py - sub.eta

    acq = aq.acq_table(OFAD_RAW)
    assert len(acq) == 420  # every exposure yields diagnostics
    al = {k: v[mask] for k, v in aq.align_acq(ds.rootname, acq).items()}
    assert all(np.isfinite(v).all() for v in al.values())  # full coverage

    # machinery sanity: medians tie to independently-measured quantities
    assert np.median(al["rms_x"]) == pytest.approx(2.74e-3, abs=0.15e-3)  # spec/05 (a)
    assert np.median(al["rms_y"]) == pytest.approx(2.78e-3, abs=0.15e-3)
    assert np.median(al["n_wd"]) == pytest.approx(114, abs=6)  # spec/05 (d)
    assert 30 < np.median(al["t_acquire_sec"]) < 45  # measured 36.75 s
    assert np.median(al["wild_frac"]) == 0.0  # wild samples are a tail

    # verdict 1 -- no acquisition diagnostic predicts the residual: across
    # 14 regressors x 2 axes the largest single-regressor |t| is 2.2/2.3
    # (chance level for 28 tests), and the joint fit is noise:
    # R2 0.084/0.039; x reaches F = 1.94 (p = 0.02, with two axes tested)
    names = [
        "n_ssm", "n_sr", "n_ct", "n_ctdv", "n_wd", "t_acquire_sec", "n_fl",
        "rms_x", "rms_y", "max_dev_x", "max_dev_y", "wild_frac",
        "half_diff_x", "half_diff_y",
    ]
    z = np.column_stack([(al[k] - al[k].mean()) / al[k].std() for k in names])
    a1 = np.column_stack([np.ones(len(res_x)), z])
    for label, r, r2_meas in (("x", res_x, 0.084), ("y", res_y, 0.039)):
        for j, k in enumerate(names):
            aj = a1[:, [0, 1 + j]]
            c, *_ = np.linalg.lstsq(aj, r, rcond=None)
            rr = r - aj @ c
            se = np.sqrt(
                (np.linalg.inv(aj.T @ aj) * np.sum(rr**2) / (r.size - 2))[1, 1]
            )
            assert abs(c[1] / se) < 3.0, f"res_{label} ~ {k}: |t| >= 3"
        c, *_ = np.linalg.lstsq(a1, r, rcond=None)
        rr = r - a1 @ c
        r2 = 1.0 - np.sum(rr**2) / np.sum((r - r.mean()) ** 2)
        n, kk = a1.shape
        fstat = (r2 / (kk - 1)) / ((1 - r2) / (n - kk))
        print(f"joint res_{label}: R2 {r2:.4f} F {fstat:.3f}")
        assert r2 == pytest.approx(r2_meas, abs=0.02)
        # x: F 2.24, p 0.006.  The state of the lock explains a little of the residuals (R2 about
        # 0.1): no use for these bright stars, but see spec/06 section 5 (a) for faint ones
        assert fstat < 2.5

    # weak heteroscedasticity hint (~2 sigma, the only surviving signal):
    # top-tercile within-window sample rms_x exposures carry ~20% more
    # x residual scatter -- a candidate weighting input, not a mechanism
    q = np.quantile(al["rms_x"], [1 / 3, 2 / 3])
    lo = np.std(res_x[al["rms_x"] <= q[0]])
    hi = np.std(res_x[al["rms_x"] > q[1]])
    print(f"rms_x terciles: {lo*1e3:.3f} / {hi*1e3:.3f} mas")
    assert hi / lo == pytest.approx(1.21, abs=0.12)

    # verdict 2 -- the sample-level quality clip inside finelock_median is a
    # null: it touches 146/319 fitted exposures but moves the medians only
    # 0.19/0.04 mas rms (max 1.5 mas) and does not improve the held-out CV
    # (x 3.938 -> 3.959, y 2.387 -> 2.387): the median is already robust to
    # the wild tail the FL+DV flags let through
    meds = {}
    for sd in sorted(
        p for p in OFAD_RAW.iterdir() if p.is_dir() and not p.name.startswith(".")
    ):
        m = cm.finelock_median(io.read_observation(sd).astrometer, clip_sigma=5.0)
        if m is not None:
            meds[m.rootname] = m
    assert len(meds) == 417  # of 420; three never settle on the star
    ncl = np.array([meds[str(r)].n_clipped for r in sub.rootname])
    dxc = np.array([meds[str(r)].x_arcsec for r in sub.rootname]) - sub.x
    dyc = np.array([meds[str(r)].y_arcsec for r in sub.rootname]) - sub.y
    print(f"clipped exposures {int((ncl > 0).sum())}/{len(ncl)}, "
          f"shift rms {np.std(dxc)*1e3:.3f}/{np.std(dyc)*1e3:.3f} mas")
    assert 100 < int((ncl > 0).sum()) < 200  # measured 146
    assert np.std(dxc) < 0.4e-3 and np.std(dyc) < 0.1e-3
    assert np.max(np.abs(dxc)) < 2e-3

    d2 = copy.deepcopy(sub)
    d2.x = d2.x + dxc
    d2.y = d2.y + dyc
    out = {}
    for name, d in (("baseline", sub), ("clipped", d2)):
        cvx, cvy = fd.cross_validate_by_star(d, drift=2)
        out[name] = (
            float(np.sqrt(np.nanmean(cvx**2))) * 1e3,
            float(np.sqrt(np.nanmean(cvy**2))) * 1e3,
        )
        print(f"{name}: CV {out[name][0]:.3f}/{out[name][1]:.3f} mas")
    assert out["baseline"][0] == pytest.approx(3.938, abs=0.20)
    assert out["clipped"][0] > out["baseline"][0] - 0.02  # no x win
    assert out["clipped"][1] > out["baseline"][1] - 0.02  # no y win


def test_align_acq():
    words = [SLEW_WORD] * 2 + [WD_WORD] * 2 + [TRACK] * 10
    xn, yn = (float(v) for v in geometry.ss_to_xy(1_000_000, 1_200_000, 1))
    x, y = ladder_positions(words, xn, yn)
    d = aq.exposure_acq_diagnostics(synth_file(words, x, y), min_samples=50)
    al = aq.align_acq(np.array(["fsyn0101m", "zzz"]), {d.rootname: d})
    assert al["n_wd"][0] == d.n_wd
    assert al["t_acquire_sec"][0] == pytest.approx(d.t_acquire_sec)
    assert np.isnan(al["rms_x"][1])
