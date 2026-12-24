"""FGS3-era support: header schema, parameter sets, flags, deadtime, slopes, DVA.

Everything here runs offline
against the committed mini fixtures under ``tests/data`` (including
``mini_1992_pupil_f0v40101m_a3f.fits``, a 1992 FGS3 exposure cut
by ``scripts/make_mini_samples.py`` — the oldest header schema on disk);
the one measurement-reproducing test is skipped when its raw data tree is
absent.

The overriding constraint on all seven: **FGS1r-era behavior must not move**.
Each item's test therefore checks both halves — the new FGS3-era answer, and
the unchanged >= 1997 / post-PCS / FGS1r answer.
"""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from picklefgs import crossmatch as cm
from picklefgs import deadtime as dt
from picklefgs import dva, geometry, io
from picklefgs import science as sc
from picklefgs import walkdown as wk

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests/data"
MINI_A = DATA / "mini_layout_a_f6at0101m_a1f.fits"  # FGS1r, Dec 2000, TARGNAME
MINI_B = DATA / "mini_layout_b_f0zk0l08m_a3f.fits"  # FGS3, 1993, F583W
MINI_1992 = DATA / "mini_1992_pupil_f0v40101m_a3f.fits"  # FGS3, 1992, PUPIL
FROZEN = REPO / "products/fgs1r_model.npz"
FGS3_SERIES_RAW = REPO / "data/proxima_cen/raw/mastDownload/HST"


# --- (i) date -> star-selector parameter set -----------------------------------


def test_param_set_selected_by_epoch():
    """Era boundaries: PRE_LAUNCH / POST_1993_OFAD / PMDB (spec/02 §2 step 3)."""
    assert geometry.param_set_for_epoch(1992.5) is geometry.PRE_LAUNCH
    assert geometry.param_set_for_epoch(1993.5) is geometry.POST_1993_OFAD
    assert geometry.param_set_for_epoch(1996.9) is geometry.POST_1993_OFAD
    assert geometry.param_set_for_epoch(1997.1) is geometry.PMDB_MARCH_2000
    assert geometry.param_set_for_epoch(2003.0) is geometry.PMDB_MARCH_2000
    # the legacy default is unchanged
    assert geometry.param_set_for_epoch(None) is geometry.PMDB_MARCH_2000
    # boundaries are closed on the left
    assert geometry.param_set_for_epoch(geometry.EPOCH_1993_OFAD_JYEAR) is (
        geometry.POST_1993_OFAD
    )
    assert geometry.param_set_for_epoch(geometry.EPOCH_PMDB_JYEAR) is (
        geometry.PMDB_MARCH_2000
    )
    assert geometry.params_for_epoch(3, 1992.0) is geometry.PRE_LAUNCH[3]
    with pytest.raises(ValueError):
        geometry.params_for_epoch(4, 2003.0)


@pytest.mark.parametrize("ifgs", [1, 2, 3])
def test_post_1997_epochs_are_bit_identical_to_the_legacy_default(ifgs):
    """M2 acceptance is protected: any >= 1997 epoch reproduces the old answer
    exactly (same PMDB constants, same arithmetic) — bit for bit, not to a
    tolerance."""
    a = np.array([300_000, 1_000_000, 1_500_000, 2_000_000])
    b = np.array([700_000, 1_200_000, 1_100_000, 300_000])
    x0, y0 = geometry.ss_to_xy(a, b, ifgs)
    for epoch in (1997.0, 2000.9, 2005.5):
        x, y = geometry.ss_to_xy(a, b, ifgs, epoch_jyear=epoch)
        assert np.array_equal(x, x0) and np.array_equal(y, y0)
    ca0, cb0 = geometry.xy_to_ss(x0, y0, ifgs)
    ca, cb = geometry.xy_to_ss(x0, y0, ifgs, epoch_jyear=2003.0)
    assert np.array_equal(ca, ca0) and np.array_equal(cb, cb0)


def test_pre_1997_fgs3_answer_actually_moves():
    """The gap was not cosmetic: on a real 1992 FGS3 exposure the era-correct
    constants move the measured position by hundreds of mas."""
    f = io.read_fgs_fits(MINI_1992)
    assert f.epoch_jyear < 1993.0
    era = cm.finelock_median(f)  # epoch-aware (default)
    pmdb = cm.finelock_median(f, epoch_params=False)  # legacy behavior
    dx = (era.x_arcsec - pmdb.x_arcsec) * 1000.0
    dy = (era.y_arcsec - pmdb.y_arcsec) * 1000.0
    assert abs(dy) > 100.0, (dx, dy)  # measured 2026-08-12: +7.6 / -441 mas
    # and the era-aware path used PRE_LAUNCH, reproducible directly
    m = f.finelock_dv_mask()
    x, y = geometry.ss_to_xy(f.ssenca[m], f.ssencb[m], 3, geometry.PRE_LAUNCH[3])
    assert float(np.median(x)) == pytest.approx(era.x_arcsec, abs=1e-9)
    assert float(np.median(y)) == pytest.approx(era.y_arcsec, abs=1e-9)


def test_params_and_epoch_are_mutually_exclusive():
    with pytest.raises(ValueError, match="not both"):
        geometry.ss_to_xy(1_000_000, 1_200_000, 3,
                          geometry.PRE_LAUNCH[3], epoch_jyear=1992.0)


def test_epoch_threads_through_every_transform_entry_point():
    """ss_to_xy / xy_to_ss / apply_ss_param_offsets / ss_params_jacobian all
    accept the epoch and agree with passing the era's params explicitly."""
    p = geometry.PRE_LAUNCH[3]
    x, y = geometry.ss_to_xy(1_000_000, 1_200_000, 3, epoch_jyear=1992.0)
    xe, ye = geometry.ss_to_xy(1_000_000, 1_200_000, 3, p)
    assert (x, y) == (xe, ye)
    assert geometry.xy_to_ss(x, y, 3, epoch_jyear=1992.0) == geometry.xy_to_ss(x, y, 3, p)
    off = geometry.apply_ss_param_offsets(x, y, 3, 1e-3, 0.0, epoch_jyear=1992.0)
    assert off == geometry.apply_ss_param_offsets(x, y, 3, 1e-3, 0.0, p)
    j = geometry.ss_params_jacobian(np.array([x]), np.array([y]), 3, epoch_jyear=1992.0)
    assert np.array_equal(j, geometry.ss_params_jacobian(np.array([x]), np.array([y]), 3, p))
    # a pre-1997 Jacobian is genuinely different from the PMDB one
    j_pmdb = geometry.ss_params_jacobian(np.array([x]), np.array([y]), 3)
    assert not np.allclose(j, j_pmdb, rtol=1e-6)


# --- (ii) census_field across both header schemas ------------------------------


def test_target_name_falls_back_to_targetid():
    """2000-era headers carry TARGNAME; 1992/1993-era ones only TARGETID."""
    ha = fits.getheader(MINI_A)
    h92 = fits.getheader(MINI_1992)
    assert sc.exposure_target_name(ha) == "OF86"  # TARGNAME
    assert "TARGNAME" not in h92 and "RA_TARG" not in h92 and "PROPOSID" not in h92
    assert sc.exposure_target_name(h92) == "2939_11"  # "<proposal>_<n>"
    assert sc.exposure_target_name(fits.Header()) == "?"


def _mast_tree(tmp_path, entries):
    """Build a MAST-layout tree: {rootname: (fixture, CAST_FLT override)}."""
    for rootname, (src, filt) in entries.items():
        d = tmp_path / rootname
        d.mkdir()
        with fits.open(src) as hdul:
            if filt is not None:
                hdul[0].header["CAST_FLT"] = filt
            hdul.writeto(d / f"{rootname}_a3f.fits")
    return tmp_path


def test_census_field_classifies_1992_era_exposures(tmp_path):
    """The 1992 schema no longer lands everything in "ref": TARGETID identifies
    the target, F5ND is the attenuator in *both* eras, and PUPIL — which has no
    OFAD and is unsupported in Position mode — is set aside as its own role."""
    raw = _mast_tree(tmp_path, {
        "f0zk0l08m": (MINI_B, None),        # F583W  -> ref
        "f0v40101m": (MINI_1992, None),     # PUPIL  -> pupil / target
        "f0v40199m": (MINI_1992, "F5ND"),   # F5ND   -> wedge
    })
    exps = sc.census_field(raw, target_names=set())
    roles = {e.median.rootname + e.filter: e.role for e in exps}
    assert len(exps) == 3
    assert roles["f0zk0l08mF583W"] == "ref"
    assert roles["f0v40101mPUPIL"] == "pupil"
    assert roles["f0v40101mF5ND"] == "wedge"
    # every exposure carries a usable identity even without TARGNAME
    assert {e.targname for e in exps} == {"4031_11", "2939_11"}

    # naming the 1992 target by its TARGETID promotes it to "target"
    exps2 = sc.census_field(raw, target_names={"2939_11"})
    by_filt = {e.filter: e.role for e in exps2}
    assert by_filt["PUPIL"] == "target" and by_filt["F5ND"] == "target"
    assert by_filt["F583W"] == "ref"


def test_pupil_role_is_excluded_from_the_reference_plate(tmp_path):
    """A PUPIL exposure must never be absorbed into the F583W plate: reduce_field
    consumes only ref/wedge/target, so the new role removes it by construction."""
    raw = _mast_tree(tmp_path, {"f0v40101m": (MINI_1992, None)})
    exps = sc.census_field(raw, target_names=set())
    assert [e.role for e in exps] == ["pupil"]
    assert not [e for e in exps if e.role in ("ref", "wedge", "target")]


# --- (iii) frozen-model validity span ------------------------------------------


@pytest.fixture(scope="module")
def frozen():
    if not FROZEN.exists():
        pytest.skip("frozen FGS1r model not present")
    return sc.FrozenModel.load(FROZEN)


def test_shipped_model_still_loads_and_exposes_its_support(frozen):
    """No .npz format change: the span comes from the stored epoch table."""
    lo, hi = frozen.sse_support_jyear
    assert (lo, hi) == pytest.approx((2000.976, 2008.69), abs=0.02)
    vlo, vhi = frozen.sse_valid_jyear
    assert vlo == pytest.approx(lo - sc.SS_EXTRAPOLATION_MARGIN_YEAR)
    assert vhi == pytest.approx(hi + sc.SS_EXTRAPOLATION_MARGIN_YEAR)


def test_ss_at_inside_span_is_the_trend(frozen):
    t = 2003.5
    got = frozen.ss_at(t)
    want = frozen.sse_const_deg + (t - frozen.sse_t0_jyear) * frozen.sse_rate_deg_yr
    assert np.allclose(got[0], want)
    # the whole validation span evaluates without complaint
    assert frozen.ss_at(np.array([2000.45, 2003.0, 2006.25])).shape == (3, 2)


def test_ss_at_refuses_the_fgs3_era(frozen):
    """The headline case: extrapolating the FGS1r trend back to 1992-1999 —
    where FGS3's secular rho_A runs the *other way* (spec/03 §4.1) — must fail
    loudly, and only an explicit flag can override it."""
    with pytest.raises(ValueError, match="outside its validity range"):
        frozen.ss_at(1995.0)
    with pytest.raises(ValueError, match="FGS3 frozen model"):
        frozen.ss_at(np.array([2003.0, 1992.1]))  # one bad epoch is enough
    forced = frozen.ss_at(1995.0, allow_extrapolation=True)
    want = frozen.sse_const_deg + (1995.0 - frozen.sse_t0_jyear) * frozen.sse_rate_deg_yr
    assert np.allclose(forced[0], want)
    # and the extrapolated delta-rho_A has the sign the trend implies, i.e. it
    # is *not* a small number: this is what would have been applied silently
    assert abs(forced[0, 0] - frozen.sse_const_deg[0]) > 1e-3  # deg


def test_ss_at_tolerates_nan_epochs(frozen):
    assert np.isnan(frozen.ss_at(np.nan)).all()


# --- (iv) per-unit deadtime -----------------------------------------------------


def test_deadtime_is_keyed_by_unit():
    assert set(dt.DEADTIME_PER_PMT) == {1, 2, 3}
    assert dt.DEADTIME_PER_PMT[1] == {
        "xa": 2.0758907e-7, "xb": 2.3018460e-7,
        "ya": 2.1073730e-7, "yb": 2.2296980e-7,
    }
    for unit in (2, 3):
        assert set(dt.DEADTIME_PER_PMT[unit]) == {"xa", "xb", "ya", "yb"}
        assert set(dt.DEADTIME_PER_PMT[unit].values()) == {2.1e-7}  # flat estimate
    assert dt.deadtime_for(3) is dt.DEADTIME_PER_PMT[3]
    assert dt.DEADTIME_FGS1R is dt.DEADTIME_PER_PMT[1]  # legacy alias
    with pytest.raises(ValueError):
        dt.deadtime_for(4)


def test_flat_fgs3_deadtime_predicts_no_differential_null_shift():
    """Consequence of the flat FGS3 estimate, worth stating in a test: a
    symmetric tau pair cannot move the null (only tau_a != tau_b can), so any
    FGS3 deadtime "result" is a bound from the FGS1r asymmetry, not a
    measurement — see DEADTIME_PER_PMT's provisional note."""
    tau3 = dt.deadtime_for(3)
    tau1 = dt.deadtime_for(1)
    # at zero gain imbalance only the (tau_a - tau_b) term can shift the
    # plateau fraction: identically zero for FGS3's flat estimate, real for
    # FGS1r's measured pair
    assert dt.plateau_frac_shift(1e5, 0.0, tau3["xa"], tau3["xb"]) == 0.0
    assert abs(dt.plateau_frac_shift(1e5, 0.0, tau1["xa"], tau1["xb"])) > 1e-5


# --- (v) per-unit S-curve slope window ------------------------------------------


def test_slope_window_is_per_unit():
    assert set(wk.SLOPE_WINDOW) == {1, 2, 3}
    assert wk.SLOPE_WINDOW[1] == (0.003, 0.020)  # FGS1r value unchanged
    for unit in (1, 2, 3):
        lo, hi = wk.slope_window(unit)
        assert 0.001 <= lo < hi <= 0.050  # arcsec; sane S-curve scales
        assert wk.slope_window(unit) == wk.SLOPE_WINDOW[unit]
    with pytest.raises(ValueError):
        wk.slope_window(7)


def test_fit_slope_honors_the_given_window():
    """The window is a parameter of the fit, not a module constant: a synthetic
    S-curve that is linear inside 16 mas and folds over beyond it is recovered
    correctly by the FGS3 window and biased by a wider one."""
    d = np.linspace(-0.030, 0.030, 601)
    fes = np.where(np.abs(d) <= 0.016, -30.0 * d,
                   -30.0 * np.sign(d) * (0.032 - np.abs(d)))
    s_narrow, _, _ = wk._fit_slope(d, fes, wk.SLOPE_WINDOW[3])
    s_wide, _, _ = wk._fit_slope(d, fes, (0.003, 0.030))
    assert s_narrow == pytest.approx(-30.0, rel=1e-6)
    assert abs(s_wide) < 0.6 * abs(s_narrow)  # folded lobe drags the slope down


@pytest.mark.skipif(not FGS3_SERIES_RAW.is_dir(), reason="1992-1997 FGS3 raw data not available")
def test_fgs3_slope_window_measurement_reproduces():
    """Reproduce the 2026-08-12 measurement behind SLOPE_WINDOW[3] on a slice of
    the 1992-1997 FGS3 series: |K1| is flat out to the chosen 16 mas edge and
    drifts high beyond the lobe peak (the bias the per-unit window avoids)."""
    paths = sorted(FGS3_SERIES_RAW.glob("*/*_a3f.fits"))[::24]
    k1 = {0.016: [], 0.028: []}
    for p in paths:
        f = io.read_fgs_fits(p)
        fl = f.finelock_dv_mask() & f.valid_mask()
        wd = wk.walkdown_mask(f) & f.valid_mask()
        if int(fl.sum()) < 50 or int(wd.sum()) < 8:
            continue
        bg = wk.BACKGROUND_DEFAULTS[f.fgs_no]
        _, _, ya, yb = (c.astype(float) - b for c, b in zip(f.pmt, bg))
        with np.errstate(invalid="ignore", divide="ignore"):
            fes = np.where(ya + yb > 0, (ya - yb) / (ya + yb), np.nan)
        x, y = geometry.ss_to_xy(f.ssenca, f.ssencb, 3, epoch_jyear=f.epoch_jyear)
        ok = np.isfinite(x) & np.isfinite(y)
        dy = y - float(np.median(y[fl & ok]))
        approach = np.zeros(f.n_samples, bool)
        i0 = int(np.flatnonzero(wd)[0])
        after = np.flatnonzero(fl & (np.arange(f.n_samples) > i0))
        approach[i0 : (int(after[0]) if after.size else f.n_samples)] = True
        approach &= ok
        for outer in k1:
            s, _, _ = wk._fit_slope(dy[approach], fes[approach], (0.003, outer))
            if np.isfinite(s):
                k1[outer].append(abs(1.0 / s))
    assert len(k1[0.016]) >= 8, "too few fittable exposures to conclude"
    med16 = float(np.median(k1[0.016]))
    med28 = float(np.median(k1[0.028]))
    assert 0.019 <= med16 <= 0.044, med16  # inside the calfgsA k1s table range
    assert med28 > med16  # wider window reaches past the lobe peak, |K1| biased up


# --- (vi) era-keyed FineLock flag word ------------------------------------------


def test_flag_word_is_keyed_by_era_not_unit():
    assert set(io.FINELOCK_DV_WORDS) == {io.PRE_PCS_ERA, io.POST_PCS_ERA}
    assert io.FINELOCK_DV_WORDS[io.PRE_PCS_ERA] == 0x30800000  # FL|DV|SP
    assert io.FINELOCK_DV_WORDS[io.POST_PCS_ERA] == 0x30880000  # + PCS (bit 19)
    assert io.finelock_dv_word(io.POST_PCS_ERA) == 0x30880000
    with pytest.raises(ValueError):
        io.finelock_dv_word("whenever")
    # the calendar fallback brackets the Nov-2000 PCS change
    assert io.product_era_from_date(io.PCS_ERA_START_MJD - 1) == io.PRE_PCS_ERA
    assert io.product_era_from_date(io.PCS_ERA_START_MJD) == io.POST_PCS_ERA


@pytest.mark.parametrize(
    "path, era, n_finelock",
    [(MINI_A, io.POST_PCS_ERA, 1080), (MINI_B, io.PRE_PCS_ERA, 1080),
     (MINI_1992, io.PRE_PCS_ERA, 1080)],
)
def test_both_channel_layouts_keep_working(path, era, n_finelock):
    """Both product generations resolve their own era and extract the same
    FineLock windows as before (the counts are the committed expected values)."""
    f = io.read_fgs_fits(path)
    assert f.product_era == era
    assert int(f.finelock_dv_mask().sum()) == n_finelock


def test_fgs2_astrometer_no_longer_raises():
    """The old per-unit dict had no FGS2 key: any FGS2 astrometer file raised
    KeyError.  Era keying serves every unit."""
    n = 600
    words = np.full(n // 6, 0x30880000, dtype=np.int64)
    flags = np.full(n, io.FILL_SENTINEL, dtype=np.int64)
    flags[: words.size] = words
    ch = np.full(n, 1000, dtype=np.int64)
    f = io.FgsFile(
        path=Path("<synthetic>"), rootname="fsyn0101m", fgs_no=2, astrometer_fgs=2,
        mode="POSITION", header=fits.Header(),
        channels={"PMTXA": ch, "PMTXB": ch, "PMTYA": ch, "PMTYB": ch,
                  "SSENCA": ch, "SSENCB": ch, "FLAGS": flags},
        time_sec=(51900.0 - io.SEC1985_EPOCH_MJD) * 86400.0 + 0.025 * np.arange(n),
    )
    assert f.product_era == io.POST_PCS_ERA
    assert int(f.finelock_dv_mask().sum()) == n


# --- (vii) alignment-point era guard --------------------------------------------


def test_alignment_point_eras():
    """Boundaries translated from get_pcs_alignment_pt.f:64-90."""
    from astropy.time import Time

    assert dva.ALIGNMENT_V1_ERA_END_MJD == Time("1993-03-07").mjd  # 1993 day 066
    assert dva.ALIGNMENT_HEADER_ERA_START_MJD == Time("2001-01-01").mjd
    assert dva.alignment_point_era(48000.0) == "v1"  # 1990
    assert dva.alignment_point_era(50600.0) == "grand_slew"  # 1997
    assert dva.alignment_point_era(52000.0) == "header"  # 2001


def test_alignment_point_unchanged_without_a_date():
    """Legacy call signature and values are untouched (tests/test_dva.py locks
    the formula; this pins that the guard is opt-in)."""
    assert dva.alignment_point(1, -48.0, -35.0) == pytest.approx((32.7, 680.0))
    assert dva.alignment_point(3, 0.0, 0.0) == pytest.approx((3.45, 727.190))


def test_alignment_point_refuses_the_grand_slew_era():
    """1993-066..2000 needs the undelivered grand.slew file — exactly the FGS3
    FGS3 span.  Silently returning the post-2001 formula there is the bug."""
    with pytest.raises(ValueError, match="grand_slew"):
        dva.alignment_point(3, 0.0, 0.0, mjd_utc=50600.0)
    with pytest.raises(ValueError, match="v1"):
        dva.alignment_point(3, 0.0, 0.0, mjd_utc=48000.0)
    # 2001+ data are the branch this function implements
    assert dva.alignment_point(3, 0.0, 0.0, mjd_utc=52000.0) == pytest.approx(
        dva.alignment_point(3, 0.0, 0.0))
    # explicit override for exploratory work
    forced = dva.alignment_point(3, 0.0, 0.0, mjd_utc=50600.0,
                                 allow_missing_grand_slew=True)
    assert forced == pytest.approx(dva.alignment_point(3, 0.0, 0.0))


def test_v1_mode_dva_needs_no_alignment_point():
    """Why the guard is not a blocker: the production path (v1_mode) ignores the
    alignment point entirely, so FGS3-era DVA still runs."""
    q = dva.attitude_quaternion(217.0, -62.0, 260.0, fgs=3)
    vel = np.array([10.0, -20.0, 5.0])
    a = dva.deaberrate_xy(10.0, 700.0, vel, q, None, fgs=3, astfgs=3, v1_mode=True)
    b = dva.deaberrate_xy(10.0, 700.0, vel, q, (3.45, 727.19),
                          fgs=3, astfgs=3, v1_mode=True)
    assert a == pytest.approx(b)  # the alignment point is not consulted
