"""Acceptance: Gaia DR4 <-> FGS cross-match.

Fast tests run from the checked-in mini exposure + mini Gaia sample; the
full-field acceptance tests need the M35 proposal-8469 data through the data/
symlinks (skipped when absent) and compare against an audited reference
commanded-coordinate cross-match (ofad_gaia_crossmatch.csv).
"""

import csv
from pathlib import Path

import numpy as np
import pytest

from picklefgs import crossmatch as cm
from picklefgs import dva, io, refframe

REPO = Path(__file__).resolve().parents[1]
MINI_FITS = REPO / "tests/data/mini_layout_a_f6at0101m_a1f.fits"
MINI_GAIA = REPO / "tests/data/gaia_m35_mini.npz"
OFAD_RAW = REPO / "data/ofad_calibration/raw/proposal_8469/mastDownload/HST"
GAIA_FULL = REPO / "products/gaia_dr4_m35.fits"
PRIOR_CSV = REPO / "data/ofad_calibration/ofad_gaia_crossmatch.csv"

# Gaia counterpart of target 8469_35 (commanded coords match to 0.15";
# next-nearest catalog star is 16" away).
MINI_SOURCE_ID = 3426271063301260544

needs_ofad = pytest.mark.skipif(
    not (OFAD_RAW.is_dir() and GAIA_FULL.is_file() and PRIOR_CSV.is_file()),
    reason="M35 proposal-8469 data / Gaia catalog / prior cross-match not available",
)


# --- attitude mapping (dva.xy_to_sky / sky_to_xy) ---------------------------


def test_xy_sky_roundtrip():
    rng = np.random.default_rng(7)
    x = rng.uniform(-500, 500, 200)
    y = rng.uniform(560, 840, 200)
    att = (92.25505, 24.58277, 269.5941)
    ra, dec = dva.xy_to_sky(x, y, *att, fgs=1)
    xb, yb = dva.sky_to_xy(ra, dec, *att, fgs=1)
    assert np.max(np.hypot(xb - x, yb - y)) < 1e-9  # arcsec

    # scalar in -> scalar out
    ra0, dec0 = dva.xy_to_sky(33.4, 680.6, *att, fgs=1)
    assert isinstance(ra0, float) and isinstance(dec0, float)


def test_sky_to_xy_behind_boresight_is_nan():
    att = (92.0, 24.0, 269.0)
    x, y = dva.sky_to_xy(92.0 + 180.0, -24.0, *att, fgs=1)
    assert np.isnan(x) and np.isnan(y)


def test_xy_to_sky_boresight_is_v1_axis():
    # (0, 0) in any FGS frame is the V1 boresight direction itself
    for fgs in (1, 2, 3):
        ra, dec = dva.xy_to_sky(0.0, 0.0, 92.25505, 24.58277, 269.5941, fgs)
        assert abs(ra - 92.25505) * np.cos(np.radians(dec)) * 3600 < 1e-6
        assert abs(dec - 24.58277) * 3600 < 1e-6


# --- natural place ties to the validated apparent-place chain ---------------


def test_natural_place_plus_aberration_equals_apparent_place():
    """natural_place must be exactly apparent_place minus deflection+aberration."""
    from astropy.time import Time

    gaia = cm.load_gaia_catalog(MINI_GAIA)
    t = Time("2000-12-20T18:00:00", scale="utc")
    ra_nat, dec_nat = cm.natural_place(gaia, t)

    obs = refframe.observer_state(t)
    em = np.linalg.norm(obs.pos_au - obs.sun_pos_au, axis=-1)
    u_app = refframe.aberrate(
        refframe.unit_vectors(ra_nat, dec_nat), obs.vel_km_s, sun_distance_au=em
    )
    ra_a = np.degrees(np.arctan2(u_app[:, 1], u_app[:, 0])) % 360.0
    dec_a = np.degrees(np.arcsin(u_app[:, 2]))

    ra_ref, dec_ref = refframe.apparent_place(
        gaia["ra"], gaia["dec"], gaia["parallax"], gaia["pmra"], gaia["pmdec"],
        t, rv_km_s=gaia["radial_velocity"], include_deflection=False,
    )
    sep_mas = 3.6e6 * np.hypot(
        (ra_a - ra_ref) * np.cos(np.radians(dec_ref)), dec_a - dec_ref
    )
    assert np.max(sep_mas) < 1e-3  # < 1 uas


# --- mini exposure end-to-end ------------------------------------------------


def test_mini_exposure_crossmatch():
    """Full chain on checked-in data: telemetry -> median -> Gaia identification."""
    f = io.read_fgs_fits(MINI_FITS)
    med = cm.finelock_median(f)
    assert med is not None
    assert med.n_finelock == 1080  # 27 s of clean FineLock in the 30 s window
    assert med.mad_x_arcsec < 0.01 and med.mad_y_arcsec < 0.01  # quiet lock

    gaia = cm.load_gaia_catalog(MINI_GAIA)
    rec = cm.crossmatch_exposure(med, gaia)

    # commanded-coordinate identification
    assert rec.matched_source_id == MINI_SOURCE_ID
    assert rec.matched_sep < 0.3  # measured 0.155"

    # measured-position identification agrees even before offset removal
    # (nearest neighbor is 16" from the target, beyond the ~12" offset)
    assert rec.nn_source_id == MINI_SOURCE_ID

    # the measured-minus-predicted offset is the documented FGS1r-to-ideal-
    # pickle-frame alignment signature (measured (-8.80, +7.92)")
    assert 5.0 < np.hypot(rec.dx_arcsec, rec.dy_arcsec) < 20.0

    # re-matching with the exposure's own offset closes exactly (inverse pair)
    rec2 = cm.crossmatch_exposure(med, gaia, offset_xy=(rec.dx_arcsec, rec.dy_arcsec))
    assert rec2.nn_source_id == MINI_SOURCE_ID
    assert rec2.nn_sep < 1e-6
    assert rec2.dx_arcsec == pytest.approx(rec.dx_arcsec)  # offset not folded in


def test_missing_gaia_columns_rejected(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, ra=np.array([1.0]), dec=np.array([2.0]))
    with pytest.raises(ValueError, match="missing columns"):
        cm.load_gaia_catalog(bad)


# --- full proposal-8469 acceptance -------------------------------------------


@pytest.fixture(scope="module")
def full_field():
    gaia = cm.load_gaia_catalog(GAIA_FULL)
    pass1 = cm.crossmatch_directory(OFAD_RAW, gaia)
    offset = cm.alignment_offset(pass1)
    pass2 = cm.crossmatch_directory(OFAD_RAW, gaia, offset_xy=offset)
    return gaia, pass1, offset, pass2


@needs_ofad
def test_all_targets_match_prior_art(full_field):
    """Every 8469 target maps to exactly one Gaia source; IDs equal prior art."""
    _, pass1, _, _ = full_field
    assert len(pass1) == 417  # of 420 observations; three never settle on their star

    by_target: dict[str, set] = {}
    for r in pass1:
        by_target.setdefault(r.median.target_id, set()).add(r.matched_source_id)
    assert len(by_target) == 65
    assert all(len(s) == 1 for s in by_target.values())
    ours = {t: next(iter(s)) for t, s in by_target.items()}
    # no Gaia source claimed by two targets
    assert len(set(ours.values())) == len(ours)

    with open(PRIOR_CSV) as fh:
        prior = {row["target_id"]: int(row["gaia_source_id"]) for row in csv.DictReader(fh)}
    # the same star keeps its ID, except three that DR4 renumbered (positions
    # agree with the old IDs to < 7 mas)
    assert {t for t in ours if ours[t] != prior[t]} == {"8469_1", "8469_45", "8469_49"}

    seps = np.array([r.matched_sep for r in pass1])
    assert np.median(seps) < 0.5  # measured 0.265"
    assert seps.max() < 3.0  # measured 2.56"


@needs_ofad
def test_measured_positions_identify_the_same_stars(full_field):
    """Offset-corrected FineLock medians re-identify the matched sources."""
    _, pass1, offset, pass2 = full_field

    # first-cut FGS1r alignment: stable regression anchor (measured
    # (-9.66, +7.19)" over 420 exposures, 5 days)
    assert np.hypot(offset[0] - (-9.66), offset[1] - 7.19) < 1.0

    agree1 = sum(r.nn_index == r.matched_index for r in pass1)
    agree2 = sum(r.nn_index == r.matched_index for r in pass2)
    assert agree2 >= 410  # measured 415/420 (pass 1: 298 -- offset matters)
    assert agree2 > agree1

    # every pass-2 disagreement is a known close pair (sep < 2.5" < residual
    # distortion) -- flagged for the plate-solve stage
    close_pairs = {"8469_38", "8469_32", "8469_81", "8469_1", "8469_45"}
    assert {r.median.target_id for r in pass2 if r.nn_index != r.matched_index} <= close_pairs

    # residual after global-offset removal = pre-OFAD distortion + attitude
    # error; bounds what the instrument model must absorb
    res = np.array(
        [[r.dx_arcsec - offset[0], r.dy_arcsec - offset[1]] for r in pass2]
    )
    rr = np.hypot(res[:, 0], res[:, 1])
    assert np.median(rr) < 2.0  # measured 1.34"
    assert rr.max() < 5.0  # measured 3.88"


def test_settled_drops_the_slide_and_nothing_else():
    rng = np.random.default_rng(0)
    n = 1500
    x, y = rng.normal(0, 0.003, (2, n))
    assert cm.settled(x, y).all()
    slide = y + np.where(np.arange(n) < 700, np.linspace(0.8, 0.0, n) * 0 + 0.8 * (1 - np.arange(n) / 700).clip(0), 0.0)
    on = cm.settled(x, slide)
    assert not on[:600].any() and on[-700:].all()
    assert abs(np.median(slide)) > 0.004 and abs(np.median(slide[on])) < 0.001
    assert cm.settled(x, y + np.linspace(0.0, 2.0, n)) is None  # never came to rest
    creep = y + 0.5 * (1 - np.arange(n) / (0.8 * n)).clip(0)  # on the star for the last quarter only
    assert cm.settled(x, creep) is None
    late = y + np.where(np.arange(n) > 1300, 0.3, 0.0)  # lost at the very end
    assert cm.settled(x, late)[:1200].all() and not cm.settled(x, late)[1400:].any()
