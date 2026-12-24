"""Acceptance: reader output must match an audited reference
FineLock extraction (ofad_finelock_samples.npz) on the M35 proposal-8469 data.

These tests need the real datasets reachable through the data/ symlinks and are
skipped automatically when absent. Runtime is a few minutes (421 FITS files).
"""

from pathlib import Path

import numpy as np
import pytest

from picklefgs.io import read_fgs_fits, read_observation

REPO = Path(__file__).resolve().parents[1]
OFAD_RAW = REPO / "data/ofad_calibration/raw/proposal_8469/mastDownload/HST"
ORACLE_NPZ = REPO / "data/ofad_calibration/ofad_finelock_samples.npz"
FGS3_RAW = REPO / "data/proxima_cen/raw/mastDownload/HST"

needs_ofad = pytest.mark.skipif(
    not (OFAD_RAW.is_dir() and ORACLE_NPZ.is_file()),
    reason="M35 proposal-8469 data / oracle NPZ not available",
)
needs_fgs3 = pytest.mark.skipif(
    not FGS3_RAW.is_dir(), reason="1992-1997 FGS3 raw data not available"
)

# The oracle kept only observations with >= 50 FineLock samples
# (extract_ofad_positions.py:125).
ORACLE_MIN_FINELOCK = 50


def _oracle_replica_flag_mask(f):
    """FineLock mask with the oracle's float-based flag indexing.

    extract_ofad_positions.py:93-96 computed the 6.67 Hz flag slot as
    ``int((time[i]-t0)/(6*dt))``; float rounding pulls roughly half of the
    ``i % 6 == 0`` samples into the *previous* flag slot. The correct mapping
    is ``i // 6`` (spec/01 §3), which picklefgs.io implements — this replica
    exists only to compare bit-for-bit against the cached oracle NPZ.
    """
    from picklefgs.io import finelock_dv_word

    n = f.n_samples
    dt = float(f.header["CD1_1"])
    n_flag = n // 6
    words = f.flags_raw[:n_flag].astype(np.int64)
    # exact float path of the oracle: (t0 + i*dt) - t0, NOT i*dt — the
    # cancellation at t0 ~ 5e8 s is part of the behaviour being replicated
    elapsed = f.time_sec - f.time_sec[0]
    fi = np.minimum((elapsed / (dt * 6)).astype(int), n_flag - 1)
    return words[fi] == finelock_dv_word(f.product_era)


def _extract(rootname: str, replica: bool):
    """FineLock extraction with picklefgs.io, mirroring the oracle's selection."""
    f = read_fgs_fits(OFAD_RAW / rootname / f"{rootname}_a1f.fits")
    mask = _oracle_replica_flag_mask(f) if replica else f.finelock_dv_mask()
    n_fl = int(mask.sum())
    if n_fl < ORACLE_MIN_FINELOCK:
        return None
    fes_x, fes_y = f.fes()
    return {
        "time_sec": f.time_sec[mask],
        "ssenca": f.ssenca[mask].astype(np.float64),
        "ssencb": f.ssencb[mask].astype(np.float64),
        "fes_x": fes_x[mask],
        "fes_y": fes_y[mask],
        "target_id": f.target_id,
        "date_obs": str(f.header["DATE-OBS"]),
    }


@needs_ofad
def test_finelock_extraction_matches_oracle():
    """Bit-for-bit agreement with the cached oracle, using its flag indexing."""
    oracle = np.load(ORACLE_NPZ, allow_pickle=True)
    rootnames_all = sorted(p.name for p in OFAD_RAW.iterdir() if not p.name.startswith("."))

    mismatches = []
    n_samples_total = 0
    cursor = 0
    obs_i = 0

    for rn in rootnames_all:
        ours = _extract(rn, replica=True)
        if ours is None:
            continue
        assert oracle["rootname"][obs_i] == rn, (
            f"observation order diverges at #{obs_i}: {oracle['rootname'][obs_i]} != {rn}"
        )
        n = len(ours["time_sec"])
        sl = slice(cursor, cursor + n)
        obs_mask = oracle["obs_idx"] == obs_i
        assert obs_mask.sum() == n, f"{rn}: {obs_mask.sum()} oracle vs {n} our FineLock samples"
        for ok, mk in (
            ("mjd", "time_sec"),  # oracle 'mjd' actually holds raw seconds
            ("ssenca", "ssenca"),
            ("ssencb", "ssencb"),
            ("fes_x", "fes_x"),
            ("fes_y", "fes_y"),
        ):
            if not np.array_equal(oracle[ok][sl], ours[mk]):
                mismatches.append((rn, ok))
        assert oracle["target_id"][obs_i] == ours["target_id"]
        assert oracle["date_obs"][obs_i] == ours["date_obs"]
        cursor += n
        n_samples_total += n
        obs_i += 1

    assert not mismatches, f"value mismatches: {mismatches[:10]}"
    assert obs_i == len(oracle["rootname"]), (
        f"kept {obs_i} observations, oracle has {len(oracle['rootname'])}"
    )
    assert n_samples_total == len(oracle["mjd"])


@needs_ofad
def test_correct_flag_mapping_differs_only_at_boundaries():
    """Our i//6 mapping vs the oracle's float indexing: differences must be
    confined to i % 6 == 0 samples at flag-word transitions, a handful per
    observation (one 25 ms sample per FineLock entry/exit)."""
    rootnames = sorted(p.name for p in OFAD_RAW.iterdir() if not p.name.startswith("."))
    total_diff = 0
    total_fl = 0
    for rn in rootnames[::5]:
        f = read_fgs_fits(OFAD_RAW / rn / f"{rn}_a1f.fits")
        correct = f.finelock_dv_mask()
        replica = _oracle_replica_flag_mask(f)
        diff = np.flatnonzero(correct != replica)
        assert np.all(diff % 6 == 0), rn
        assert diff.size <= 10, (rn, diff.size)  # few transitions per obs
        total_diff += diff.size
        total_fl += int(correct.sum())
    # the artifact is a per-transition edge effect, not a bulk shift
    assert total_diff < 0.005 * total_fl, (total_diff, total_fl)


@needs_ofad
def test_state_vectors_and_time_axis_all_ofad():
    """Header state vectors in km / km/s; time axis agrees with AUTOS start."""
    rootnames = sorted(p.name for p in OFAD_RAW.iterdir() if not p.name.startswith("."))
    checked = 0
    for rn in rootnames[::10]:
        f = read_fgs_fits(OFAD_RAW / rn / f"{rn}_a1f.fits")
        pos, vel = f.state_vector()
        assert 6500.0 < np.linalg.norm(pos) < 7200.0, rn  # km (LEO)
        assert 7.0 < np.linalg.norm(vel) < 8.0, rn  # km/s
        # telemetry starts at/just before the actual obs start, never after
        # by more than a sample, and never more than a few minutes early
        dt_start = (f.obs_start_time().mjd - f.time_mjd_utc()[0]) * 86400.0
        assert -1.0 < dt_start < 300.0, (rn, dt_start)
        checked += 1
    assert checked >= 40


@needs_ofad
def test_read_observation_loads_all_units():
    rn = "f6at0101m"
    obs = read_observation(OFAD_RAW / rn)
    assert set(obs.files) == {1, 2, 3}
    assert obs.astrometer.fgs_no == obs.astrometer.astrometer_fgs == 1
    assert [g.fgs_no for g in obs.guiders] == [2, 3]
    assert obs.parts.visit_id == "f6at01"
    # all three units cover the same interval on the same 40 Hz clock
    t0s = [f.time_sec[0] for f in obs.files.values()]
    assert max(t0s) - min(t0s) < 1.0


@needs_fgs3
def test_layout_b_reads_and_finds_finelock():
    roots = sorted(p.name for p in FGS3_RAW.iterdir() if not p.name.startswith("."))[:25]
    n_with_fl = 0
    for rn in roots:
        p = FGS3_RAW / rn / f"{rn}_a3f.fits"
        if not p.exists():
            continue
        f = read_fgs_fits(p)
        assert f.n_channels == 17
        assert f.fgs_no == 3
        if f.finelock_dv_mask().sum() >= 50:
            n_with_fl += 1
    assert n_with_fl >= 5
