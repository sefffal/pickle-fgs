"""Fast reader tests against the checked-in mini samples (no external data).

The mini files are real MAST telemetry windows cut by scripts/make_mini_samples.py;
the expected values in the *_expected.json files were computed by that script
independently of picklefgs.io. The full oracle comparison lives in
tests/test_io_acceptance.py.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from picklefgs.io import (
    END_OF_DATA_SENTINEL,
    FILL_SENTINEL,
    contiguous_intervals,
    parse_rootname,
    read_fgs_fits,
)

DATA = Path(__file__).parent / "data"

LAYOUTS = ["layout_a", "layout_b"]


@pytest.fixture(params=LAYOUTS)
def mini(request):
    label = request.param
    expected = json.loads((DATA / f"mini_{label}_expected.json").read_text())
    (fits_path,) = DATA.glob(f"mini_{label}_*.fits")
    return read_fgs_fits(fits_path), expected


def test_channels_mapped_by_gtype(mini):
    f, exp = mini
    assert f.n_channels == exp["n_channels"]
    assert f.n_samples == exp["n_samples"]
    for name in ("PMTXA", "PMTXB", "PMTYA", "PMTYB", "SSENCA", "SSENCB", "FLAGS"):
        assert name in f.channels
    if exp["n_channels"] == 17:
        for name in ("FESAVGX", "FESAVGY", "SSAVGA", "SSAVGB"):
            assert name in f.channels
    assert f.fgs_no == exp["fgs_no"]


def test_time_axis(mini):
    f, exp = mini
    assert f.time_sec[0] == pytest.approx(exp["crval1"], abs=0)
    assert np.all(np.diff(f.time_sec) > 0)
    # float64 resolution at t ~ 5e8 s is ~6e-8 s, so the step is only
    # approximately CD1_1 (the oracle extraction computes time identically)
    assert f.time_sec[1] - f.time_sec[0] == pytest.approx(exp["cd1_1"], rel=1e-5)
    # seconds-since-1985 epoch: MJD must land on the AUTOS observation start
    # (the mini window begins ~30 s after the original telemetry start)
    mjd0 = f.time_mjd_utc()[0]
    assert abs(mjd0 - f.obs_start_time().mjd) < 0.01


def test_finelock_mask_and_intervals(mini):
    f, exp = mini
    mask = f.finelock_dv_mask()
    assert int(mask.sum()) == exp["n_finelock"]
    assert int(np.flatnonzero(mask)[0]) == exp["first_finelock_index"]
    intervals = f.finelock_intervals()
    assert sum(b - a for a, b in intervals) == exp["n_finelock"]
    # the mini window was cut to start before the FineLock transition
    assert intervals[0][0] == exp["first_finelock_index"]


def test_finelock_encoder_medians(mini):
    f, exp = mini
    mask = f.finelock_dv_mask()
    assert np.median(f.ssenca[mask]) == exp["median_ssenca_finelock"]
    assert np.median(f.ssencb[mask]) == exp["median_ssencb_finelock"]


def test_fes(mini):
    f, exp = mini
    fes_x, fes_y = f.fes()
    mask = f.finelock_dv_mask()
    assert np.mean(fes_x[mask]) == pytest.approx(exp["mean_fes_x_finelock"], rel=1e-12)
    # during FineLock the S-curve value sits near the null
    assert abs(np.median(fes_x[mask])) < 0.2
    assert abs(np.median(fes_y[mask])) < 0.2


def test_flags_padding_is_fill(mini):
    f, exp = mini
    n_flag = f.n_samples // 6
    assert np.all(f.flags_raw[n_flag:] == FILL_SENTINEL)


def test_valid_mask_flags_padding_not_counted(mini):
    f, _ = mini
    # PMT/encoder channels in these windows contain no sentinels
    assert f.valid_mask().all()


def test_state_vector_units(mini):
    f, _ = mini
    pos, vel = f.state_vector()
    assert 6500.0 < np.linalg.norm(pos) < 7200.0  # km, LEO
    assert 7.0 < np.linalg.norm(vel) < 8.0  # km/s


def test_parse_rootname():
    p = parse_rootname("f6at0101m")
    assert (p.program, p.visit, p.exposure, p.source) == ("6at", "01", "01", "m")
    assert p.visit_id == "f6at01"
    with pytest.raises(ValueError):
        parse_rootname("j8ba01021")  # not an FGS rootname


def test_contiguous_intervals():
    assert contiguous_intervals(np.array([], dtype=bool)) == []
    assert contiguous_intervals(np.array([0, 0, 0], dtype=bool)) == []
    assert contiguous_intervals(np.array([1, 1, 1], dtype=bool)) == [(0, 3)]
    assert contiguous_intervals(np.array([0, 1, 1, 0, 1], dtype=bool)) == [(1, 3), (4, 5)]
    assert contiguous_intervals(np.array([1, 0, 0, 1, 1, 0], dtype=bool)) == [(0, 1), (3, 5)]


def test_sentinel_masking_synthetic(mini):
    f, _ = mini
    f.channels["SSENCA"] = f.channels["SSENCA"].copy()
    f.channels["SSENCA"][5] = FILL_SENTINEL
    f.channels["SSENCA"][7] = END_OF_DATA_SENTINEL
    m = f.valid_mask("SSENCA")
    assert not m[5] and not m[7]
    assert m.sum() == f.n_samples - 2
