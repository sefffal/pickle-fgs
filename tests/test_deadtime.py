"""PMT deadtime model: bright-target F5ND bias refutation.

Unit tests exercise picklefgs.deadtime (exact nonparalyzable model, calfgsA
constants, DHB 5.2.3 cancellation structure).
"""

from __future__ import annotations

import numpy as np
import pytest

from picklefgs import deadtime as dt

TAU_XA, TAU_XB = dt.DEADTIME_FGS1R["xa"], dt.DEADTIME_FGS1R["xb"]


# ---------------------------------------------------------------- unit ----

def test_rate_roundtrip():
    r = np.array([1e3, 1e4, 1e5, 5e5])
    assert np.allclose(dt.true_rate(dt.measured_rate(r, TAU_XA), TAU_XA), r)


def test_zero_rate_undistorted():
    assert dt.plateau_frac_shift(0.0, 0.05, TAU_XA, TAU_XB) == pytest.approx(0.0)
    assert dt.slope_ratio(0.0, 0.05, TAU_XA, TAU_XB) == pytest.approx(1.0)
    assert dt.null_shift_arcsec(0.0, -20.0, 0.05, TAU_XA, TAU_XB, "true") == (
        pytest.approx(0.0, abs=1e-12))


def test_symmetric_tau_balanced_pair_no_shift():
    # equal deadtimes + no gain imbalance: pure compression, no null shift
    sh = dt.null_shift_arcsec(3e5, -20.0, 0.0, 2.1e-7, 2.1e-7, "true")
    assert abs(sh) < 1e-12
    # but the slope still compresses by ~ R_pmt * tau
    ratio = dt.slope_ratio(3e5, 0.0, 2.1e-7, 2.1e-7)
    assert ratio == pytest.approx(1.0 - 1.5e5 * 2.1e-7, rel=0.05)


def test_onboard_cancellation_is_exact():
    # DHB 5.2.3: baseline measured at the same total rate -> lock at f = 0
    for total, beta in [(3.3e5, 0.035), (4e5, -0.07), (1e4, 0.0)]:
        sh = dt.null_shift_arcsec(total, -22.0, beta, TAU_XA, TAU_XB, "onboard")
        assert abs(sh) * 1e3 < 1e-6  # mas


def test_plateau_shift_first_order():
    total, beta = 2e5, 0.04
    exact = dt.plateau_frac_shift(total, beta, TAU_XA, TAU_XB)
    r = total / 2
    first = -(r / 2) * ((TAU_XA - TAU_XB) + beta * (TAU_XA + TAU_XB))
    assert exact == pytest.approx(first, rel=0.05)


def test_zeta_gem_regime_upper_bound():
    # at the measured zeta Gem target rate the no-cancellation branch is
    # bounded ~0.03 mas -- two orders below the +3.5 mas bright-target signal
    sh = dt.null_shift_arcsec(2 * 1.66e5, -22.1, 0.035, TAU_XA, TAU_XB, "true")
    assert 0.0 < sh * 1e3 < 0.06
