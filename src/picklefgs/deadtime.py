"""Physical model of PMT count-rate nonlinearity through the FineLock chain.

Bright-target F5ND FineLock bias candidate (calfgs-findings F11): the two
identified bright F5ND fields prefer wedge_x ≈ +3.5
mas over the frozen cross-filter wedge model while zeta Gem's Gaia-anchored F5ND witness
sits ON the model — target-specific and magnitude-flavored.  calfgsA carries
per-PMT deadtime constants but applies them to *photometry only*
(compute_magnitude.f:143-166, correction form
``n_true = n_meas / (1 - n_meas * 40 * tau)`` per 25 ms sample, i.e.
nonparalyzable ``m = r / (1 + r*tau)``); no rate term exists anywhere in the
position chain (xy_position_null.f).  This module prices what asymmetric
deadtime *would* do to the achieved FineLock null, exactly.

Fringe model (spec/05 (d); walkdown.py conventions).  Per interferometer
axis, PMT pair (A, B) with gain imbalance ``beta`` and interferometric
modulation ``f`` (f = 0 at the true null and far off the fringe; the
Koesters prism conserves A+B, so the *total* rate is the same at the
plateau and at the null):

    A(f) = (T/2) (1 + beta) (1 + f)        [true rates, counts/s]
    B(f) = (T/2) (1 - beta) (1 - f)
    S_true = (A - B)/(A + B) = (beta + f)/(1 + beta f)

so the off-fringe plateau reads S = beta (the walkdown ``frac_wd``) and the
FES slope near null is dS/dx = (1 - beta^2) df/dx.

Cancellation structure (DHB §5.2.3, p. 107, verified against the PDF-page
text): the Fine Guidance Electronics measures DIFF and SUM once, **at the
start of the WalkDown** (off-fringe plateau, 0.4 s for V < 12.5), and
computes the fine error signal from those stored values for the remainder
of the acquisition — lock lands where the *measured* fraction equals the
*measured* plateau fraction.  Because per-PMT rates at the true null equal
the plateau rates exactly, any static rate nonlinearity distorts both
identically and cancels at first order: **classical deadtime does not shift
the achieved null through the onboard chain** (branch ``baseline='onboard'``
below).  What survives:

* symmetric distortion compresses the S-curve slope by ≈ (1 - R·tau) — an
  *observable* used as the deadtime diagnostic, not a position bias;
* the no-cancellation branch (``baseline='true'``) — the pessimistic upper
  bound, physical only if the effective baseline were rate-free;
* any *slow* differential A/B gain change between the 0.4 s baseline
  measurement and the FineLock tracking minutes later (PMT dynode sag has
  exactly this signature; classical microsecond deadtime does not):
  shift = d(frac)/slope, see :func:`sag_shift`.

All rates are true incident counts/s per PMT unless stated; measured counts
per 25 ms sample convert as rate = counts * 40.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "DEADTIME_PER_PMT",
    "DEADTIME_FGS1R",
    "deadtime_for",
    "SAMPLE_HZ",
    "measured_rate",
    "true_rate",
    "pair_rates",
    "measured_frac",
    "plateau_frac_shift",
    "slope_ratio",
    "null_shift_frac",
    "null_shift_arcsec",
    "sag_shift",
]

#: Per-unit, per-PMT nonparalyzable deadtime [s], keyed by FGS unit number
#: (FGSNO) then PMT ("xa"/"xb"/"ya"/"yb").  Straight from calfgsA
#: ``fsrc/compute_magnitude.f:156-169``, which sets all three units'
#: constants side by side:
#:
#: * FGS1r (unit 1): four *measured*, per-PMT values;
#: * FGS2r2 (unit 2) and **FGS3 (unit 3): a flat 2.1e-7 estimate** — the
#:   source comment at :156-163 is explicit that "dead time is only
#:   calibrated for FGS1r; values used for FGS2r2 and FGS3 are estimates
#:   based upon FGS1r, not the 1.85d-7 from ground tests".
#:
#: **The FGS3 value is therefore provisional**: an FGS1r-derived guess with no
#: per-PMT asymmetry, i.e. exactly the ingredient this module's shift model is
#: sensitive to (an *asymmetric* tau_a - tau_b is what moves a null; a flat
#: symmetric value predicts zero differential effect by construction).  A real
#: FGS3 calibration does not exist (spec/08); until then treat FGS3
#: deadtime results as an order-of-magnitude bound, not a correction.
DEADTIME_PER_PMT: dict[int, dict[str, float]] = {
    1: {  # FGS1r, measured (compute_magnitude.f:156-159)
        "xa": 2.0758907e-7,
        "xb": 2.3018460e-7,
        "ya": 2.1073730e-7,
        "yb": 2.2296980e-7,
    },
    2: dict.fromkeys(("xa", "xb", "ya", "yb"), 2.1e-7),  # FGS2r2, estimate (:161-164)
    3: dict.fromkeys(("xa", "xb", "ya", "yb"), 2.1e-7),  # FGS3, estimate (:166-169)
}

#: Backwards-compatible alias for the FGS1r row.  Prefer
#: :func:`deadtime_for`, which forces the caller to say which unit.
DEADTIME_FGS1R: dict[str, float] = DEADTIME_PER_PMT[1]


def deadtime_for(fgs: int) -> dict[str, float]:
    """Per-PMT deadtime [s] of FGS unit ``fgs`` (:data:`DEADTIME_PER_PMT`).

    Raises for an unknown unit rather than falling back to FGS1r — the FGS1r
    values are asymmetric and unit-specific, and applying them to FGS3 would
    manufacture a differential shift that the (flat) FGS3 estimate does not
    support.
    """
    try:
        return DEADTIME_PER_PMT[int(fgs)]
    except KeyError:
        raise ValueError(f"no deadtime constants for FGS{fgs}; units are 1, 2, 3") from None

#: 40 Hz PMT sampling (25 ms accumulations).
SAMPLE_HZ = 40.0


def measured_rate(rate: float | np.ndarray, tau: float) -> float | np.ndarray:
    """Nonparalyzable deadtime: observed rate for true incident ``rate``."""
    return rate / (1.0 + rate * tau)


def true_rate(measured: float | np.ndarray, tau: float) -> float | np.ndarray:
    """Invert :func:`measured_rate` (the calfgsA correction form)."""
    return measured / (1.0 - measured * tau)


def pair_rates(
    total: float, beta: float, f: float | np.ndarray
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """True (A, B) rates at fringe modulation ``f`` (module docstring)."""
    a = 0.5 * total * (1.0 + beta) * (1.0 + f)
    b = 0.5 * total * (1.0 - beta) * (1.0 - f)
    return a, b


def measured_frac(
    total: float, beta: float, f: float | np.ndarray, tau_a: float, tau_b: float
) -> float | np.ndarray:
    """Deadtime-distorted (A-B)/(A+B) at fringe modulation ``f``."""
    if total == 0:  # zero-rate limit: the undistorted S-curve
        return (beta + f) / (1.0 + beta * f)
    a, b = pair_rates(total, beta, f)
    am, bm = measured_rate(a, tau_a), measured_rate(b, tau_b)
    return (am - bm) / (am + bm)


def plateau_frac_shift(
    total: float, beta: float, tau_a: float, tau_b: float
) -> float:
    """Distortion of the off-fringe plateau fraction, ``beta_m - beta``.

    First order: -(R/2)[(tau_a - tau_b) + beta (tau_a + tau_b)] with
    R = total/2 the per-PMT rate; this function is exact.
    """
    return float(measured_frac(total, beta, 0.0, tau_a, tau_b) - beta)


def slope_ratio(total: float, beta: float, tau_a: float, tau_b: float) -> float:
    """Measured/true FES slope at the null (exact, numeric derivative).

    Symmetric deadtime compresses the S-curve by ≈ (1 - R_pmt * tau); this
    is the direct empirical signature of deadtime at FineLock conditions —
    measurable from walkdown slope fits vs count rate.
    """
    df = 1e-6
    dm = (
        measured_frac(total, beta, +df, tau_a, tau_b)
        - measured_frac(total, beta, -df, tau_a, tau_b)
    ) / (2 * df)
    # true slope dS/df at f=0: (1 - beta^2)/(1 + beta*f)^2 -> 1 - beta^2
    return float(dm / (1.0 - beta**2))


def null_shift_frac(
    total: float,
    beta: float,
    tau_a: float,
    tau_b: float,
    baseline: str = "onboard",
) -> float:
    """Achieved-lock offset from the true null, in fringe-modulation units.

    Lock condition: measured fraction equals the servo baseline.

    * ``baseline='onboard'`` — baseline = plateau fraction measured at the
      same total rate (DHB §5.2.3 chain).  Identically zero for a flat
      envelope: the cancellation branch.
    * ``baseline='true'`` — baseline = the rate-free plateau value ``beta``:
      the no-cancellation upper bound.

    Returns f_L such that the star sits at fringe modulation f_L when the
    servo reads null.  Solved exactly (bisection on the monotonic branch).
    """
    if baseline == "onboard":
        target = measured_frac(total, beta, 0.0, tau_a, tau_b)
    elif baseline == "true":
        target = beta
    else:
        raise ValueError(f"unknown baseline {baseline!r}")

    def g(f: float) -> float:
        return float(measured_frac(total, beta, f, tau_a, tau_b)) - target

    lo, hi = -0.5, 0.5
    glo, ghi = g(lo), g(hi)
    if glo == 0.0:
        return lo
    if glo * ghi > 0:  # pragma: no cover - unphysical parameters
        raise ValueError("no null crossing in [-0.5, 0.5]")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if glo * gm <= 0:
            hi = mid
        else:
            lo, glo = mid, gm
    return 0.5 * (lo + hi)


def null_shift_arcsec(
    total: float,
    slope: float,
    beta: float,
    tau_a: float,
    tau_b: float,
    baseline: str = "onboard",
) -> float:
    """Achieved-lock position offset [arcsec] from the true null.

    ``slope`` is the *measured* signed FES slope dFES/dx [1/arcsec] near
    null (walkdown.py convention); positions convert as
    x = f * (1 - beta^2) / slope.
    """
    f_l = null_shift_frac(total, beta, tau_a, tau_b, baseline)
    return f_l * (1.0 - beta**2) / slope


def sag_shift(dfrac_sag: float, slope: float) -> float:
    """Position shift [arcsec] from a slow differential gain change.

    ``dfrac_sag`` = change of the plateau-equivalent fraction between the
    0.4 s onboard DIFF/SUM measurement and FineLock tracking (e.g. PMT
    dynode-sag differential droop).  The servo holds the *stored* baseline,
    so the star is displaced by the full fraction change over the slope —
    this channel does NOT cancel.
    """
    return dfrac_sag / slope
