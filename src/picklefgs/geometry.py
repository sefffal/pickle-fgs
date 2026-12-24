"""Star-selector geometry: encoder counts -> FGS object-space (x, y) and inverse.

Implements the exact spherical two-arm transform of calfgsA's ``ss_to_xy_for.f``
(the only complete public statement of this transformation — see
spec/02_star_selector_geometry.md), including the encoder LSB conversion, the
FGS3-only periodic encoder-error tables, and the March-2000 PMDB constants.

Conventions (spec/02 §2):

* Encoder LSB = 1,296,000" / (2**21 - 1) of *shaft* angle per count — the
  calfgsA divisor, i.e. 2,097,151 counts per revolution, not 2**21.  pickle-fgs
  adopts this convention throughout (spec/02 §2 caveat).
* Output (x, y) are arcseconds in object space, distorted (pre-OFAD), origin at
  pickle center.
* calfgsA's fill/end sentinels (99999998/99999999 counts) map to NaN here, not
  to calfgsA's 99999999.0 output sentinel.
* The star-selector constants are epoch-dependent: pass ``epoch_jyear`` (decimal
  Julian year of the observation) to the transform entry points to get the
  historical set in force at that date (:func:`param_set_for_epoch`, spec/02 §2
  step 3).  Omitting it keeps the March-2000 PMDB set, correct for FGS1r-era
  (>= 1997) data and *wrong* for the 1990s FGS3 archive.

The inverse is our own exact spherical solve (spec/02 §4 recommends against
porting the degraded ``xy_to_ss_for.f``).  The two-arm geometry is two-valued
("elbow" degeneracy: only cos(angle_b - angle_a) enters the forward transform);
the inverse returns the branch with (angle_b - angle_a) mod 2pi in (0, pi),
which matches observed flight encoder readings (spec/02 §7 DHB example) and
``xy_to_ss_for.f``'s own convention.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ENCODER_COUNTS_PER_REV",
    "LSB_ARCSEC",
    "ENCODER_SENTINELS",
    "StarSelectorParams",
    "PMDB_MARCH_2000",
    "POST_1993_OFAD",
    "PRE_LAUNCH",
    "PARAM_SET_ERAS",
    "EPOCH_1993_OFAD_JYEAR",
    "EPOCH_PMDB_JYEAR",
    "param_set_for_epoch",
    "params_for_epoch",
    "FGS3_SSA_ERR",
    "FGS3_SSB_ERR",
    "ss_to_xy",
    "xy_to_ss",
]

# calfgsA convention: full circle = 2**21 - 1 counts (ss_to_xy_for.f:172).
ENCODER_COUNTS_PER_REV = 2**21 - 1
# Arcsec of shaft angle per encoder count = 0.6179812517..." (spec/02 §7).
LSB_ARCSEC = 1.296e6 / ENCODER_COUNTS_PER_REV

# Fill / end-of-data encoder readings (ss_to_xy_for.f:143-148).
ENCODER_SENTINELS = (99999998, 99999999)

_DEG2RAD = np.pi / 180.0


@dataclass(frozen=True)
class StarSelectorParams:
    """Per-FGS star-selector constants (spec/02 §2 step 3).

    Angles in degrees; ``magnification`` is the dimensionless HST angular
    magnification M.  ``theta_b_offset_deg`` is 0 in every historical set (the
    kappa_B == 0 convention, McArthur 2002 p. 374).
    """

    theta_a_dev_deg: float
    theta_b_dev_deg: float
    theta_a_offset_deg: float
    theta_b_offset_deg: float
    magnification: float


# Active calfgsA set: spacecraft characteristics file (PMDB) as of March 2000,
# incl. FGS1r/FGS2r mini-OFAD results (ss_to_xy_for.f:84-96).  Treat as initial
# guesses for the Gaia refit, not truth (spec/02 §2 step 3 caveats).
PMDB_MARCH_2000: dict[int, StarSelectorParams] = {
    1: StarSelectorParams(6.816475654, 6.804827062, 0.845195201, 0.0, 57.399025811),
    2: StarSelectorParams(6.868205333, 6.772780000, 0.38637247, 0.0, 57.2363899),
    3: StarSelectorParams(6.902244037, 6.898154924, -0.58140887, 0.0, 57.39902581),
}

# Historical sets kept for provenance (ss_to_xy_for.f:56-80); required when
# reducing pre-1997 data against calfgsA-era conventions.
PRE_LAUNCH: dict[int, StarSelectorParams] = {
    1: StarSelectorParams(6.8851742, 6.86249, -0.049323366, 0.0, 57.2197188),
    2: StarSelectorParams(6.7595273, 6.77278, 0.56866557, 0.0, 57.2363899),
    3: StarSelectorParams(6.8525727, 6.85744, -0.6275796, 0.0, 57.043404),
}

POST_1993_OFAD: dict[int, StarSelectorParams] = {
    1: PRE_LAUNCH[1],
    2: PRE_LAUNCH[2],
    3: StarSelectorParams(6.868708354, 6.866711038, -0.670103683, 0.0, 57.043404),
}


# FGS3-only periodic encoder-error tables (ss_to_xy_for.f:101-137): empirical
# correction in arcsec of shaft angle, indexed by the 7 least-significant bits
# of the raw count (pattern repeats every 128 counts; ~8-11 mas peak in object
# space after /M — spec/02 §3).
FGS3_SSA_ERR = np.array([
    0.00, 0.01, -0.07, -0.03, 0.00, 0.00, -0.01, -0.03,
    0.06, 0.11, 0.09, 0.13, 0.11, 0.17, 0.18, 0.16,
    0.14, 0.22, 0.21, 0.19, 0.21, 0.29, 0.30, 0.32,
    0.34, 0.32, 0.36, 0.41, 0.40, 0.41, 0.39, 0.44,
    0.45, 0.44, 0.39, 0.47, 0.45, 0.46, 0.42, 0.47,
    0.41, 0.43, 0.37, 0.43, 0.38, 0.36, 0.34, 0.25,
    0.21, 0.19, 0.13, 0.11, 0.09, 0.05, 0.03, 0.01,
    -0.01, -0.03, -0.04, -0.16, -0.18, -0.07, -0.12, -0.06,
    -0.08, -0.10, -0.12, -0.11, -0.12, -0.07, -0.03, -0.11,
    -0.03, -0.11, -0.03, -0.05, -0.04, -0.09, -0.03, 0.01,
    -0.01, -0.03, 0.03, -0.02, 0.02, 0.00, -0.05, -0.09,
    -0.11, -0.17, -0.09, -0.17, -0.15, -0.30, -0.26, -0.24,
    -0.26, -0.31, -0.29, -0.35, -0.33, -0.25, -0.26, -0.32,
    -0.30, -0.26, -0.24, -0.29, -0.17, -0.19, -0.25, -0.20,
    -0.21, -0.16, -0.28, -0.20, -0.26, -0.17, -0.25, -0.17,
    -0.19, -0.18, -0.26, -0.18, -0.20, -0.18, -0.24, -0.18,
])

FGS3_SSB_ERR = np.array([
    0.00, -0.05, -0.14, -0.06, 0.10, 0.07, 0.16, 0.14,
    0.23, 0.17, 0.25, 0.23, 0.28, 0.27, 0.28, 0.33,
    0.38, 0.32, 0.29, 0.36, 0.34, 0.35, 0.37, 0.36,
    0.37, 0.35, 0.36, 0.28, 0.27, 0.21, 0.19, 0.14,
    0.09, 0.11, 0.06, -0.03, -0.12, -0.10, -0.08, -0.13,
    -0.19, -0.21, -0.23, -0.24, -0.22, -0.18, -0.23, -0.22,
    -0.29, -0.28, -0.27, -0.25, -0.27, -0.22, -0.24, -0.19,
    -0.21, -0.13, -0.14, -0.06, -0.05, -0.07, -0.05, 0.00,
    0.05, 0.06, 0.04, -0.01, 0.08, 0.13, 0.14, 0.12,
    0.13, 0.19, 0.24, 0.12, 0.13, 0.18, 0.20, 0.15,
    0.19, 0.11, 0.13, 0.14, 0.06, 0.07, 0.05, 0.01,
    0.02, 0.00, -0.05, -0.01, -0.08, -0.14, -0.19, -0.24,
    -0.33, -0.34, -0.36, -0.41, -0.50, -0.49, -0.46, -0.48,
    -0.47, -0.52, -0.54, -0.59, -0.57, -0.59, -0.58, -0.63,
    -0.58, -0.60, -0.55, -0.60, -0.56, -0.53, -0.52, -0.47,
    -0.43, -0.48, -0.39, -0.44, -0.33, -0.38, -0.30, -0.31,
])


# --- date -> parameter-set selection -----------------------------------------
#
# The three sets above are *epochs of the calibration*, not alternatives: which
# one calfgsA would have used depends on when the data were taken (spec/02 §2
# step 3 — "quote them if reducing pre-1997 data").  Boundaries adopted here:
#
#   t <  1993.026   PRE_LAUNCH      launch (1990.3) to the first on-orbit OFAD
#   t <  1997.0     POST_1993_OFAD  from the Spring-1993 OFAD (1993-01-10,
#                                   JD 2448997.8 = 1993.0261; spec/03 §5 table)
#   t >= 1997.0     PMDB_MARCH_2000 the active PMDB set, which folds in the
#                                   FGS1r/FGS2r mini-OFADs of 04/1997 and
#                                   04/2000 (ss_to_xy_for.f:84-86)

#: Julian year of the Spring-1993 OFAD (spec/03 §5 calibration-history table).
EPOCH_1993_OFAD_JYEAR = 1993.026
#: Julian year from which the March-2000 PMDB set applies.  **Provisional for
#: FGS3**: the PMDB comment justifies the set by the *FGS1r/FGS2r* mini-OFADs,
#: but its FGS3 constants also differ from POST_1993_OFAD (rho_A 6.9022 vs
#: 6.8687 deg, M 57.399 vs 57.043) and no source we hold dates that change —
#: it plausibly tracks the Fall-1995 or Spring-1997 delta-OFAD (spec/03 §5).
#: 1997.0 is spec/02 §2 step 3's "pre-1997 data" boundary (an open
#: question, spec/08).  A wrong choice here is absorbed by the per-epoch
#: (rho_A, kappa_A) of the frozen model to first order, but not exactly.
EPOCH_PMDB_JYEAR = 1997.0

#: (start_jyear, parameter set, name), ascending; ``-inf`` opens the first era.
PARAM_SET_ERAS: tuple[tuple[float, dict[int, StarSelectorParams], str], ...] = (
    (-np.inf, PRE_LAUNCH, "PRE_LAUNCH"),
    (EPOCH_1993_OFAD_JYEAR, POST_1993_OFAD, "POST_1993_OFAD"),
    (EPOCH_PMDB_JYEAR, PMDB_MARCH_2000, "PMDB_MARCH_2000"),
)


def param_set_for_epoch(epoch_jyear: float | None) -> dict[int, StarSelectorParams]:
    """The star-selector parameter set in force at ``epoch_jyear``.

    ``epoch_jyear`` is the observation date as a decimal Julian year (the
    UTC/TDB distinction is ~1e-8 yr and irrelevant against era boundaries
    years wide).  ``None`` selects :data:`PMDB_MARCH_2000` — the legacy
    default of calls without a date, and the correct set for all FGS1r-era
    (>= 1997) data.
    """
    if epoch_jyear is None:
        return PMDB_MARCH_2000
    t = float(epoch_jyear)
    if not np.isfinite(t):
        raise ValueError(f"epoch_jyear must be finite, got {epoch_jyear!r}")
    chosen = PARAM_SET_ERAS[0][1]
    for start, pset, _name in PARAM_SET_ERAS:
        if t >= start:
            chosen = pset
    return chosen


def params_for_epoch(ifgs: int, epoch_jyear: float | None) -> StarSelectorParams:
    """Per-unit star-selector constants for ``ifgs`` at ``epoch_jyear``.

    See :func:`param_set_for_epoch` for the era boundaries and units.
    """
    try:
        return param_set_for_epoch(epoch_jyear)[ifgs]
    except KeyError:
        raise ValueError(f"ifgs must be 1, 2, or 3; got {ifgs!r}") from None


def _params_for(
    ifgs: int,
    params: StarSelectorParams | None,
    epoch_jyear: float | None = None,
) -> StarSelectorParams:
    """Resolve the constants: explicit ``params``, else the era of ``epoch_jyear``.

    Passing both is refused rather than silently ignoring one of them (an
    explicit override and an observation date can disagree).
    """
    if params is not None:
        if epoch_jyear is not None:
            raise ValueError(
                "pass either params= or epoch_jyear=, not both "
                "(an explicit parameter set and an observation date can disagree)"
            )
        return params
    return params_for_epoch(ifgs, epoch_jyear)


def _lsb_corrections(ss_a, ss_b, ifgs: int):
    """FGS3 periodic encoder-error correction in arcsec of shaft angle.

    Table lookup on the 7 LSBs of the raw count (ss_to_xy_for.f:158-163);
    zero for FGS1/FGS2.
    """
    if ifgs != 3:
        return np.zeros(np.shape(ss_a)), np.zeros(np.shape(ss_b))
    return FGS3_SSA_ERR[ss_a & 127], FGS3_SSB_ERR[ss_b & 127]


def _spherical_xy(angle_a, angle_b, a_dev, b_dev, magnification):
    """Shaft angles [rad] -> object-space (x, y) [arcsec].

    The spherical two-arm composition of ``ss_to_xy_for.f:180-192`` (spec/02
    §2 steps 4-6), factored out so the star-selector-parameter sensitivity
    helpers below evaluate the *identical* operations; order preserved for
    bit-level agreement with calfgsA.
    """
    r_prime = np.arccos(
        np.cos(a_dev) * np.cos(b_dev)
        - np.sin(a_dev) * np.sin(b_dev) * np.cos(angle_b - angle_a)
    )
    arg = (np.cos(b_dev) - np.cos(a_dev) * np.cos(r_prime)) / (np.sin(a_dev) * np.sin(r_prime))
    v = np.arccos(np.clip(arg, -1.0, 1.0))  # clip == calfgsA's >=+1 / <=-1 clamps
    phi = angle_a + v

    r = r_prime / magnification
    x = np.sin(r) * np.cos(phi) / _DEG2RAD * 3600.0
    y = np.sin(r) * np.sin(phi) / _DEG2RAD * 3600.0
    return x, y


def _xy_to_angles(x, y, a_dev, b_dev, magnification):
    """Object-space (x, y) [arcsec] -> shaft angles [rad] (canonical branch).

    Exact inverse of :func:`_spherical_xy` on (angle_b - angle_a) mod 2pi in
    (0, pi); the angle-recovery core of :func:`xy_to_ss`.
    """
    sin_r = np.hypot(x, y) * _DEG2RAD / 3600.0
    r_prime = np.arcsin(sin_r) * magnification
    phi = np.arctan2(y, x)

    cos_rp, sin_rp = np.cos(r_prime), np.sin(r_prime)
    v = np.arccos(np.clip(
        (np.cos(b_dev) - np.cos(a_dev) * cos_rp) / (np.sin(a_dev) * sin_rp), -1.0, 1.0))
    angle_a = phi - v
    delta = np.arccos(np.clip(
        (np.cos(a_dev) * np.cos(b_dev) - cos_rp) / (np.sin(a_dev) * np.sin(b_dev)), -1.0, 1.0))
    angle_b = angle_a + delta
    return angle_a, angle_b


def apply_ss_param_offsets(
    x,
    y,
    ifgs: int,
    drho_a_deg,
    dkappa_a_deg,
    params: StarSelectorParams | None = None,
    *,
    epoch_jyear: float | None = None,
):
    """Re-derive (x, y) as if reduced with perturbed rho_A / kappa_A.

    ``x, y`` [arcsec] were produced by :func:`ss_to_xy` under ``params``
    (or the ``epoch_jyear`` era set; default PMDB set).  This recovers the exact shaft angles implied by the
    nominal reduction and re-runs the spherical composition with
    ``theta_a_dev_deg + drho_a_deg`` (rho_A, arm-A deviation angle) and
    ``theta_a_offset_deg + dkappa_a_deg`` (kappa_A, arm-A encoder zero-point;
    a shaft-angle shift of arm A only).  Exact -- no linearization; the FGS3
    LSB table correction is a property of the raw counts and cancels
    identically in this re-derivation.  All offsets in degrees (the McA02
    Figs. 3-6 rho_A/kappa_A unit -- see spec/03 §4.1).
    """
    p = _params_for(ifgs, params, epoch_jyear)
    a_dev = p.theta_a_dev_deg * _DEG2RAD
    b_dev = p.theta_b_dev_deg * _DEG2RAD
    angle_a, angle_b = _xy_to_angles(x, y, a_dev, b_dev, p.magnification)
    return _spherical_xy(
        angle_a + np.asarray(dkappa_a_deg) * _DEG2RAD,
        angle_b,
        a_dev + np.asarray(drho_a_deg) * _DEG2RAD,
        b_dev,
        p.magnification,
    )


def ss_params_jacobian(
    x,
    y,
    ifgs: int,
    params: StarSelectorParams | None = None,
    step_deg: float = 1e-3,
    *,
    epoch_jyear: float | None = None,
):
    """d(x, y)/d(rho_A, kappa_A) [arcsec/deg] at the measured positions.

    Central differences of :func:`apply_ss_param_offsets`; returns an array
    of shape ``(..., 2, 2)`` with ``J[..., i, j]`` = d(x, y)[i] / d(rho_A,
    kappa_A)[j].  Used by the instrument solve to fit per-orbit
    delta-rho_A/delta-kappa_A linearly (spec/03 §4.1, §7); linearization
    error is second-order in offsets of ~1e-3 deg (~ sub-microarcsecond).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    j = np.empty(x.shape + (2, 2))
    for col, (dr, dk) in enumerate([(step_deg, 0.0), (0.0, step_deg)]):
        xp, yp = apply_ss_param_offsets(x, y, ifgs, dr, dk, params, epoch_jyear=epoch_jyear)
        xm, ym = apply_ss_param_offsets(x, y, ifgs, -dr, -dk, params, epoch_jyear=epoch_jyear)
        j[..., 0, col] = (xp - xm) / (2.0 * step_deg)
        j[..., 1, col] = (yp - ym) / (2.0 * step_deg)
    return j


def ss_to_xy(
    ss_a,
    ss_b,
    ifgs: int,
    params: StarSelectorParams | None = None,
    *,
    epoch_jyear: float | None = None,
):
    """Star-selector encoder counts -> distorted object-space (x, y) [arcsec].

    Exact port of ``ss_to_xy_for.f`` (spec/02 §2), vectorized.  Sentinel
    encoder readings (99999998/99999999) yield NaN.

    Parameters
    ----------
    ss_a, ss_b
        Raw 21-bit encoder counts (integer array_like).
    ifgs
        FGS unit, 1/2/3.  Selects the default constants and gates the
        FGS3-only LSB error correction.
    params
        Override the star-selector constants (default: ``PMDB_MARCH_2000[ifgs]``).
        The FGS3 LSB correction is keyed on ``ifgs``, not on ``params``.
        Mutually exclusive with ``epoch_jyear``.
    epoch_jyear
        Observation date as a decimal Julian year; selects the historical
        parameter set in force at that date (:func:`param_set_for_epoch`).
        ``None`` (default) keeps the legacy March-2000 PMDB set — correct for
        all FGS1r-era data, **wrong for pre-1997 FGS3 data**, which is what
        this argument exists for.

    Returns
    -------
    x, y : ndarray (float64, arcsec, object space, pre-OFAD)
    """
    p = _params_for(ifgs, params, epoch_jyear)
    ss_a = np.asarray(ss_a)
    ss_b = np.asarray(ss_b)
    if not (np.issubdtype(ss_a.dtype, np.integer) and np.issubdtype(ss_b.dtype, np.integer)):
        raise TypeError("encoder counts must be integers (LSB-correction bit lookup)")

    bad = (
        (ss_a == ENCODER_SENTINELS[0]) | (ss_a == ENCODER_SENTINELS[1])
        | (ss_b == ENCODER_SENTINELS[0]) | (ss_b == ENCODER_SENTINELS[1])
    )

    ss_a_corr, ss_b_corr = _lsb_corrections(ss_a, ss_b, ifgs)

    a_dev = p.theta_a_dev_deg * _DEG2RAD
    b_dev = p.theta_b_dev_deg * _DEG2RAD

    # Counts -> shaft angles [rad] (ss_to_xy_for.f:174-178); operation order
    # preserved for bit-level agreement with calfgsA.
    angle_a = ((ss_a * LSB_ARCSEC + ss_a_corr) / 3600.0 + p.theta_a_offset_deg) * _DEG2RAD
    angle_b = ((ss_b * LSB_ARCSEC + ss_b_corr) / 3600.0 + p.theta_b_offset_deg) * _DEG2RAD

    # Spherical composition of the two fixed deviations (ss_to_xy_for.f:180-192).
    x, y = _spherical_xy(angle_a, angle_b, a_dev, b_dev, p.magnification)

    x = np.where(bad, np.nan, x)
    y = np.where(bad, np.nan, y)
    if x.ndim == 0:
        return float(x), float(y)
    return x, y


def xy_to_ss(
    x,
    y,
    ifgs: int,
    params: StarSelectorParams | None = None,
    *,
    epoch_jyear: float | None = None,
):
    """Distorted object-space (x, y) [arcsec] -> real-valued encoder counts.

    Exact spherical inverse of :func:`ss_to_xy` on the canonical branch
    (angle_b - angle_a) mod 2pi in (0, pi) — see module docstring.  Returns
    *float* counts normalized to [0, 2**21 - 1).

    FGS3 caveat: the LSB error correction (up to ~0.63" of shaft angle ~ 1
    count, keyed on the integer count's low bits) makes the count -> shaft-angle
    map non-monotonic, so within ~a table step of some count values the inverse
    is genuinely multivalued.  This function returns a *self-consistent*
    solution (its count reproduces the input shaft angle exactly under the
    forward correction rule) nearest the uncorrected estimate; it may differ
    from the count that produced (x, y) by up to ~1 count in those ambiguous
    zones while still mapping back to the same (x, y).

    ``params`` / ``epoch_jyear`` select the constants exactly as in
    :func:`ss_to_xy` (and must be the same ones used there for a round trip).

    Not a port of the degraded ``xy_to_ss_for.f`` (spec/02 §4).
    """
    p = _params_for(ifgs, params, epoch_jyear)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    a_dev = p.theta_a_dev_deg * _DEG2RAD
    b_dev = p.theta_b_dev_deg * _DEG2RAD

    # Undo magnification/projection, recover the two shaft angles (canonical
    # branch: + elbow) -- see _xy_to_angles.
    angle_a, angle_b = _xy_to_angles(x, y, a_dev, b_dev, p.magnification)

    def _counts(angle, offset_deg, err_table):
        # Normalize to [0, full revolution) *before* the FGS3 bin lookup: the
        # 128-count table period does not divide the 2097151-count revolution,
        # so a negative-equivalent count indexes the wrong bin.
        full_rev_arcsec = ENCODER_COUNTS_PER_REV * LSB_ARCSEC
        shaft_arcsec = np.asarray(
            ((angle / _DEG2RAD - offset_deg) * 3600.0) % full_rev_arcsec)
        counts = shaft_arcsec / LSB_ARCSEC
        if ifgs == 3:
            # The correction is keyed on the low bits of the *integer* count,
            # so solve count = (shaft - table[count & 127]) / LSB by scanning
            # candidate integer counts around the uncorrected estimate and
            # keeping a self-consistent solution (round(c) == candidate)
            # nearest that estimate.  See the docstring caveat on ambiguity.
            cand = np.round(counts).astype(np.int64)[..., None] + np.arange(-2, 3)
            bins = (cand % ENCODER_COUNTS_PER_REV) & 127  # wrap the seam too
            c = (shaft_arcsec[..., None] - err_table[bins]) / LSB_ARCSEC
            consistent = np.round(c).astype(np.int64) == cand
            score = np.where(consistent, 0.0, 1e9) + np.abs(c - counts[..., None])
            counts = np.take_along_axis(
                c, np.argmin(score, axis=-1)[..., None], axis=-1)[..., 0]
        return counts % ENCODER_COUNTS_PER_REV

    ss_a = _counts(angle_a, p.theta_a_offset_deg, FGS3_SSA_ERR)
    ss_b = _counts(angle_b, p.theta_b_offset_deg, FGS3_SSB_ERR)
    if ss_a.ndim == 0:
        return float(ss_a), float(ss_b)
    return ss_a, ss_b
