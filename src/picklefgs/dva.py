"""Differential velocity aberration (DVA) — calfgsA ``velab.c`` equivalent.

HST's pointing control system (PCS) holds the light from one chosen sky
position fixed at a chosen focal-plane **alignment point**, compensating
stellar aberration exactly *at* that point only; the residual field-dependent
part must be corrected in software (see spec/04 §1-2, FGS DHB v4 §5.2.7).

This module is an exact, vectorized reimplementation of the calfgsA chain
``c_correct_() -> velocity_aberrate() -> aberration() -> diffaber() ->
fullaber()`` (``calfgsa-original/csrc/velab.c``, ``doquat.c``, ``trans.c``),
verified against the compiled original to sub-µas (tests/test_dva.py). It
deliberately reuses calfgsA's own numerical constants (``asec_to_rad`` etc.,
``csrc/filter.h``) so that agreement with the oracle is limited only by
floating-point noise; the truncation of those constants is µas-irrelevant.

Directions
----------
``deaberrate_xy``  removes aberration from measured FGS positions relative to
the PCS-stabilized alignment point (calfgsA's direction: "we de-aberrate the
un-ofad'ed raw coords", csrc/c_correct.c:13-16).
``aberrate_xy``    is the exact inverse (catalog -> observed FGS frame); the
relativistic aberration map with velocity **v** is inverted by the same map
with **-v**, and the PCS differential rotation is inverted by its conjugate.

The pickle-fgs forward model aberrates catalog directions in ICRS via
:mod:`picklefgs.refframe`; this module exists to (a) validate those
conventions against calfgsA and (b) support exact-match regression against
historical ``.tab`` products, including calfgsA's legacy time quirks (see
``legacy_ephemeris_jd`` and spec/04 §3).

Units: FGS object-space (x, y) in arcsec; velocities in km/s; angles of the
V1 axis / roll in degrees; times as UTC Julian dates unless noted.
"""

from __future__ import annotations

import re
import warnings

import numpy as np

# --- calfgsA constants (csrc/filter.h, csrc/velab.c) -- keep bit-identical --
ASEC_TO_RAD = 206264.8062  # calfgsA's truncated rad->arcsec factor (filter.h:25)
C_KM_S = 299792.458  # speed of light, km/s (velab.c:279)
AU_TO_KM = 1.49597870e8  # filter.h:22
DAY_TO_SEC = 86400.0
_DEG2RAD = np.pi / 180.0

# FGS "pickle" attitude quaternions, scalar-first (csrc/trans.c getpickleQ).
_PICKLE_Q = {
    1: np.array([0.70710678118655, 0.0, 0.70710678118655, 0.0]),
    2: np.array([0.5, -0.5, 0.5, -0.5]),
    3: np.array([0.0, 0.70710678118655, 0.0, 0.70710678118655]),
}

# V2/V3 aperture centers (arcsec) hardwired in fsrc/get_pcs_alignment_pt.f:93-98
# (post-2001 branch; used with header FGSOFFV2/FGSOFFV3).
_V2_CTR = {1: +728.0, 2: +5.10, 3: -727.190}
_V3_CTR = {1: +2.3, 2: -728.96, 3: +3.45}


# --- quaternion primitives (Hamilton convention, scalar-first) --------------


def _qmul(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Hamilton product x ⊗ y (csrc/doquat.c quatmply)."""
    w = x[0] * y[0] - x[1] * y[1] - x[2] * y[2] - x[3] * y[3]
    i = x[0] * y[1] + y[0] * x[1] + x[2] * y[3] - x[3] * y[2]
    j = x[0] * y[2] + y[0] * x[2] + x[3] * y[1] - x[1] * y[3]
    k = x[0] * y[3] + y[0] * x[3] + x[1] * y[2] - x[2] * y[1]
    return np.array([w, i, j, k])


def _frame_matrix(q: np.ndarray) -> np.ndarray:
    """3x3 matrix M with M @ v = vector part of Q* v Q (doquat.c quatrot).

    ``quatrot`` is the *frame transformation* (passive) convention: it gives
    the components of a fixed vector in the frame rotated by Q, i.e. the
    transpose of the active rotation matrix of Q.
    """
    w, x, y, z = q
    active = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return active.T


def attitude_quaternion(
    ra_v1_deg: float, dec_v1_deg: float, roll_v3_deg: float, fgs: int
) -> np.ndarray:
    """HST attitude quaternion for one FGS frame (doquat.c transv1q).

    Q = Qz(RA) ⊗ Qy(−DEC) ⊗ Qx(ROLL) ⊗ Qpickle(fgs); ``quatrot`` with this Q
    maps J2000/ICRS equatorial vector components into the FGS pickle frame.
    (transv1q's Q2 ⊗ Q2* factor is the exact identity and is omitted.)
    """
    ra = ra_v1_deg * _DEG2RAD
    dec = dec_v1_deg * _DEG2RAD
    roll = roll_v3_deg * _DEG2RAD
    q_ra = np.array([np.cos(ra / 2), 0.0, 0.0, np.sin(ra / 2)])
    q_dec = np.array([np.cos(-dec / 2), 0.0, np.sin(-dec / 2), 0.0])
    q_roll = np.array([np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0])
    q = _qmul(_qmul(q_ra, q_dec), q_roll)
    return _qmul(q, _PICKLE_Q[fgs])


def xy_to_sky(x_asec, y_asec, ra_v1_deg, dec_v1_deg, roll_v3_deg, fgs: int):
    """FGS object-space (x, y) [arcsec] -> RA/Dec [deg] under a given attitude.

    The pickle-frame z-axis is the V1 boresight and (x, y) are direction
    cosines about it (locked by tests/test_dva.py); the attitude quaternion
    frame-matrix therefore maps sky vectors to FGS components, and its
    transpose maps measurements back to the sky.  With the header's commanded
    attitude (PRAV1/PDECV1/PROLV3, J2000) the result is in the **natural
    (aberration-free) ICRS** frame up to the differential-aberration and
    instrument-model terms: the PCS holds the aberrated guide stars at
    aberration-compensated commanded positions, so full velocity aberration is
    removed by the control loop itself (spec/04 §1; verified empirically on
    proposal 8469, see picklefgs.crossmatch).
    """
    u = _unit_from_xy(x_asec, y_asec)
    m = _frame_matrix(attitude_quaternion(ra_v1_deg, dec_v1_deg, roll_v3_deg, fgs))
    us = u @ m  # == m.T @ u per row
    ra = np.degrees(np.arctan2(us[..., 1], us[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(us[..., 2], -1.0, 1.0)))
    if np.ndim(x_asec) == 0 and np.ndim(y_asec) == 0:
        return float(ra), float(dec)
    return ra, dec


def sky_to_xy(ra_deg, dec_deg, ra_v1_deg, dec_v1_deg, roll_v3_deg, fgs: int):
    """Inverse of :func:`xy_to_sky`: RA/Dec [deg] -> FGS (x, y) [arcsec].

    Directions behind the V1 boresight plane (z <= 0 in the pickle frame)
    return NaN.
    """
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    u = np.stack(
        np.broadcast_arrays(np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)),
        axis=-1,
    )
    m = _frame_matrix(attitude_quaternion(ra_v1_deg, dec_v1_deg, roll_v3_deg, fgs))
    uf = u @ m.T  # == m @ u per row
    behind = uf[..., 2] <= 0.0
    x = np.where(behind, np.nan, uf[..., 0] * ASEC_TO_RAD)
    y = np.where(behind, np.nan, uf[..., 1] * ASEC_TO_RAD)
    if np.ndim(ra_deg) == 0 and np.ndim(dec_deg) == 0:
        return float(x), float(y)
    return x, y


# --- special-relativistic aberration (velab.c fullaber) ---------------------


def _aberrate_dirs(u: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Exact SR aberration of unit vectors ``u`` (..., 3) by ``beta`` = v/c (3,).

    new = L(u + β) / (γ (1 + u·β)),  L = I + (γ−1) β̂β̂ᵀ   (velab.c:267-344).
    The map with −β is the exact inverse of the map with +β.
    """
    b = np.linalg.norm(beta)
    gamma = 1.0 / np.sqrt(1.0 - b * b)
    bhat = beta / b
    lorentz = np.eye(3) + (gamma - 1.0) * np.outer(bhat, bhat)
    num = (u + beta) @ lorentz.T
    den = gamma * (1.0 + u @ beta)
    return num / den[..., np.newaxis]


# --- FGS-pair frame permutations (velab.c:89-124, 166-195) -------------------

# (fgs, astfgs) -> function taking (x, y) to astrometer-frame (x', y').
_PERM_IN = {
    (1, 3): lambda x, y: (-x, -y),
    (3, 1): lambda x, y: (-x, -y),
    (2, 3): lambda x, y: (-y, +x),
    (2, 1): lambda x, y: (+y, -x),
    (1, 2): lambda x, y: (-y, +x),
    (3, 2): lambda x, y: (+y, -x),
}
_PERM_OUT = {
    (1, 3): lambda x, y: (-x, -y),
    (3, 1): lambda x, y: (-x, -y),
    (2, 3): lambda x, y: (+y, -x),
    (2, 1): lambda x, y: (-y, +x),
    (1, 2): lambda x, y: (+y, -x),
    (3, 2): lambda x, y: (-y, +x),
}


def _unit_from_xy(x_asec: np.ndarray, y_asec: np.ndarray) -> np.ndarray:
    ux = np.asarray(x_asec, dtype=np.float64) / ASEC_TO_RAD
    uy = np.asarray(y_asec, dtype=np.float64) / ASEC_TO_RAD
    uz = np.sqrt(1.0 - (ux * ux + uy * uy))
    return np.stack(np.broadcast_arrays(ux, uy, uz), axis=-1)


def _pcs_quaternion(
    beta: np.ndarray, align_xy: tuple[float, float] | None
) -> np.ndarray:
    """Differential (PCS-correction) quaternion difQ (velab.c:219-231).

    Axis = boresight if ``align_xy`` is None (velabV1 mode), else the
    alignment point; difQ rotates the aberrated axis back onto the true axis.
    """
    if align_xy is None:
        axis = np.array([0.0, 0.0, 1.0])
    else:
        axis = _unit_from_xy(align_xy[0], align_xy[1])
    axis_ab = _aberrate_dirs(axis, beta)
    # quatmply(axis, aberrated_axis) for pure-vector quaternions:
    w = -float(axis @ axis_ab)
    vec = np.cross(axis, axis_ab)
    cos_half = np.sqrt(0.5 * (1.0 - w))
    return np.concatenate(([cos_half], vec * (0.5 / cos_half)))


def _velab_core(
    x_asec,
    y_asec,
    vel_km_s,
    quaternion,
    align_xy,
    fgs,
    astfgs,
    v1_mode,
    forward,
):
    x = np.asarray(x_asec, dtype=np.float64)
    y = np.asarray(y_asec, dtype=np.float64)
    scalar_in = x.ndim == 0 and y.ndim == 0

    permute = fgs != astfgs and not v1_mode
    if permute:
        x, y = _PERM_IN[(fgs, astfgs)](x, y)

    u = _unit_from_xy(x, y)
    m = _frame_matrix(np.asarray(quaternion, dtype=np.float64))
    # de-aberration uses VA = -V (velab.c:133-136); beta in the FGS frame
    beta_de = m @ (-np.asarray(vel_km_s, dtype=np.float64)) / C_KM_S
    dif_q = _pcs_quaternion(beta_de, None if v1_mode else align_xy)
    dif_m = _frame_matrix(dif_q)

    if not forward:
        out = _aberrate_dirs(u, beta_de) @ dif_m.T
    else:
        out = _aberrate_dirs(u @ dif_m, -beta_de)

    xo = out[..., 0] * ASEC_TO_RAD
    yo = out[..., 1] * ASEC_TO_RAD
    if permute:
        xo, yo = _PERM_OUT[(fgs, astfgs)](xo, yo)
    if scalar_in:
        return float(xo), float(yo)
    return xo, yo


def deaberrate_xy(
    x_asec,
    y_asec,
    vel_km_s,
    quaternion,
    align_xy: tuple[float, float] | None = None,
    *,
    fgs: int,
    astfgs: int,
    v1_mode: bool = False,
):
    """Remove (differential) velocity aberration from measured FGS positions.

    Exact equivalent of calfgsA ``velocity_aberrate`` given the same total
    observer velocity (spec/04 §2). Parameters: positions in arcsec in the
    frame of ``fgs``; ``vel_km_s`` = total observer barycentric velocity,
    J2000/ICRS equatorial km/s (HST geocentric + Earth barycentric);
    ``quaternion`` from :func:`attitude_quaternion` (built for ``fgs`` if
    ``v1_mode`` else ``astfgs``, per doquat.c make_quaternion); ``align_xy``
    = PCS alignment point (arcsec, astrometer frame; see
    :func:`alignment_point`), ignored in ``v1_mode`` where the compensation
    axis is the boresight.
    """
    return _velab_core(
        x_asec, y_asec, vel_km_s, quaternion, align_xy, fgs, astfgs, v1_mode, False
    )


def aberrate_xy(
    x_asec,
    y_asec,
    vel_km_s,
    quaternion,
    align_xy: tuple[float, float] | None = None,
    *,
    fgs: int,
    astfgs: int,
    v1_mode: bool = False,
):
    """Exact inverse of :func:`deaberrate_xy` (catalog -> observed FGS frame)."""
    return _velab_core(
        x_asec, y_asec, vel_km_s, quaternion, align_xy, fgs, astfgs, v1_mode, True
    )


# --- alignment point (fsrc/get_pcs_alignment_pt.f) ---------------------------

#: Era boundaries of ``get_pcs_alignment_pt.f``'s three branches, as MJD (UTC).
#: The Fortran tests calendar fields (:64-65, :72, :90), so these are exact
#: translations, not approximations:
#:
#: * before 1993 day 066 (= 1993-03-07 = MJD 49053): V1/boresight mode, no
#:   alignment point at all (``V1_key = 1``, x = y = 0);
#: * 1993-066 .. 2000-12-31: the alignment point comes from the mission
#:   "grand slew" SMS library (``read_pcs_alignment_pt.f:39`` →
#:   ``refdir/fgsa/grand.slew``) — **that file was never delivered**
#:   (spec/08 §2), and calfgsA itself skips the DVA correction when the
#:   lookup fails ("ERROR: diff velab align pt not in grand slew",
#:   output_table.f:953);
#: * 1993-066 onwards *by year*: obs_year >= 2001 takes the header
#:   FGSOFFV2/V3 branch implemented below.  (spec/04 §2.1 words this as
#:   "after Sept 2001"; the source condition is the calendar year.)
ALIGNMENT_V1_ERA_END_MJD = 49053.0  # 1993 day 066
ALIGNMENT_HEADER_ERA_START_MJD = 51910.0  # 2001-01-01


def alignment_point_era(mjd_utc: float) -> str:
    """Which ``get_pcs_alignment_pt.f`` branch applies at ``mjd_utc`` [MJD, UTC].

    Returns ``"v1"`` (pre-1993-066), ``"grand_slew"`` (1993-066..2000, data we
    cannot reproduce) or ``"header"`` (2001+, FGSOFFV2/V3).
    """
    t = float(mjd_utc)
    if t < ALIGNMENT_V1_ERA_END_MJD:
        return "v1"
    if t < ALIGNMENT_HEADER_ERA_START_MJD:
        return "grand_slew"
    return "header"


def alignment_point(
    astfgs: int,
    fgsoffv2_asec: float,
    fgsoffv3_asec: float,
    *,
    mjd_utc: float | None = None,
    allow_missing_grand_slew: bool = False,
) -> tuple[float, float]:
    """PCS alignment point (x, y arcsec, astrometer frame) from FGSOFFV2/V3.

    Post-2001 rule (get_pcs_alignment_pt.f:90-117): header offsets are added
    to hardwired aperture-center V2/V3 and rotated into the astrometer frame.
    **This function implements that branch only** — it has no other.

    ``mjd_utc`` (optional) is the observation date; when given, the era is
    checked:

    * ``"grand_slew"`` era (1993-066..2000):
      raises, because the correct alignment point lives in the undelivered
      ``grand.slew`` file and the header keywords this function consumes do
      not exist in the products of the 1990s.  FGS1r products of 2000 do have them,
      and they are right (:func:`pcs_alignment_point`).  Pass
      ``allow_missing_grand_slew=True`` to get the post-2001 formula anyway
      for exploratory work — it is *not* the alignment point those data were
      taken with.
    * ``"v1"`` era (pre-1993-066): raises likewise; calfgsA uses V1 mode with
      no alignment point there, which is what ``v1_mode=True`` already does.

    ``mjd_utc=None`` (default) skips the check: having FGSOFFV2/V3 header values to
    pass implies data of 2000 or later.
    """
    if mjd_utc is not None:
        era = alignment_point_era(mjd_utc)
        if era != "header" and not allow_missing_grand_slew:
            why = (
                "needs the undelivered grand.slew SMS library"
                if era == "grand_slew"
                else "predates the alignment-point branch (calfgsA uses V1/boresight mode)"
            )
            raise ValueError(
                f"alignment_point: MJD {float(mjd_utc):.1f} is in the {era!r} era, which "
                f"{why} (spec/04 §2.1, spec/08 §2).  The post-2001 FGSOFFV2/V3 formula "
                "need not return the right point.  Reductions of the 1990s run "
                "DVA with v1_mode=True, where no alignment point is used; pass "
                "allow_missing_grand_slew=True only for exploratory work."
            )
    # calfgsA's rounded centers; the header's own FGSREFV2/V3 differ by 7-10", worth 0.2 mas
    v2 = _V2_CTR[astfgs] + fgsoffv2_asec
    v3 = _V3_CTR[astfgs] + fgsoffv3_asec
    if astfgs == 1:
        return (-v3, +v2)
    if astfgs == 2:
        return (-v2, -v3)
    if astfgs == 3:
        return (+v3, -v2)
    raise ValueError(f"astfgs must be 1, 2 or 3, got {astfgs}")


#: visits held on the V1 axis although their headers name an aperture: programme 11964
#: (NGC 5617) but for visits 04 and 08.  Hardwired in get_pcs_alignment_pt.f:52-62; the drift of
#: its repeated stars finds the same five visits, and no others (spec/04 §2.1).
HELD_ON_V1 = re.compile(r"fb9p(?!04|08)", re.IGNORECASE)


def header_offset_arcsec(header, key: str) -> float:
    """``FGSOFFV2`` or ``FGSOFFV3`` [arcsec], as written.

    Headers from February to August 2003 hold some of them cut off after 20 characters, in the
    middle of the exponent: ``-7.500000000003411E+`` is no number, and ``9.800000000004729E+0``
    reads as 9.8 but means 98.  They have an exponent only from 10" on, and no offset reaches
    500", so what is missing is E+01 or E+02; it is E+01 wherever another visit of the same star has
    the value in full (spec/04 §2.1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # astropy repairs the first kind, by making it a string
        text = header.cards[key].image[10:].split("/")[0].strip(" '")
    cut = re.fullmatch(r"([+-]?\d\.\d+)E\+0?", text)
    return 10.0 * float(cut[1]) if cut else float(text)


def pcs_alignment_point(header, astfgs: int, rootname: str = "") -> tuple[float, float] | None:
    """The point the pointing system held still during an exposure (x, y arcsec, frame of the
    astrometer), or None for the V1 axis.

    From FGSOFFV2 and FGSOFFV3, which every FGS1r header since 2000 has.  calfgsA uses them from 2001
    on; the telemetry says they hold in 2000 as well (spec/04 §2.1).  The products of the 1990s do
    not have them, and the point is unknown: None, whose error the drift terms of the plate absorb."""
    if HELD_ON_V1.match(rootname) or "FGSOFFV2" not in header or "FGSOFFV3" not in header:
        return None
    return alignment_point(astfgs, *(header_offset_arcsec(header, k) for k in ("FGSOFFV2", "FGSOFFV3")))


# --- calfgsA legacy time chain (csrc/julian.c, transform_time.c, velab.c) ----


def calfgs_utc_jd(year: int, doy: int, hour: int, minute: int, sec: float) -> float:
    """UTC Julian date via calfgsA's julian.c case-2 formula (valid 1901-2099)."""
    days = (year - 1900) * 365 + (year - 1901) // 4 + (doy - 1)
    return 2415020.5 + days + (hour * 3600.0 + minute * 60.0 + sec) / 86400.0


def legacy_ephemeris_jd(jd_utc: float) -> tuple[float, float]:
    """(jd1, jd2) actually handed to DE405 by calfgsA for an observation at
    ``jd_utc`` — reproducing two defects (spec/04 §3, docs/calfgs-findings.md):

    1. the TT/TDB conversion is computed then overwritten (velab.c:39-40), so
       the ephemeris epoch is UTC-based;
    2. ``split_time`` (transform_time.c:12-27) adds 0.5 d to the fraction
       without compensating the integer part, so DE405 is queried at
       **JD + 0.5** — twelve hours late.
    """
    jd1 = float(np.trunc(jd_utc))
    jd2 = jd_utc - jd1 + 0.5
    while jd2 >= 1.0:
        jd1 += 1.0
        jd2 -= 1.0
    return jd1, jd2


def legacy_observer_velocity(
    jd_utc: float, hst_vel_km_s, earth_vel_au_day=None
) -> np.ndarray:
    """Total observer velocity as calfgsA computes it (velab.c:36-48), km/s.

    ``earth_vel_au_day`` overrides the Earth term (e.g. with genuine DE405
    values from the compiled oracle); otherwise erfa's epv00 analytical
    ephemeris is evaluated at the same (defective) legacy epoch — the two
    agree to ~1e-9 AU/day, far below any astrometric relevance here.
    """
    if earth_vel_au_day is None:
        import erfa

        jd1, jd2 = legacy_ephemeris_jd(jd_utc)
        _, pvb = erfa.epv00(jd1, jd2)
        earth_vel_au_day = pvb[1]
    earth = np.asarray(earth_vel_au_day, dtype=np.float64) * AU_TO_KM / DAY_TO_SEC
    return np.asarray(hst_vel_km_s, dtype=np.float64) + earth
