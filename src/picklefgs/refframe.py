"""Reference frame: Gaia epoch propagation and apparent places.

Implements the catalog side of the spec/04 §6 reference-frame chain:

1. Gaia DR4 ICRS astrometry at catalog epoch (2017.5), with 5x5 covariance.
2. Rigorous 3-D epoch propagation (Butkevich & Lindegren 2014, A&A 570, A62)
   to the observation epoch -- barycentric direction (spec/04 §4).  The
   `apparent_place` wrapper Roemer-adjusts the propagation epoch by
   (u . b_obs)/c, matching erfa's convention (see its docstring).
3. Per-star parallactic displacement to the apparent direction from the
   observer (HST ~= Earth) (spec/04 §5).
4. Solar gravitational light deflection (via ``erfa.ldsun``; up to ~9 mas
   absolute at HST's ~50 deg solar-avoidance limit, tens of uas differential
   across the FGS FOV -- small but kept for a clean apparent-place definition).
5. Exact special-relativistic annual+orbital aberration (the forward
   counterpart of calfgsA ``velab.c fullaber()``, spec/04 §2) -- this module
   *forward-aberrates catalog directions*; never combine with de-aberrated
   FGS measurements (spec/04 §6 step 4).
6. Gnomonic (tangent-plane) projection, basis p = East, q = North.

Every stage has a covariance path: `propagate_covariance` carries the Gaia
5x5 through the epoch propagation, and `tangent_plane_covariance` maps it
through the full apparent chain to a 2x2 (xi, eta) covariance including the
parallax-error term sigma_plx * |b_perp| (spec/06 R2/R3).

Conventions
-----------
* Angles: catalog RA/Dec in **degrees**, proper motions **mas/yr** (pmra =
  mu_alpha* = mu_alpha cos(delta), Gaia native), parallax **mas**, radial
  velocity **km/s**; tangent-plane (xi, eta) in **arcsec**; unit vectors are
  ICRS/BCRS Cartesian.
* Covariance basis is Gaia-native (alpha*, delta, parallax, mu_alpha*,
  mu_delta) in mas and mas/yr -- the Jacobians work in alpha* (not alpha)
  throughout; mixing alpha and alpha* columns is a classic covariance error.
* Epochs are **TDB Julian years** (Gaia's 2017.5 is nominally TCB; the
  TCB-TDB rate difference shifts epochs by <0.5 s -- sub-nas at these proper
  motions).  Convert `astropy.time.Time` with `jyear_tdb`; never feed UTC
  Julian years to the propagator without conversion (calfgsA's stubbed
  leap-second handling is a known defect we do not replicate, spec/04 §3).
* Observer states are barycentric ICRS: position in **AU**, velocity in
  **km/s**.  Ephemerides come from astropy (`solar_system_ephemeris`,
  default 'builtin' = ERFA epv00; km-level Earth position error -> sub-nas
  apparent-place error).  The HST geocentric state vector from the FITS
  headers (spec/01; km, km/s) is *assumed* ICRS-oriented -- to be verified
  against velab.c in the DVA comparison (spec/08).
"""

from __future__ import annotations

from dataclasses import dataclass

import erfa
import numpy as np
from astropy import units as u
from astropy.coordinates import get_body_barycentric, get_body_barycentric_posvel
from astropy.time import Time

__all__ = [
    "AU_KM",
    "C_KM_S",
    "PC_AU",
    "GAIA_EPOCH",
    "jyear_tdb",
    "propagate_astrometry",
    "propagate_covariance",
    "build_covariance",
    "ObserverState",
    "observer_state",
    "topocentric_direction",
    "aberrate",
    "deaberrate",
    "deflect_sunlight",
    "apparent_unit_vectors",
    "apparent_place",
    "unit_vectors",
    "tangent_basis",
    "sky_to_tangent",
    "tangent_to_sky",
    "tangent_plane_covariance",
]

# IAU 2012/2015 exact constants.
AU_KM = 149_597_870.7  # km per au
C_KM_S = 299_792.458  # speed of light, km/s
PC_AU = 648_000.0 / np.pi  # au per parsec (exact, IAU 2015 B2)
JYEAR_S = 365.25 * 86400.0  # seconds per Julian year
KM_S_TO_AU_YR = JYEAR_S / AU_KM  # ~4.74047 (au/yr) per (km/s)
MAS_TO_RAD = np.radians(1.0) / 3.6e6
RAD_TO_ARCSEC = np.degrees(1.0) * 3600.0

GAIA_EPOCH = 2017.5  # Gaia DR4 reference epoch; TCB Julian year; treated as TDB (see module docstring)

# Schwarzschild radius of the Sun x2, in au (2 GM_sun / c^2; ERFA's SRS):
# scales the light-bending terms in `deflect_sunlight` and `aberrate`.
SRS_AU = 1.97412574336e-08

# Light travel time for 1 au, in Julian years (~499.005 s): the Roemer term.
AU_LIGHT_YR = (AU_KM / C_KM_S) / JYEAR_S

# Parallax floor substituted for missing/non-positive parallaxes: 1e-7 mas
# puts the star at ~2e15 au, making the parallactic displacement < 1 nas
# while keeping the 3-D propagation machinery finite.
_PLX_FLOOR_MAS = 1e-7


def jyear_tdb(time):
    """TDB Julian year of an `astropy.time.Time` (any scale).

    jyear = 2000.0 + (JD_TDB - 2451545.0)/365.25 (the ERFA convention).
    """
    t = Time(time)
    jd = t.tdb.jd1 + t.tdb.jd2
    return 2000.0 + (jd - 2451545.0) / 365.25


def unit_vectors(ra_deg, dec_deg):
    """ICRS unit vector(s) for RA/Dec in degrees; shape (..., 3)."""
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    return np.stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1
    )


def tangent_basis(ra_deg, dec_deg):
    """Normal triad (p_East, q_North) at RA/Dec; each shape (..., 3)."""
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    zero = np.zeros_like(ra)
    p = np.stack([-np.sin(ra), np.cos(ra), zero], axis=-1)
    q = np.stack(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1
    )
    return p, q


def _sanitize(parallax_mas, pmra, pmdec, rv_km_s):
    """Replace missing Gaia values: NaN pm/rv -> 0, NaN or <=0 plx -> floor."""
    plx = np.asarray(parallax_mas, dtype=np.float64)
    plx = np.where(np.isfinite(plx) & (plx > 0.0), plx, _PLX_FLOOR_MAS)
    pmra = np.nan_to_num(np.asarray(pmra, dtype=np.float64))
    pmdec = np.nan_to_num(np.asarray(pmdec, dtype=np.float64))
    rv = np.zeros_like(plx) if rv_km_s is None else np.nan_to_num(
        np.asarray(rv_km_s, dtype=np.float64)
    )
    return plx, pmra, pmdec, rv


# ---------------------------------------------------------------------------
# Epoch propagation (Butkevich & Lindegren 2014): linear motion in 3-D
# Cartesian BCRS, exact conversions on both ends.  Vectorized over stars.
# ---------------------------------------------------------------------------

def _astro_to_cart(ra_deg, dec_deg, plx_mas, pmra, pmdec, rv_km_s):
    """(alpha, delta, plx, mu_a*, mu_d, rv) -> position (au) and velocity (au/yr)."""
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    d_au = (1000.0 / plx_mas) * PC_AU
    r = unit_vectors(ra_deg, dec_deg)
    p, q = tangent_basis(ra_deg, dec_deg)
    del ra, dec
    v_tan = (pmra * MAS_TO_RAD)[..., None] * p + (pmdec * MAS_TO_RAD)[..., None] * q
    vel = d_au[..., None] * v_tan + (rv_km_s * KM_S_TO_AU_YR)[..., None] * r
    return d_au[..., None] * r, vel


def _cart_to_astro(pos, vel):
    """Inverse of `_astro_to_cart`; returns the 6 astrometric parameters."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    d_au = np.sqrt(x * x + y * y + z * z)
    ra = np.arctan2(y, x)
    dec = np.arctan2(z, np.hypot(x, y))
    ra_deg = np.degrees(ra) % 360.0
    dec_deg = np.degrees(dec)
    plx_mas = 1000.0 * PC_AU / d_au
    r = pos / d_au[..., None]
    p, q = tangent_basis(ra_deg, dec_deg)
    vr = np.sum(vel * r, axis=-1)
    pmra = np.sum(vel * p, axis=-1) / d_au / MAS_TO_RAD
    pmdec = np.sum(vel * q, axis=-1) / d_au / MAS_TO_RAD
    return ra_deg, dec_deg, plx_mas, pmra, pmdec, vr / KM_S_TO_AU_YR


def propagate_astrometry(
    ra_deg,
    dec_deg,
    parallax_mas,
    pmra_mas_yr,
    pmdec_mas_yr,
    rv_km_s=None,
    epoch_from=GAIA_EPOCH,
    epoch_to=2000.0,
):
    """Propagate Gaia astrometry between epochs (TDB Julian years) in 3-D.

    Rigorous B&L14 "standard model": uniform space motion, no light-time
    terms (Gaia's own convention).  Missing values are sanitized per
    `_sanitize`.  Returns a dict with the six parameters at ``epoch_to``.
    See spec/04 §4.
    """
    plx, pmra, pmdec, rv = _sanitize(parallax_mas, pmra_mas_yr, pmdec_mas_yr, rv_km_s)
    # a negative parallax is a legitimate noisy measurement of a small one: the path is that
    # of a distant star, and the parallax itself passes through unchanged
    given = np.asarray(parallax_mas, dtype=np.float64)
    negative = np.isfinite(given) & (given <= 0.0)
    pos, vel = _astro_to_cart(ra_deg, dec_deg, plx, pmra, pmdec, rv)
    dt = np.asarray(epoch_to, dtype=np.float64) - np.asarray(epoch_from, dtype=np.float64)
    pos = pos + vel * dt[..., None]
    ra1, dec1, plx1, pmra1, pmdec1, rv1 = _cart_to_astro(pos, vel)
    return {
        "ra_deg": ra1,
        "dec_deg": dec1,
        "parallax_mas": np.where(negative, parallax_mas, plx1),
        "pmra_mas_yr": pmra1,
        "pmdec_mas_yr": pmdec1,
        "rv_km_s": rv1,
    }


# Central-difference steps for the propagation Jacobian, in the parameter
# units (mas, mas, mas, mas/yr, mas/yr).  ~1e-7 relative truncation+roundoff.
_JAC_STEPS = (1.0, 1.0, None, 1.0, 1.0)  # None -> relative step for parallax


def _propagation_jacobian(ra, dec, plx, pmra, pmdec, rv, epoch_from, epoch_to):
    """d(alpha1*, delta1, plx1, pmra1, pmdec1) / d(alpha0*, ...): (..., 5, 5).

    Numerical central differences through `propagate_astrometry`, vectorized
    over stars.  Both bases are Gaia-native (alpha* = alpha cos(delta), mas).
    """
    ra = np.asarray(ra, dtype=np.float64)
    base = propagate_astrometry(ra, dec, plx, pmra, pmdec, rv, epoch_from, epoch_to)
    cosd0 = np.cos(np.radians(np.asarray(dec, dtype=np.float64)))
    cosd1 = np.cos(np.radians(base["dec_deg"]))

    def params_out(prop):
        dra = (prop["ra_deg"] - base["ra_deg"] + 180.0) % 360.0 - 180.0
        return np.stack(
            [
                dra * 3.6e6 * cosd1,
                (prop["dec_deg"] - base["dec_deg"]) * 3.6e6,
                prop["parallax_mas"] - base["parallax_mas"],
                prop["pmra_mas_yr"] - base["pmra_mas_yr"],
                prop["pmdec_mas_yr"] - base["pmdec_mas_yr"],
            ],
            axis=-1,
        )

    J = np.empty(np.shape(plx) + (5, 5))
    for j, step in enumerate(_JAC_STEPS):
        # mas; relative step for the parallax column
        h = np.asarray(1e-3 * plx if step is None else step, dtype=np.float64)
        h = np.broadcast_to(h, np.shape(plx)) if np.shape(plx) else h
        args_p = [np.array(a, dtype=np.float64) for a in (ra, dec, plx, pmra, pmdec)]
        args_m = [a.copy() for a in args_p]
        if j == 0:  # alpha* perturbation -> dalpha = h / cos(delta)
            args_p[0] = args_p[0] + h / 3.6e6 / cosd0
            args_m[0] = args_m[0] - h / 3.6e6 / cosd0
        elif j == 1:
            args_p[1] = args_p[1] + h / 3.6e6
            args_m[1] = args_m[1] - h / 3.6e6
        else:
            args_p[j] = args_p[j] + h
            args_m[j] = args_m[j] - h
        prop_p = propagate_astrometry(*args_p, rv, epoch_from, epoch_to)
        prop_m = propagate_astrometry(*args_m, rv, epoch_from, epoch_to)
        J[..., :, j] = (params_out(prop_p) - params_out(prop_m)) / (2.0 * h)[..., None]
    return J


def propagate_covariance(
    ra_deg,
    dec_deg,
    parallax_mas,
    pmra_mas_yr,
    pmdec_mas_yr,
    cov,
    rv_km_s=None,
    epoch_from=GAIA_EPOCH,
    epoch_to=2000.0,
):
    """Propagate the 5x5 covariance (alpha*, delta, plx, mu_a*, mu_d) to epoch_to.

    ``cov`` has shape (..., 5, 5) in mas^2 / mas^2 yr^-1 / mas^2 yr^-2 (Gaia
    native).  RV uncertainty is not propagated (its foreshortening effect is
    << all other terms for these fields).  Returns (..., 5, 5) at epoch_to.
    """
    plx, pmra, pmdec, rv = _sanitize(parallax_mas, pmra_mas_yr, pmdec_mas_yr, rv_km_s)
    J = _propagation_jacobian(ra_deg, dec_deg, plx, pmra, pmdec, rv, epoch_from, epoch_to)
    cov = np.asarray(cov, dtype=np.float64)
    return J @ cov @ np.swapaxes(J, -1, -2)


_CORR_SLOTS = {
    "ra_dec_corr": (0, 1),
    "ra_parallax_corr": (0, 2),
    "ra_pmra_corr": (0, 3),
    "ra_pmdec_corr": (0, 4),
    "dec_parallax_corr": (1, 2),
    "dec_pmra_corr": (1, 3),
    "dec_pmdec_corr": (1, 4),
    "parallax_pmra_corr": (2, 3),
    "parallax_pmdec_corr": (2, 4),
    "pmra_pmdec_corr": (3, 4),
}


def build_covariance(table):
    """(N, 5, 5) Gaia covariance from a table/dict with *_error and *_corr columns.

    Basis (alpha*, delta, plx, mu_a*, mu_d); NaN correlations -> 0; NaN errors
    (2-parameter solutions) propagate NaN into the affected rows/columns --
    filter those stars upstream.
    """
    sigma = np.stack(
        [
            np.asarray(table[k], dtype=np.float64)
            for k in ("ra_error", "dec_error", "parallax_error", "pmra_error", "pmdec_error")
        ],
        axis=-1,
    )
    n = sigma.shape[:-1]
    R = np.broadcast_to(np.eye(5), n + (5, 5)).copy()
    for name, (i, j) in _CORR_SLOTS.items():
        c = np.nan_to_num(np.asarray(table[name], dtype=np.float64))
        R[..., i, j] = c
        R[..., j, i] = c
    return sigma[..., :, None] * R * sigma[..., None, :]


# ---------------------------------------------------------------------------
# Observer state and the apparent-place chain
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ObserverState:
    """Barycentric ICRS observer state.

    pos_au / vel_km_s: (..., 3) observer position (au) and velocity (km/s);
    sun_pos_au: (..., 3) solar-system-barycenter -> Sun vector (au), needed
    for the light-deflection stage.
    """

    pos_au: np.ndarray
    vel_km_s: np.ndarray
    sun_pos_au: np.ndarray


def _xyz(rep, unit):
    """astropy CartesianRepresentation -> (..., 3) ndarray in `unit`."""
    return np.moveaxis(rep.xyz.to_value(unit), 0, -1)


GM_EARTH_KM3_S2 = 398600.4418


def move_state_vector(pos_km, vel_km_s, dt_s: float):
    """HST's geocentric (position, velocity) ``dt_s`` seconds later, on a Kepler orbit.

    Headers give them for the start of an exposure and its position is that of the middle, typically
    75 s later: 5 degrees along the orbit, 0.6 km/s.  Neglects J2, 1 m/s after 100 s."""
    r, v = np.asarray(pos_km, dtype=np.float64), np.asarray(vel_km_s, dtype=np.float64)
    n = max(1, int(np.ceil(abs(dt_s) / 20.0)))
    h = dt_s / n

    def acc(x):
        return -GM_EARTH_KM3_S2 * x / np.linalg.norm(x) ** 3

    for _ in range(n):  # Runge-Kutta; 1e-7 km/s after ten minutes
        v2 = v + 0.5 * h * acc(r)
        v3 = v + 0.5 * h * acc(r + 0.5 * h * v)
        v4 = v + h * acc(r + 0.5 * h * v2)
        r, v = (r + h / 6 * (v + 2 * v2 + 2 * v3 + v4),
                v + h / 6 * (acc(r) + 2 * acc(r + 0.5 * h * v) + 2 * acc(r + 0.5 * h * v2) + acc(r + h * v3)))
    return r, v


def observer_state(time, hst_pos_km=None, hst_vel_km_s=None):
    """Barycentric observer state at `time` (astropy Time, any scale).

    Earth state from the active astropy solar-system ephemeris evaluated at
    TDB, plus an optional HST geocentric offset (km, km/s, assumed
    ICRS-oriented -- spec/08 open question, to be verified vs velab.c).
    """
    t = Time(time).tdb
    epos, evel = get_body_barycentric_posvel("earth", t)
    spos = get_body_barycentric("sun", t)
    pos = _xyz(epos, u.au)
    vel = _xyz(evel, u.km / u.s)
    if hst_pos_km is not None:
        pos = pos + np.asarray(hst_pos_km, dtype=np.float64) / AU_KM
    if hst_vel_km_s is not None:
        vel = vel + np.asarray(hst_vel_km_s, dtype=np.float64)
    return ObserverState(pos_au=pos, vel_km_s=vel, sun_pos_au=_xyz(spos, u.au))


def topocentric_direction(u_bary, parallax_mas, obs_pos_au):
    """Barycentric unit vector(s) -> direction from the observer (unit vectors).

    Exact per-star parallactic displacement (spec/04 §5): place the star at
    its catalog distance and subtract the observer's barycentric position.
    Never place a star at its barycentric position in the forward model.
    """
    u_bary = np.asarray(u_bary, dtype=np.float64)
    plx = np.asarray(parallax_mas, dtype=np.float64)
    # in units of the star's distance: also right for a zero or negative (measured) parallax
    per_au = np.where(np.isfinite(plx), plx, 0.0) / 1000.0 / PC_AU
    vec = u_bary - per_au[..., None] * np.asarray(obs_pos_au, dtype=np.float64)
    return vec / np.linalg.norm(vec, axis=-1, keepdims=True)


def aberrate(u_natural, vel_km_s, sun_distance_au=None):
    """Natural -> proper (aberrated) direction; exact special relativity.

    Closed-form Lorentz aberration, equivalent to calfgsA ``fullaber()``
    (velab.c:267-344, spec/04 §2):
    u' ~ sqrt(1-b^2) u + (1 + (u.b)/(1+sqrt(1-b^2))) b, renormalized.
    If ``sun_distance_au`` (observer's heliocentric distance) is given, the
    Sun's gravitational-potential cross term is added exactly as in
    ``erfa.ab`` (~1 uas at 1 au; Klioner 2003).
    """
    b = np.asarray(vel_km_s, dtype=np.float64) / C_KM_S
    un = np.asarray(u_natural, dtype=np.float64)
    bm1 = np.sqrt(1.0 - np.sum(b * b, axis=-1))[..., None]
    udb = np.sum(un * b, axis=-1)[..., None]
    out = bm1 * un + (1.0 + udb / (1.0 + bm1)) * b
    if sun_distance_au is not None:
        w2 = (SRS_AU / np.asarray(sun_distance_au, dtype=np.float64))[..., None]
        out = out + w2 * (b - udb * un)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def deaberrate(u_proper, vel_km_s):
    """Proper (aberrated) -> natural direction: exact inverse of `aberrate`.

    Omits the solar-potential cross term (sub-uas); intended for the
    calfgsA-style de-aberration of FGS measurements, spec/04 §6 step 4.
    """
    return aberrate(u_proper, -np.asarray(vel_km_s, dtype=np.float64))


def deflect_sunlight(u_natural, observer):
    """Solar gravitational light deflection (erfa.ldsun) of unit vector(s)."""
    helio = observer.pos_au - observer.sun_pos_au
    em = np.linalg.norm(helio, axis=-1, keepdims=True)
    return erfa.ldsun(np.asarray(u_natural, dtype=np.float64), helio / em, em[..., 0])


def apparent_unit_vectors(
    ra_deg, dec_deg, parallax_mas, observer, include_deflection=True
):
    """Full apparent chain (spec/04 §6 steps 3-4) on epoch-propagated astrometry.

    Inputs are the *barycentric* place at the observation epoch (i.e. after
    `propagate_astrometry`); returns aberrated apparent unit vectors as seen
    by `observer`.
    """
    uvec = topocentric_direction(unit_vectors(ra_deg, dec_deg), parallax_mas, observer.pos_au)
    em = np.linalg.norm(observer.pos_au - observer.sun_pos_au, axis=-1)
    if include_deflection:
        uvec = deflect_sunlight(uvec, observer)
    return aberrate(uvec, observer.vel_km_s, sun_distance_au=em)


def apparent_place(
    ra_deg,
    dec_deg,
    parallax_mas,
    pmra_mas_yr,
    pmdec_mas_yr,
    time,
    rv_km_s=None,
    epoch_from=GAIA_EPOCH,
    hst_pos_km=None,
    hst_vel_km_s=None,
    include_deflection=True,
):
    """Catalog astrometry -> apparent RA/Dec (degrees) at `time` (astropy Time).

    Convenience wrapper: epoch propagation + parallactic displacement +
    deflection + aberration for an observer at Earth (+ optional HST offset).
    Includes the Roemer term: the wavefront reaching the observer at `time`
    passes the barycenter (u . b_obs)/c (up to ~499 s) earlier/later, so the
    propagation epoch is shifted accordingly -- matches erfa's `pmpx`
    convention, ~1.6 uas per 100 mas/yr of proper motion, negligible for the
    M35 field but kept for rigor.  Returns (ra_app_deg, dec_app_deg).
    """
    obs = observer_state(time, hst_pos_km, hst_vel_km_s)
    roemer_yr = np.sum(unit_vectors(ra_deg, dec_deg) * obs.pos_au, axis=-1) * AU_LIGHT_YR
    prop = propagate_astrometry(
        ra_deg, dec_deg, parallax_mas, pmra_mas_yr, pmdec_mas_yr,
        rv_km_s, epoch_from, jyear_tdb(time) + roemer_yr,
    )
    uvec = apparent_unit_vectors(
        prop["ra_deg"], prop["dec_deg"], prop["parallax_mas"], obs, include_deflection
    )
    ra = np.degrees(np.arctan2(uvec[..., 1], uvec[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(uvec[..., 2], -1.0, 1.0)))
    return ra, dec


# ---------------------------------------------------------------------------
# Gnomonic (tangent-plane) projection, p = East, q = North (spec/04 §6 step 5)
# ---------------------------------------------------------------------------

def sky_to_tangent(ra_deg, dec_deg, ra0_deg, dec0_deg):
    """Gnomonic projection about (ra0, dec0) -> (xi_East, eta_North) arcsec."""
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    ra0 = np.radians(np.asarray(ra0_deg, dtype=np.float64))
    dec0 = np.radians(np.asarray(dec0_deg, dtype=np.float64))
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cos_c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_c
    return xi * RAD_TO_ARCSEC, eta * RAD_TO_ARCSEC


def tangent_to_sky(xi_arcsec, eta_arcsec, ra0_deg, dec0_deg):
    """Inverse gnomonic: (xi, eta) arcsec about (ra0, dec0) -> RA/Dec degrees."""
    xi = np.asarray(xi_arcsec, dtype=np.float64) / RAD_TO_ARCSEC
    eta = np.asarray(eta_arcsec, dtype=np.float64) / RAD_TO_ARCSEC
    ra0 = np.radians(np.asarray(ra0_deg, dtype=np.float64))
    dec0 = np.radians(np.asarray(dec0_deg, dtype=np.float64))
    denom = np.cos(dec0) - eta * np.sin(dec0)
    ra = ra0 + np.arctan2(xi, denom)
    dec = np.arctan2(np.sin(dec0) + eta * np.cos(dec0), np.hypot(xi, denom))
    return np.degrees(ra) % 360.0, np.degrees(dec)


def tangent_plane_covariance(
    cov5, ra_deg, dec_deg, parallax_mas, observer, ra0_deg, dec0_deg,
    include_deflection=True,
):
    """2x2 (xi, eta) covariance [mas^2] of the apparent tangent-plane place.

    ``cov5`` is the epoch-propagated (alpha*, delta, plx, ...) covariance
    (only the 3x3 position+parallax block enters a single-epoch place).  The
    Jacobian d(xi, eta)/d(alpha*, delta, plx) is taken numerically through
    the full apparent chain, so the parallax-displacement sensitivity
    (~ sigma_plx * |b_perp|, spec/04 §5) is included by construction.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    plx = np.asarray(parallax_mas, dtype=np.float64)
    cosd = np.cos(np.radians(dec))

    def chain(ra_i, dec_i, plx_i):
        uvec = apparent_unit_vectors(ra_i, dec_i, plx_i, observer, include_deflection)
        ra_a = np.degrees(np.arctan2(uvec[..., 1], uvec[..., 0]))
        dec_a = np.degrees(np.arcsin(np.clip(uvec[..., 2], -1.0, 1.0)))
        xi, eta = sky_to_tangent(ra_a, dec_a, ra0_deg, dec0_deg)
        return np.stack([xi, eta], axis=-1) * 1000.0  # mas

    J = np.empty(np.shape(plx) + (2, 3))
    h = 1.0  # mas
    plx_h = np.maximum(1e-3 * np.abs(plx), 1e-6)
    zero = np.zeros_like(plx)
    columns = [
        (h / 3.6e6 / cosd, zero, zero, np.broadcast_to(h, np.shape(plx))),
        (zero, np.full_like(plx, h / 3.6e6), zero, np.broadcast_to(h, np.shape(plx))),
        (zero, zero, plx_h, plx_h),
    ]
    for j, (dra, ddec, dplx, hj) in enumerate(columns):
        diff = chain(ra + dra, dec + ddec, plx + dplx) - chain(ra - dra, dec - ddec, plx - dplx)
        J[..., :, j] = diff / (2.0 * np.asarray(hj))[..., None]
    block = np.asarray(cov5, dtype=np.float64)[..., :3, :3]
    return J @ block @ np.swapaxes(J, -1, -2)
