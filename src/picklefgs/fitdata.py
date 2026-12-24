"""Fit-dataset assembly and first-cut instrument solve (plates + OFAD).

Builds the Gaia-anchored calibration dataset from cross-match results
(:mod:`picklefgs.crossmatch`) and fits the first two layers of the spec/03 §7
instrument model as one *linear* least-squares problem:

* per-orbit plate: 6-parameter affine per orbit (absorbs true attitude,
  FGS-to-V1 alignment, scale/roll error and the OFAD constant+linear terms);
* OFAD: the 13-term-per-axis fifth-order polynomial basis of McA02 Eq. 1
  with the plate-absorbed constant/linear terms removed (spec/03 §2.1),
  shared across all orbits of one calibration epoch.

Model (per exposure, per axis, normalized coordinates xn = x/rnorm):

    xi  = a0[orbit] + a1[orbit]*xn + a2[orbit]*yn + B(xn, yn) @ a
    eta = b0[orbit] + b1[orbit]*xn + b2[orbit]*yn + B(xn, yn) @ b

where (x, y) is the *measured* FineLock-median object-space position
(optionally corrected for differential velocity aberration, below) and
(xi, eta) is the matched Gaia star's natural place mapped into the ideal
FGS frame under the orbit's commanded attitude (the crossmatch convention,
spec/04 §6.1).  The two axes decouple into independent linear systems.
Writing the polynomial additively in the target frame (instead of composing
plate∘poly) differs only at second order: |plate linear − identity| (< ~1%)
times the polynomial amplitude (< ~0.5") -- < ~5 mas, to be iterated away
when the model matures past that level.

Differential velocity aberration -- measured determination (2000-era data):
``build_fit_dataset(apply_dva=True)`` can remove the differential-aberration
term about the V1 boresight with the validated
:func:`picklefgs.dva.deaberrate_xy` (v1_mode).  On proposal 8469 (Dec 2000,
FGS1r) this *degrades* the plate+OFAD solve (y rms 9.1 -> 13.0 mas, x
unchanged): the measurements carry no detectable
differential-aberration signal, i.e. the era's onboard PCS aberration
compensation already tracked the full differential across the FOV, not just
one alignment point.  This is consistent with calfgsA applying DVA only to
post-Sept-2001 data (spec/04 §2.1) -- the flight-software compensation
scheme changed then.  Measured update (proposal 8897,
tests/test_8897.py): the DVA signal *is present* from Aug 2001 onward
(residual-vs-shift slope -0.82 +/- 0.08; the compensation cutover falls
between Dec 2000 and Aug 2001, earlier than calfgsA's Sept-2001 rule --
spec/04 §6.1, calfgs defect #14).  The apparent absence in 8469 is
(scripts/build_fgs3_model.py) a ``drift=0`` artefact
-- without intra-orbit drift terms the within-orbit ramp of the DVA
correction is mis-attributed.  Reproduced exactly: 8469 y 9.12 -> 13.04 mas
at drift=0 but 8.65 -> 8.74 at drift=2 with x improving 4.84 -> 4.38; under
the accepted recipe (RUWE + 4-sigma clip + drift=2) DVA *improves* 8469 to
1.92/1.77 mas fit and 2.61/2.42 mas CV.  Every 1990s FGS3 LTSTAB proposal
carries the full signal (slope -0.79..-1.21).  Normative: ``apply_dva=True``
for every dataset measured so far, all eras.  The constructor default stays
``False`` because the shipped FGS1r model reduces 8469 without it.
v1_mode suffices at fixed pointing (the
alignment-point form differs by a nearly plate-absorbable term); switch to
header alignment points (:func:`picklefgs.dva.alignment_point`) when
sub-mas DVA fidelity matters.

Per-orbit star-selector offsets (spec/03 §4.1/§7): with
``ss_params=True`` the solve adds two parameters per orbit, delta-rho_A and
delta-kappa_A [deg] -- offsets of the arm-A deviation angle and encoder
zero-point from the PMDB constants used in the count->(x,y) reduction (the
archived effort's single biggest accuracy win).  They enter linearly through
the exact numerical Jacobian d(x,y)/d(rho_A,kappa_A) evaluated at each
measured position (:func:`picklefgs.geometry.ss_params_jacobian`); each
parameter moves *both* axes, so the solve becomes one joint system instead of
two decoupled ones.  The per-epoch mean delta is nearly degenerate with the
shared OFAD polynomial (a smooth field function), so recovered values are
meaningful as *orbit-to-orbit variations*; compare predicted positions, not
raw delta values, across model variants.

Multi-proposal joint model (tests/test_multiproposal.py):
:func:`concat_datasets` merges per-proposal datasets (stars keyed by Gaia
source_id), and ``ss_groups`` shares one SSE-offset pair across groups of
orbits (per LTSTAB epoch is the physical choice).  This is the measured core
of the FGS1r model: a *static* OFAD shared across 2000-2005 fails (joint CV
5.78/5.14 mas), but shared OFAD + per-epoch delta-rho_A/delta-kappa_A beats
every per-proposal fit (CV 3.18/2.54 mas, held-out chi2red 1.13/1.24; 795
exposures / 28 orbits / 17 epochs) -- the offsets drift secularly at
+0.48 (rho_A) / +1.5 (kappa_A) mdeg/yr (spec/03 §4.1).  The joint path
carries covariance: one joint-column-space Gram inverse for both axes and
per-axis sigma_fit under an even dof split (see :class:`InstrumentFit`).

Intra-orbit drift (McA02's "per-plate drift" parameters, spec/03
§5): with ``drift=k`` (k = 1 or 2) each orbit's plate gains k polynomial
time terms per axis, evaluated on the exposure time relative to the orbit's
mean (normalized by ``DRIFT_TSCALE_MIN``).  Motivated by measurement, not
assumption: on proposal 8469 the plate+OFAD residuals show a mean lag-1
intra-orbit autocorrelation of +0.20 on both axes and per-orbit slopes up to
0.3 mas/min (~ +-5 mas across a 38-min orbit), and the terms improve
leave-one-star-out CV on *both* axes (mean per-axis 3.62 -> 3.45 mas linear,
3.39 quadratic) -- unlike the per-orbit SSE offsets,
they generalize.  The recovered rates (~0.05-0.3 mas/min) sit in the range
of the DHB drift phenomenology; this per-orbit polynomial is
the plate-level stopgap until the check-star drift model exists.

Orbital-phase breathing terms (spec/05 (c)): ``breathing=k`` adds shared
cos/sin(j*phi) harmonic displacement columns per axis (j = 1..k) on the HST
orbital day/night phase ``FitDataset.phase`` (:func:`orbital_phase`), one
coefficient set per ``breathing_groups`` orbit group -- the physical
(phase-locked, thermally driven) alternative to the free per-orbit ``drift``
polynomial.  Measured verdict (all four M35 proposals,
tests/test_multiproposal.py): **null**.  A shared phase curve cannot replace
per-orbit drift (single-guider proposals: y CV 10-12 mas vs 2.5-3.5 with
drift) and adds nothing on top of it, even on 8469 where all 12 orbits
repeat the same ~130-deg phase window (shared component exists but is minor,
~1.0/0.5 mas rms vs 2.8/1.7 mas per-orbit drift; CV unchanged).  Intra-orbit
drift is orbit-specific thermal history, not repeatable orbital-phase
breathing.  Default off; the machinery stays for TRANSFER-mode/sub-median
work and as the R6 export regressor (``phase`` is carried per exposure).

Four-frequency Fourier x-term (spec/03 §3, McA02 p.377): ``fourier=True``
adds cos/sin(k*theta), k = 1..4, theta = atan2(y, x) FOV position angle, to
the **x axis only** (the McA02 signature; fitting it on y degrades y CV,
measured).  Caution (measured): proposal 8469 alone spans only
~79 deg of position angle, where this basis is nearly degenerate with the
plates+OFAD (design condition 1.3e5 -> 2.3e6); it buys a small x CV gain
(3.98 -> 3.84 mas with quadratic drift) with unstable coefficients, i.e. it
acts as extra smooth-field freedom, not an identified PA signature.  Keep it
off by default until multi-orientation data can identify it.

Honest covariances (spec/06 R2/R4): decoupled-axis fits carry the
unscaled per-axis Gram inverse (A^T A)^-1 (SVD-based; the design is
ill-conditioned) and the dof-corrected residual scale ``sigma_fit``.  The
per-exposure prediction error for a *new* measurement is

    sigma^2 = sigma_sys^2 + sigma_scatter^2 + sigma_fit^2 * h,

where ``sigma_sys`` (:func:`sigma_sys`) is the per-axis white systematic
floor implied by the fit (sigma_fit^2 minus the mean scatter-SE variance --
the documented floor of spec/06 R4) and h = b (A^T A)^-1 b^T is the design
leverage propagating calibration-parameter uncertainty (R2).
:func:`cross_validate_by_star` with ``errors=True`` returns these for
held-out stars, so reduced chi^2 of z = residual/sigma on stars *not in the
fit* validates the model (spec/06 R5; the acceptance statistic).

Per-dataset floors (spec/06 R4 refinement): on multi-proposal
datasets sigma_sys is a per-proposal property (8469 x = 3.16 mas inside the
joint fit vs 2.0-2.3 elsewhere); :func:`sigma_sys_grouped` estimates floors
per exposure group with effective parameters apportioned by leverage sums,
and ``predict_errors(..., groups=...)`` /
``cross_validate_by_star(..., error_groups=...)`` use them.  Grouped floors
calibrate within-8469 held-out chi2red to 1.05/1.08 (pooled: 1.57/1.15) and
unmask the star-level correlated term on the multi-epoch proposals
(sigma_star ~ 1.1-2.0 mas per axis, ~0 on single-epoch 8469 x) -- a
correlated component for the R6 export/GLS design, not a white floor.

Not yet modeled: check-star drift/dejitter, per-exposure weighting in the
solve itself, the star-level correlated component (above) in the exported
covariance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.time import Time

from . import dva, geometry, refframe
from .crossmatch import MatchRecord

#: Fixed coordinate normalization (arcsec) for the polynomial basis; the
#: pickle spans |x| <~ 850", so normalized coordinates are < 1 in magnitude.
RNORM = 1000.0

#: McA02 Eq. 1 term labels (subscripts ij of a_ij/b_ij) in basis-column order;
#: constant + linear (00, 10, 01) are plate-absorbed and excluded (spec/03 §2.1).
OFAD_TERMS = ("20", "02", "11", "30", "21", "12", "03", "50", "41", "32", "23", "14", "05")

#: 1.4826 * MAD = sigma for a normal distribution.
MAD_TO_SIGMA = 1.4826

#: Normalization (minutes) of the intra-orbit drift time coordinate: exposure
#: times within one 8469 orbit span ~+-19 min, so dt/20 is ~[-1, 1].
DRIFT_TSCALE_MIN = 20.0

#: Fourier position-angle frequencies of the McA02 x-residual term (spec/03 §3).
FOURIER_K = (1, 2, 3, 4)


def orbital_phase(time_mjd_utc, pos_km, vel_km_s) -> np.ndarray:
    """HST orbital day/night phase [rad, (-pi, pi]]; 0 = orbital noon.

    Signed angle, about the orbit normal r x v, from the Sun direction
    projected into the orbit plane to the HST position vector -- increasing
    along the motion, so 0 is the subsolar point of the orbit ("orbital
    noon") and +-pi the shadow side ("orbital midnight").  This is the phase
    that thermal breathing is locked to (day/night cycling, spec/05 (c)).

    ``pos_km``/``vel_km_s`` are the header geocentric state vectors
    (J2000-oriented, spec/01); the state epoch (PUTOS) precedes the FineLock
    median time by ~1 min, a near-common ~4 deg phase offset absorbed by the
    free harmonic coefficients.
    """
    from astropy.coordinates import get_sun

    t = Time(np.atleast_1d(np.asarray(time_mjd_utc, dtype=np.float64)), format="mjd", scale="utc")
    s = get_sun(t).cartesian.xyz.to_value("km").T  # (m, 3), GCRS ~ J2000-oriented
    r = np.atleast_2d(np.asarray(pos_km, dtype=np.float64))
    v = np.atleast_2d(np.asarray(vel_km_s, dtype=np.float64))
    n = np.cross(r, v)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    s = s - np.sum(s * n, axis=1, keepdims=True) * n
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    rhat = r / np.linalg.norm(r, axis=1, keepdims=True)
    return np.arctan2(np.sum(np.cross(s, rhat) * n, axis=1), np.sum(s * rhat, axis=1))


def breathing_basis(phase, k: int) -> np.ndarray:
    """2k-column harmonic design in orbital phase: cos(j*phi), sin(j*phi),
    j = 1..k (spec/05 (c)).  The constant term is plate-absorbed."""
    phi = np.asarray(phase, dtype=np.float64)
    cols = []
    for j in range(1, k + 1):
        cols.extend([np.cos(j * phi), np.sin(j * phi)])
    return np.stack(cols, axis=-1)


def ofad_basis(x_arcsec, y_arcsec, rnorm: float = RNORM) -> np.ndarray:
    """13-column OFAD design matrix B(x, y) (spec/03 §2, McA02 Eq. 1).

    Columns follow ``OFAD_TERMS``: 3 quadratic + 4 cubic + 6 quintic; both
    axes use this same basis (verified against the McA02 PDF, spec/03 §2).
    Input arcsec; the basis is evaluated on x/rnorm, y/rnorm.
    """
    x = np.asarray(x_arcsec, dtype=np.float64) / rnorm
    y = np.asarray(y_arcsec, dtype=np.float64) / rnorm
    r2 = x * x + y * y
    d2 = x * x - y * y  # x^2 - y^2
    return np.stack(
        [
            x * x,  # 20
            y * y,  # 02
            x * y,  # 11
            x * r2,  # 30: x(x^2+y^2)
            x * d2,  # 21: x(x^2-y^2)
            -y * d2,  # 12: y(y^2-x^2)
            y * r2,  # 03: y(y^2+x^2)
            x * r2 * r2,  # 50: x(x^2+y^2)^2
            y * r2 * r2,  # 41: y(y^2+x^2)^2
            x * (x**4 - y**4),  # 32
            y * (y**4 - x**4),  # 23
            x * d2 * d2,  # 14: x(x^2-y^2)^2
            y * d2 * d2,  # 05: y(y^2-x^2)^2
        ],
        axis=-1,
    )


def fourier_basis(x_arcsec, y_arcsec) -> np.ndarray:
    """8-column Fourier design in FOV position angle theta = atan2(y, x).

    Columns cos(k*theta), sin(k*theta) for k in ``FOURIER_K`` -- the McA02
    x-residual correction basis (spec/03 §3; x axis only, module docstring).
    """
    th = np.arctan2(np.asarray(y_arcsec, dtype=np.float64), np.asarray(x_arcsec, dtype=np.float64))
    cols = []
    for k in FOURIER_K:
        cols.extend([np.cos(k * th), np.sin(k * th)])
    return np.stack(cols, axis=-1)


@dataclass
class FitDataset:
    """Flat per-exposure arrays for the instrument solve (one FGS epoch).

    All positions are arcsec in the astrometer's object-space frame.
    ``x/y`` are measured FineLock medians (differential-DVA-corrected about
    V1 iff ``dva_corrected``); ``xi/eta`` are the matched Gaia DR4 star's
    natural place under the commanded attitude.  ``sigma_x/y`` are
    scatter-only standard errors of the median (spec/06: *not* a full error
    budget).  ``use`` marks exposures whose commanded-target and
    measured-position identifications agree (close-pair mismatches are
    excluded from fits but kept in the dataset).
    """

    rootname: np.ndarray  # str
    target_id: np.ndarray  # str
    orbit_id: np.ndarray  # str, IPPPSS visit id == one orbit on the M35 fields
    orbit: np.ndarray  # int index into unique orbit ids
    source_id: np.ndarray  # int64 Gaia DR4
    star: np.ndarray  # int index into unique source ids
    fgs: np.ndarray  # int astrometer unit
    time_mjd_utc: np.ndarray
    x: np.ndarray
    y: np.ndarray
    sigma_x: np.ndarray
    sigma_y: np.ndarray
    n_finelock: np.ndarray
    xi: np.ndarray
    eta: np.ndarray
    gmag: np.ndarray
    ruwe: np.ndarray  # Gaia RUWE (NaN if absent) -- >~1.4 flags bad Gaia solutions
    use: np.ndarray  # bool
    dva_corrected: bool
    #: HST orbital day/night phase [rad] (:func:`orbital_phase`; NaN if unknown).
    #: Trailing optional field so files without it stay valid.
    phase: np.ndarray | None = None
    #: offset prior [mas] of an accepted non-single star, NaN for every other row
    #: (:func:`picklefgs.crossmatch.wide_priors`).
    wide_prior_mas: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.phase is None:
            self.phase = np.full(self.rootname.shape, np.nan)
        if self.wide_prior_mas is None:
            self.wide_prior_mas = np.full(self.rootname.shape, np.nan)

    def __len__(self) -> int:
        return self.rootname.size

    @property
    def n_orbits(self) -> int:
        return int(self.orbit.max()) + 1 if len(self) else 0

    @property
    def n_stars(self) -> int:
        return int(self.star.max()) + 1 if len(self) else 0

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            **{k: getattr(self, k) for k in self.__dataclass_fields__ if k != "dva_corrected"},
            dva_corrected=np.bool_(self.dva_corrected),
        )

    @classmethod
    def load(cls, path: str | Path) -> "FitDataset":
        with np.load(path) as f:
            kw = {k: f[k] for k in cls.__dataclass_fields__ if k in f.files}
            if "phase" not in kw:  # files without the phase field
                kw["phase"] = np.full(f["x"].shape, np.nan)
        kw["dva_corrected"] = bool(kw["dva_corrected"])
        return cls(**kw)


def reference_ok(ds: FitDataset, ruwe_max: float) -> np.ndarray:
    """Rows whose star may anchor a plate: a single-star Gaia solution with
    RUWE <= ``ruwe_max``, or an accepted non-single star (``wide_prior_mas``).
    A missing RUWE alone never qualifies."""
    return (ds.ruwe <= ruwe_max) | np.isfinite(ds.wide_prior_mas)


def build_fit_dataset(records: list[MatchRecord], gaia, apply_dva: bool = False) -> FitDataset:
    """Assemble the fit dataset from cross-match records (module docstring).

    Identification: the commanded-target match where the header provides
    RA_TARG (all 2000-era files), else the measured-position match; ``use``
    is False where both exist and disagree, and for stars without a finite Gaia
    parallax and proper motion (DR4 publishes none for sources solved as binaries
    or accelerating): their place at the FGS epoch is unknown, and propagation
    would silently treat them as stationary.  ``gaia`` is the catalog dict the
    records were matched against (:func:`picklefgs.crossmatch.load_gaia_catalog`).
    """
    n = len(records)
    rootname, target_id, orbit_id = [], [], []
    src = np.empty(n, dtype=np.int64)
    fgs = np.empty(n, dtype=np.int16)
    t_mjd = np.empty(n)
    x = np.empty(n)
    y = np.empty(n)
    sx = np.empty(n)
    sy = np.empty(n)
    nfl = np.empty(n, dtype=np.int32)
    xi = np.empty(n)
    eta = np.empty(n)
    gmag = np.full(n, np.nan)
    ruwe = np.full(n, np.nan)
    wide = np.full(n, np.nan)
    use = np.ones(n, dtype=bool)
    hst_pos = np.empty((n, 3))
    hst_vel = np.empty((n, 3))
    g_mag = gaia.get("phot_g_mean_mag")
    g_ruwe = gaia.get("ruwe")
    g_wide = gaia.get("wide_prior_mas")
    has_motion = np.isfinite(np.asarray(gaia["parallax"], float)) & np.isfinite(
        np.asarray(gaia["pmra"], float)) & np.isfinite(np.asarray(gaia["pmdec"], float))

    for i, r in enumerate(records):
        m = r.median
        idx = r.matched_index if r.matched_index is not None else r.nn_index
        if r.matched_index is not None:
            use[i] = r.matched_index == r.nn_index
        use[i] &= has_motion[idx]
        rootname.append(m.rootname)
        target_id.append(m.target_id)
        orbit_id.append(m.rootname[:6].lower())
        src[i] = int(gaia["source_id"][idx])
        fgs[i] = m.fgs
        t_mjd[i] = m.time.utc.mjd
        # dx/dy reference the same identification (crossmatch.crossmatch_exposure),
        # so measured - (dx, dy) is the star's predicted natural place in FGS frame.
        xi[i] = m.x_arcsec - r.dx_arcsec
        eta[i] = m.y_arcsec - r.dy_arcsec
        xm, ym = m.x_arcsec, m.y_arcsec
        if apply_dva:
            obs = refframe.observer_state(m.time, m.hst_pos_km, m.hst_vel_km_s)
            q = dva.attitude_quaternion(m.ra_v1_deg, m.dec_v1_deg, m.roll_v3_deg, m.fgs)
            xm, ym = dva.deaberrate_xy(
                xm, ym, obs.vel_km_s, q, fgs=m.fgs, astfgs=m.fgs, v1_mode=True
            )
        x[i], y[i] = xm, ym
        hst_pos[i] = m.hst_pos_km
        hst_vel[i] = m.hst_vel_km_s
        se = MAD_TO_SIGMA / np.sqrt(m.n_finelock)
        sx[i] = se * m.mad_x_arcsec
        sy[i] = se * m.mad_y_arcsec
        nfl[i] = m.n_finelock
        if g_mag is not None:
            gmag[i] = float(g_mag[idx])
        if g_ruwe is not None:
            ruwe[i] = float(g_ruwe[idx])
        if g_wide is not None:
            wide[i] = float(g_wide[idx])

    orbit_ids, orbit = np.unique(np.asarray(orbit_id), return_inverse=True)
    source_ids, star = np.unique(src, return_inverse=True)
    del orbit_ids, source_ids
    return FitDataset(
        rootname=np.asarray(rootname),
        target_id=np.asarray(target_id),
        orbit_id=np.asarray(orbit_id),
        orbit=orbit.astype(np.int32),
        source_id=src,
        star=star.astype(np.int32),
        fgs=fgs,
        time_mjd_utc=t_mjd,
        x=x,
        y=y,
        sigma_x=sx,
        sigma_y=sy,
        n_finelock=nfl,
        xi=xi,
        eta=eta,
        gmag=gmag,
        ruwe=ruwe,
        wide_prior_mas=wide,
        phase=orbital_phase(t_mjd, hst_pos, hst_vel) if n else np.empty(0),
        use=use,
        dva_corrected=apply_dva,
    )


# --- linear instrument solve -------------------------------------------------


@dataclass
class InstrumentFit:
    """Result of :func:`fit_instrument`.

    ``plates[o]`` = per-orbit affine [[a0, a1, a2], [b0, b1, b2]] acting on
    (1, x/rnorm, y/rnorm) -> (xi, eta) arcsec; ``coeffs`` = (2, 13) OFAD
    coefficients on ``ofad_basis`` columns (arcsec per normalized term), or
    None for a plate-only fit; ``ss[o]`` = per-orbit (delta-rho_A,
    delta-kappa_A) [deg] star-selector offsets (module docstring), or None.
    ``drift[o, axis, k-1]`` = per-orbit polynomial drift coefficients (arcsec
    per (dt/DRIFT_TSCALE_MIN)^k, dt from the orbit reference time
    ``drift_t0[o]`` [MJD UTC]), or None; ``fourier`` = 8 x-axis coefficients
    on ``fourier_basis`` columns (arcsec), or None.  Residuals are
    data - model (arcsec), NaN for exposures not in the fit mask.

    Covariance machinery (module docstring, spec/06 R2): ``gram_inv`` =
    per-axis unscaled (A^T A)^-1 over the axis' design columns (x first; the
    x matrix may carry Fourier columns) and ``sigma_fit`` = per-axis
    sqrt(SSR/(n-p)) [arcsec].  On the ss_params joint path both axes share
    one joint-column-space Gram inverse and ``sigma_fit`` uses an even split
    of the joint parameter count as the per-axis dof (approximate -- the
    shared SSE parameters couple the axes).
    """

    plates: np.ndarray
    coeffs: np.ndarray | None
    rnorm: float
    fitted: np.ndarray  # bool mask of exposures used
    res_x: np.ndarray
    res_y: np.ndarray
    ss: np.ndarray | None = None
    drift: np.ndarray | None = None
    drift_t0: np.ndarray | None = None
    fourier: np.ndarray | None = None
    gram_inv: tuple[np.ndarray, np.ndarray] | None = None
    sigma_fit: np.ndarray | None = None
    #: orbit -> SSE-group map used by the joint (ss_params) path; None on the
    #: decoupled path or for per-orbit SSE offsets.
    ss_groups: np.ndarray | None = None
    #: (2, n_breathing_groups, 2k) orbital-phase harmonic coefficients
    #: [arcsec] on ``breathing_basis`` columns (spec/05 (c)), or None.
    breathing: np.ndarray | None = None
    #: orbit -> breathing-group map (None when breathing is off).
    breathing_groups: np.ndarray | None = None

    @property
    def rms_mas(self) -> tuple[float, float]:
        """Per-axis rms of the fitted residuals, in mas."""
        m = self.fitted
        return (
            float(np.sqrt(np.mean(self.res_x[m] ** 2))) * 1e3,
            float(np.sqrt(np.mean(self.res_y[m] ** 2))) * 1e3,
        )


def _orbit_t0(ds: FitDataset, mask: np.ndarray) -> np.ndarray:
    """Per-orbit drift reference time [MJD UTC]: mean masked exposure time.

    The exact reference only reparametrizes the per-orbit constant/drift
    terms (the polynomial family is closed under time shifts); orbits with no
    masked exposures get 0.0 and are undetermined anyway (rank check in
    :func:`fit_instrument`).
    """
    t0 = np.zeros(ds.n_orbits)
    for o in range(ds.n_orbits):
        rows = mask & (ds.orbit == o)
        if rows.any():
            t0[o] = ds.time_mjd_utc[rows].mean()
    return t0


def _design(
    ds: FitDataset,
    mask: np.ndarray,
    ofad: bool,
    rnorm: float,
    drift: int = 0,
    t0: np.ndarray | None = None,
    breathing: int = 0,
    breathing_groups: np.ndarray | None = None,
) -> np.ndarray:
    """Core design matrix (shared by both axes): per-orbit affine(+drift)
    blocks + polynomial basis + per-group breathing harmonics.  Per-orbit
    block width is 3 + ``drift`` (constant, xn, yn, then dt^k drift columns,
    module docstring); breathing adds 2*``breathing`` orbital-phase harmonic
    columns per breathing group after the OFAD block."""
    n_orb = ds.n_orbits
    xn = ds.x[mask] / rnorm
    yn = ds.y[mask] / rnorm
    orb = ds.orbit[mask]
    m = int(mask.sum())
    w = 3 + drift
    nof = 13 if ofad else 0
    n_bgrp = (int(breathing_groups.max()) + 1) if breathing else 0
    a = np.zeros((m, w * n_orb + nof + 2 * breathing * n_bgrp))
    rows = np.arange(m)
    a[rows, w * orb] = 1.0
    a[rows, w * orb + 1] = xn
    a[rows, w * orb + 2] = yn
    if drift:
        dt = (ds.time_mjd_utc[mask] - t0[orb]) * (24.0 * 60.0) / DRIFT_TSCALE_MIN
        for k in range(1, drift + 1):
            a[rows, w * orb + 2 + k] = dt**k
    if ofad:
        a[:, w * n_orb : w * n_orb + nof] = ofad_basis(ds.x[mask], ds.y[mask], rnorm)
    if breathing:
        bb = breathing_basis(ds.phase[mask], breathing)  # (m, 2k)
        grp = breathing_groups[orb]
        b0 = w * n_orb + nof
        for c in range(2 * breathing):
            a[rows, b0 + 2 * breathing * grp + c] = bb[:, c]
    return a


def _design_joint(
    ds: FitDataset,
    mask: np.ndarray,
    a: np.ndarray,
    fb: np.ndarray | None,
    npl: int,
    nsh: int,
    nf: int,
    groups: np.ndarray,
) -> np.ndarray:
    """Joint x+y design for the ss_params path (x rows on top, y rows below).

    Column layout: [plates_x | plates_y | shared_x | shared_y | fourier |
    (delta-rho_A, delta-kappa_A) per SSE group], where the ``nsh``-wide
    shared block is OFAD (+ breathing) columns.  ``a`` is the core decoupled
    design (:func:`_design`), ``groups`` maps orbit index -> SSE group.
    """
    m = int(mask.sum())
    n_grp = int(groups.max()) + 1
    cols = 2 * (npl + nsh) + nf + 2 * n_grp
    aj = np.zeros((2 * m, cols))
    aj[:m, :npl] = a[:, :npl]
    aj[m:, npl : 2 * npl] = a[:, :npl]
    if nsh:
        aj[:m, 2 * npl : 2 * npl + nsh] = a[:, npl:]
        aj[m:, 2 * npl + nsh : 2 * npl + 2 * nsh] = a[:, npl:]
    if nf:
        aj[:m, 2 * (npl + nsh) : 2 * (npl + nsh) + nf] = fb
    jac = ss_jacobian(ds, mask)
    grp = groups[ds.orbit[mask]]
    rows = np.arange(m)
    b0 = 2 * (npl + nsh) + nf
    aj[rows, b0 + 2 * grp] = jac[:, 0, 0]
    aj[rows, b0 + 2 * grp + 1] = jac[:, 0, 1]
    aj[m + rows, b0 + 2 * grp] = jac[:, 1, 0]
    aj[m + rows, b0 + 2 * grp + 1] = jac[:, 1, 1]
    return aj


def ss_jacobian(ds: FitDataset, mask: np.ndarray, epoch_params: bool = True) -> np.ndarray:
    """Per-exposure d(x,y)/d(rho_A,kappa_A) [arcsec/deg], shape (m, 2, 2).

    Evaluated at the measured positions with the per-unit star-selector
    constants (:func:`picklefgs.geometry.ss_params_jacobian`); grouped by FGS
    unit *and* parameter-set era, so the Jacobian is consistent with the
    constants the positions themselves were reduced with (
    ``epoch_params`` matches :func:`picklefgs.crossmatch.finelock_median`).
    For >= 1997 data every era resolves to the March-2000 PMDB set, so this
    is bit-identical to the single-set behavior.
    """
    x, y, f = ds.x[mask], ds.y[mask], ds.fgs[mask]
    jac = np.empty((x.size, 2, 2))
    # decimal Julian year per row (io.FgsFile.epoch_jyear convention)
    t = 2000.0 + (np.asarray(ds.time_mjd_utc)[mask] - 51544.5) / 365.25
    starts = np.array([e[0] for e in geometry.PARAM_SET_ERAS])
    era = (
        np.searchsorted(starts, t, side="right") - 1
        if epoch_params
        else np.full(x.size, len(starts) - 1, dtype=int)  # PMDB for everything
    )
    for unit in np.unique(f):
        for k in np.unique(era):
            s = (f == unit) & (era == k)
            if not s.any():
                continue
            # a representative in-era epoch: the era start, or None for PMDB
            # (None reproduces the legacy default exactly)
            ep = None if k == len(starts) - 1 else float(t[s][0])
            jac[s] = geometry.ss_params_jacobian(x[s], y[s], int(unit), epoch_jyear=ep)
    return jac


def _unpack_core(sol: np.ndarray, n_orb: int, w: int):
    """Split one axis' per-orbit block solution into plates and drift parts."""
    blk = sol[: w * n_orb].reshape(n_orb, w)
    return blk[:, :3], (blk[:, 3:] if w > 3 else None)


def fit_instrument(
    ds: FitDataset,
    ofad: bool = True,
    mask: np.ndarray | None = None,
    rnorm: float = RNORM,
    ss_params: bool = False,
    drift: int = 0,
    fourier: bool = False,
    ss_groups: np.ndarray | None = None,
    breathing: int = 0,
    breathing_groups: np.ndarray | None = None,
) -> InstrumentFit:
    """Linear LSQ solve of per-orbit plates (+ shared OFAD polynomial
    + optional per-orbit delta-rho_A/delta-kappa_A, per-orbit polynomial
    drift of order ``drift``, and the x-only Fourier PA term -- module
    docstring).

    ``mask`` restricts the fit (default ``ds.use``); residuals are evaluated
    for *all* masked exposures.  Unweighted (spec/06: scatter-only sigmas are
    not an honest error model; weighting revisited with the error budget).
    Raises if the system is rank-deficient (an orbit with too few exposures,
    or a degenerate star distribution).

    ``ss_groups`` (with ``ss_params=True``): int array of shape (n_orbits,)
    mapping each orbit to an SSE-offset group -- one (delta-rho_A,
    delta-kappa_A) pair is fitted per *group* (e.g. per proposal or per
    LTSTAB epoch) instead of per orbit.  The returned ``ss`` is still
    expanded to per-orbit shape (n_orbits, 2) so downstream prediction is
    layout-independent.  Default (None) is one group per orbit.

    ``breathing`` (spec/05 (c)): number of orbital-phase harmonics; adds
    2*``breathing`` per-axis columns per breathing group (cos/sin(j*phi) on
    ``ds.phase``), shared across the orbits of a group (``breathing_groups``
    maps orbit -> group; default one group for the whole dataset).  The
    physical alternative to the free per-orbit ``drift`` polynomial: one
    phase-locked displacement curve instead of an independent time curve per
    orbit.
    """
    if mask is None:
        mask = ds.use
    n_orb = ds.n_orbits
    if breathing:
        bgroups = (
            np.zeros(n_orb, dtype=int)
            if breathing_groups is None
            else np.asarray(breathing_groups, dtype=int)
        )
        if bgroups.shape != (n_orb,):
            raise ValueError(f"breathing_groups must have shape ({n_orb},), got {bgroups.shape}")
        if not np.isfinite(ds.phase[mask]).all():
            raise ValueError("breathing terms need finite ds.phase for all masked exposures")
    else:
        bgroups = None
    t0 = _orbit_t0(ds, mask) if drift else None
    a = _design(ds, mask, ofad, rnorm, drift=drift, t0=t0, breathing=breathing, breathing_groups=bgroups)
    w = 3 + drift
    npl, nof = w * n_orb, 13 if ofad else 0
    nsh = a.shape[1] - npl  # shared per-axis columns: OFAD + breathing
    nf = 8 if fourier else 0
    fb = fourier_basis(ds.x[mask], ds.y[mask]) if fourier else None
    n_bgrp = int(bgroups.max()) + 1 if breathing else 0

    def _shared(sol_axis):
        """Split one axis' shared block into OFAD coeffs and breathing coeffs."""
        c = sol_axis[:nof] if ofad else None
        b = sol_axis[nof:nsh].reshape(n_bgrp, 2 * breathing) if breathing else None
        return c, b

    if not ss_params:
        # axes decouple; the Fourier term applies to x only (module docstring)
        ax = np.hstack([a, fb]) if fourier else a
        sol_x, _, rank_x, _ = np.linalg.lstsq(ax, ds.xi[mask], rcond=None)
        sol_y, _, rank_y, _ = np.linalg.lstsq(a, ds.eta[mask], rcond=None)
        if rank_x < ax.shape[1] or rank_y < a.shape[1]:
            raise ValueError(
                f"instrument solve rank-deficient: ranks {rank_x}/{rank_y} < "
                f"{ax.shape[1]}/{a.shape[1]} params"
            )
        px, dx = _unpack_core(sol_x, n_orb, w)
        py, dy = _unpack_core(sol_y, n_orb, w)
        plates = np.stack([px, py], axis=1)
        drift_c = np.stack([dx, dy], axis=1) if drift else None
        cx, bx = _shared(sol_x[npl:])
        cy, by = _shared(sol_y[npl:])
        coeffs = np.stack([cx, cy]) if ofad else None
        breath = np.stack([bx, by]) if breathing else None
        four = sol_x[npl + nsh :] if fourier else None
        ss = None
        # spec/06 R2: unscaled per-axis Gram inverses (A^T A)^-1 via SVD --
        # the design is ill-conditioned on the annulus, never form A^T A
        gi = []
        for m_ in (ax, a):
            _, sv, vt = np.linalg.svd(m_, full_matrices=False)
            gi.append((vt.T / sv**2) @ vt)
        gram_inv = tuple(gi)
    else:
        # delta-rho_A/delta-kappa_A move both axes through the same parameter
        # -> one joint system: x rows on top, y rows below.
        groups = np.arange(n_orb) if ss_groups is None else np.asarray(ss_groups, dtype=int)
        if groups.shape != (n_orb,):
            raise ValueError(f"ss_groups must have shape ({n_orb},), got {groups.shape}")
        n_grp = int(groups.max()) + 1
        aj = _design_joint(ds, mask, a, fb, npl, nsh, nf, groups)
        cols = aj.shape[1]
        sol, _, rank, _ = np.linalg.lstsq(
            aj, np.concatenate([ds.xi[mask], ds.eta[mask]]), rcond=None
        )
        if rank < cols:
            raise ValueError(f"instrument solve rank-deficient: rank {rank} < {cols} params")
        px, dx = _unpack_core(sol, n_orb, w)
        py, dy = _unpack_core(sol[npl:], n_orb, w)
        plates = np.stack([px, py], axis=1)
        drift_c = np.stack([dx, dy], axis=1) if drift else None
        cx, bx = _shared(sol[2 * npl : 2 * npl + nsh])
        cy, by = _shared(sol[2 * npl + nsh : 2 * npl + 2 * nsh])
        coeffs = np.stack([cx, cy]) if ofad else None
        breath = np.stack([bx, by]) if breathing else None
        b0 = 2 * (npl + nsh) + nf
        four = sol[2 * (npl + nsh) : b0] if fourier else None
        ss = sol[b0:].reshape(n_grp, 2)[groups]  # expand groups -> per-orbit
        # joint-path covariance: one (A^T A)^-1 over the joint columns, used
        # for both axes' leverage (the x/y design rows live in the same
        # parameter space); per-axis sigma_fit under an even dof split of the
        # joint parameter count (module docstring).
        _, sv, vt = np.linalg.svd(aj, full_matrices=False)
        gj = (vt.T / sv**2) @ vt
        gram_inv = (gj, gj)
    fit = InstrumentFit(
        plates=plates,
        coeffs=coeffs,
        rnorm=rnorm,
        fitted=mask.copy(),
        res_x=np.full(len(ds), np.nan),
        res_y=np.full(len(ds), np.nan),
        ss=ss,
        drift=drift_c,
        drift_t0=t0,
        fourier=four,
        gram_inv=gram_inv,
        ss_groups=None if not ss_params else (np.arange(n_orb) if ss_groups is None else np.asarray(ss_groups, dtype=int)),
        breathing=breath,
        breathing_groups=bgroups,
    )
    xi_m, eta_m = predict(fit, ds, mask)
    fit.res_x[mask] = ds.xi[mask] - xi_m
    fit.res_y[mask] = ds.eta[mask] - eta_m
    if gram_inv is not None:
        n = int(mask.sum())
        if ss_params:
            # even split of the joint parameter count per axis (docstring)
            dofs = (n - gram_inv[0].shape[0] / 2.0, n - gram_inv[1].shape[0] / 2.0)
        else:
            dofs = (n - gram_inv[0].shape[0], n - gram_inv[1].shape[0])
        fit.sigma_fit = np.array(
            [
                np.sqrt(np.sum(fit.res_x[mask] ** 2) / dofs[0]),
                np.sqrt(np.sum(fit.res_y[mask] ** 2) / dofs[1]),
            ]
        )
    return fit


def predict(fit: InstrumentFit, ds: FitDataset, mask: np.ndarray | None = None):
    """Model (xi, eta) [arcsec] for the masked exposures of ``ds``."""
    if mask is None:
        mask = np.ones(len(ds), dtype=bool)
    xn = ds.x[mask] / fit.rnorm
    yn = ds.y[mask] / fit.rnorm
    p = fit.plates[ds.orbit[mask]]  # (m, 2, 3)
    one = np.stack([np.ones_like(xn), xn, yn], axis=-1)
    out = np.einsum("mai,mi->ma", p, one)
    if fit.coeffs is not None:
        out = out + ofad_basis(ds.x[mask], ds.y[mask], fit.rnorm) @ fit.coeffs.T
    if fit.drift is not None:
        dt = (ds.time_mjd_utc[mask] - fit.drift_t0[ds.orbit[mask]]) * (24.0 * 60.0)
        dt /= DRIFT_TSCALE_MIN
        for k in range(fit.drift.shape[2]):
            out = out + fit.drift[ds.orbit[mask], :, k] * (dt ** (k + 1))[:, None]
    if fit.breathing is not None:
        k = fit.breathing.shape[2] // 2
        bb = breathing_basis(ds.phase[mask], k)  # (m, 2k)
        grp = fit.breathing_groups[ds.orbit[mask]]
        out = out + np.einsum("amk,mk->ma", fit.breathing[:, grp, :], bb)
    if fit.fourier is not None:
        out[:, 0] += fourier_basis(ds.x[mask], ds.y[mask]) @ fit.fourier
    if fit.ss is not None:
        jac = ss_jacobian(ds, mask)
        out = out + np.einsum("mij,mj->mi", jac, fit.ss[ds.orbit[mask]])
    return out[:, 0], out[:, 1]


def _fit_design_rows(fit: InstrumentFit, ds: FitDataset, mask: np.ndarray):
    """Per-axis design rows for the masked exposures under ``fit``'s model
    configuration (x first; x may carry Fourier columns).  Used for leverage
    propagation -- rows must belong to orbits represented in the fit.  On the
    ss_params joint path both axes' rows live in the joint column space
    (matching the joint ``gram_inv``)."""
    ofad = fit.coeffs is not None
    drift = fit.drift.shape[2] if fit.drift is not None else 0
    breathing = fit.breathing.shape[2] // 2 if fit.breathing is not None else 0
    a = _design(
        ds, mask, ofad, fit.rnorm, drift=drift, t0=fit.drift_t0,
        breathing=breathing, breathing_groups=fit.breathing_groups,
    )
    fb = fourier_basis(ds.x[mask], ds.y[mask]) if fit.fourier is not None else None
    if fit.ss is not None:
        n_orb = fit.plates.shape[0]
        npl = (3 + drift) * n_orb
        nsh = a.shape[1] - npl  # OFAD + breathing shared columns
        nf = 8 if fit.fourier is not None else 0
        groups = fit.ss_groups if fit.ss_groups is not None else np.arange(n_orb)
        aj = _design_joint(ds, mask, a, fb, npl, nsh, nf, groups)
        m = int(mask.sum())
        return aj[:m], aj[m:]
    if fit.fourier is not None:
        return np.hstack([a, fb]), a
    return a, a


def sigma_sys(fit: InstrumentFit, ds: FitDataset) -> np.ndarray:
    """Per-axis white systematic error floor [arcsec] implied by the fit.

    The dof-corrected residual variance ``sigma_fit^2`` minus the mean
    scatter-SE variance of the fitted exposures, floored at zero: the
    per-exposure error *not* explained by FineLock scatter.  This is the
    documented floor term of spec/06 R4 (measured ~2.9/1.7 mas vs ~0.09 mas
    scatter on proposal 8469).
    """
    if fit.sigma_fit is None:
        raise ValueError("fit carries no covariance (ss_params joint path)")
    m = fit.fitted
    sc2 = np.array([np.mean(ds.sigma_x[m] ** 2), np.mean(ds.sigma_y[m] ** 2)])
    return np.sqrt(np.maximum(fit.sigma_fit**2 - sc2, 0.0))


def sigma_sys_grouped(fit: InstrumentFit, ds: FitDataset, groups):
    """Per-group white systematic floors and residual scales (spec/06 R4).

    ``groups`` is a length-``len(ds)`` array of group labels (e.g. one label
    per proposal on a :func:`concat_datasets` dataset).  Returns
    ``(labels, sigma_sys, sigma_fit)`` with the arrays of shape
    (n_groups, 2) [arcsec], ``labels`` sorted as by ``np.unique``.

    Within each group g: ``sigma_fit_g^2 = SSR_g / (n_g - p_g)`` where the
    effective parameter count ``p_g = sum of leverage h_i`` over the group's
    fitted rows -- leverage sums apportion the shared calibration parameters
    across groups exactly (sum over all rows of h = total parameter count on
    the decoupled path; the joint ss_params path inherits the even-dof-split
    convention of :class:`InstrumentFit` per axis).  ``sigma_sys_g^2 =
    max(sigma_fit_g^2 - mean scatter^2_g, 0)``.  Groups with no fitted rows
    get NaN.  Motivated by measurement: the pooled floor leaves within-8469
    x held-out chi2red ~1.6 in the joint M35 fit while the other proposals
    sit at 0.8-1.1 -- the floor is a per-dataset property (spec/06 §4).
    """
    if fit.gram_inv is None:
        raise ValueError("fit carries no covariance")
    groups = np.asarray(groups)
    if groups.shape != (len(ds),):
        raise ValueError(f"groups must have shape ({len(ds)},), got {groups.shape}")
    labels, gidx = np.unique(groups, return_inverse=True)
    m = fit.fitted
    rows = _fit_design_rows(fit, ds, m)
    gm = gidx[m]
    n_grp = labels.size
    sfit = np.full((n_grp, 2), np.nan)
    ssys = np.full((n_grp, 2), np.nan)
    res = (fit.res_x[m], fit.res_y[m])
    scatter = (ds.sigma_x[m], ds.sigma_y[m])
    for axis in range(2):
        h = np.einsum("ij,jk,ik->i", rows[axis], fit.gram_inv[axis], rows[axis])
        for g in range(n_grp):
            sel = gm == g
            n_g = int(sel.sum())
            if n_g == 0:
                continue
            dof = max(float(n_g) - float(h[sel].sum()), 1.0)
            sfit[g, axis] = np.sqrt(np.sum(res[axis][sel] ** 2) / dof)
            sc2 = float(np.mean(scatter[axis][sel] ** 2))
            ssys[g, axis] = np.sqrt(max(sfit[g, axis] ** 2 - sc2, 0.0))
    return labels, ssys, sfit


def predict_errors(
    fit: InstrumentFit,
    ds: FitDataset,
    mask: np.ndarray | None = None,
    groups=None,
):
    """Per-exposure 1-sigma prediction errors (sig_x, sig_y) [arcsec].

    Error model for a new measured exposure (module docstring, spec/06 R2/R4):

        sigma^2 = sigma_sys^2 + sigma_scatter^2 + sigma_fit^2 * h

    with h = b (A^T A)^-1 b^T the leverage of the exposure's design row b --
    the calibration-parameter covariance propagated into the prediction.
    Valid for exposures inside or outside the fit mask (held-out stars);
    their orbit must have been in the fit (its plate is a fitted parameter).

    ``groups`` (optional): length-``len(ds)`` group labels; sigma_sys and
    sigma_fit are then evaluated per group (:func:`sigma_sys_grouped` --
    per-dataset floors on multi-proposal datasets) instead of pooled.
    """
    if fit.gram_inv is None:
        raise ValueError("fit carries no covariance (ss_params joint path)")
    if mask is None:
        mask = np.ones(len(ds), dtype=bool)
    rows = _fit_design_rows(fit, ds, mask)
    scatter = (ds.sigma_x[mask], ds.sigma_y[mask])
    if groups is None:
        ssys = sigma_sys(fit, ds)
        sfit = fit.sigma_fit
        ssys_m = (np.full(int(mask.sum()), ssys[0]), np.full(int(mask.sum()), ssys[1]))
        sfit_m = (np.full(int(mask.sum()), sfit[0]), np.full(int(mask.sum()), sfit[1]))
    else:
        labels, ssys_g, sfit_g = sigma_sys_grouped(fit, ds, groups)
        gidx = np.searchsorted(labels, np.asarray(groups)[mask])
        ssys_m = (ssys_g[gidx, 0], ssys_g[gidx, 1])
        sfit_m = (sfit_g[gidx, 0], sfit_g[gidx, 1])
    out = []
    for axis in range(2):
        h = np.einsum("ij,jk,ik->i", rows[axis], fit.gram_inv[axis], rows[axis])
        out.append(np.sqrt(ssys_m[axis] ** 2 + scatter[axis] ** 2 + sfit_m[axis] ** 2 * h))
    return out[0], out[1]


def subset_dataset(ds: FitDataset, rows: np.ndarray) -> FitDataset:
    """New FitDataset with the selected rows; orbit/star indices recompacted."""
    kw = {}
    for k in ds.__dataclass_fields__:
        v = getattr(ds, k)
        kw[k] = v[rows] if isinstance(v, np.ndarray) else v
    kw["orbit"] = np.unique(kw["orbit_id"], return_inverse=True)[1].astype(np.int32)
    kw["star"] = np.unique(kw["source_id"], return_inverse=True)[1].astype(np.int32)
    return FitDataset(**kw)


def concat_datasets(datasets: list[FitDataset]) -> FitDataset:
    """Concatenate per-proposal FitDatasets into one joint fit dataset.

    Orbit and star indices are recompacted over the union (stars are keyed by
    Gaia ``source_id``, so a star observed in several proposals gets *one*
    index -- the joint leave-one-star-out CV then holds it out everywhere).
    Orbit ids (IPPPSS) are unique across proposals by construction.  Inputs
    may differ in ``dva_corrected``: each era's dataset carries the correction
    appropriate to it (spec/04 §6.1 -- pre-2001 data must *not* be corrected),
    and the flag is reported True only if all inputs agree, so check the
    per-proposal datasets, not the concatenation, for provenance.
    """
    if not datasets:
        raise ValueError("no datasets to concatenate")
    kw = {}
    for k in FitDataset.__dataclass_fields__:
        v0 = getattr(datasets[0], k)
        if isinstance(v0, np.ndarray):
            kw[k] = np.concatenate([getattr(d, k) for d in datasets])
    kw["orbit"] = np.unique(kw["orbit_id"], return_inverse=True)[1].astype(np.int32)
    kw["star"] = np.unique(kw["source_id"], return_inverse=True)[1].astype(np.int32)
    kw["dva_corrected"] = all(d.dva_corrected for d in datasets)
    return FitDataset(**kw)


def clip_outliers(
    ds: FitDataset,
    nsigma: float = 4.0,
    ofad: bool = True,
    mask: np.ndarray | None = None,
    rnorm: float = RNORM,
    ss_params: bool = False,
    drift: int = 0,
    fourier: bool = False,
    max_iter: int = 10,
    ss_groups: np.ndarray | None = None,
    breathing: int = 0,
    breathing_groups: np.ndarray | None = None,
) -> np.ndarray:
    """Iterative per-exposure outlier rejection; returns the surviving mask.

    Refits the instrument model and drops exposures whose residual on either
    axis exceeds ``nsigma`` robust sigmas (MAD-based) of the current fit,
    until convergence.  Targets isolated per-exposure events (FineLock
    glitches: -40..-80 mas y excursions on proposal 8469), not star-level
    offsets -- station-keeping for the fit, not a
    substitute for modeling.  Never mutates ``ds.use``.
    """
    mask = (ds.use if mask is None else mask).copy()
    for _ in range(max_iter):
        fit = fit_instrument(
            ds, ofad=ofad, mask=mask, rnorm=rnorm, ss_params=ss_params,
            drift=drift, fourier=fourier, ss_groups=ss_groups,
            breathing=breathing, breathing_groups=breathing_groups,
        )
        sig_x = MAD_TO_SIGMA * np.nanmedian(np.abs(fit.res_x[mask]))
        sig_y = MAD_TO_SIGMA * np.nanmedian(np.abs(fit.res_y[mask]))
        bad = mask & (
            (np.abs(fit.res_x) > nsigma * sig_x) | (np.abs(fit.res_y) > nsigma * sig_y)
        )
        if not bad.any():
            break
        mask &= ~bad
    return mask


def cross_validate_by_star(
    ds: FitDataset,
    ofad: bool = True,
    rnorm: float = RNORM,
    ss_params: bool = False,
    drift: int = 0,
    fourier: bool = False,
    errors: bool = False,
    ss_groups: np.ndarray | None = None,
    breathing: int = 0,
    breathing_groups: np.ndarray | None = None,
    error_groups: np.ndarray | None = None,
):
    """Leave-one-star-out CV residuals (arcsec; NaN where not evaluable).

    For each star, refit plates(+OFAD) on all other stars' used exposures and
    predict the held-out ones -- residuals then measure generalization, not
    self-fit (the acceptance statistic).  With ``errors=True``
    also return the per-exposure prediction sigmas from each training fit
    (:func:`predict_errors`; on the ss_params joint path these use the joint
    Gram inverse -- see :class:`InstrumentFit`): z = residual/sigma on
    held-out stars is the spec/06 R5 uncertainty validation -- reduced chi^2
    of z should be ~1.  ``error_groups`` (with ``errors=True``): per-exposure
    group labels for per-dataset systematic floors (:func:`sigma_sys`).
    """
    res_x = np.full(len(ds), np.nan)
    res_y = np.full(len(ds), np.nan)
    sig_x = np.full(len(ds), np.nan)
    sig_y = np.full(len(ds), np.nan)
    for s in np.unique(ds.star[ds.use]):
        hold = ds.use & (ds.star == s)
        train = ds.use & (ds.star != s)
        fit = fit_instrument(
            ds, ofad=ofad, mask=train, rnorm=rnorm, ss_params=ss_params,
            drift=drift, fourier=fourier, ss_groups=ss_groups,
            breathing=breathing, breathing_groups=breathing_groups,
        )
        xi_m, eta_m = predict(fit, ds, hold)
        res_x[hold] = ds.xi[hold] - xi_m
        res_y[hold] = ds.eta[hold] - eta_m
        if errors:
            sig_x[hold], sig_y[hold] = predict_errors(fit, ds, hold, groups=error_groups)
    if errors:
        return res_x, res_y, sig_x, sig_y
    return res_x, res_y


def jackknife_orbits(
    ds: FitDataset,
    ofad: bool = True,
    mask: np.ndarray | None = None,
    rnorm: float = RNORM,
    drift: int = 0,
    fourier: bool = False,
) -> np.ndarray:
    """Leave-one-orbit-out stability of the shared field terms.

    For each orbit, refit on the remaining orbits and evaluate the change of
    the shared distortion function (OFAD [+ x-only Fourier]) at all masked
    exposure positions, with the best-fit *global affine* removed per axis --
    an affine component of the change is absorbed by the per-orbit plates and
    has no astrometric meaning (the raw coefficient vectors are strongly
    collinear on the annulus and not comparable directly).  Returns rms
    deltas [arcsec], shape (n_orbits, 2); NaN for orbits empty under
    ``mask``.
    """
    if not ofad:
        raise ValueError("jackknife stability tests the shared OFAD terms")
    mask = ds.use if mask is None else mask
    full = fit_instrument(ds, ofad=True, mask=mask, rnorm=rnorm, drift=drift, fourier=fourier)
    x, y = ds.x[mask], ds.y[mask]
    basis = ofad_basis(x, y, rnorm)
    fb = fourier_basis(x, y) if fourier else None
    aff = np.stack([np.ones_like(x), x / rnorm, y / rnorm], axis=-1)
    out = np.full((ds.n_orbits, 2), np.nan)
    for o in range(ds.n_orbits):
        rows = mask & (ds.orbit != o)
        if rows.sum() == mask.sum():
            continue
        sub = subset_dataset(ds, rows)
        fit_o = fit_instrument(
            sub, ofad=True, mask=np.ones(len(sub), dtype=bool), rnorm=rnorm,
            drift=drift, fourier=fourier,
        )
        delta = basis @ (fit_o.coeffs - full.coeffs).T  # (m, 2)
        if fourier:
            delta[:, 0] += fb @ (fit_o.fourier - full.fourier)
        for axis in range(2):
            coef, *_ = np.linalg.lstsq(aff, delta[:, axis], rcond=None)
            out[o, axis] = float(np.sqrt(np.mean((delta[:, axis] - aff @ coef) ** 2)))
    return out
