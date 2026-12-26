"""Octofitter epoch-astrometry export (spec/09_octofitter_export.md).

Serializes one reduced science target -- per-orbit normal points in the sky
tangent plane, factorized covariance, wedge nuisance prior, reference-frame
nuisance posterior, and calibration provenance -- into a single FITS product
an external orbit fitter (Octofitter.jl) can ingest without loss.

Frames and conventions (spec/09 §2-3):

* Epochs are **tangent-plane offsets** ``(dx, dy) = (dalpha*, ddelta)`` [mas,
  ICRS] of the measured normal point from the *reference solution*'s natural
  place at the epoch, both mapped through the pipeline's own anchoring chain
  (``crossmatch.natural_place`` -> ``dva.sky_to_xy``), so the per-epoch 2x2
  ideal->sky linearization ``M`` is computed, never assumed.  A fitter
  reproduces our astrometry by modeling, per epoch i,

      offset_i = dalpha*0/ddelta0 + dmu * tau_i + dplx * F_i  [+ M_i @ w]

  with ``tau = jyear_tdb - ref epoch`` and ``F`` the exported parallax-factor
  columns (linearized form; :func:`refit_from_product` is the reference
  implementation), or rigorously by differencing its own propagated
  barycentric astrometry against the reference solution (Octofitter's
  ``AbsoluteVisual`` path -- differential aberration over mas separations is
  < 1e-4 mas and cancels).
* The F5ND cross-filter wedge ``w`` [mas] is constant in the *ideal frame*
  (detector-fixed): its sky signature per epoch is ``M_i @ w``.  It is
  exported as an explicit 2-parameter nuisance with the frozen-model Gaussian
  prior (spec/05 (f)), never pre-subtracted -- corr(pi, wedge_x) ~ 0.99 free,
  and the joint posterior should stay inspectable.
* Reference-frame nuisances (per-star sky offsets, spec/06 §4) come in
  factorized form: ``cov_cond`` (normal-point covariance *conditional* on the
  offsets) + ``offset_design`` (B_eff, the normal points' sensitivity to the
  offsets through the joint plate solve) + the offsets' posterior
  ``N(offset_mean, offset_cov)`` from the reference solve, with the exact
  identity (asserted at build time)

      cov_marg = cov_cond + B_eff @ offset_cov @ B_eff.T

  so marginalization is a *load-time choice*: compose-and-Cholesky (default)
  or instantiate the k offsets as fit parameters with their Gaussian prior.
  Both give the identical science posterior (linear-Gaussian); post-hoc
  *re-scanning* of the original offset prior width is NOT possible from the
  file (offset_cov already folds prior with reference data -- regenerate the
  product to change the prior; spec/09 §4).

Provenance policy (spec/09 §6): everything acting *downstream* of the normal
points is embedded in full (wedge model + its per-sample provenance,
reference-star table, offset posterior, reference solution, recipe
parameters); *upstream* calibrations (frozen instrument model, raw MAST
trees) are identified by name + SHA-256 + pipeline git SHA.

Format v2 adds the **lock-state block**: wrong-locked
target orbits are exported instead of dropped (the v1 ``REJORBS`` policy).
Each epoch carries a crossing-cluster label (``LOCK_CLU``, -1 = clean) and
the mixture flip posterior (``LOCK_PFLIP``, diagnostic); the ``LOCKSTATE``
table lists one row per active (cluster, axis) with the in-repo fitted
crossing offset [mas, ideal frame] and its GLS sigma.  The consumer treats
each (cluster, axis) as ONE shared free linear nuisance delta with the sky
signature ``M_i[:, axis] * delta`` on member epochs, under a broad
zero-mean Gaussian conditioning prior ``LOCKPRI`` (the physical crossing slab
prior arbitrated the *states* upstream in :mod:`picklefgs.lockstate`; the
export ships the converged hard assignment, p ~ 1 on all measured fields).
Marginalizing the deltas analytically (they are linear-Gaussian) reproduces
the producing pipeline's mixture fit; a displaced axis's partner datum keeps
its full astrometric leverage.  When the reference solve carried lock
groups (``StarOffsets.lock_row``), those enter the *offset* nuisance block
as extra (dx, dy) pairs after the per-star rows -- same factorized algebra,
flagged by ``KIND = 'lock'`` in ``OFFSET_POST`` (their pair is ideal-frame
(dx, dy), not sky (dra*, ddec)).

Format v3 adds the **ideal-frame drift block**: a per-field detector-frame
linear drift (no named generative mechanism survives; the effect is an
empirical per-field, roll-identified linear term) is fitted in the embedded validation fit
(``fit_target_astrometry(ideal_drift=True)``) and shipped as TWO free
linear nuisances -- the LOCKSTATE pattern, so the orbit fit does not
inherit a point estimate.  The ``DRIFT`` table lists one row per axis with
the producer's fitted rate [mas/yr, ideal frame] and GLS sigma
(diagnostic; the consumer refits); the sky signature on epoch i is
``M_i[:, axis] * rate * (jyear_tdb_i - DRFEPOCH)`` on EVERY epoch, under a
broad zero-mean conditioning prior ``DRFPRI``.  An ideal-frame drift is
identified only by a roll flip between epoch families -- do not enable it
on single-roll-family fields (degenerate with PM).  The drift is NOT
pre-subtracted from the epochs.

Format v3 addendum -- **the OFAD-era flag**.  A frozen
model with per-era OFAD blocks (:class:`picklefgs.science.FrozenModel`'s
``ofad_era_bounds_jyear``; FGS1r and FGS3) reduces different parts of a long
arc against *different* distortion solves whose held-out accuracies differ
(docs/calibration.md).
Which era an epoch was reduced under is therefore a property of the
measurement, so the ``EPOCHS`` table gains an ``OFAD_ERA`` integer column
(primary header ``HASERA``) letting a consumer subset the series by era
without re-running the pipeline.  It is a **label, not a nuisance**: nothing
is pre-subtracted and no extra parameter is implied.  Older products and
single-era models simply do not carry the column; readers must treat
it as optional.  This is an additive column, not a format bump -- v3 readers
that ignore it are unaffected.

Fields with **no F5ND exposures at all** (the FGS3 POS
heritage is F583W-only, and no FGS3 cross-filter calibration exists) pass ``wedge_model=None``: the embedded validation fit runs
``wedge="none"`` and the ``WEDGE`` HDU ships a **null** model (prior
(0, 0) +/- (:data:`NULL_WEDGE_SIGMA_MAS`, ...), zero coefficients, zero
samples) purely so the format stays uniform for consumers.  Because
``IS_F5ND`` is False on every epoch the wedge design columns vanish
identically, so the nuisance is inert and the science posterior is unchanged
by its presence.  Building a no-wedge product from a field that *does* carry
F5ND epochs is refused.

Format v3 also carries the target-side lateral color: the shipped wedge prior is the
frozen-model prior shifted by ``latcol_model.at(target_color, f5nd=True)``
with the calibration sigma added in quadrature -- identical to what
``fit_target_astrometry(latcol_model=...)`` applies internally, so the
consumer's prior matches the embedded validation fit.

Error inflation: files made with the joint plate solve (``RECIPE = 'standard'``) are
not inflated.  Their errors include the scatter measured within seasons, and the
excess chi2 of a parallax-only fit may be a companion's orbit.  For the per-orbit
plate solve the shipped measurement covariances
(``cov_marg``, ``cov_cond``, ``offset_cov``) are inflated by
``max(1, chi2red_5p)`` of the embedded validation fit, so any downstream fit
inherits sigma -> sigma * sqrt(max(1, chi2red)).  The applied factor ships
as ``INFLCHI2`` (``meta['sigma_inflation']``; absent on pre-contract
products = uninflated); ``CHI2R5P`` remains the pre-inflation gate
diagnostic and ``PLXCHKS`` is the stated sigma.  Calibration
priors (wedge, lock conditioning) are not scaled.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time

from . import dva, refframe
from .crossmatch import natural_place, natural_place_parts
from .science import MAS, ScienceField, fit_target_astrometry, target_normal_points

#: a series whose parallax error exceeds the first number measures none; the second is then
#: written as the error [mas]
PLX_USELESS_MAS, PLX_UNMEASURED_MAS = 30.0, 1000.0
FORMAT_NAME = "PICKLEFGS-EPOCHASTROM"
FORMAT_VERSION = 4  # v4: reference track (RA/DEC/PLX_REF, ROEMER_YR); v3: drift block
#                     v2: lock-state block; reader accepts v1/v2/v3
#: broad zero-mean conditioning prior on the exported lock offsets [mas] --
#: wide against the measured crossing scale (medians ~63 mas, max seen 411)
#: so the shrinkage on a fitted delta is O((sigma/prior)^2) ~ 1e-4
LOCK_PRIOR_MAS = 1000.0
#: broad zero-mean conditioning prior on the exported ideal-frame drift
#: rates [mas/yr] -- wide against the measured per-field scale (survey
#: tau_x 0.56, largest carrier zeta Gem -2.5)
#: so the shrinkage on a fitted rate is O((sigma/prior)^2) ~ 2.6e-4
DRIFT_PRIOR_MAS_YR = 10.0
#: prior width [mas] of the *null* wedge nuisance shipped by a field with no
#: F5ND epochs (module docstring).  The parameter is inert -- its design
#: columns are identically zero -- so this only has to be a sane, broad number
#: for a consumer that instantiates it anyway.
NULL_WEDGE_SIGMA_MAS = 1.0


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


OUTPUTS = (":!validation", ":!products/epoch_astrometry", ":!docs/figures", ":!README.md")


def _git_sha(repo: Path) -> str:
    """Commit of the checkout (``-dirty`` when modified), else the package version.  The files
    that a reduction writes do not count as modifications."""
    from . import __version__

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)

    try:
        head = git("rev-parse", "--verify", "-q", "HEAD")
        if head.returncode == 0:
            return head.stdout.strip() + ("-dirty" if git("status", "--porcelain", "--", ".", *OUTPUTS).stdout.strip() else "")
    except OSError:
        pass
    return f"v{__version__}"


@dataclass
class EpochAstrometry:
    """In-memory form of the epoch-astrometry product (module docstring).

    All angles mas unless noted; ``(2m,)`` vectors/covariances are in
    ``dxy.ravel()`` order (x0, y0, x1, y1, ...).  ``k = 0`` (empty offset
    arrays, ``cov_cond is None``) when the field was reduced without
    per-star reference nuisance offsets.
    """

    target: str
    ref_solution: dict  # ra/dec [deg], parallax, pmra, pmdec [mas(/yr)], rv_kms, epoch_jyear, source_id
    # per-epoch (m)
    time_mjd_utc: np.ndarray
    jyear_tdb: np.ndarray
    dxy_mas: np.ndarray  # (m, 2) tangent-plane offset vs reference solution
    xi_ideal_arcsec: np.ndarray  # (m, 2) native ideal-frame normal points
    ideal_to_sky: np.ndarray  # (m, 2, 2) M_i: ideal-frame vector -> sky tangent plane
    plx_factor: np.ndarray  # (m, 2) d(offset)/d(parallax) [mas/mas], via the full chain
    roll_v3: np.ndarray  # deg
    ra_v1: np.ndarray  # deg
    dec_v1: np.ndarray  # deg
    fgs: np.ndarray
    is_f5nd: np.ndarray
    orbit_id: np.ndarray
    n_exp: np.ndarray
    det_xy_arcsec: np.ndarray  # (m, 2) mean detector position of the orbit
    # covariances [mas^2]
    cov_marg: np.ndarray  # (2m, 2m)
    cov_cond: np.ndarray | None  # (2m, 2m), conditional on the offsets
    # reference-frame offset nuisances (k = 2 * n_ref_stars, or 0)
    offset_design: np.ndarray  # (2m, k) B_eff [mas/mas]
    offset_mean: np.ndarray  # (k,) posterior mean [mas], already applied to dxy
    offset_cov: np.ndarray  # (k, k) posterior covariance [mas^2]
    offset_source_id: np.ndarray  # (k//2,) Gaia source id per star (dalpha*, ddelta pairs)
    offset_prior_mas: float
    # wedge nuisance (ideal frame, mas)
    wedge_prior_mean: np.ndarray  # (2,)
    wedge_prior_sigma: np.ndarray  # (2,)
    wedge_eval_xy: tuple  # detector position the frozen model was evaluated at
    wedge_model_info: dict  # full frozen-model record (coefs, cov, floors, provenance)
    # reference-star table (one row per fitted reference)
    ref_stars: dict  # column name -> array
    meta: dict = dc_field(default_factory=dict)  # config, hashes, validation numbers
    # lock-state block (format v2, module docstring).  ``lock_cols``:
    # one dict per active (cluster, axis) free nuisance -- keys cluster,
    # axis ("x"/"y"), delta_mas, sigma_mas (the in-repo GLS posterior,
    # diagnostic; the consumer refits the delta).  ``offset_kind``: "star"
    # or "lock" per offset-nuisance *pair* (k//2 entries; lock pairs are
    # ideal-frame (dx, dy) from a reference-side lock group).
    lock_cluster: np.ndarray | None = None  # (m,) int, -1 = clean
    lock_p_flip: np.ndarray | None = None  # (m,) mixture flip posterior
    lock_cols: list = dc_field(default_factory=list)
    lock_prior_mas: float = LOCK_PRIOR_MAS
    offset_kind: np.ndarray | None = None  # (k//2,) "star" | "lock"
    # ideal-frame drift block (format v3, module docstring).
    # ``drift_cols``: one dict per axis free nuisance -- keys axis ("x"/"y"),
    # rate_mas_yr, sigma_mas_yr (the producer's GLS posterior, diagnostic;
    # the consumer refits).  ``drift_epoch_jyear``: the rates' zero point
    # [jyear TDB] = the embedded validation fit's epoch_jyear.
    drift_cols: list = dc_field(default_factory=list)
    drift_epoch_jyear: float | None = None
    drift_prior_mas_yr: float = DRIFT_PRIOR_MAS_YR
    # OFAD-era flag (format v3 addendum; module docstring): (m,) int
    # index of the frozen model's OFAD era each epoch was reduced under, or
    # None for a single-era model.  A label; nothing is subtracted.
    ofad_era: np.ndarray | None = None
    ofad_era_bounds_jyear: np.ndarray | None = None
    # Reference track (format v4; spec/09 section 2).  The BARYCENTRIC half of
    # the track that ``dxy_mas`` was differenced against -- the reference
    # solution propagated to each epoch's Roemer-retarded time, *before* the
    # parallactic displacement -- plus the Roemer shift itself.
    #
    # ``dxy = M^-1 (xi_meas - xi_ref)`` and ``xi_ref`` is the FULL natural
    # place, parallax included, so a consumer predicting the source's own
    # barycentric path differences against ``ref_track`` and supplies the
    # parallax through ``plx_factor``: the two halves reassemble ``xi_ref``
    # exactly.  Differencing against the full natural place instead would
    # double-count the parallax ellipse.
    #
    # ``ref_track[:, 2]`` (the propagated parallax) is not needed to evaluate
    # the model; it is here so the round-trip test can rebuild the natural
    # place from the product alone, and it is a real quantity for nearby
    # stars with a large radial velocity.
    ref_track: np.ndarray | None = None  # (m, 3) ra [deg], dec [deg], parallax [mas]
    roemer_yr: np.ndarray | None = None  # (m,) observer->SSB light time [jyear]


def _ref_track(cat: dict, t: Time, att, fgs: int, eps_deg: float = 1.0 / 3600.0):
    """Reference-solution ideal position, ideal->sky map, parallax factor at one epoch.

    Finite differences of the exact anchoring chain (natural_place ->
    sky_to_xy) around the reference solution: J = d(xi, eta)/d(dalpha*,
    ddelta) [arcsec/arcsec], M = J^-1; the parallax factor is the chain
    difference under parallax + 1 mas, mapped to the sky plane by M (mas/mas).

    Also returns the **barycentric** half of the reference track --
    ``(ra_bary_deg, dec_bary_deg, plx_bary_mas, roemer_yr)``, the propagated
    solution *before* the parallactic displacement, exported from format v4 as
    RA_REF_DEG / DEC_REF_DEG / PLX_REF_MAS / ROEMER_YR.  A consumer that models
    the parallax through PLXFAC must difference against this, not against the
    full natural place, or it double-counts the parallax ellipse (spec/09 s2).
    """
    ra_n, dec_n, prop, roemer_yr = natural_place_parts(cat, t)
    x0, y0 = dva.sky_to_xy(ra_n, dec_n, *att, fgs)
    cosd = np.cos(np.radians(float(dec_n[0])))
    xa, ya = dva.sky_to_xy(ra_n + eps_deg / cosd, dec_n, *att, fgs)
    xd, yd = dva.sky_to_xy(ra_n, dec_n + eps_deg, *att, fgs)
    jac = np.array(
        [
            [float(xa[0] - x0[0]), float(xd[0] - x0[0])],
            [float(ya[0] - y0[0]), float(yd[0] - y0[0])],
        ]
    ) / (eps_deg * 3600.0)
    cat_p = dict(cat)
    cat_p["parallax"] = cat["parallax"] + 1.0
    ra_p, dec_p = natural_place(cat_p, t)
    xp, yp = dva.sky_to_xy(ra_p, dec_p, *att, fgs)
    minv = np.linalg.inv(jac)
    fac = minv @ (np.array([float(xp[0] - x0[0]), float(yp[0] - y0[0])]) / MAS)
    bary = (
        float(prop["ra_deg"][0]),
        float(prop["dec_deg"][0]),
        float(prop["parallax_mas"][0]),
        float(np.atleast_1d(roemer_yr)[0]),
    )
    return np.array([float(x0[0]), float(y0[0])]), minv, fac, bary


def build_epoch_astrometry(
    field: ScienceField,
    wedge_model,
    ref_solution: dict,
    rv_kms: float = 0.0,
    gaia: dict | None = None,
    config: dict | None = None,
    lock_fit=None,
    lock_prior_mas: float = LOCK_PRIOR_MAS,
    fit_drift: bool = False,
    drift_prior_mas_yr: float = DRIFT_PRIOR_MAS_YR,
    latcol_model=None,
    target_color: float | None = None,
) -> EpochAstrometry:
    """Assemble the product from a reduced field (module docstring, spec/09).

    ``ref_solution``: the 5-parameter solution defining the exported offsets
    -- dict with ra/dec [deg], parallax/pmra/pmdec [mas(/yr)], rv_kms,
    epoch_jyear (Gaia DR4: 2017.5), source_id.  Conventionally the target's
    Gaia DR4 row; any solution within ~arcsec of truth works (offsets stay
    small, linearization exact to <<0.01 mas).  ``rv_kms`` is used for the
    embedded validation fit; the reference solution carries its own rv.

    ``lock_fit`` (format v2): a converged
    :class:`picklefgs.lockstate.LockMixtureFit` of THIS field with the SAME
    wedge/rv configuration -- its hard state assignment becomes the exported
    lock-state block (module docstring) and the embedded validation fit runs
    lock-aware (``PLXCHK`` is then the mixture parallax; always quoted at the REFSOL
    epoch -- see the ``plx_at_ref`` comment below).  The wrong-locked
    epochs stay in the product with their as-measured ``dxy``; nothing is
    pre-subtracted.

    ``fit_drift`` (format v3, module docstring): fit the ideal-frame linear
    drift in the embedded validation fit and ship the two rates as free
    nuisances (the ``DRIFT`` table).  Only for fields where the drift is
    identified (>= 2 roll families).  Nothing is
    pre-subtracted; ``PLXCHK`` is then the drift-modelled parallax.

    ``wedge_model``: the frozen cross-filter calibration, or **None** for a
    field with no F5ND epochs at all (module docstring) -- the embedded
    validation fit then runs ``wedge="none"`` and a null wedge block ships so
    the format stays uniform.  Refused if any epoch is F5ND.

    ``latcol_model`` + ``target_color`` (target-side only):
    passed through to the embedded validation fit AND applied identically to
    the *shipped* wedge prior, so the consumer's prior matches the fit.

    Runs the production validation fit (``wedge="model"``) and stores its
    parallax/chi2red in ``meta`` -- the per-field calibration gate (spec/09
    §7): a product whose ``chi2red_5p`` is far from 1 (e.g. zeta Gem's 3.1)
    ships flagged, not silently.
    """
    ds = field.ds
    rows = field.role == "target"
    names = np.unique(ds.target_id[rows])
    if names.size != 1:
        raise ValueError(f"one target per product: {names}")
    so = field.star_offsets
    if so is not None and (
        so.pm_mas_yr is not None or len(so.stars) != len(np.unique(so.stars))
    ):
        raise NotImplementedError(
            "the export carries constant per-star offsets only (the "
            "production configuration, spec/06 §4); PM/epoch/subgroup "
            "variants need a format extension"
        )

    npts = target_normal_points(field, rows)

    # lock-state block (docstring): converged mixture assignment of the
    # normal points + the active (cluster, axis) nuisance list
    lock_assign = lock_axes = None
    lock_cluster = lock_p_flip = None
    lock_cols: list = []
    if lock_fit is not None:
        if not np.array_equal(
            np.asarray(lock_fit.orbit_id, str), np.asarray(npts.orbit_id, str)
        ):
            raise ValueError(
                "lock_fit normal points do not match the field's target orbits"
            )
        lock_cluster = np.asarray(lock_fit.assign, int).copy()
        lock_p_flip = np.asarray(lock_fit.p_flip, float).copy()
        lock_axes = [
            tuple("xy".index(a) for a in c["axes"]) for c in lock_fit.clusters
        ]
        lock_assign = lock_cluster if (lock_cluster >= 0).any() else None
        for c, cl in enumerate(lock_fit.clusters):
            for a in cl["axes"]:
                lock_cols.append(
                    dict(
                        cluster=c,
                        axis=a,
                        delta_mas=float(cl[f"delta_{a}_mas"]),
                        sigma_mas=float(cl[f"sigma_{a}_mas"]),
                    )
                )
    m = npts.time_mjd_utc.size
    t = Time(npts.time_mjd_utc, format="mjd", scale="utc")
    jy = refframe.jyear_tdb(t)

    rv_ref = ref_solution.get("rv_kms", 0.0)
    cat = {
        "ra": np.atleast_1d(float(ref_solution["ra"])),
        "dec": np.atleast_1d(float(ref_solution["dec"])),
        "parallax": np.atleast_1d(float(ref_solution["parallax"])),
        "pmra": np.atleast_1d(float(ref_solution["pmra"])),
        "pmdec": np.atleast_1d(float(ref_solution["pmdec"])),
        "radial_velocity": np.atleast_1d(0.0 if rv_ref is None or np.isnan(rv_ref) else float(rv_ref)),
        # REFSOL epoch; crossmatch.catalog_epoch reads it in natural_place
        "ref_epoch": np.atleast_1d(float(ref_solution.get("epoch_jyear", refframe.GAIA_EPOCH))),
    }

    dxy = np.empty((m, 2))
    minv_all = np.empty((m, 2, 2))
    plx_fac = np.empty((m, 2))
    ref_track = np.empty((m, 3))  # barycentric ra [deg], dec [deg], parallax [mas]
    roemer = np.empty(m)  # observer->SSB light time [jyear]
    for i in range(m):
        att = (float(npts.ra_v1[i]), float(npts.dec_v1[i]), float(npts.roll_v3[i]))
        xi_ref, minv, fac, bary = _ref_track(cat, t[i], att, int(npts.fgs[i]))
        minv_all[i] = minv
        plx_fac[i] = fac
        ref_track[i] = bary[:3]
        roemer[i] = bary[3]
        dxy[i] = minv @ (npts.xi[i] - xi_ref) / MAS

    # block-diagonal ideal->sky rotation of the covariances, arcsec^2 -> mas^2
    T = np.zeros((2 * m, 2 * m))
    for i in range(m):
        T[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = minv_all[i]
    if npts.cov is not None:
        cov_marg_id = npts.cov
    else:
        cov_marg_id = np.zeros((2 * m, 2 * m))
        v = (npts.sig**2).ravel()
        cov_marg_id[np.diag_indices_from(cov_marg_id)] = v
    cov_marg = T @ cov_marg_id @ T.T / MAS**2
    # SSE calibration share of cov_marg (already inside npts.cov,
    # so it rides cov_marg AND cov_cond -- independent of the offsets)
    sse_sig = None
    if getattr(npts, "cov_sse", None) is not None:
        sse_sig = np.sqrt(np.diagonal(T @ npts.cov_sse @ T.T / MAS**2)).reshape(-1, 2)

    joint = getattr(field, "joint", None)
    if joint is not None:
        # joint plate solve (picklefgs.jointplates): the same factorization, with
        # the star offsets' regression design computed by the solver
        sdd = joint.offset_cov
        cov_cond_id = cov_marg_id - joint.design @ sdd @ joint.design.T
        if np.linalg.eigvalsh(cov_cond_id)[0] <= 0.0:
            raise AssertionError("joint-solve conditional covariance is not positive definite")
        cov_cond = T @ cov_cond_id @ T.T / MAS**2
        offset_design = T @ joint.design
        offset_mean = joint.offset_mas.ravel().astype(float)
        offset_cov = sdd / MAS**2
        offset_source_id = joint.offset_source_id
        offset_kind = np.array(["star"] * offset_source_id.size)
        offset_prior = float(so.prior_mas)
    elif so is not None:
        npl2 = 2 * so.npl
        B = npts.design
        Bp, Bd = B[:, :npl2], B[:, npl2:]
        if Bd.size and np.abs(Bd).max() != 0.0:
            raise AssertionError("target normal points must carry no direct offset columns")
        Spp = so.cov[:npl2, :npl2]
        Spd = so.cov[:npl2, npl2:]
        Sdd = so.cov[npl2:, npl2:]
        beff = Bp @ np.linalg.solve(Sdd, Spd.T).T  # (2m, k), dimensionless
        cov_cond_id = cov_marg_id - beff @ Sdd @ beff.T
        # independent identity check: white + Bp (Spp - Spd Sdd^-1 Sdp) Bp^T
        white = cov_marg_id - B @ so.cov @ B.T
        scond = Spp - Spd @ np.linalg.solve(Sdd, Spd.T)
        ref_cond = white + Bp @ scond @ Bp.T
        if not np.allclose(cov_cond_id, ref_cond, rtol=1e-8, atol=1e-16):
            raise AssertionError("covariance factorization identity failed")
        cov_cond = T @ cov_cond_id @ T.T / MAS**2
        offset_design = T @ beff  # mas (offset in sky plane) per mas (Delta)
        offset_mean = so.delta_mas.ravel().astype(float)
        offset_cov = Sdd / MAS**2  # arcsec^2 -> mas^2
        offset_source_id = so.source_id.astype(np.int64)
        offset_kind = np.array(["star"] * so.source_id.size)
        offset_prior = float(so.prior_mas)
        # reference-side lock groups ride the same nuisance block as
        # extra (dx, dy) pairs after the per-star rows (module docstring);
        # so.cov already carries them, so Sdd/beff/cov_cond are generic
        lrow = getattr(so, "lock_row", None)
        n_reflock = (
            so.lock_delta_mas.shape[0]
            if lrow is not None and so.lock_delta_mas is not None
            else 0
        )
        if n_reflock:
            offset_mean = np.concatenate(
                [offset_mean, so.lock_delta_mas.ravel().astype(float)]
            )
            lock_sids = np.array(
                [
                    int(ds.source_id[np.flatnonzero((lrow == g) & ds.use)[0]])
                    for g in range(n_reflock)
                ],
                dtype=np.int64,
            )
            offset_source_id = np.concatenate([offset_source_id, lock_sids])
            offset_kind = np.concatenate([offset_kind, ["lock"] * n_reflock])
        if offset_mean.size != offset_cov.shape[0]:
            raise AssertionError(
                "offset nuisance bookkeeping mismatch (StarOffsets layout?)"
            )
    else:
        cov_cond = None
        offset_design = np.zeros((2 * m, 0))
        offset_mean = np.zeros(0)
        offset_cov = np.zeros((0, 0))
        offset_source_id = np.zeros(0, dtype=np.int64)
        offset_kind = np.zeros(0, dtype="<U4")
        offset_prior = np.nan

    # wedge prior at the target's mean detector position (same convention as
    # fit_target_astrometry(wedge="model"))
    ex, ey = float(np.mean(ds.x[rows])), float(np.mean(ds.y[rows]))
    if wedge_model is None:
        # no cross-filter calibration applies to this field (module docstring)
        if bool(np.any(npts.is_f5nd)):
            raise ValueError(
                "wedge_model=None is only for fields with no F5ND epochs; this "
                f"field has {int(np.sum(npts.is_f5nd))} of {m}"
            )
        if latcol_model is not None:
            raise ValueError("latcol_model rides the wedge prior: needs a wedge_model")
        wmean = np.zeros(2)
        wsig = np.full(2, NULL_WEDGE_SIGMA_MAS)
    else:
        wmean, wsig = wedge_model.at(ex, ey)
    if latcol_model is not None:
        # target-side lateral color rides the wedge prior
        # (same formula as fit_target_astrometry(latcol_model=...), so the
        # shipped prior and the embedded validation fit agree)
        if target_color is None or not np.isfinite(target_color):
            raise ValueError("latcol_model needs a finite target_color (Gaia BP-RP)")
        lc_mu, lc_sig = latcol_model.at(float(target_color), f5nd=True)
        wmean = np.asarray(wmean, float) + lc_mu
        wsig = np.hypot(np.asarray(wsig, float), lc_sig)
    winfo = {
        # null block: one constant term with a zero coefficient and zero
        # parameter variance, the whole prior width carried by the "scatter"
        # floor -- so WedgeModel.at()-style reconstruction returns (0, sigma)
        "terms_x": ["1"],
        "terms_y": ["1"],
        "coef_x": np.zeros(1),
        "coef_y": np.zeros(1),
        "cov_x": np.zeros((1, 1)),
        "cov_y": np.zeros((1, 1)),
        "scatter_x_mas": NULL_WEDGE_SIGMA_MAS,
        "scatter_y_mas": NULL_WEDGE_SIGMA_MAS,
        "n_samples": 0,
        "provenance": {},
    } if wedge_model is None else {
        "terms_x": list(wedge_model.terms_x),
        "terms_y": list(wedge_model.terms_y),
        "coef_x": np.asarray(wedge_model.coef_x, float),
        "coef_y": np.asarray(wedge_model.coef_y, float),
        "cov_x": np.asarray(wedge_model.cov_x, float),
        "cov_y": np.asarray(wedge_model.cov_y, float),
        "scatter_x_mas": float(wedge_model.scatter_x_mas),
        "scatter_y_mas": float(wedge_model.scatter_y_mas),
        "n_samples": int(wedge_model.n_samples),
        "provenance": {k: np.asarray(v) for k, v in wedge_model.provenance.items()},
    }

    # per-epoch mean detector position (same orbit iteration order as
    # target_normal_points: np.unique of the orbit index)
    idx = np.flatnonzero(rows)
    det = np.empty((m, 2))
    for j, o in enumerate(np.unique(ds.orbit[rows]) if joint is None else joint.orbit_index):
        s = ds.orbit[idx] == o
        det[j] = float(np.mean(ds.x[idx][s])), float(np.mean(ds.y[idx][s]))

    # reference-star table (per star: exclude ref-lock nuisance pairs)
    uniq_sid = (
        joint.offset_source_id
        if joint is not None
        else so.source_id.astype(np.int64)
        if so is not None
        else np.unique(ds.source_id[field.role == "ref"]).astype(np.int64)
    )
    ref_stars: dict = {"source_id": uniq_sid}
    if gaia is not None:
        cols = ("ra", "dec", "parallax", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp", "ruwe")
        gi = {int(s): i for i, s in enumerate(gaia["source_id"])}
        for c in cols:
            if c in gaia:
                ref_stars[c] = np.array(
                    [gaia[c][gi[int(s)]] if int(s) in gi else np.nan for s in uniq_sid]
                )

    # embedded production validation fit + calibration gate numbers (lock-
    # aware when a lock_fit is given: PLXCHK is then the mixture parallax)
    af = fit_target_astrometry(
        field,
        wedge="model" if wedge_model is not None else "none",
        wedge_model=wedge_model,
        rv_kms=rv_kms,
        lock_assign=lock_assign,
        lock_axes=lock_axes if lock_assign is not None else None,
        ideal_drift=fit_drift,
        latcol_model=latcol_model,
        target_color=target_color,
    )
    i_p = af.param_names.index("parallax_mas")

    # PLXCHK is quoted at the **REFSOL epoch**, because that is the epoch the
    # exported parameterization lives at (spec/09 §2; the Octofitter loader
    # enforces it) and therefore the epoch :func:`refit_from_product` returns.
    # ``fit_target_astrometry`` solves at its own well-conditioned epoch (the
    # data mean), so the fitted 5-parameter solution is propagated forward
    # rigorously.  For most targets this is a <0.02 mas formality; for a
    # high-|v_r| nearby star it is not: the parallax itself changes
    # measurably over the decades between the two epochs.  The fit-epoch value
    # and its epoch ship alongside as ``plx_fit_epoch_mas`` /
    # ``plx_fit_epoch_jyear`` (headers PLXFTPI / PLXFTEP).
    _pn = list(af.param_names)
    _prop = refframe.propagate_astrometry(
        float(af.params[_pn.index("ra_deg")]),
        float(af.params[_pn.index("dec_deg")]),
        float(af.params[i_p]),
        float(af.params[_pn.index("pmra_mas_yr")]),
        float(af.params[_pn.index("pmdec_mas_yr")]),
        rv_kms,
        epoch_from=float(af.epoch_jyear),
        epoch_to=float(ref_solution.get("epoch_jyear", refframe.GAIA_EPOCH)),
    )
    plx_at_ref = float(np.atleast_1d(_prop["parallax_mas"])[0])

    # ideal-frame drift block (format v3, module docstring): the fitted
    # rates ship as diagnostics, the consumer refits them as free nuisances
    drift_cols: list = []
    drift_epoch = None
    if fit_drift:
        drift_epoch = float(af.epoch_jyear)
        for axis in "xy":
            j = af.param_names.index(f"drift_{axis}_mas_yr")
            drift_cols.append(
                dict(
                    axis=axis,
                    rate_mas_yr=float(af.params[j]),
                    sigma_mas_yr=float(np.sqrt(af.cov[j, j])),
                )
            )

    # OFAD-era flag (format v3 addendum; module docstring): which of a
    # multi-era frozen model's distortion blocks each epoch was reduced under.
    era_bounds = getattr(field.model, "ofad_era_bounds_jyear", None)
    ofad_era = None
    if era_bounds is not None and np.asarray(field.model.coeffs).ndim == 3:
        era_bounds = np.asarray(era_bounds, float)
        ofad_era = np.clip(
            np.searchsorted(era_bounds, np.asarray(jy, float), side="right") - 1,
            0, era_bounds.size - 2,
        ).astype(np.int32)

    # export contract (spec/09 section 6): the shipped measurement
    # covariances carry the chi2red-gated inflation sigma -> sigma *
    # sqrt(max(1, chi2red)) of the final validation fit, fixed form,
    # sample-wide.  Applied to every measurement-derived block (epoch
    # covariance + offset-nuisance posterior); calibration priors (wedge =
    # rule iii's domain, lock conditioning) are NOT scaled.  chi2red_5p
    # stays the pre-inflation gate diagnostic; PLXCHKS is the rule-(ii)
    # stated sigma.
    # Not for the joint plate solve: its errors include the scatter measured within
    # seasons, and what is left over may be the companion the user wants to fit.
    infl = 1.0 if joint is not None else float(max(1.0, af.chi2red)) ** 0.5
    cov_marg = cov_marg * infl**2
    if cov_cond is not None:
        cov_cond = cov_cond * infl**2
    offset_cov = offset_cov * infl**2

    # a series too short for a parallax: say so instead of quoting the numerical noise
    plx_sigma = float(np.sqrt(af.cov[i_p, i_p])) * infl if af.cov[i_p, i_p] > 0 else np.inf
    plx_ok = bool(np.isfinite(plx_at_ref) and plx_sigma < PLX_USELESS_MAS)
    if not plx_ok:
        plx_at_ref = plx_fit = float(ref_solution["parallax"])
        plx_sigma = PLX_UNMEASURED_MAS
    else:
        plx_fit = float(af.params[i_p])
    chi2red = float(af.chi2red) if np.isfinite(af.chi2red) else 0.0

    meta = dict(config or {})
    meta.update(
        sse_propagate=sse_sig is not None,
        sse_sigma_x_mas=None if sse_sig is None else float(np.sqrt(np.mean(sse_sig[:, 0] ** 2)) * infl),
        sse_sigma_y_mas=None if sse_sig is None else float(np.sqrt(np.mean(sse_sig[:, 1] ** 2)) * infl),
    )
    meta.update(
        target=str(names[0]),
        n_epochs=m,
        rv_kms=rv_kms,
        plx_check_mas=plx_at_ref,
        plx_check_sigma=plx_sigma,
        plx_measured=plx_ok,
        plx_fit_epoch_mas=plx_fit,
        plx_fit_epoch_jyear=float(af.epoch_jyear),
        pmra_at_ref_mas_yr=float(np.atleast_1d(_prop["pmra_mas_yr"])[0]),
        pmdec_at_ref_mas_yr=float(np.atleast_1d(_prop["pmdec_mas_yr"])[0]),
        chi2red_5p=chi2red,
        chi2_ok=bool(0.5 < chi2red < 2.0),
        sigma_inflation=infl,
        pipeline_sha=_git_sha(Path(__file__).resolve().parents[2]),
    )
    if lock_fit is not None:
        meta.update(
            n_lock_clusters=len(lock_fit.clusters),
            n_lock_epochs=int((np.asarray(lock_fit.assign) >= 0).sum()),
        )
    if fit_drift:
        meta.update(
            drift_x_mas_yr=drift_cols[0]["rate_mas_yr"],
            drift_y_mas_yr=drift_cols[1]["rate_mas_yr"],
        )
    if latcol_model is not None:
        meta.update(latcol_target_side=True, target_bp_rp=float(target_color))

    return EpochAstrometry(
        target=str(names[0]),
        ref_solution=dict(ref_solution),
        time_mjd_utc=npts.time_mjd_utc,
        jyear_tdb=np.asarray(jy, float),
        dxy_mas=dxy,
        xi_ideal_arcsec=npts.xi,
        ideal_to_sky=minv_all,
        plx_factor=plx_fac,
        roll_v3=npts.roll_v3,
        ra_v1=npts.ra_v1,
        dec_v1=npts.dec_v1,
        fgs=npts.fgs,
        is_f5nd=npts.is_f5nd,
        orbit_id=npts.orbit_id,
        n_exp=npts.n_exp,
        det_xy_arcsec=det,
        cov_marg=cov_marg,
        cov_cond=cov_cond,
        offset_design=offset_design,
        offset_mean=offset_mean,
        offset_cov=offset_cov,
        offset_source_id=offset_source_id,
        offset_prior_mas=offset_prior,
        wedge_prior_mean=np.asarray(wmean, float),
        wedge_prior_sigma=np.asarray(wsig, float),
        wedge_eval_xy=(ex, ey),
        wedge_model_info=winfo,
        ref_stars=ref_stars,
        meta=meta,
        lock_cluster=lock_cluster,
        lock_p_flip=lock_p_flip,
        lock_cols=lock_cols,
        lock_prior_mas=float(lock_prior_mas),
        offset_kind=offset_kind,
        drift_cols=drift_cols,
        drift_epoch_jyear=drift_epoch,
        drift_prior_mas_yr=float(drift_prior_mas_yr),
        ofad_era=ofad_era,
        ofad_era_bounds_jyear=era_bounds if ofad_era is not None else None,
        ref_track=ref_track,
        roemer_yr=roemer,
    )


# --- FITS serialization ---------------------------------------------------------


def write_product(prod: EpochAstrometry, path) -> None:
    """Write the product to FITS (spec/09 §5 HDU layout)."""
    ph = fits.PrimaryHDU()
    h = ph.header
    h["FORMAT"] = (FORMAT_NAME, "product format")
    # There is one output format, and it is the current one.  A product with no
    # reference track can only have come from `read_product` on a v1-v3 file;
    # writing it back would produce a file no consumer accepts, so say so here
    # rather than emitting a quietly-downgraded product.
    if prod.ref_track is None or prod.roemer_yr is None:
        raise ValueError(
            f"cannot write {path}: this EpochAstrometry carries no reference track "
            "(ref_track/roemer_yr), so it was read from a pre-v4 file. The columns "
            "are a function of the reference solution and the epoch times, but they "
            "are computed during the reduction (export._ref_track) and cannot be "
            "recovered from an old product — rebuild it with "
            "scripts/reduce_field.py."
        )
    h["FVERS"] = (FORMAT_VERSION, "format version")
    h["TARGET"] = prod.target
    h["NEPOCH"] = prod.meta.get("n_epochs", len(prod.time_mjd_utc))
    h["HASOFFS"] = (prod.cov_cond is not None, "reference-frame offset nuisances present")
    h["HASLOCK"] = (prod.lock_cluster is not None, "lock-state block present (format v2)")
    if prod.lock_cluster is not None:
        h["NLOCKC"] = (len({c["cluster"] for c in prod.lock_cols}),
                       "wrong-lock crossing clusters")
    h["HASDRIFT"] = (bool(prod.drift_cols), "ideal-frame drift block present (format v3)")
    h["HASERA"] = (prod.ofad_era is not None,
                   "EPOCHS carries OFAD_ERA (multi-era model)")
    if prod.ofad_era is not None:
        h["NOFADERA"] = (int(np.asarray(prod.ofad_era_bounds_jyear).size - 1),
                         "number of OFAD eras in the frozen model")
        h["ERABNDS"] = (",".join(f"{v:.3f}" for v in prod.ofad_era_bounds_jyear),
                        "OFAD era bin edges [jyear TDB]")
    for key, kw in (
        ("plx_check_mas", "PLXCHK"),
        ("plx_check_sigma", "PLXCHKS"),
        ("plx_measured", "PLXOK"),
        ("plx_fit_epoch_mas", "PLXFTPI"),
        ("plx_fit_epoch_jyear", "PLXFTEP"),
        ("chi2red_5p", "CHI2R5P"),
        ("chi2_ok", "CHI2OK"),
        ("sigma_inflation", "INFLCHI2"),
        ("rv_kms", "RVKMS"),
        ("pipeline_sha", "PIPESHA"),
        ("ruwe_max", "RUWEMAX"),
        ("star_offset_prior_mas", "OFFPRIOR"),
        ("drift", "DRIFT"),
        ("target_orbits_rejected", "REJORBS"),
        ("dropped_refs", "DROPREFS"),
        ("sse_extrap", "SSEEXTR"),
        ("sse_mode", "SSEMODE"),
        ("sse_propagate", "SSEPROP"),
        ("sse_sigma_x_mas", "SSESIGX"),
        ("sse_sigma_y_mas", "SSESIGY"),
        ("model_file", "MODELFIL"),
        ("model_sha256", "MODELSHA"),
        ("wedge_file", "WEDGEFIL"),
        ("wedge_sha256", "WEDGESHA"),
        ("gaia_file", "GAIAFIL"),
        ("gaia_sha256", "GAIASHA"),
        ("raw_dir", "RAWDIR"),
        ("recipe", "RECIPE"),
        ("target_jitter_mas", "TGTJIT"),
        ("plate_shape_file", "PLSHFIL"),
        ("plate_shape_sha256", "PLSHSHA"),
        ("star_terms_file", "STRMFIL"),
        ("star_terms_sha256", "STRMSHA"),
        ("season_sigma_mas", "SEASSIG"),
        ("season_widths_file", "SEASFIL"),
        ("season_widths_sha256", "SEASSHA"),
        ("loose_refs", "LOOSEREF"),
        ("wide_refs", "WIDEREF"),
        ("set_refs", "SETREF"),
        ("excluded_refs", "EXCLREF"),
        ("thin_orbits", "THINORB"),
        ("lost_lock", "LOSTLOCK"),
        ("dropped_exposures", "DROPEXP"),
        ("planned_elsewhere", "PLANOFF"),
        ("companion", "COMPANIO"),
        ("grade", "GRADE"),
        ("summary", "SUMMARY"),
        ("target_jitter_from", "TGTJFROM"),
        ("reference_solution", "REFSRC"),
        ("accelerating_refs", "ACCREF"),
        ("unvetted_refs", "UNVETREF"),
        ("suspect", "SUSPECT"),
        ("created_utc", "DATE-OBS"),
    ):
        if key in prod.meta and prod.meta[key] is not None:
            h[kw] = prod.meta[key]

    mi = prod.ideal_to_sky
    ep_cols = [
        fits.Column("TIME_MJD_UTC", "D", array=prod.time_mjd_utc),
        fits.Column("JYEAR_TDB", "D", array=prod.jyear_tdb),
        fits.Column("DX_MAS", "D", unit="mas", array=prod.dxy_mas[:, 0]),
        fits.Column("DY_MAS", "D", unit="mas", array=prod.dxy_mas[:, 1]),
        fits.Column("SIG_X_MAS", "D", unit="mas", array=np.sqrt(np.diagonal(prod.cov_marg))[0::2]),
        fits.Column("SIG_Y_MAS", "D", unit="mas", array=np.sqrt(np.diagonal(prod.cov_marg))[1::2]),
        fits.Column("PLXFAC_X", "D", unit="mas/mas", array=prod.plx_factor[:, 0]),
        fits.Column("PLXFAC_Y", "D", unit="mas/mas", array=prod.plx_factor[:, 1]),
        fits.Column("M11", "D", array=mi[:, 0, 0]),
        fits.Column("M12", "D", array=mi[:, 0, 1]),
        fits.Column("M21", "D", array=mi[:, 1, 0]),
        fits.Column("M22", "D", array=mi[:, 1, 1]),
        fits.Column("IS_F5ND", "L", array=prod.is_f5nd),
        fits.Column("ROLL_V3_DEG", "D", array=prod.roll_v3),
        fits.Column("RA_V1_DEG", "D", array=prod.ra_v1),
        fits.Column("DEC_V1_DEG", "D", array=prod.dec_v1),
        fits.Column("FGS", "J", array=np.asarray(prod.fgs, int)),
        fits.Column(
            "ORBIT_ID",
            f"{max(len(str(s)) for s in prod.orbit_id)}A",
            array=np.asarray(prod.orbit_id, str),
        ),
        fits.Column("N_EXP", "J", array=np.asarray(prod.n_exp, int)),
        fits.Column("XI_ARCSEC", "D", unit="arcsec", array=prod.xi_ideal_arcsec[:, 0]),
        fits.Column("ETA_ARCSEC", "D", unit="arcsec", array=prod.xi_ideal_arcsec[:, 1]),
        fits.Column("DET_X_ARCSEC", "D", unit="arcsec", array=prod.det_xy_arcsec[:, 0]),
        fits.Column("DET_Y_ARCSEC", "D", unit="arcsec", array=prod.det_xy_arcsec[:, 1]),
        # The reference track: the BARYCENTRIC half of what DX/DY were
        # differenced against (dataclass docstring; spec/09 section 2).
        fits.Column("RA_REF_DEG", "D", unit="deg", array=prod.ref_track[:, 0]),
        fits.Column("DEC_REF_DEG", "D", unit="deg", array=prod.ref_track[:, 1]),
        fits.Column("PLX_REF_MAS", "D", unit="mas", array=prod.ref_track[:, 2]),
        fits.Column("ROEMER_YR", "D", unit="yr", array=prod.roemer_yr),
    ]
    if prod.lock_cluster is not None:
        ep_cols += [
            fits.Column("LOCK_CLU", "J", array=np.asarray(prod.lock_cluster, int)),
            fits.Column("LOCK_PFLIP", "D", array=np.asarray(prod.lock_p_flip, float)),
        ]
    if prod.ofad_era is not None:
        ep_cols.append(fits.Column("OFAD_ERA", "J", array=np.asarray(prod.ofad_era, int)))
    epochs = fits.BinTableHDU.from_columns(ep_cols, name="EPOCHS")
    epochs.header["COMMENT"] = (
        "DX/DY: tangent-plane (dalpha*, ddelta) offset of the normal point"
        " from the REFSOL solution's natural place at the epoch. M = ideal->sky."
    )
    if prod.ofad_era is not None:
        epochs.header["COMMENT"] = (
            "OFAD_ERA: index of the frozen model's OFAD block this epoch was"
            " reduced under (edges in the primary header ERABNDS). A label for"
            " subsetting -- nothing is pre-subtracted and no nuisance implied."
        )

    refsol = fits.BinTableHDU.from_columns(
        [
            fits.Column("SOURCE_ID", "K", array=[int(prod.ref_solution.get("source_id", -1))]),
            fits.Column("RA_DEG", "D", array=[prod.ref_solution["ra"]]),
            fits.Column("DEC_DEG", "D", array=[prod.ref_solution["dec"]]),
            fits.Column("PARALLAX_MAS", "D", array=[prod.ref_solution["parallax"]]),
            fits.Column("PMRA_MASYR", "D", array=[prod.ref_solution["pmra"]]),
            fits.Column("PMDEC_MASYR", "D", array=[prod.ref_solution["pmdec"]]),
            fits.Column("RV_KMS", "D", array=[prod.ref_solution.get("rv_kms", 0.0)]),
            fits.Column("EPOCH_JYEAR", "D", array=[prod.ref_solution.get("epoch_jyear", refframe.GAIA_EPOCH)]),
        ],
        name="REFSOL",
    )

    hdus = [ph, epochs, refsol, fits.ImageHDU(prod.cov_marg, name="COV_MARG")]
    if prod.cov_cond is not None:
        hdus += [
            fits.ImageHDU(prod.cov_cond, name="COV_COND"),
            fits.ImageHDU(prod.offset_design, name="OFFSET_DESIGN"),
            fits.ImageHDU(prod.offset_cov, name="OFFSET_COV"),
        ]
        ocols = [
            fits.Column("SOURCE_ID", "K", array=prod.offset_source_id),
            fits.Column("DRA_MAS", "D", unit="mas", array=prod.offset_mean[0::2]),
            fits.Column("DDEC_MAS", "D", unit="mas", array=prod.offset_mean[1::2]),
        ]
        if prod.offset_kind is not None and prod.offset_kind.size:
            ocols.append(fits.Column("KIND", "4A", array=np.asarray(prod.offset_kind, str)))
        opost = fits.BinTableHDU.from_columns(ocols, name="OFFSET_POST")
        opost.header["PRIORMAS"] = (prod.offset_prior_mas, "zero-mean Gaussian prior width")
        opost.header["COMMENT"] = (
            "Flat offset ordering: (star0 dra*, star0 ddec, star1 dra*, ...),"
            " matching OFFSET_DESIGN columns and OFFSET_COV. cov_marg ="
            " cov_cond + design @ offset_cov @ design.T (exact)."
            " KIND='lock' pairs are ideal-frame (dx, dy) of a reference-side"
            " lock group, not sky (dra*, ddec)."
        )
        hdus.append(opost)

    if prod.lock_cols:
        lh = fits.Header()
        lh["LOCKPRI"] = (
            prod.lock_prior_mas,
            "broad zero-mean Gaussian conditioning prior [mas]",
        )
        lockhdu = fits.BinTableHDU.from_columns(
            [
                fits.Column("CLUSTER", "J", array=[c["cluster"] for c in prod.lock_cols]),
                fits.Column("AXIS", "1A", array=[c["axis"] for c in prod.lock_cols]),
                fits.Column("DELTA_MAS", "D", unit="mas",
                            array=[c["delta_mas"] for c in prod.lock_cols]),
                fits.Column("SIGMA_MAS", "D", unit="mas",
                            array=[c["sigma_mas"] for c in prod.lock_cols]),
            ],
            name="LOCKSTATE",
            header=lh,
        )
        lockhdu.header["COMMENT"] = (
            "One free ideal-frame crossing offset per row, shared by the"
            " EPOCHS rows with LOCK_CLU == CLUSTER; sky signature"
            " M_i[:, axis] * delta on those epochs. DELTA/SIGMA are the"
            " producing pipeline's fitted values (diagnostic; refit them)."
        )
        hdus.append(lockhdu)

    if prod.drift_cols:
        dh = fits.Header()
        dh["DRFEPOCH"] = (
            prod.drift_epoch_jyear,
            "drift zero point [jyear TDB]",
        )
        dh["DRFPRI"] = (
            prod.drift_prior_mas_yr,
            "broad zero-mean Gaussian conditioning prior [mas/yr]",
        )
        drifthdu = fits.BinTableHDU.from_columns(
            [
                fits.Column("AXIS", "1A", array=[c["axis"] for c in prod.drift_cols]),
                fits.Column("RATE_MASYR", "D", unit="mas/yr",
                            array=[c["rate_mas_yr"] for c in prod.drift_cols]),
                fits.Column("SIGMA_MASYR", "D", unit="mas/yr",
                            array=[c["sigma_mas_yr"] for c in prod.drift_cols]),
            ],
            name="DRIFT",
            header=dh,
        )
        drifthdu.header["COMMENT"] = (
            "One free ideal-frame linear drift rate per row, on EVERY epoch:"
            " sky signature M_i[:, axis] * rate * (JYEAR_TDB_i - DRFEPOCH)."
            " RATE/SIGMA are the producing pipeline's fitted values"
            " (diagnostic; refit them). Identified by the roll flip between"
            " epoch families."
        )
        hdus.append(drifthdu)

    wi = prod.wedge_model_info
    wh = fits.Header()
    wh["WPRI_X"] = (float(prod.wedge_prior_mean[0]), "wedge prior mean x [mas, ideal frame]")
    wh["WPRI_Y"] = (float(prod.wedge_prior_mean[1]), "wedge prior mean y [mas, ideal frame]")
    wh["WSIG_X"] = (float(prod.wedge_prior_sigma[0]), "wedge prior sigma x [mas]")
    wh["WSIG_Y"] = (float(prod.wedge_prior_sigma[1]), "wedge prior sigma y [mas]")
    wh["WEVAL_X"] = (prod.wedge_eval_xy[0], "detector x the model was evaluated at [arcsec]")
    wh["WEVAL_Y"] = (prod.wedge_eval_xy[1], "detector y [arcsec]")
    wh["TERMS_X"] = ",".join(wi["terms_x"])
    wh["TERMS_Y"] = ",".join(wi["terms_y"])
    wh["SCAT_X"] = wi["scatter_x_mas"]
    wh["SCAT_Y"] = wi["scatter_y_mas"]
    wh["NSAMPLES"] = wi["n_samples"]
    for nm, arr in (
        ("COEF_X", wi["coef_x"]),
        ("COEF_Y", wi["coef_y"]),
        ("COV_X", wi["cov_x"].ravel()),
        ("COV_Y", wi["cov_y"].ravel()),
    ):
        for j, v in enumerate(arr):
            wh[f"{nm}{j}"] = float(v)
    prov = wi["provenance"]
    n_samp = wi["n_samples"]
    pcols = []
    for k, v in sorted(prov.items()):
        v = np.asarray(v)
        if v.ndim == 1 and v.size == n_samp:
            fmt = "K" if v.dtype.kind in "iu" else ("D" if v.dtype.kind == "f" else "32A")
            pcols.append(fits.Column(k.upper()[:16], fmt, array=v))
        else:
            wh[f"P_{k[:6].upper()}"] = str(np.asarray(v).tolist())[:60]
    wedge_hdu = (
        fits.BinTableHDU.from_columns(pcols, name="WEDGE", header=wh)
        if pcols
        else fits.BinTableHDU(name="WEDGE", header=wh)
    )
    hdus.append(wedge_hdu)

    rcols = [fits.Column("SOURCE_ID", "K", array=prod.ref_stars["source_id"])]
    for c, arr in prod.ref_stars.items():
        if c != "source_id":
            rcols.append(fits.Column(c.upper(), "D", array=np.asarray(arr, float)))
    hdus.append(fits.BinTableHDU.from_columns(rcols, name="REFSTARS"))

    fits.HDUList(hdus).writeto(path, overwrite=True)


def read_product(path) -> EpochAstrometry:
    """Read a product written by :func:`write_product` back into memory."""
    with fits.open(path) as hl:
        h = hl[0].header
        if h.get("FORMAT") != FORMAT_NAME:
            raise ValueError(f"{path}: not a {FORMAT_NAME} file")
        if h.get("FVERS") not in (1, 2, 3, FORMAT_VERSION):
            raise ValueError(f"{path}: format version {h.get('FVERS')} > {FORMAT_VERSION}")
        ep = hl["EPOCHS"].data
        rs = hl["REFSOL"].data[0]
        ref_solution = dict(
            source_id=int(rs["SOURCE_ID"]),
            ra=float(rs["RA_DEG"]),
            dec=float(rs["DEC_DEG"]),
            parallax=float(rs["PARALLAX_MAS"]),
            pmra=float(rs["PMRA_MASYR"]),
            pmdec=float(rs["PMDEC_MASYR"]),
            rv_kms=float(rs["RV_KMS"]),
            epoch_jyear=float(rs["EPOCH_JYEAR"]),
        )
        m = len(ep)
        mi = np.empty((m, 2, 2))
        mi[:, 0, 0], mi[:, 0, 1] = ep["M11"], ep["M12"]
        mi[:, 1, 0], mi[:, 1, 1] = ep["M21"], ep["M22"]
        cov_marg = np.asarray(hl["COV_MARG"].data, float)
        has_off = h.get("HASOFFS", False)
        if has_off:
            cov_cond = np.asarray(hl["COV_COND"].data, float)
            offset_design = np.asarray(hl["OFFSET_DESIGN"].data, float)
            offset_cov = np.asarray(hl["OFFSET_COV"].data, float)
            op = hl["OFFSET_POST"].data
            offset_source_id = np.asarray(op["SOURCE_ID"], np.int64)
            offset_mean = np.empty(2 * len(op))
            offset_mean[0::2], offset_mean[1::2] = op["DRA_MAS"], op["DDEC_MAS"]
            offset_prior = float(hl["OFFSET_POST"].header["PRIORMAS"])
            offset_kind = (
                np.asarray(op["KIND"], str)
                if "KIND" in op.columns.names
                else np.array(["star"] * len(op))
            )
        else:
            cov_cond = None
            offset_design = np.zeros((2 * m, 0))
            offset_mean = np.zeros(0)
            offset_cov = np.zeros((0, 0))
            offset_source_id = np.zeros(0, dtype=np.int64)
            offset_kind = np.zeros(0, dtype="<U4")
            offset_prior = np.nan
        # lock-state block (format v2, module docstring)
        lock_cluster = lock_p_flip = None
        lock_cols: list = []
        lock_prior = LOCK_PRIOR_MAS
        if h.get("HASLOCK", False):
            lock_cluster = np.asarray(ep["LOCK_CLU"], int)
            lock_p_flip = np.asarray(ep["LOCK_PFLIP"], float)
            if "LOCKSTATE" in hl:
                ls = hl["LOCKSTATE"].data
                lock_prior = float(hl["LOCKSTATE"].header["LOCKPRI"])
                lock_cols = [
                    dict(
                        cluster=int(ls["CLUSTER"][j]),
                        axis=str(ls["AXIS"][j]),
                        delta_mas=float(ls["DELTA_MAS"][j]),
                        sigma_mas=float(ls["SIGMA_MAS"][j]),
                    )
                    for j in range(len(ls))
                ]
        # drift block (format v3, module docstring)
        drift_cols: list = []
        drift_epoch = None
        drift_prior = DRIFT_PRIOR_MAS_YR
        if h.get("HASDRIFT", False) and "DRIFT" in hl:
            dd = hl["DRIFT"].data
            drift_epoch = float(hl["DRIFT"].header["DRFEPOCH"])
            drift_prior = float(hl["DRIFT"].header["DRFPRI"])
            drift_cols = [
                dict(
                    axis=str(dd["AXIS"][j]),
                    rate_mas_yr=float(dd["RATE_MASYR"][j]),
                    sigma_mas_yr=float(dd["SIGMA_MASYR"][j]),
                )
                for j in range(len(dd))
            ]
        # OFAD-era flag (format v3 addendum; optional)
        ofad_era = era_bounds = None
        if h.get("HASERA", False) and "OFAD_ERA" in ep.columns.names:
            ofad_era = np.asarray(ep["OFAD_ERA"], np.int32)
            if h.get("ERABNDS"):
                era_bounds = np.array([float(v) for v in str(h["ERABNDS"]).split(",")])
        wh = hl["WEDGE"].header
        n_coef_x = len(wh["TERMS_X"].split(","))
        n_coef_y = len(wh["TERMS_Y"].split(","))
        winfo = {
            "terms_x": wh["TERMS_X"].split(","),
            "terms_y": wh["TERMS_Y"].split(","),
            "coef_x": np.array([wh[f"COEF_X{j}"] for j in range(n_coef_x)]),
            "coef_y": np.array([wh[f"COEF_Y{j}"] for j in range(n_coef_y)]),
            "cov_x": np.array([wh[f"COV_X{j}"] for j in range(n_coef_x**2)]).reshape(
                n_coef_x, n_coef_x
            ),
            "cov_y": np.array([wh[f"COV_Y{j}"] for j in range(n_coef_y**2)]).reshape(
                n_coef_y, n_coef_y
            ),
            "scatter_x_mas": float(wh["SCAT_X"]),
            "scatter_y_mas": float(wh["SCAT_Y"]),
            "n_samples": int(wh["NSAMPLES"]),
            "provenance": {
                c.name.lower(): np.asarray(hl["WEDGE"].data[c.name])
                for c in (hl["WEDGE"].columns or [])
            }
            if hl["WEDGE"].data is not None
            else {},
        }
        rst = hl["REFSTARS"].data
        ref_stars = {c.name.lower(): np.asarray(rst[c.name]) for c in rst.columns}
        meta = dict(
            target=h["TARGET"],
            n_epochs=int(h["NEPOCH"]),
            plx_check_mas=h.get("PLXCHK"),
            plx_check_sigma=h.get("PLXCHKS"),
            plx_fit_epoch_mas=h.get("PLXFTPI"),
            plx_fit_epoch_jyear=h.get("PLXFTEP"),
            chi2red_5p=h.get("CHI2R5P"),
            chi2_ok=h.get("CHI2OK"),
            sigma_inflation=h.get("INFLCHI2"),
            rv_kms=h.get("RVKMS"),
            pipeline_sha=h.get("PIPESHA"),
            target_orbits_rejected=h.get("REJORBS"),
            dropped_refs=h.get("DROPREFS"),
            sse_mode=h.get("SSEMODE"),
            sse_propagate=h.get("SSEPROP"),
            sse_sigma_x_mas=h.get("SSESIGX"),
            sse_sigma_y_mas=h.get("SSESIGY"),
            model_file=h.get("MODELFIL"),
        )
        return EpochAstrometry(
            target=h["TARGET"],
            ref_solution=ref_solution,
            time_mjd_utc=np.asarray(ep["TIME_MJD_UTC"], float),
            jyear_tdb=np.asarray(ep["JYEAR_TDB"], float),
            dxy_mas=np.stack([ep["DX_MAS"], ep["DY_MAS"]], axis=1).astype(float),
            xi_ideal_arcsec=np.stack([ep["XI_ARCSEC"], ep["ETA_ARCSEC"]], axis=1).astype(float),
            ideal_to_sky=mi,
            plx_factor=np.stack([ep["PLXFAC_X"], ep["PLXFAC_Y"]], axis=1).astype(float),
            roll_v3=np.asarray(ep["ROLL_V3_DEG"], float),
            ra_v1=np.asarray(ep["RA_V1_DEG"], float),
            dec_v1=np.asarray(ep["DEC_V1_DEG"], float),
            fgs=np.asarray(ep["FGS"], int),
            is_f5nd=np.asarray(ep["IS_F5ND"], bool),
            orbit_id=np.asarray(ep["ORBIT_ID"], str),
            n_exp=np.asarray(ep["N_EXP"], int),
            det_xy_arcsec=np.stack([ep["DET_X_ARCSEC"], ep["DET_Y_ARCSEC"]], axis=1).astype(float),
            ref_track=(
                np.stack([ep["RA_REF_DEG"], ep["DEC_REF_DEG"], ep["PLX_REF_MAS"]], axis=1).astype(float)
                if "RA_REF_DEG" in ep.columns.names
                else None
            ),
            roemer_yr=(
                np.asarray(ep["ROEMER_YR"], float) if "ROEMER_YR" in ep.columns.names else None
            ),
            cov_marg=cov_marg,
            cov_cond=cov_cond,
            offset_design=offset_design,
            offset_mean=offset_mean,
            offset_cov=offset_cov,
            offset_source_id=offset_source_id,
            offset_prior_mas=offset_prior,
            wedge_prior_mean=np.array([wh["WPRI_X"], wh["WPRI_Y"]]),
            wedge_prior_sigma=np.array([wh["WSIG_X"], wh["WSIG_Y"]]),
            wedge_eval_xy=(wh["WEVAL_X"], wh["WEVAL_Y"]),
            wedge_model_info=winfo,
            ref_stars=ref_stars,
            meta=meta,
            lock_cluster=lock_cluster,
            lock_p_flip=lock_p_flip,
            lock_cols=lock_cols,
            lock_prior_mas=lock_prior,
            offset_kind=offset_kind,
            drift_cols=drift_cols,
            drift_epoch_jyear=drift_epoch,
            drift_prior_mas_yr=drift_prior,
            ofad_era=ofad_era,
            ofad_era_bounds_jyear=era_bounds,
        )


# --- reference re-fit (the Octofitter-side algebra, in Python) -------------------


def refit_from_product(prod: EpochAstrometry, marginalize: bool = True) -> dict:
    """Linear GLS astrometric fit from the product contents ONLY (spec/09 §3).

    This is the reference implementation of the consumer-side likelihood:
    columns [dalpha*0, ddelta0, dparallax, dpmra, dpmdec] (about the REFSOL
    solution, at its epoch) + the 2 wedge nuisances under their Gaussian
    prior + (format v2) one free crossing offset per LOCKSTATE row with the
    sky signature ``M_i[:, axis]`` on its member epochs, under the broad
    ``LOCKPRI`` conditioning prior + (format v3) one free ideal-frame drift
    rate per DRIFT row with the sky signature ``M_i[:, axis] * (jyear_tdb_i
    - DRFEPOCH)`` on every epoch, under the broad ``DRFPRI`` conditioning
    prior; ``marginalize=False`` additionally
    instantiates the k reference-frame offsets as parameters with prior
    N(offset_mean, offset_cov) on the *conditional* covariance -- both paths
    must return the identical science posterior (linear-Gaussian; locked by
    tests/test_export.py).  The parallax/PM columns are the exported
    linearization of the rigorous forward model; agreement with the in-repo
    Gauss-Newton fit is ~0.01 mas (validation tolerance 0.1).

    Returns absolute parallax/pm (REFSOL + fitted offset), sigmas, the
    (5+2)-parameter covariance [mas grid], chi2red, the wedge posterior,
    (v2) ``lock_mas``/``lock_sigma_mas`` aligned with ``prod.lock_cols``,
    and (v3) ``drift_mas_yr``/``drift_sigma_mas_yr`` aligned with
    ``prod.drift_cols``.
    """
    m = len(prod.time_mjd_utc)
    tau = prod.jyear_tdb - prod.ref_solution["epoch_jyear"]
    y = prod.dxy_mas.ravel()
    n_lock = len(prod.lock_cols)
    n_drift = len(prod.drift_cols)
    n_ast = 7 + n_lock + n_drift  # [5 astrometric | 2 wedge | locks | drift]
    A = np.zeros((2 * m, n_ast))
    for i in range(m):
        r = 2 * i
        A[r, 0] = 1.0
        A[r + 1, 1] = 1.0
        A[r, 2], A[r + 1, 2] = prod.plx_factor[i]
        A[r, 3] = tau[i]
        A[r + 1, 4] = tau[i]
        if prod.is_f5nd[i]:
            A[r, 5:7] = prod.ideal_to_sky[i, 0]
            A[r + 1, 5:7] = prod.ideal_to_sky[i, 1]
    for j, lc in enumerate(prod.lock_cols):
        a = "xy".index(lc["axis"])
        for i in np.flatnonzero(prod.lock_cluster == lc["cluster"]):
            A[2 * i, 7 + j] = prod.ideal_to_sky[i, 0, a]
            A[2 * i + 1, 7 + j] = prod.ideal_to_sky[i, 1, a]
    if n_drift:
        tdr = prod.jyear_tdb - prod.drift_epoch_jyear
        for j, dc in enumerate(prod.drift_cols):
            a = "xy".index(dc["axis"])
            for i in range(m):
                A[2 * i, 7 + n_lock + j] = prod.ideal_to_sky[i, 0, a] * tdr[i]
                A[2 * i + 1, 7 + n_lock + j] = prod.ideal_to_sky[i, 1, a] * tdr[i]

    wp_mu, wp_sig = prod.wedge_prior_mean, prod.wedge_prior_sigma

    def _base_priors(n_par):
        rows = np.zeros((2 + n_lock + n_drift, n_par))
        rows[0, 5], rows[1, 6] = 1.0 / wp_sig[0], 1.0 / wp_sig[1]
        for j in range(n_lock):
            rows[2 + j, 7 + j] = 1.0 / prod.lock_prior_mas
        for j in range(n_drift):
            rows[2 + n_lock + j, 7 + n_lock + j] = 1.0 / prod.drift_prior_mas_yr
        return rows, np.concatenate([wp_mu / wp_sig, np.zeros(n_lock + n_drift)])

    if marginalize or prod.cov_cond is None:
        C = prod.cov_marg
        cols = A
        y_eff = y
        n_par = n_ast
        prior_rows, prior_res = _base_priors(n_par)
    else:
        k = prod.offset_design.shape[1]
        n_par = n_ast + k
        cols = np.hstack([A, prod.offset_design])
        y_eff = y  # offsets parameterized as (Delta - mean); data already at mean
        C = prod.cov_cond
        Ld = np.linalg.cholesky(prod.offset_cov)
        base_rows, base_res = _base_priors(n_par)
        off_rows = np.zeros((k, n_par))
        off_rows[:, n_ast:] = np.linalg.inv(Ld)
        prior_rows = np.vstack([base_rows, off_rows])
        prior_res = np.concatenate([base_res, np.zeros(k)])

    L = np.linalg.cholesky(C)
    from scipy.linalg import solve_triangular

    Jw = solve_triangular(L, cols, lower=True)
    rw = solve_triangular(L, y_eff, lower=True)
    J = np.vstack([Jw, prior_rows])
    R = np.concatenate([rw, prior_res])
    p, *_ = np.linalg.lstsq(J, R, rcond=None)
    _, sv, vt = np.linalg.svd(J, full_matrices=False)
    cov = (vt.T / sv**2) @ vt
    resid = R - J @ p
    dof = len(R) - n_par
    chi2red = float(resid @ resid / dof) if dof > 0 else np.nan

    rs = prod.ref_solution
    cosd = np.cos(np.radians(rs["dec"]))
    return {
        "ra_deg": rs["ra"] + p[0] / 3.6e6 / cosd,
        "dec_deg": rs["dec"] + p[1] / 3.6e6,
        "parallax_mas": rs["parallax"] + p[2],
        "pmra_mas_yr": rs["pmra"] + p[3],
        "pmdec_mas_yr": rs["pmdec"] + p[4],
        "wedge_mas": p[5:7].copy(),
        "sigma": np.sqrt(np.diagonal(cov)[:7]),
        "cov": cov[:7, :7],
        "params_offset_grid": p[:7].copy(),
        "lock_mas": p[7 : 7 + n_lock].copy() if n_lock else None,
        "lock_sigma_mas": np.sqrt(np.diagonal(cov)[7 : 7 + n_lock]) if n_lock else None,
        "drift_mas_yr": p[7 + n_lock : n_ast].copy() if n_drift else None,
        "drift_sigma_mas_yr": (
            np.sqrt(np.diagonal(cov)[7 + n_lock : n_ast]) if n_drift else None
        ),
        "offsets_mas": prod.offset_mean + p[n_ast:] if n_par > n_ast else None,
        "chi2red": chi2red,
        "epoch_jyear": rs["epoch_jyear"],
    }
