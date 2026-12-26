"""Gaia DR4 <-> FGS cross-match for the M35 calibration field.

For each POS-mode exposure this module identifies the Gaia DR4 source the
astrometer observed and validates the identification with the measured
FineLock median position mapped to the sky (spec/04 §6 stages 1-3 + the
star-selector transform of spec/02).

Reference-frame convention (determined empirically on proposal 8469):
FineLock medians mapped through the header's
*commanded* attitude (PRAV1/PDECV1/PROLV3) land in the **natural
(aberration-free) J2000/ICRS** frame -- HST's ground system commands
mean-place attitudes and the PCS holds the velocity-aberrated guide stars at
aberration-compensated FGS positions, so full stellar aberration is removed by
the control loop up to the differential term (< ~0.1", spec/04 §1).  Gaia
predictions here are therefore epoch-propagated + parallax-displaced but *not*
aberrated (contrast :func:`picklefgs.refframe.apparent_place`).  What remains
is a stable FGS-frame offset + linear map (~12" offset, <~1% linear terms on
FGS1r): the true FGS-to-V1 alignment vs the ideal pickle quaternion plus
pre-OFAD distortion -- both absorbed by the instrument model and irrelevant
for source identification.

Two complementary identifications are recorded per exposure:

* ``matched_*``      -- nearest Gaia source to the commanded RA_TARG/DEC_TARG
                        (what the proposers pointed at: nearest-source
                        association against the commanded target position).
* ``nn_*``           -- nearest Gaia source to the *measured* median position
                        (works without RA_TARG, e.g. 1993-era headers).

Both agree on 100% of proposal 8469 (tests/test_crossmatch.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.spatial import cKDTree

from . import dva, geometry, io, refframe

# Gaia columns the cross-match consumes (astrometry + match diagnostics).
GAIA_CORE = ("source_id", "ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity")
#: ``astrometry_origin`` (which pipeline produced the gaia_source
#: astrometry: all_source_astrometry = plain single-star; nss_* / environment
#: solutions carry NaN RUWE) -- see science.reduce_field ``ruwe_max``.
GAIA_EXTRA = ("phot_g_mean_mag", "bp_rp", "ruwe", "ra_error", "dec_error", "parallax_error",
              "pmra_error", "pmdec_error", "ref_epoch", "astrometry_origin")


#: offset prior [mas] for references that DR4 solves as astrometric binaries.
#: Their catalogue motion is that of the system, which FGS finds within 1-8 mas
#: of the star (docs/calibration.md), so they get a wider prior than the 2 mas
#: of single stars.
ORBIT_PRIOR_MAS = 4.0


def wide_priors(gaia) -> np.ndarray:
    """Per-source offset prior [mas] of the non-single stars accepted as references.

    ``ORBIT_PRIOR_MAS`` for DR4 two-body orbit solutions that carry a parallax and
    proper motion; NaN for every other source.  Single stars are judged by RUWE
    instead.  Accelerating and environment solutions stay NaN with NaN RUWE, i.e.
    rejected (:func:`picklefgs.fitdata.reference_ok`).
    """
    n = len(gaia["source_id"])
    if "astrometry_origin" not in gaia:
        return np.full(n, np.nan)
    orbit = np.char.strip(np.asarray(gaia["astrometry_origin"]).astype(str)) == "nss_two_body_orbit"
    for k in ("parallax", "pmra", "pmdec"):
        orbit &= np.isfinite(np.asarray(gaia[k], float))
    return np.where(orbit, ORBIT_PRIOR_MAS, np.nan)


#: a reference with another catalogue source closer than this is not used
CLOSE_PAIR_ARCSEC = 1.0


def close_pairs(gaia, max_sep_arcsec: float = CLOSE_PAIR_ARCSEC) -> np.ndarray:
    """Mask of sources with another catalogue source within ``max_sep_arcsec``.

    Such a star cannot anchor a plate: FGS may lock on either component, and the
    exposure may be matched to the other one.  Measured on zeta Gem (a 0.35" pair):
    FGS sat (351, -92) mas from the matched star, whose neighbour is at (339, -87).
    RUWE does not catch these, because DR4 can fit both components well
    (docs/calibration.md)."""
    dec = np.radians(np.asarray(gaia["dec"], float))
    ra = np.radians(np.asarray(gaia["ra"], float))
    if ra.size < 2:
        return np.zeros(ra.size, bool)
    xyz = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    chord, _ = cKDTree(xyz).query(xyz, k=2)
    return np.degrees(2.0 * np.arcsin(chord[:, 1] / 2.0)) * 3600.0 < max_sep_arcsec


def admit_accelerating(gaia, table, source_ids, epoch_jyear: float) -> dict:
    """Copy of ``gaia`` with the listed accelerating stars accepted as references.

    For fields that would otherwise have too few.  Each star gets the position,
    parallax and proper motion of its DR4 acceleration solution (``table``, rows of
    products/gaia_dr4_acceleration.fits), i.e. the straight line tangent to its
    path at the catalogue epoch: extrapolating the curvature back to the FGS
    epochs does worse.  The prior widens with the neglected curvature,
    sqrt(2^2 + (0.5 * a dt^2 / 2)^2) mas.
    """
    out = {k: np.array(v) for k, v in gaia.items()}
    out["wide_prior_mas"] = np.array(gaia.get("wide_prior_mas", wide_priors(gaia)), float)
    dt = epoch_jyear - catalog_epoch(gaia)
    rows = {int(s): r for r, s in enumerate(table["source_id"])}
    for s in source_ids:
        i, r = int(np.flatnonzero(out["source_id"] == s)[0]), rows[int(s)]
        for k in ("ra", "dec", "parallax", "pmra", "pmdec"):
            out[k][i] = table[k][r]
        curve = 0.5 * dt**2 * np.hypot(table["acceleration_ra"][r], table["acceleration_dec"][r])
        out["wide_prior_mas"][i] = np.hypot(2.0, 0.5 * curve)
    return out


def catalog_epoch(gaia) -> float:
    """Reference epoch of a field catalog [Julian yr].

    Field catalogs carry a per-row ``ref_epoch`` column
    (picklefgs.gaia_release); the internal single-row dicts built by the
    target fit have none and are at the Gaia DR4 epoch (2017.5).  A mixed-epoch catalog is refused rather than guessed.
    """
    ep = gaia.get("ref_epoch") if hasattr(gaia, "get") else None
    if ep is None:
        return refframe.GAIA_EPOCH
    u = np.unique(np.asarray(ep, float))
    if u.size != 1:
        raise ValueError(f"catalog mixes reference epochs {u}")
    return float(u[0])

#: Minimum FineLock+DataValid samples for a usable exposure median.
MIN_FINELOCK = 50


def load_gaia_catalog(path: str | Path) -> dict[str, np.ndarray]:
    """Load a Gaia catalog (FITS table or .npz) into a dict of arrays.

    Requires the ``GAIA_CORE`` columns (2017.5 epoch astrometry); keeps any
    ``GAIA_EXTRA`` columns present.
    """
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as f:
            cols = {k: np.asarray(f[k]) for k in f.files}
    else:
        from astropy.io import fits

        with fits.open(path) as hdul:
            data = hdul[1].data
            cols = {c.name: np.asarray(data[c.name]) for c in hdul[1].columns}
    missing = set(GAIA_CORE) - set(cols)
    if missing:
        raise ValueError(f"{path}: Gaia catalog missing columns {sorted(missing)}")
    keep = [k for k in (*GAIA_CORE, *GAIA_EXTRA) if k in cols]
    out = {k: cols[k] for k in keep}
    out["wide_prior_mas"] = wide_priors(out)
    return out


@dataclass(frozen=True)
class ExposureMedian:
    """Whole-exposure FineLock median of one astrometer file (pre-OFAD)."""

    rootname: str
    target_id: str
    fgs: int  # FGS unit the (x, y) frame belongs to (= astrometer)
    x_arcsec: float  # median object-space x (spec/02, distorted)
    y_arcsec: float
    mad_x_arcsec: float  # raw median absolute deviation of the samples
    mad_y_arcsec: float
    n_finelock: int
    time: Time  # median FineLock sample time (UTC)
    ra_v1_deg: float  # commanded attitude (PRAV1/PDECV1/PROLV3, obset start)
    dec_v1_deg: float
    roll_v3_deg: float
    #: commanded target position [deg].  ``RA_TARG``/``DEC_TARG`` on 2000-era
    #: products; on the 1990s FGS3 schema those keywords do not exist and the
    #: equivalent ``PRATGT``/``PDECTGT`` ("PRED RA/DEC OF TARGET") are read
    #: instead (restoring the commanded-vs-Gaia identification check on
    #: the 1990s archive is worth 180+ mas of fit rms on a single proposal).
    #: None only if the header carries neither pair.
    ra_targ_deg: float | None
    dec_targ_deg: float | None
    hst_pos_km: np.ndarray  # at ``time`` (FGS3: at the start of the exposure)
    hst_vel_km_s: np.ndarray
    n_clipped: int = 0  # samples removed by the quality clip (0 = no clip)
    #: where the pointing system compensated aberration; None: the V1 axis (dva.pcs_alignment_point)
    align_xy: tuple[float, float] | None = None


#: MAD floor for the quality clip [arcsec]: one encoder LSB (~0.62 mas,
#: spec/02) -- quantized-position windows must not clip on a zero MAD.
_CLIP_MAD_FLOOR = 6.2e-4


def _mad_clip(x: np.ndarray, y: np.ndarray, nsigma: float, max_iter: int = 10):
    """Iterative per-axis MAD clip; True = keep.  A sample is dropped when
    either axis deviates from its median by > nsigma * 1.4826 * MAD."""
    keep = np.ones(x.size, dtype=bool)
    for _ in range(max_iter):
        changed = False
        for v in (x, y):
            med = np.median(v[keep])
            scale = max(1.4826 * float(np.median(np.abs(v[keep] - med))), _CLIP_MAD_FLOOR)
            bad = keep & (np.abs(v - med) > nsigma * scale)
            if bad.any():
                keep &= ~bad
                changed = True
        if not changed:
            break
    return keep


#: a stretch of an exposure whose median is further than this from the settled level
#: is not on the star yet (or no longer) [arcsec]
SETTLED_ARCSEC = 0.015
SETTLE_BLOCKS = 12
#: raise when :func:`finelock_median` changes, so that no script reuses an older cache
MEDIAN_VERSION = 5


def settled(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Samples taken while the sensor sat on the star, or None if it never settled.

    The fine-lock flag can be set while the interferometer still slides onto the fringe, by up to an
    arcsecond; if that takes nearly half of the exposure, its median is off by 3-15 mas
    although its scatter looks harmless.  The level is the median of the last third;
    stretches whose own median is within :data:`SETTLED_ARCSEC` of it are kept, so a brief
    excursion costs only itself.  All samples of an ordinary exposure pass."""
    n = x.size
    size = max(20, int(np.ceil(n / SETTLE_BLOCKS)))
    block = np.arange(n) // size
    level = np.median(x[-(n // 3):]), np.median(y[-(n // 3):])
    good = np.array([max(abs(np.median(v[block == k]) - c) for v, c in zip((x, y), level)) < SETTLED_ARCSEC
                     for k in range(block[-1] + 1)])
    if good.all():
        return np.ones(n, bool)
    # the level is that of the last third: less than that, and the sensor was still creeping
    return good[block] if good.mean() >= 1 / 3 else None


def finelock_median(
    f: io.FgsFile,
    min_samples: int = MIN_FINELOCK,
    clip_sigma: float | None = None,
    epoch_params: bool = True,
    settle: bool = True,
) -> ExposureMedian | None:
    """Median FineLock position of one astrometer file, or None if too few samples.

    ``clip_sigma`` enables an iterative per-axis MAD-based sample clip inside
    the FineLock window (spec/05 (a): brief loss-of-lock excursions survive
    the FL+DV flags in a wild tail of exposures) before the median is taken;
    if the clip would leave fewer than ``min_samples`` samples it is skipped
    for that exposure.  Default off -- the no-clip path is bit-identical to
    the oracle-validated behavior.

    ``epoch_params`` (default on) reduces the encoder counts with the
    star-selector parameter set of the exposure's own era
    (:func:`picklefgs.geometry.param_set_for_epoch`).  For >= 1997 data that
    *is* the March-2000 PMDB set, so FGS1r behavior is unchanged bit for bit;
    it matters for the 1990s FGS3 archive.  Set False to force the
    PMDB set on all epochs (calfgsA-as-shipped emulation).

    ``settle`` (default on, FGS1r only: the FGS3 model was built without it): use only the
    samples taken after the sensor settled (:func:`settled`); an exposure that never does
    counts as not locked.
    """
    mask = f.finelock_dv_mask()
    if int(mask.sum()) < min_samples:
        return None
    epoch = f.epoch_jyear if epoch_params else None
    x, y = geometry.ss_to_xy(f.ssenca[mask], f.ssencb[mask], f.fgs_no, epoch_jyear=epoch)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < min_samples:
        return None
    t_all = f.time_mjd_utc()[mask][ok]
    x, y = x[ok], y[ok]
    n_clipped = 0
    if settle and f.fgs_no == 1:
        on = settled(x, y)
        if on is None or int(on.sum()) < min_samples:
            return None
        n_clipped = int((~on).sum())
        x, y, t_all = x[on], y[on], t_all[on]
    if clip_sigma is not None:
        keep = _mad_clip(x, y, clip_sigma)
        if int(keep.sum()) >= min_samples:
            n_clipped += int((~keep).sum())
            x, y, t_all = x[keep], y[keep], t_all[keep]
    xm, ym = float(np.median(x)), float(np.median(y))
    h, time = f.header, Time(float(np.median(t_all)), format="mjd", scale="utc")
    pos, vel = f.state_vector()  # at the start of the exposure
    if f.fgs_no == 1:  # like ``settle``: the FGS3 model was built without
        pos, vel = refframe.move_state_vector(pos, vel, (time - f.obs_start_time()).to_value("s"))
    # 1990s FGS3 products carry PRATGT/PDECTGT instead of RA_TARG/DEC_TARG
    # (ExposureMedian.ra_targ_deg); both name the *commanded* target place.
    ra_targ = h.get("RA_TARG", h.get("PRATGT"))
    dec_targ = h.get("DEC_TARG", h.get("PDECTGT"))
    return ExposureMedian(
        rootname=f.rootname,
        target_id=f.target_id,
        fgs=f.fgs_no,
        x_arcsec=xm,
        y_arcsec=ym,
        mad_x_arcsec=float(np.median(np.abs(x - xm))),
        mad_y_arcsec=float(np.median(np.abs(y - ym))),
        n_finelock=int(x.size),
        time=time,
        ra_v1_deg=float(h["PRAV1"]),
        dec_v1_deg=float(h["PDECV1"]),
        roll_v3_deg=float(h["PROLV3"]),
        ra_targ_deg=None if ra_targ is None else float(ra_targ),
        dec_targ_deg=None if dec_targ is None else float(dec_targ),
        hst_pos_km=pos,
        hst_vel_km_s=vel,
        n_clipped=n_clipped,
        align_xy=dva.pcs_alignment_point(h, f.astrometer_fgs, f.rootname),
    )


def deaberrated_xy(m: ExposureMedian) -> tuple[float, float]:
    """The measured position without differential aberration [arcsec] (spec/04 §2.2)."""
    obs = refframe.observer_state(m.time, m.hst_pos_km, m.hst_vel_km_s)
    q = dva.attitude_quaternion(m.ra_v1_deg, m.dec_v1_deg, m.roll_v3_deg, m.fgs)
    return dva.deaberrate_xy(m.x_arcsec, m.y_arcsec, obs.vel_km_s, q, m.align_xy,
                             fgs=m.fgs, astfgs=m.fgs, v1_mode=m.align_xy is None)


def natural_place_parts(
    gaia: dict[str, np.ndarray], time: Time, hst_pos_km=None, hst_vel_km_s=None
):
    """:func:`natural_place`, with its two halves kept separate.

    Returns ``(ra_deg, dec_deg, prop, roemer_yr)`` where ``prop`` is the
    :func:`refframe.propagate_astrometry` result -- the **barycentric**
    direction at the Roemer-retarded epoch, *before* the parallactic
    displacement -- and ``roemer_yr`` is the observer-to-SSB light-time offset
    [Julian yr] the propagation epoch was shifted by.

    The split exists because a consumer that models the parallax itself needs
    the barycentric half alone: adding ``prop`` to its own parallax term and
    to the full natural place would double-count the parallax ellipse.  See
    ``export._ref_track`` and spec/09 section 2.
    """
    obs = refframe.observer_state(time, hst_pos_km, hst_vel_km_s)
    u0 = refframe.unit_vectors(gaia["ra"], gaia["dec"])
    roemer_yr = np.sum(u0 * obs.pos_au, axis=-1) * refframe.AU_LIGHT_YR
    prop = refframe.propagate_astrometry(
        gaia["ra"], gaia["dec"], gaia["parallax"], gaia["pmra"], gaia["pmdec"],
        gaia.get("radial_velocity"), catalog_epoch(gaia),
        refframe.jyear_tdb(time) + roemer_yr,
    )
    u = refframe.topocentric_direction(
        refframe.unit_vectors(prop["ra_deg"], prop["dec_deg"]),
        prop["parallax_mas"], obs.pos_au,
    )
    ra = np.degrees(np.arctan2(u[..., 1], u[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(u[..., 2], -1.0, 1.0)))
    return ra, dec, prop, roemer_yr


def natural_place(gaia: dict[str, np.ndarray], time: Time, hst_pos_km=None, hst_vel_km_s=None):
    """Natural (aberration-free) ICRS place of the catalog at ``time``.

    Epoch propagation + per-star parallactic displacement for an observer at
    Earth center (+ optional HST offset), i.e. :func:`refframe.apparent_place`
    minus light deflection and aberration -- the frame in which commanded
    pointing keywords live (module docstring).  Returns (ra_deg, dec_deg).

    See :func:`natural_place_parts` for the same chain with the barycentric
    direction and the Roemer shift exposed.
    """
    ra, dec, _, _ = natural_place_parts(gaia, time, hst_pos_km, hst_vel_km_s)
    return ra, dec


def nearest_source(ra_deg, dec_deg, cat_ra_deg, cat_dec_deg):
    """Nearest catalog source to one position: (index, sep_arcsec, sep2_arcsec).

    Exact angular separations via unit-vector dot products; ``sep2`` is the
    second-nearest separation (match-ambiguity diagnostic).
    """
    u = refframe.unit_vectors(ra_deg, dec_deg)
    uc = refframe.unit_vectors(np.asarray(cat_ra_deg), np.asarray(cat_dec_deg))
    sep = 2.0 * np.arcsin(np.clip(np.linalg.norm(uc - u, axis=-1) / 2.0, 0.0, 1.0))
    sep_asec = np.degrees(sep) * 3600.0
    order = np.argsort(sep_asec)
    i = int(order[0])
    sep2 = float(sep_asec[order[1]]) if sep_asec.size > 1 else np.inf
    return i, float(sep_asec[i]), sep2


@dataclass(frozen=True)
class MatchRecord:
    """One exposure's cross-match result (all separations in arcsec)."""

    median: ExposureMedian
    # commanded-target identification (None fields if header lacks RA_TARG)
    matched_index: int | None  # row in the Gaia catalog
    matched_source_id: int | None
    matched_sep: float | None  # commanded coords vs Gaia natural place
    # measured-position identification (always available)
    nn_index: int  # nearest predicted position to the measured median
    nn_source_id: int
    nn_sep: float  # in the FGS plane, includes the alignment offset
    nn_sep2: float  # second-nearest (ambiguity margin)
    # measured - predicted FGS position of the identified star (arcsec);
    # dominated by the FGS-to-V1 alignment offset + pre-OFAD distortion
    dx_arcsec: float
    dy_arcsec: float


#: a star identified beforehand is accepted this far from its predicted place; the
#: prediction ignores the instrument's scale and rotation, worth a few arcsec
KNOWN_STAR_ARCSEC = 5.0


def crossmatch_exposure(
    med: ExposureMedian,
    gaia: dict[str, np.ndarray],
    offset_xy: tuple[float, float] = (0.0, 0.0),
    source_id: int | None = None,
) -> MatchRecord:
    """Identify the Gaia source observed in one exposure (module docstring).

    ``offset_xy`` (arcsec) is subtracted from the measured position before the
    nearest-neighbor search: the FGS-to-V1 alignment offset (~12" on FGS1r) is
    comparable to close-pair separations in the M35 field, so run a first pass
    with the default, estimate :func:`alignment_offset`, and re-match with it
    (two-pass; see tests/test_crossmatch.py for measured agreement rates).
    ``dx/dy_arcsec`` in the result never include ``offset_xy``.

    ``source_id``: the star is already known (fields/registry.json, from where FGS measured
    it).  The commanded coordinates are then ignored: some are several arcsec wrong, and
    some are nearer to another star.
    """
    ra_nat, dec_nat = natural_place(gaia, med.time, med.hst_pos_km, med.hst_vel_km_s)

    # predicted FGS-frame positions of the whole catalog under the commanded attitude
    xp, yp = dva.sky_to_xy(
        ra_nat, dec_nat, med.ra_v1_deg, med.dec_v1_deg, med.roll_v3_deg, med.fgs
    )
    d = np.hypot(xp - (med.x_arcsec - offset_xy[0]), yp - (med.y_arcsec - offset_xy[1]))
    d = np.where(np.isfinite(d), d, np.inf)
    order = np.argsort(d)
    nn = int(order[0])
    nn_sep2 = float(d[order[1]]) if d.size > 1 else np.inf

    known = np.flatnonzero(gaia["source_id"] == source_id) if source_id is not None else ()
    if len(known):
        ref = matched_index = int(known[0])
        matched_source_id, matched_sep = int(source_id), 0.0
        if d[ref] < KNOWN_STAR_ARCSEC:
            nn = ref
    elif med.ra_targ_deg is not None:
        mi, msep, _ = nearest_source(med.ra_targ_deg, med.dec_targ_deg, ra_nat, dec_nat)
        matched_index, matched_source_id, matched_sep = mi, int(gaia["source_id"][mi]), msep
        ref = mi
    else:
        matched_index = matched_source_id = matched_sep = None
        ref = nn

    return MatchRecord(
        median=med,
        matched_index=matched_index,
        matched_source_id=matched_source_id,
        matched_sep=matched_sep,
        nn_index=nn,
        nn_source_id=int(gaia["source_id"][nn]),
        nn_sep=float(d[nn]),
        nn_sep2=nn_sep2,
        dx_arcsec=med.x_arcsec - float(xp[ref]),
        dy_arcsec=med.y_arcsec - float(yp[ref]),
    )


def crossmatch_directory(
    raw_dir: str | Path,
    gaia: dict[str, np.ndarray],
    min_samples: int = MIN_FINELOCK,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    accept=None,
) -> list[MatchRecord]:
    """Cross-match every observation under a MAST download tree.

    ``raw_dir`` holds one folder per rootname (MAST layout); the astrometer
    file of each observation is used.  Observations with fewer than
    ``min_samples`` usable FineLock samples are skipped.  For ``offset_xy``
    see :func:`crossmatch_exposure` (two-pass matching).  ``accept``: optional test of
    the astrometer file (an :class:`picklefgs.io.FgsFile`); others are skipped.
    """
    raw_dir = Path(raw_dir)
    records = []
    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        obs = io.read_observation(sub)
        if accept is not None and not accept(obs.astrometer):
            continue
        med = finelock_median(obs.astrometer, min_samples)
        if med is not None:
            records.append(crossmatch_exposure(med, gaia, offset_xy))
    return records


def alignment_offset(records: list[MatchRecord]) -> tuple[float, float]:
    """Median measured-minus-predicted FGS-frame offset (arcsec) over records.

    A first-cut estimate of the true-FGS-to-ideal-pickle-frame alignment
    offset (module docstring); the instrument solve refits this rigorously.
    """
    dx = float(np.median([r.dx_arcsec for r in records]))
    dy = float(np.median([r.dy_arcsec for r in records]))
    return dx, dy
