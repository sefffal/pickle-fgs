"""One target, from classified exposures to an epoch-astrometry product.

This is the recipe every shipped FGS1r file is made with: plates without wrong-lock
gates, then :func:`picklefgs.jointplates.solve_standard`, then the export
(:mod:`picklefgs.export`).  The drivers in ``scripts/`` only decide which exposures and
which catalogue row belong to the target.
"""

from __future__ import annotations

import collections
import dataclasses
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import export, fgs1r_select, jointplates, science
from .crossfilter import F5ND_MAG, LATE_WEDGE_SD_MAS, WedgeModel
from .crossmatch import admit_accelerating, catalog_epoch, crossmatch_exposure
from .latcol import StarTerms

PRODUCTS = Path(__file__).resolve().parents[2] / "products"
WEDGE = PRODUCTS / "fgs1r_crossfilter_wedge.npz"
ACCELERATION = PRODUCTS / "gaia_dr4_acceleration.fits"
RUWE_MAX = 2.5
OFFSET_PRIOR_MAS = 2.0  #: in the plates that prepare the data; the joint solve has its own (NoiseWidths.catalogue_mas)
SIGMA_GATE_ARCSEC = 1e-3  #: largest standard error of an exposure's median position
MIN_REF_STARS = 3  #: reference stars that fix a linear plate


@dataclass
class Reduction:
    product: export.EpochAstrometry
    field: science.ScienceField  #: after the joint solve
    joint: jointplates.JointPlates
    info: dict  #: provenance and warnings, as written to the product header


def admit_needed_references(exposures, gaia: dict, identities: dict | None = None) -> tuple[dict, list[int]]:
    """Accept accelerating reference stars where most visits would otherwise have fewer
    than :data:`MIN_REF_STARS` (docs/calibration.md).  Returns (catalogue, their ids)."""
    seen, visits = set(), collections.defaultdict(set)
    for e in exposures:
        visit = visits[e.median.rootname[:6].lower()]
        if e.role != "ref":
            continue
        r = crossmatch_exposure(e.median, gaia, source_id=science.identity_of(identities, e))
        if r.matched_sep is not None and r.matched_sep > 5.0:
            continue  # not in the catalogue; the reduction drops it too
        i = r.matched_index if r.matched_index is not None else r.nn_index
        seen.add(i)
        if gaia["ruwe"][i] <= RUWE_MAX or np.isfinite(gaia["wide_prior_mas"][i]):
            visit.add(i)
    if np.median([len(v) for v in visits.values()]) >= MIN_REF_STARS or not ACCELERATION.is_file():
        return gaia, []
    from astropy.io import fits

    with fits.open(ACCELERATION) as h:
        table = {c: np.array(h[1].data[c]) for c in h[1].columns.names}
    have = set(map(int, table["source_id"]))
    add = [int(gaia["source_id"][i]) for i in sorted(seen) if int(gaia["source_id"][i]) in have]
    if not add:
        return gaia, []
    epoch = float(np.mean([e.median.time.utc.jyear for e in exposures]))
    return admit_accelerating(gaia, table, add, epoch), add


def one_target_filter_per_orbit(exposures) -> tuple[list, int]:
    """Drop target exposures in an orbit's rarer filter: F5ND and F583W see different
    offsets, so they cannot share a normal point.  Returns (exposures, number dropped)."""
    count = collections.defaultdict(collections.Counter)
    for e in exposures:
        if e.role == "target":
            count[e.median.rootname[:6].lower()][e.filter] += 1
    main = {o: c.most_common(1)[0][0] for o, c in count.items()}
    keep = [e for e in exposures if e.role != "target" or e.filter == main[e.median.rootname[:6].lower()]]
    return keep, len(exposures) - len(keep)


def reduce_target(exposures, gaia: dict, truth: dict, *, rv_kms: float = 0.0, bp_rp: float = np.nan, g_mag: float = np.nan,
                  identities: dict | None = None, max_bad: int = 3, drop_refs=(), star_priors: dict | None = None,
                  admit_refs: dict | None = None, target_jitter_mas: float | None = None, config: dict | None = None, model=None,
                  vetting=None) -> Reduction:
    """Reduce the exposures whose role is ``target`` against those with role ``ref``.

    ``truth``: the astrometric solution the offsets are written against (source_id, ra,
    dec, parallax, pmra, pmdec, epoch_jyear).  It is a numerical origin, not a prior.
    ``identities``: {TARGNAME: Gaia source_id} of the reference stars.
    ``bp_rp``, ``g_mag``: the target's Gaia photometry, for the colour and brightness terms.
    ``max_bad``: most single exposures the mis-lock search may remove from one orbit;
    its cost grows steeply with the number of exposures per orbit.
    ``admit_refs``: {source_id: width_mas} of stars that fail the reference rule (RUWE,
    solution type) but are used all the same, their position known only to that width.
    ``drop_refs``, ``star_priors``, ``target_jitter_mas``: decisions about one field,
    taken after looking at it (:func:`picklefgs.jointplates.solve_standard`)."""
    model = model or fgs1r_select.load()
    exposures, n_mixed = one_target_filter_per_orbit(exposures)
    if admit_refs:
        gaia = dict(gaia, wide_prior_mas=np.array(gaia["wide_prior_mas"], float))
        for s, width in admit_refs.items():
            i = np.flatnonzero(gaia["source_id"] == int(s))
            if not i.size or not np.isfinite(gaia["pmra"][i[0]]):
                raise ValueError(f"admit_refs: {s} is not in the catalogue, or without a proper motion")
            gaia["wide_prior_mas"][i[0]] = float(width)
    gaia, accelerating = admit_needed_references(exposures, gaia, identities)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(ruwe_max=RUWE_MAX, clip_nsigma=None, star_offset_prior_mas=OFFSET_PRIOR_MAS, keep_pairs=True,
                  sigma_gate_arcsec=SIGMA_GATE_ARCSEC, drop_thin_orbits=True, identities=identities)
        # these plates only prepare the data for the joint solve, in which the target's exposures
        # measure the drift too: it can use orbits with one reference exposure less, and a series
        # that would otherwise keep a single epoch needs them
        field = None
        try:
            field = science.reduce_field(exposures, gaia, model, drift=1, **kw)
        except ValueError as err:
            if "rank-deficient" not in str(err) and "enough reference" not in str(err):
                raise
        if field is None or np.unique(field.ds.orbit[field.role == "target"]).size < 2:
            field = science.reduce_field(exposures, gaia, model, drift=0, **kw)
    if len(drop_refs):
        gone = np.isin(field.ds.source_id, [int(s) for s in drop_refs]) & (field.role == "ref")
        if not gone.any():
            raise ValueError(f"drop_refs: none of {list(drop_refs)} is a reference of this field")
        field = dataclasses.replace(field, ds=dataclasses.replace(field.ds, use=field.ds.use & ~gone))
    # guiding was lost: the target drifts during the exposure.  Healthy exposures scatter
    # by 0.05-0.6 mas from G 3 to 16.  References pass the same gate in reduce_field.
    ds = field.ds
    lost = (field.role == "target") & (np.maximum(ds.sigma_x, ds.sigma_y) > SIGMA_GATE_ARCSEC)
    if lost.any():
        field = dataclasses.replace(field, role=np.where(lost, "target_rej", field.role.astype("<U16")))
    target = field.role == "target"
    if not target.any():
        raise ValueError("no target exposure survived the reduction")
    f5nd = bool((field.filter[target] == science.ATTENUATOR_FILTER).any())
    wedge = WedgeModel.load(WEDGE) if f5nd else None
    # the target's brightness as the detectors see it: through F5ND if it was used
    mine = np.isin(field.role, ("target", "target_rej"))[:, None]
    seen = g_mag + F5ND_MAG * (field.filter == science.ATTENUATOR_FILTER)
    field = dataclasses.replace(field, photometry=np.where(
        mine, np.stack([np.full(seen.size, bp_rp), seen], 1), field.photometry))
    terms = StarTerms.load(fgs1r_select.STAR_TERMS)
    color_excess = float(terms.values(bp_rp, g_mag)[0, 0])
    field, joint, info = jointplates.solve_standard(
        field, wedge="model" if f5nd else "none", wedge_model=wedge, rv_kms=rv_kms, max_bad=max_bad, vetting=vetting,
        star_priors={int(s): v for s, v in (star_priors or {}).items()}, target_jitter_mas=target_jitter_mas,
        f5nd_sd_mas=np.full(2, terms.sd_f5nd * abs(color_excess)), late_f5nd_sd_mas=LATE_WEDGE_SD_MAS)
    if len(drop_refs):
        info["excluded_refs"] = ",".join(map(str, drop_refs))
    if lost.any():
        info["lost_lock"] = ",".join(str(r) for r in ds.rootname[lost])
    if field.thin_orbits:
        info["thin_orbits"] = ",".join(field.thin_orbits)
    if n_mixed:
        info["mixed_filter_dropped"] = n_mixed
    if accelerating:
        info["accelerating_refs"] = ",".join(map(str, accelerating))
    path = fgs1r_select.path()
    cfg = dict(ruwe_max=RUWE_MAX, star_offset_prior_mas=OFFSET_PRIOR_MAS, drift=1, model_file=path.name,
               model_sha256=fgs1r_select.sha256(path), sse_mode=model.sse_mode)
    if wedge is None:
        cfg["wedge_file"] = "none (no F5ND epochs in this series)"
    else:
        cfg.update(wedge_file=WEDGE.name, wedge_sha256=fgs1r_select.sha256(WEDGE))
    truth = {"epoch_jyear": catalog_epoch(gaia), **truth, "rv_kms": rv_kms}
    product = export.build_epoch_astrometry(
        field, wedge, truth, rv_kms=rv_kms, gaia=gaia, config={**cfg, **info, **(config or {})})
    return Reduction(product, field, joint, info)
