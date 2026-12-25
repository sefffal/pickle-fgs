"""Parallax validation harness: one published FGS1r parallax field, end-to-end.

For any field in validation/fields.json:

1. **Census + coordinate target ID.**  All POS-mode exposures under the raw
   tree; the science target's TARGNAME(s) are resolved by matching the
   commanded target coordinates (RA_TARG/DEC_TARG) to the entry's catalog
   position within 15 arcsec (references sit arcminutes away).  Exposures
   outside the frozen-model calibration span (config tmin/tmax_jyear) are
   dropped.

2. **Wrong-lock gate 1 (references).**  The discrete-FineLock defect
   generalized: iterate per-visit plate fits, flag reference rows
   > 8 mas (either axis) from their (roll family, star, sequence-slot)
   group median, drop visits below plate support, refit.  On fields with
   few same-key repeats the group median degenerates to the row itself and
   the gate passes everything through — the generic 5-sigma robust clip in
   reduce_field stays on.

3. **Production reduction** (spec/06 §4): frozen M35 model + per-orbit
   plates with linear drift + constant per-star sky offsets (prior 2 mas,
   RUWE <= 2.5).  The lateral-color term is applied TARGET-SIDE ONLY
   (step 5); both reference-side variants were measured and rejected --
   see the LATCOL constant note.

4. **Wrong-lock gate 2 (target)** : iterative GLS whole-orbit rejection of
   target normal points at |z| > 5 under the astrometric fit.

5. **Astrometric fit**: wedge="model" (frozen cross-filter calibration)
   when the target has F5ND normal points, else wedge="none"; RV from the
   field's Gaia catalog when present (perspective term, spec/04 §4).

Writes validation/results/<slug>.json with the recovered parallax/PM,
gate bookkeeping, and the external comparisons (Gaia DR4 + published).

Usage:
    python scripts/validate_field.py <entry ...>   (slugs, e.g. wz_sge)
    python scripts/validate_field.py --all [--refresh]
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from picklefgs import fgs1r_select as fs  # noqa: E402
from picklefgs import fitdata as fd  # noqa: E402
from picklefgs import lockstate as lk  # noqa: E402
from picklefgs import refframe  # noqa: E402
from picklefgs import science as sc  # noqa: E402
from picklefgs.crossfilter import WedgeModel  # noqa: E402
from picklefgs.crossmatch import (  # noqa: E402
    admit_accelerating,
    alignment_offset,
    close_pairs,
    crossmatch_exposure,
    load_gaia_catalog,
)
from picklefgs.latcol import LatColModel  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "validation/fields.json"
CACHE = REPO / "products/cache"
RESULTS = REPO / "validation/results"
ACCELERATION = REPO / "products/gaia_dr4_acceleration.fits"
MIN_REF_STARS = 3  #: reference stars needed to fix a linear plate
WEDGE = REPO / "products/fgs1r_crossfilter_wedge_v1.npz"
LATCOL = REPO / "products/fgs1r_latcol.npz"
#: Lateral-color adoption is TARGET-SIDE ONLY.  Both reference-side
#: application variants were measured survey-wide and REJECTED: (a) the
#: calibration posterior as a per-field Bayesian prior -- sparse reference
#: sets cannot identify a color slope against per-star structure, coefficient
#: posteriors dragged to 0.02..4.10 mas/mag, V1223 Sgr's rule-(i) family
#: displacement laundered into a 3.1 mas/mag pseudo-slope, T Vul / FF Aql
#: covariances degenerate; (b) the frozen mean pinned -- clean-sample z
#: degrades (+0.10 -> -0.59 mean, 2.44 -> 2.78 std): the detector-frame color
#: pattern of a sparse frame projects into pi through the two-phase-group
#: family mode, and the +1.02 mas/mag slope (honest p ~ 0.065, M35 null)
#: is not supported as global truth.  Reference chromatic displacements,
#: if real, stay priced inside the per-star sky-offset nuisances; the
#: target-side F5ND wedge-prior shift (<= 0.36 mas, full calibration sigma
#: riding) is where the term is identified and applied.

#: commanded-coordinate match radius for the target.  Tight enough to
#: exclude real neighboring references (RU Peg's REF-2 sits 12.2" away),
#: loose enough for commanded-position offsets (EX Hya 2.4", high-PM
#: targets a few arcsec from their epoch-2000 catalog position).
TARGET_ID_ARCSEC = 6.0
WRONGLOCK_TOL = 8e-3  #: gate-1 deviation from group median [arcsec]
MIN_PLATE_ROWS = 4  #: minimum clean rows for a drift=1 plate
TARGET_ZMAX = 5.0  #: gate-2 whitened-|z| threshold on target normal points
ROLL_FAMILY_DEG = 8.0  #: gate-1 roll-family bin width


def load_config() -> dict:
    """Field list with each target's Gaia DR4 values read from its field catalog
    (NaN parallax/RUWE = DR4 publishes no single-star solution for it)."""
    cfg = json.loads(CONFIG.read_text())
    for e in cfg["entries"]:
        g = load_gaia_catalog(gaia_path(e))
        i = np.flatnonzero(g["source_id"] == e["gaia_source_id"])
        if not i.size:
            raise ValueError(f"{e['name']}: target absent from its Gaia catalog")
        i = int(i[0])
        e.update(gaia_plx_mas=float(g["parallax"][i]),
                 gaia_plx_err_mas=float(g["parallax_error"][i]),
                 gaia_ruwe=float(g["ruwe"][i]), gaia_g=float(g["phot_g_mean_mag"][i]))
    return cfg


def gaia_path(entry: dict) -> Path:
    return REPO / f"products/gaia_dr4_{entry['field']}.fits"


def result_slug(entry: dict) -> str:
    return entry["field"] if entry["field"] != "pleiades" else entry["name"].lower()


def raw_dir(entry: dict) -> Path:
    return REPO / "data/raw" / entry["field"] / "mastDownload/HST"


def census(field_slug: str, raw: Path, refresh: bool = False) -> list:
    """All POS exposures of the raw field tree (roles assigned later)."""
    f = CACHE / f"census_{field_slug}.pkl"
    if f.is_file() and not refresh:
        with open(f, "rb") as fh:
            return pickle.load(fh)
    exps = sc.census_field(raw, set())
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(f, "wb") as fh:
        pickle.dump(exps, fh)
    return exps


def _match_targnames(exps: list, ra_deg: float, dec_deg: float) -> list[str]:
    """TARGNAMEs whose commanded coordinates match a catalog position."""
    sep_of = collections.defaultdict(list)
    for e in exps:
        m = e.median
        if m.ra_targ_deg is None:
            continue
        d = np.hypot((m.ra_targ_deg - ra_deg) * np.cos(np.radians(dec_deg)),
                     m.dec_targ_deg - dec_deg) * 3600.0
        sep_of[e.targname].append(d)
    return sorted(n for n, d in sep_of.items()
                  if np.median(d) < TARGET_ID_ARCSEC)


def assign_roles(exps: list, entry: dict, cfg: dict,
                 peers: list[dict] = ()) -> tuple[list, list[str]]:
    """Time-span filter + coordinate-based target ID (module docstring, step 1).

    Two exclusion rules, both z-blind data-quality rules:

    * exposures through a filter with no calibration (anything other than
      F583W / the calibrated F5ND) are dropped entirely -- measured
      defect: proposal 10012 visit 01's F550W cross-filter exposures of
      H3179 silently entered the P3179 target normal points AND the
      P3030/P3063 plates as references;
    * ``peers`` -- the other survey entries sharing this field -- are
      excluded from the frame entirely (never references).  Measured defect
      (the Pleiades shared-plate split): members-as-references carry their
      own photocentre/PM errors into the plates and redistribute them into
      the other targets with opposite sign (P3179 as ref pulled
      +8.8/+16.8 mas; the split moved half-way to Gaia when removed).
    """
    targets = _match_targnames(exps, entry["ra_deg"], entry["dec_deg"])
    if not targets:
        raise ValueError(f"{entry['name']}: no TARGNAME within "
                         f"{TARGET_ID_ARCSEC}\" of catalog position")
    peer_names = set()
    for p in peers:
        peer_names |= set(_match_targnames(exps, p["ra_deg"], p["dec_deg"]))
    peer_names -= set(targets)
    # TARGNAME variants of the same star (e.g. H3030 / H3030-A) collapse to
    # one canonical name so the astrometric fit sees a single target
    canon = targets[0]
    out = []
    for e in exps:
        jy = e.median.time.utc.jyear
        if not (cfg["tmin_jyear"] <= jy <= cfg["tmax_jyear"]):
            continue
        if e.filter not in ("F583W", "F5ND"):
            continue  # uncalibrated cross-filter exposure (e.g. F550W)
        if e.targname in peer_names:
            continue  # co-target of a shared field: never a reference
        if e.targname in targets:
            out.append(dataclasses.replace(e, role="target", targname=canon))
        else:
            role = "wedge" if e.filter == "F5ND" else "ref"
            out.append(dataclasses.replace(e, role=role))
    return out, targets


def wronglock_gate(exps: list, gaia: dict, model, entry: dict,
                   refresh: bool = False) -> dict:
    """Gate 1: discrete wrong-lock reference exposures (module docstring)."""
    f = CACHE / f"wronglock_{entry['field']}_{entry['name'].replace(' ', '')}{fs.tag()}.pkl"
    if f.is_file() and not refresh:
        with open(f, "rb") as fh:
            return pickle.load(fh)
    refs = [e for e in exps if e.role == "ref"]
    if len(refs) < MIN_PLATE_ROWS:
        return dict(bad_rootnames=[], weak_visits=[], gate_fit_rms_mas=None)
    pass1 = [crossmatch_exposure(e.median, gaia) for e in refs]
    off = alignment_offset([r for r in pass1
                            if r.matched_sep is None or r.matched_sep <= 5.0])
    recs = [crossmatch_exposure(e.median, gaia, off) for e in refs]
    ds = fd.build_fit_dataset(recs, gaia, apply_dva=True)
    terms = sc.frozen_field_terms(ds, model, np.ones(len(ds), bool))
    ds.xi -= terms[:, 0]
    ds.eta -= terms[:, 1]
    # match the production gates (reduce_field ruwe_max=2.5 and the
    # max_match_arcsec absent-from-catalog guard) so the below-support
    # "weak visit" list is computed on the rows that will actually carry
    # the plates -- otherwise a visit passing here can drop under plate
    # rank inside reduce_field (rank-deficient solve)
    match_ok = np.array([r.matched_sep is None or r.matched_sep <= 5.0
                         for r in recs])
    paired = close_pairs(gaia)
    single = np.array([not paired[r.matched_index if r.matched_index is not None else r.nn_index]
                       for r in recs])
    base = (ds.use & (ds.sigma_x < 1e-3) & (ds.sigma_y < 1e-3)
            & fd.reference_ok(ds, 2.5) & match_ok & single)

    fam = ROLL_FAMILY_DEG
    rollmap = {e.median.rootname[:6].lower(): round(e.median.roll_v3_deg / fam) * fam
               for e in refs}
    key_of = {}
    for oid in np.unique(ds.orbit_id):
        idx = np.flatnonzero(base & (ds.orbit_id == oid))
        idx = sorted(idx, key=lambda i: ds.time_mjd_utc[i])
        for slot, i in enumerate(idx):
            key_of[i] = (rollmap[oid], str(ds.target_id[i]), slot)

    flag = np.zeros(len(ds), bool)
    fit = None
    for _ in range(10):
        support = collections.Counter(ds.orbit_id[base & ~flag])
        keep = [o for o, n in support.items() if n >= MIN_PLATE_ROWS]
        rows_fit = np.flatnonzero(base & ~flag & np.isin(ds.orbit_id, keep))
        if rows_fit.size < MIN_PLATE_ROWS:
            return dict(bad_rootnames=[], weak_visits=[], gate_fit_rms_mas=None)
        sub = fd.subset_dataset(ds, rows_fit)
        fit = fd.fit_instrument(sub, ofad=False, mask=np.ones(len(sub), bool), drift=1)
        groups = collections.defaultdict(list)
        for j, i in enumerate(rows_fit):
            groups[key_of[i]].append((fit.res_x[j], fit.res_y[j]))
        med = {k: np.median(np.array(v), axis=0) for k, v in groups.items()}
        newflag = flag.copy()
        for j, i in enumerate(rows_fit):
            mx, my = med[key_of[i]]
            if (abs(fit.res_x[j] - mx) > WRONGLOCK_TOL
                    or abs(fit.res_y[j] - my) > WRONGLOCK_TOL):
                newflag[i] = True
        if (newflag == flag).all():
            break
        flag = newflag
    support = collections.Counter(ds.orbit_id[base & ~flag])
    weak = sorted(str(o) for o in np.unique(ds.orbit_id)
                  if support.get(o, 0) < MIN_PLATE_ROWS)
    out = dict(bad_rootnames=sorted(str(r) for r in ds.rootname[flag]),
               weak_visits=weak,
               gate_fit_rms_mas=tuple(float(v) for v in fit.rms_mas))
    with open(f, "wb") as fh:
        pickle.dump(out, fh)
    return out


def fit_with_target_zclip(field, wedge: str, wedge_model=None, rv_kms: float = 0.0,
                          zmax: float = TARGET_ZMAX,
                          latcol_model=None, target_color: float | None = None):
    """Gate 2: iterative wrong-lock rejection of whole target orbits.  ``latcol_model``
    + ``target_color``: the lateral-color term riding the F5ND wedge
    prior (pass only with wedge='model'/'prior'; spec/05 (e))."""
    fld = copy.copy(field)
    fld.role = field.role.astype("<U16")
    dropped = []
    while True:
        af = sc.fit_target_astrometry(fld, wedge=wedge, wedge_model=wedge_model,
                                      latcol_model=latcol_model,
                                      target_color=target_color,
                                      rv_kms=rv_kms)
        np_ = sc.target_normal_points(fld)
        if np_.cov is not None:
            chol = np.linalg.cholesky(np_.cov * 1e6)
            z = np.linalg.solve(chol, af.res_mas.ravel()).reshape(-1, 2)
        else:
            z = af.res_mas / (np_.sig * 1e3)
        zz = np.abs(z).max(axis=1)
        worst = int(np.argmax(zz))
        if zz[worst] <= zmax or len(dropped) >= 8 or zz.size <= 4:
            return af, dropped, fld
        ds = fld.ds
        rows = fld.role == "target"
        oid = np.unique(ds.orbit_id[rows][np.isclose(
            ds.time_mjd_utc[rows], np_.time_mjd_utc[worst], atol=0.5)])[0]
        fld.role[(ds.orbit_id == oid) & (fld.role == "target")] = "target_rej"
        dropped.append((str(oid), round(float(zz[worst]), 1)))


def _fallback_references(entry: dict, exps: list, gaia: dict) -> tuple[dict, list[int]]:
    """Admit accelerating reference stars only where most visits would otherwise
    have fewer than MIN_REF_STARS, too few for a plate (docs/calibration.md)."""
    seen, visits, paired = set(), collections.defaultdict(set), close_pairs(gaia)
    for e in exps:
        visit = visits[e.median.rootname[:6].lower()]
        if e.role == "ref":
            r = crossmatch_exposure(e.median, gaia)
            if r.matched_sep is not None and r.matched_sep > 5.0:
                continue  # star not in the catalog; the reduction drops it too
            i = r.matched_index if r.matched_index is not None else r.nn_index
            if paired[i]:
                continue
            seen.add(i)
            if gaia["ruwe"][i] <= 2.5 or np.isfinite(gaia["wide_prior_mas"][i]):
                visit.add(i)
    if np.median([len(v) for v in visits.values()]) >= MIN_REF_STARS:
        return gaia, []
    with fits.open(ACCELERATION) as h:
        table = {c: np.array(h[1].data[c]) for c in h[1].columns.names}
    have = set(map(int, table["source_id"]))
    add = [int(gaia["source_id"][i]) for i in sorted(seen) if int(gaia["source_id"][i]) in have]
    if not add:
        return gaia, []
    epoch = float(np.mean([e.median.time.utc.jyear for e in exps]))
    return admit_accelerating(gaia, table, add, epoch), add


def reduce_entry(entry: dict, cfg: dict, refresh: bool = False,
                 no_gates: bool = False) -> dict:
    """Module-docstring steps 1-3 for one entry; the single reduction path used by
    the survey, the error-treatment stages and the epoch-astrometry export."""
    gaia = load_gaia_catalog(gaia_path(entry))
    model = fs.load()
    # per-field span overrides (e.g. the 2000.62 Pleiades/EX Hya first epochs)
    fcfg = next((f for f in cfg["fields"] if f["slug"] == entry["field"]), {})
    span_cfg = dict(cfg, tmin_jyear=fcfg.get("tmin_jyear", cfg["tmin_jyear"]),
                    tmax_jyear=fcfg.get("tmax_jyear", cfg["tmax_jyear"]))
    exps = census(entry["field"], raw_dir(entry), refresh)
    peers = [e2 for e2 in cfg["entries"]
             if e2["field"] == entry["field"] and e2["name"] != entry["name"]]
    exps, targets = assign_roles(exps, entry, span_cfg, peers=peers)
    gaia, accelerating = _fallback_references(entry, exps, gaia)
    bad, weak = set(), set()
    if not no_gates:
        gate = wronglock_gate(exps, gaia, model, entry, refresh)
        bad, weak = set(gate["bad_rootnames"]), set(gate["weak_visits"])
    filt = [e for e in exps if e.median.rootname.lower()[:6] not in weak
            and not (e.role == "ref" and e.median.rootname.lower() in bad)]

    # production first; on a rank-deficient solve fall back in order: clip off
    # (gate 1 is the outlier stage, and the generic 5-sigma clip can push a
    # gate-passing visit below plate rank), then static plates for sparse
    # (3-4 star) fields.  The combination used is recorded in the result.
    field = loose = None
    for drift, clip in ((1, 5.0), (0, 5.0), (1, None), (0, None)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                cand = sc.reduce_field(filt, gaia, model, drift=drift,
                                       ruwe_max=2.5, clip_nsigma=clip,
                                       star_offset_prior_mas=2.0)
            except ValueError as exc:
                if "rank-deficient" not in str(exc):
                    raise
                continue
        # a structurally solvable but effectively degenerate plate set shows
        # up as an exploding residual
        if np.all(np.isfinite(cand.fit.rms_mas)) and max(cand.fit.rms_mas) < 30.0:
            field = cand
            break
        if loose is None and np.all(np.isfinite(cand.fit.rms_mas)):
            loose = (cand, drift, clip)
    loose_reduction = field is None and loose is not None
    if loose_reduction:
        # family capture can poison the plates beyond the sanity guard (W Sgr,
        # docs/calfgs-findings F6); the reference-side mixture arbitrates
        field, drift, clip = loose
    if field is None:
        raise ValueError("no drift/clip fallback yields a sane plate solve")

    # target RV (perspective term, spec/04 §4) and colour from the config / catalog
    rv = entry.get("rv_kms", 0.0)
    gi = int(np.flatnonzero(gaia["source_id"] == entry["gaia_source_id"])[0])
    if not rv:
        v = float(gaia["radial_velocity"][gi])
        rv = v if np.isfinite(v) else 0.0
    if not (field.role == "target").any():
        raise ValueError(f"{entry['name']}: no target rows survived reduction")
    return dict(field=field, exps=exps, filt=filt, targets=targets, gaia=gaia,
                gaia_index=gi, model=model, bad=bad, weak=weak, drift=drift,
                clip=clip, loose=loose_reduction, rv=rv, accelerating=accelerating,
                bp_rp=float(gaia["bp_rp"][gi]), tmin_jyear=span_cfg["tmin_jyear"],
                has_f5nd=bool((field.filter[field.role == "target"] == "F5ND").any()))


def run_entry(entry: dict, cfg: dict, refresh: bool = False,
              no_gates: bool = False) -> dict:
    """``no_gates=True`` replays the historical treatment: wrong-lock gates 1
    and 2 are disabled, so flagged reference rows stay in the plates and no
    target orbit is rejected.  Results go to <slug>_nogates.json."""
    slug = result_slug(entry) + ("_nogates" if no_gates else "")
    red = reduce_entry(entry, cfg, refresh, no_gates)
    field, exps, filt, targets, gaia, model = (
        red[k] for k in ("field", "exps", "filt", "targets", "gaia", "model"))
    bad, weak, drift, clip = (red[k] for k in ("bad", "weak", "drift", "clip"))
    loose_reduction, rv, t_bprp = red["loose"], red["rv"], red["bp_rp"]
    span_cfg = dict(tmin_jyear=red["tmin_jyear"])
    wm = WedgeModel.load(WEDGE)
    # target-side lateral colour: a wedge-prior shift at the target's BP-RP on
    # F5ND fields, with its full calibration sigma (see LATCOL)
    lc = LatColModel.load(LATCOL)
    lc_target = lc if np.isfinite(t_bprp) else None

    rows = field.role == "target"
    if not rows.any():
        raise ValueError(f"{entry['name']}: no target rows survived reduction")
    has_f5nd = bool((field.filter[rows] == "F5ND").any())
    wedge_mode = "model" if has_f5nd else "none"
    # target-side lateral color rides the wedge prior -- F5ND fields only
    # (on wedge="none" fields a constant target displacement has no
    # parameter to ride; the reference-side correction above still applies)
    lc_t = lc_target if has_f5nd else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        af, t_dropped, fld = fit_with_target_zclip(
            field, wedge_mode, wm if has_f5nd else None, rv_kms=rv,
            zmax=float("inf") if no_gates else TARGET_ZMAX,
            latcol_model=lc_t, target_color=t_bprp if lc_t else None)

    p = dict(zip(af.param_names, af.params))
    i = af.param_names.index("parallax_mas")
    plx, splx = float(af.params[i]), float(np.sqrt(af.cov[i, i]))
    j_ra = af.param_names.index("pmra_mas_yr")
    j_de = af.param_names.index("pmdec_mas_yr")
    prop = refframe.propagate_astrometry(
        p["ra_deg"], p["dec_deg"], p["parallax_mas"], p["pmra_mas_yr"],
        p["pmdec_mas_yr"], rv, epoch_from=af.epoch_jyear,
        epoch_to=refframe.GAIA_EPOCH)

    np_final = sc.target_normal_points(fld)
    zg = ((plx - entry["gaia_plx_mas"])
          / np.hypot(splx, entry["gaia_plx_err_mas"]))
    zp = ((plx - entry["pi_pub_mas"])
          / np.hypot(splx, entry["sigma_pub_mas"]))
    res = dict(
        name=entry["name"], field=entry["field"], targnames=targets,
        n_exposures=len(filt), n_ref_used=int(field.ds.use.sum()),
        n_normal_points=int(np_final.time_mjd_utc.size),
        plate_rms_mas=[float(v) for v in field.fit.rms_mas],
        n_clip=int(field.n_clip),
        gates="off" if no_gates else "on",
        loose_reduction=loose_reduction,
        gate1_flagged=len(bad), gate1_weak_visits=sorted(weak),
        gate2_dropped=t_dropped,
        wedge=wedge_mode, rv_kms=rv, drift=drift, clip_nsigma=clip,
        tmin_jyear=span_cfg["tmin_jyear"],
        epoch_jyear=float(af.epoch_jyear),
        pi_mas=plx, sigma_mas=splx, chi2red=float(af.chi2red),
        pmra_ref_epoch=float(np.atleast_1d(prop["pmra_mas_yr"])[0]),
        pmdec_ref_epoch=float(np.atleast_1d(prop["pmdec_mas_yr"])[0]),
        sigma_pmra=float(np.sqrt(af.cov[j_ra, j_ra])),
        sigma_pmdec=float(np.sqrt(af.cov[j_de, j_de])),
        gaia_plx=entry["gaia_plx_mas"], gaia_sig=entry["gaia_plx_err_mas"],
        gaia_ruwe=entry["gaia_ruwe"], gaia_g=entry["gaia_g"],
        pi_pub=entry["pi_pub_mas"], sig_pub=entry["sigma_pub_mas"],
        bibcode=entry["bibcode"], pubs=entry["pubs"], note=entry["note"],
        z_gaia=float(zg), z_pub=float(zp),
    )
    if wedge_mode == "model":
        res["wedge_fit_mas"] = [float(p["wedge_x_mas"]), float(p["wedge_y_mas"])]
    # lateral-color provenance (target-side-only adoption)
    lc_res = dict(applied="target" if lc_t is not None else "none",
                  target_bp_rp=(None if not np.isfinite(t_bprp)
                                else round(t_bprp, 3)),
                  pivot_mag=round(lc.pivot_mag, 3))
    if lc_t is not None:
        mu_t, sig_t = lc.at(t_bprp, f5nd=True)
        lc_res["target_shift_mas"] = [round(float(v), 3) for v in mu_t]
        lc_res["target_shift_sig_mas"] = [round(float(v), 3) for v in sig_t]
    res["latcol"] = lc_res
    # cross-roll-family consistency (the W Sgr blind spot): a wrong-lock
    # that captures a whole (star, roll family) group is invisible to the
    # gate-1 group-median test, but the family-median residuals of that
    # star disagree across families.  Metric: max over stars of the
    # pairwise family-median residual spread (either axis), families with
    # >= 3 clean rows only.
    ds = field.ds
    fams = np.round(field.roll_v3 / ROLL_FAMILY_DEG) * ROLL_FAMILY_DEG
    spread = 0.0
    for sid in np.unique(ds.source_id[ds.use]):
        meds = []
        for f in np.unique(fams):
            r = ds.use & (ds.source_id == sid) & (fams == f) & np.isfinite(field.fit.res_x)
            if r.sum() >= 3:
                meds.append((np.median(field.fit.res_x[r]), np.median(field.fit.res_y[r])))
        if len(meds) >= 2:
            meds = np.array(meds)
            for ax in (0, 1):
                spread = max(spread, float(np.ptp(meds[:, ax])))
    res["family_spread_mas"] = spread * 1e3
    if spread * 1e3 > 8.0:
        res["note"] = (res.get("note") or entry["note"]) + \
            " | WRONG-LOCK SUSPECT: cross-family per-star residual spread " \
            f"{spread * 1e3:.1f} mas"

    # per-reference diagnostics (offset pulls, catalog quality)
    so = field.star_offsets
    if so is not None:
        refs = []
        for k, sid in enumerate(so.source_id):
            gi2 = np.flatnonzero(gaia["source_id"] == sid)
            refs.append(dict(
                source_id=int(sid),
                g=float(gaia["phot_g_mean_mag"][gi2[0]]) if gi2.size else None,
                ruwe=float(gaia["ruwe"][gi2[0]]) if gi2.size else None,
                plx=float(gaia["parallax"][gi2[0]]) if gi2.size else None,
                offset_mas=[float(v) for v in so.delta_mas[k]],
                offset_sig=[float(v) for v in so.sigma_mas[k]]))
        res["ref_stars"] = refs
        res["n_ref_stars"] = len(refs)

    # Fold-back lock-state mixture stage (part of the production recipe).
    # The field is RE-reduced with every
    # gate-1-flagged row and below-support visit kept (clip off -- the
    # mixture is the outlier stage), the
    # ROW-level reference mixture prices wrong-locked rows as shared
    # (star, family) crossing offsets -- this subsumes the group-level
    # family-capture arbitration (all rows of a captured group cluster
    # together) AND recovers the straddled-group rows gate 1 drops -- then
    # the per-orbit target crossing mixture runs on the healed plates.
    # The gated result above stays the committed baseline.
    if not no_gates:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                priors = lk.load_lock_priors()
                fold = None
                for drift_f in (drift, 0):
                    try:
                        cand = sc.reduce_field(
                            exps, gaia, model, drift=drift_f, ruwe_max=2.5,
                            clip_nsigma=None, star_offset_prior_mas=2.0)
                    except ValueError as exc:
                        if "rank-deficient" not in str(exc):
                            raise
                        continue
                    if np.all(np.isfinite(cand.fit.rms_mas)):
                        fold = cand
                        break
                if fold is None:
                    raise ValueError("no fold-back reduction solves")
                # group-level family-capture pass FIRST (pooled evidence: a
                # whole captured (star, family) group is blatant per-group
                # but can be marginal per-row under the poisoned plate
                # sigma -- RU Peg/W Sgr, calfgs-findings F6), then its
                # flagged groups seed the row-level EM, which re-arbitrates
                # every row under the healed plates (the clean-control unit
                # test locks that seeds get UNFLAGGED when unwarranted)
                rfg = lk.mixture_ref_fit(fold, priors=priors)
                init = None
                if rfg.flagged.any():
                    ds_f = fold.ds
                    fam_f = np.round(fold.roll_v3 / ROLL_FAMILY_DEG).astype(int)
                    init = np.full(len(ds_f), -1)
                    for k, g in enumerate(np.flatnonzero(rfg.flagged)):
                        sel = (ds_f.use
                               & (ds_f.source_id == rfg.source_id[g])
                               & (fam_f * ROLL_FAMILY_DEG == rfg.family[g]))
                        init[sel] = k
                rff = lk.mixture_ref_rows_fit(fold, priors=priors,
                                              init_lock_rows=init)
                mx = lk.mixture_target_fit(
                    rff.field, wedge=wedge_mode,
                    wedge_model=wm if has_f5nd else None,
                    latcol_model=lc_t,
                    target_color=t_bprp if lc_t else None,
                    rv_kms=rv, priors=priors)
                i_m = mx.af.param_names.index("parallax_mas")
                pm = float(mx.af.params[i_m])
                sm = float(np.sqrt(mx.af.cov[i_m, i_m]))
                ref_groups = [dict(
                    source_id=int(g["source_id"]),
                    family=float(g["family"]),
                    n_rows=int(g["n_rows"]),
                    delta_mas=[round(float(v), 2) for v in g["delta_mas"]],
                    sigma_mas=[round(float(v), 2) for v in g["sigma_mas"]],
                ) for g in rff.groups if "delta_mas" in g]
                n_flip = int((mx.p_flip > 0.5).sum())
                res["mixture"] = dict(
                    recipe="lockfold",
                    pi_mas=pm, sigma_mas=sm, chi2red=float(mx.af.chi2red),
                    n_normal_points=int(mx.orbit_id.size),
                    n_ref_used_fold=int(fold.ds.use.sum()),
                    n_ref_lock_rows=int((rff.lock_rows >= 0).sum()),
                    n_flipped_orbits=n_flip,
                    # anchoring diagnostic (design constraint):
                    # when a large fraction of orbits flips, "epoch group
                    # displaced" vs "astrometry different" is near-degenerate
                    # on a short series and the hard EM assignment launders
                    # signal (measured: GP Com, 6/10 flips, z -0.5 -> +4.4);
                    # the honest posterior is multimodal, so the mixture
                    # numbers are flagged, not survey-grade
                    anchored=bool(n_flip <= mx.orbit_id.size / 3),
                    lock_orbits=[str(o) for o in mx.orbit_id[mx.p_flip > 0.5]],
                    clusters=mx.clusters,
                    n_ref_group_flips=len(rff.groups),
                    ref_groups=ref_groups,
                    plate_rms_fold_mas=[float(v) for v in fold.fit.rms_mas],
                    plate_rms_mixture_mas=[float(v) for v in rff.field.fit.rms_mas],
                    z_gaia=float((pm - entry["gaia_plx_mas"])
                                 / np.hypot(sm, entry["gaia_plx_err_mas"])),
                    z_pub=float((pm - entry["pi_pub_mas"])
                                / np.hypot(sm, entry["sigma_pub_mas"])),
                    converged=bool(rff.converged and mx.converged),
                )
            except Exception as exc:  # noqa: BLE001 -- survey stage, record and go on
                res["mixture"] = dict(error=f"{type(exc).__name__}: {exc}")
    res["accelerating_references"] = red["accelerating"]
    res["fgs1r_model"] = dict(file=fs.path().name, sse_mode=model.sse_mode,
                              sse_propagate=bool(getattr(model, "sse_propagate", False)))
    # non-default SSE modes never overwrite the published results
    rdir = RESULTS if fs.is_default() else RESULTS.with_name(RESULTS.name + "_" + fs.label())
    rdir.mkdir(parents=True, exist_ok=True)
    out = rdir / f"{slug}.json"
    out.write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    refresh = "--refresh" in sys.argv
    no_gates = "--no-gates" in sys.argv
    cfg = load_config()
    entries = cfg["entries"]
    if "--all" not in sys.argv:
        sel = set(args)
        entries = [e for e in entries
                   if e["field"] in sel or e["name"].lower().replace(" ", "_") in sel]
        if not entries:
            raise SystemExit(f"no entries match {sorted(sel)}; slugs: "
                             + ", ".join(e["field"] for e in cfg["entries"]))
    for e in entries:
        rd = raw_dir(e)
        if not rd.is_dir() or not any(rd.iterdir()):
            print(f"{e['name']:<12s} SKIP (no raw data at {rd})")
            continue
        try:
            r = run_entry(e, cfg, refresh, no_gates=no_gates)
        except Exception as exc:  # noqa: BLE001 -- survey run, report and move on
            print(f"{e['name']:<12s} FAILED: {exc}")
            continue
        print(f"{r['name']:<12s} pi {r['pi_mas']:8.3f} +/- {r['sigma_mas']:.3f}  "
              f"chi2red {r['chi2red']:5.2f}  n={r['n_normal_points']:3d}  "
              f"z_gaia {r['z_gaia']:+.2f}  z_pub {r['z_pub']:+.2f}  "
              f"[pub {r['pi_pub']} +/- {r['sig_pub']}, gaia {r['gaia_plx']:.3f}]"
              + ("  LOOSE" if r.get("loose_reduction") else ""))
        mixr = r.get("mixture")
        if mixr and "error" not in mixr:
            print(f"{'':<12s} mix {mixr['pi_mas']:8.3f} +/- {mixr['sigma_mas']:.3f}  "
                  f"chi2red {mixr['chi2red']:5.2f}  n={mixr['n_normal_points']:3d}  "
                  f"z_gaia {mixr['z_gaia']:+.2f}  flips {mixr['n_flipped_orbits']} orb / "
                  f"{mixr['n_ref_group_flips']} ref-grp")
        elif mixr:
            print(f"{'':<12s} mix FAILED: {mixr['error']}")


if __name__ == "__main__":
    main()
