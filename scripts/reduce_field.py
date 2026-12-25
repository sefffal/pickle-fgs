#!/usr/bin/env python
"""Reduce a star's raw HST/FGS1r files to an epoch-astrometry file.

    python scripts/reduce_field.py ru_peg            # one star
    python scripts/reduce_field.py --all --jobs 6    # every star with raw data on disk

Writes products/epoch_astrometry/<star>_fgs1r.fits (spec/09_octofitter_export.md) and
validation/results/<star>.json: the parallax check against Gaia DR4, the mis-locked
exposures, the reference stars and the fitted noise widths.  The recipe is
picklefgs.standard.reduce_target.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one process per star

import argparse  # noqa: E402
import collections  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from astropy.time import Time  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from picklefgs import export, fgs1r_select, jointplates, science, standard  # noqa: E402
from picklefgs.crossmatch import load_gaia_catalog  # noqa: E402

CONFIG = REPO / "validation/fields.json"
CACHE = REPO / "products/cache"
RESULTS = REPO / "validation/results"
PRODUCTS = REPO / "products/epoch_astrometry"
#: commanded-coordinate match radius for the target.  Tight enough to exclude real
#: neighbouring references (RU Peg's REF-2 sits 12.2" away), loose enough for
#: commanded-position offsets (EX Hya 2.4")
TARGET_ID_ARCSEC = 6.0


def load_config() -> dict:
    return json.loads(CONFIG.read_text())


def slug(entry: dict) -> str:
    return entry["field"] if entry["field"] != "pleiades" else entry["name"].lower()


def raw_dir(field: str) -> Path:
    return REPO / "data/raw" / field / "mastDownload/HST"


def gaia_path(field: str) -> Path:
    return REPO / f"products/gaia_dr4_{field}.fits"


def census(field: str) -> list:
    """Every position-mode exposure of a field on disk (roles assigned later)."""
    raw, f = raw_dir(field), CACHE / f"census_{field}.pkl"
    n = sum(1 for p in raw.iterdir() if p.is_dir() and not p.name.startswith("."))
    if f.is_file():
        with open(f, "rb") as fh:
            got = pickle.load(fh)
        if isinstance(got, tuple) and got[0] == n:
            return got[1]
    exps = science.census_field(raw, set())
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps((n, exps)))
    return exps


def _names_at(exps: list, ra_deg: float, dec_deg: float) -> list[str]:
    """TARGNAMEs whose commanded coordinates match a position."""
    sep = collections.defaultdict(list)
    for e in exps:
        m = e.median
        if m.ra_targ_deg is not None:
            sep[e.targname].append(3600.0 * np.hypot((m.ra_targ_deg - ra_deg) * np.cos(np.radians(dec_deg)),
                                                     m.dec_targ_deg - dec_deg))
    return sorted(n for n, d in sep.items() if np.median(d) < TARGET_ID_ARCSEC)


def assign_roles(exps: list, entry: dict, peers=(), tmin=-np.inf, tmax=np.inf) -> tuple[list, list[str]]:
    """Mark the target's exposures and the references; drop what cannot be used.

    Dropped: exposures outside [tmin, tmax], through filters without a calibration, and
    those of ``peers``, the field's other science targets.  A target used as a reference
    carries its own errors into the plate and passes them on with opposite sign."""
    targets = _names_at(exps, entry["ra_deg"], entry["dec_deg"])
    if not targets:
        raise ValueError(f"{entry['name']}: no exposure within {TARGET_ID_ARCSEC}\" of its position")
    other = {n for p in peers for n in _names_at(exps, p["ra_deg"], p["dec_deg"])} - set(targets)
    out = []
    for e in exps:
        if not tmin <= e.median.time.utc.jyear <= tmax or e.filter not in ("F583W", "F5ND") or e.targname in other:
            continue
        if e.targname in targets:
            out.append(dataclasses.replace(e, role="target", targname=targets[0]))
        else:
            out.append(dataclasses.replace(e, role="wedge" if e.filter == "F5ND" else "ref"))
    return out, targets


def reduce_entry(entry: dict, cfg: dict, extra_drop=()):
    """(:class:`picklefgs.standard.Reduction`, Gaia row of the target, TARGNAMEs).

    ``entry["settings"]`` holds the decisions taken for this star, each explained in
    ``entry["settings"]["why"]``: ``drop_refs``, ``star_priors``, ``target_jitter_mas``,
    ``max_bad`` (picklefgs.standard.reduce_target) and ``drop_exposures`` (rootname
    prefixes)."""
    kw = {k: v for k, v in entry.get("settings", {}).items() if k != "why"}
    skip = tuple(p.lower() for p in kw.pop("drop_exposures", ()))
    kw["drop_refs"] = [*kw.get("drop_refs", ()), *extra_drop]
    gaia = load_gaia_catalog(gaia_path(entry["field"]))
    f = next((f for f in cfg["fields"] if f["slug"] == entry["field"]), {})
    peers = [e for e in cfg["entries"] if e["field"] == entry["field"] and e["name"] != entry["name"]]
    exps, names = assign_roles(census(entry["field"]), entry, peers, f.get("tmin_jyear", cfg["tmin_jyear"]),
                               f.get("tmax_jyear", cfg["tmax_jyear"]))
    if skip:
        exps = [e for e in exps if not e.median.rootname.lower().startswith(skip)]
    i = np.flatnonzero(gaia["source_id"] == entry["gaia_source_id"])
    if not i.size:
        raise ValueError(f"{entry['name']}: Gaia source {entry['gaia_source_id']} is not in the field catalogue")
    row = {k: v[i[0]] for k, v in gaia.items()}
    rv = entry.get("rv_kms") or float(row["radial_velocity"])
    # numerical origin of the exported offsets.  Gaia publishes no parallax or motion for
    # some binaries: the registry then names another solution, at the catalogue's epoch
    truth = {k: float(row[k]) for k in ("ra", "dec", "parallax", "pmra", "pmdec")}
    source = "Gaia DR4"
    if not np.isfinite(list(truth.values())).all():
        if "reference_solution" not in entry:
            raise ValueError(f"{entry['name']}: Gaia DR4 gives no parallax and motion; add a reference_solution")
        truth.update({k: float(entry["reference_solution"][k]) for k in truth})
        source = entry["reference_solution"]["source"]
    red = standard.reduce_target(
        exps, gaia, dict(truth, source_id=int(row["source_id"])), rv_kms=rv if np.isfinite(rv) else 0.0,
        bp_rp=float(row["bp_rp"]), config=dict(
            gaia_file=gaia_path(entry["field"]).name, gaia_sha256=fgs1r_select.sha256(gaia_path(entry["field"])),
            raw_dir=f"data/raw/{entry['field']}", reference_solution=source, created_utc=Time.now().utc.isot), **kw)
    return red, row, names


def summarize(entry: dict, red: standard.Reduction, row: dict, names: list[str]) -> dict:
    j, ds, m = red.joint, red.field.ds, red.product.meta
    pi, sig, gsig = m["plx_check_mas"], m["plx_check_sigma"], float(row["parallax_error"])
    return dict(
        name=entry["name"], field=entry["field"], targnames=names, model=fgs1r_select.path().name,
        n_epochs=len(red.product.orbit_id), n_ref_stars=int(j.offset_source_id.size),
        n_roll_families=int(np.unique(j.family[np.isin(ds.orbit, j.orbit_index)]).size),
        jyear=[round(2000.0 + (float(f(red.product.time_mjd_utc)) - 51544.5) / 365.25, 3) for f in (np.min, np.max)],
        pi_mas=pi, sigma_mas=sig, chi2red=m["chi2red_5p"], gaia_plx=float(row["parallax"]), gaia_sig=gsig,
        gaia_ruwe=float(row["ruwe"]), gaia_solution=str(row["astrometry_origin"]).strip(),
        gaia_g=float(row["phot_g_mean_mag"]), z_gaia=float((pi - row["parallax"]) / np.hypot(sig, gsig)),
        pi_pub=entry.get("pi_pub_mas"), sig_pub=entry.get("sigma_pub_mas"), bibcode=entry.get("bibcode"),
        wedge=bool(np.any(red.field.filter[red.field.role == "target"] == science.ATTENUATOR_FILTER)),
        mislocks=[dict(exposure=str(ds.rootname[r]), star=str(ds.target_id[r]), displacement_mas=np.round(o, 1).tolist())
                  for r, o in zip(j.bad_rows, j.bad_offset_mas)],
        rejected_orbits=j.rejected_orbits, hyper={k: round(v, 3) for k, v in j.hyper.items()},
        reference_offsets={str(s): dict(offset_mas=np.round(o, 2).tolist(), sigma_mas=np.round(e, 2).tolist()) for s, o, e in zip(
            j.offset_source_id, j.offset_mas, 1e3 * np.sqrt(np.diag(j.offset_cov)).reshape(-1, 2))},
        implausible=jointplates.implausible_widths(j), info=red.info)


def run(a) -> dict:
    entry, cfg = a
    warnings.simplefilter("ignore")
    t0 = time.time()
    try:
        red, row, names = reduce_entry(entry, cfg)
        res = summarize(entry, red, row, names)
        PRODUCTS.mkdir(parents=True, exist_ok=True)
        export.write_product(red.product, PRODUCTS / f"{slug(entry)}_fgs1r.fits")
    except Exception as exc:  # noqa: BLE001 -- a survey: record it and go on
        res = dict(name=entry["name"], field=entry["field"], error=f"{type(exc).__name__}: {exc}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{slug(entry)}.json").write_text(json.dumps(res, indent=1) + "\n")
    return dict(res, seconds=time.time() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("star", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config()
    entries = [e for e in cfg["entries"] if args.all or slug(e) in args.star or e["field"] in args.star]
    if not entries:
        ap.error("stars: " + ", ".join(sorted(slug(e) for e in cfg["entries"])))
    for e in entries:
        if not raw_dir(e["field"]).is_dir():
            ap.error(f"{slug(e)}: no raw data; run  python scripts/fetch_validation_fields.py {e['field']}")
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in pool.map(run, [(e, cfg) for e in entries]):
            if "error" in r:
                print(f"{r['name']:<12s} FAILED {r['error'][:120]}")
                continue
            print(f"{r['name']:<12s} parallax {r['pi_mas']:8.3f} +/- {r['sigma_mas']:.3f}  Gaia DR4 {r['gaia_plx']:8.3f}  "
                  f"z {r['z_gaia']:+.2f}  chi2red {r['chi2red']:.2f}  epochs {r['n_epochs']:3d}  refs {r['n_ref_stars']}  "
                  f"mis-locks {len(r['mislocks'])}  loose {r['info']['loose_refs']}"
                  + (f"  SUSPECT {r['implausible']}" if r["implausible"] else "") + f"  [{r['seconds']:.0f} s]")


if __name__ == "__main__":
    main()
