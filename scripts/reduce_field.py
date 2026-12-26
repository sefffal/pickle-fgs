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
import dataclasses  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from astropy.time import Time  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from picklefgs import export, fgs1r_select, jointplates, science, standard  # noqa: E402
from picklefgs.crossmatch import MEDIAN_VERSION, load_gaia_catalog  # noqa: E402

REGISTRY = REPO / "fields/registry.json"  #: scripts/fields.py
DECISIONS = REPO / "fields/decisions"
CACHE = REPO / "products/cache"
RESULTS = REPO / "validation/results"
PRODUCTS = REPO / "products/epoch_astrometry"
#: a target exposure commanded further than this from the star's place is refused, unless
#: the field's decision file says it was checked (``max_offset_arcsec``)
TARGET_ID_ARCSEC = 6.0
SPLIT_TARGET_MAS = 100.0  #: target exposures of one orbit this far apart: two stars, or lost lock


class Workers:
    """Worker processes whose ``map`` repeats what is left when one of them dies: Apple's BLAS now and
    then kills a worker, and no result is affected."""

    def __init__(self, jobs: int, **kw):
        self.make = lambda: ProcessPoolExecutor(jobs, **kw)
        self.pool = self.make()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(cancel_futures=True)

    def map(self, fn, items) -> list:
        items, done, deaths = list(items), {}, 0
        while len(done) < len(items):
            before = len(done)
            todo = {i: self.pool.submit(fn, x) for i, x in enumerate(items) if i not in done}
            try:
                for i, f in todo.items():
                    done[i] = f.result()
            except BrokenProcessPool:
                deaths = deaths + 1 if len(done) == before else 0
                if deaths > 3:
                    raise
                self.pool.shutdown(cancel_futures=True)
                self.pool = self.make()
        return [done[i] for i in range(len(items))]


def load_targets() -> dict:
    """{slug: target}, with the reference stars' identities and the decisions taken for it
    (fields/decisions/<slug>.json)."""
    reg = json.loads(REGISTRY.read_text())
    stars = {f["slug"]: f.get("summary", {}).get("references", []) for f in reg["fields"]}
    out = {t["slug"]: t for t in reg["targets"]}
    for s, t in out.items():
        t["identities"] = {r["name"] + (f"@{r['programme']}" if r.get("programme") else ""): r["source_id"]
                           for r in stars[t["field"]] if r["source_id"]}
        f = DECISIONS / f"{s}.json"
        t["decision"] = json.loads(f.read_text()) if f.is_file() else {}
        t["settings"] = t["decision"].get("settings", {})
    return out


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
        if isinstance(got, tuple) and got[0] == (n, MEDIAN_VERSION):
            return got[1]
    exps = science.census_field(raw, set())
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(((n, MEDIAN_VERSION), exps)))
    return exps


def planned_offset(e, target: dict) -> float:
    """Distance [arcsec] between where an exposure was planned and where the target was then."""
    m, dt = e.median, e.median.time.utc.jyear - target["epoch_jyear"]
    dx = (m.ra_targ_deg - target["ra_deg"]) * np.cos(np.radians(target["dec_deg"])) * 3600.0 - target["pmra_mas_yr"] * dt / 1000.0
    dy = (m.dec_targ_deg - target["dec_deg"]) * 3600.0 - target["pmdec_mas_yr"] * dt / 1000.0
    return float(np.hypot(dx, dy))


def assign_roles(exps: list, target: dict, span=(-np.inf, np.inf), max_offset_arcsec=TARGET_ID_ARCSEC) -> list:
    """Mark the target's exposures and the references; drop what cannot be used.

    Dropped: other FGS units, exposures outside ``span`` (the calibration), filters
    without a calibration, and the field's other science targets.  A target used as a
    reference carries its own errors into the plate and passes them on with opposite sign."""
    names, other, out = set(target["targnames"]), set(target["other_targnames"]), []
    for e in exps:
        m, t = e.median, e.median.time.utc.jyear
        if m.fgs != 1 or not span[0] <= t <= span[1] or e.filter not in ("F583W", "F5ND") or e.targname in other:
            continue
        if e.targname not in names:
            out.append(dataclasses.replace(e, role="wedge" if e.filter == "F5ND" else "ref"))
            continue
        if planned_offset(e, target) > max_offset_arcsec:
            continue
        out.append(dataclasses.replace(e, role="target", targname=target["targnames"][0]))
    if not any(e.role == "target" for e in out):
        raise ValueError(f"{target['name']}: no usable exposure of the target")
    return out


def reduce_entry(target: dict, extra_drop=()):
    """(:class:`picklefgs.standard.Reduction`, Gaia row of the target).

    ``target["settings"]`` holds the decisions taken for this star, explained in the same
    file (``why``): ``drop_refs``, ``star_priors``, ``admit_refs``, ``target_jitter_mas``, ``max_bad``
    (picklefgs.standard.reduce_target), ``drop_exposures`` (rootname prefixes) and
    ``max_offset_arcsec`` (:func:`assign_roles`)."""
    kw = dict(target.get("settings", {}))
    kw.pop("why", None)
    skip = tuple(p.lower() for p in kw.pop("drop_exposures", ()))
    far = kw.pop("max_offset_arcsec", TARGET_ID_ARCSEC)
    kw["drop_refs"] = [*kw.get("drop_refs", ()), *extra_drop]
    model, path = fgs1r_select.load(), gaia_path(target["field"])
    gaia = load_gaia_catalog(path)
    every = census(target["field"])
    elsewhere = [e.median.rootname for e in every if e.targname in target["targnames"] and planned_offset(e, target) > far]
    exps = assign_roles(every, target, model.sse_valid_jyear, far)
    if skip:
        unused = [p for p in skip if not any(e.median.rootname.lower().startswith(p) for e in exps)]
        if unused:
            raise ValueError(f"{target['name']}: drop_exposures: nothing begins with {', '.join(unused)}")
        exps = [e for e in exps if not e.median.rootname.lower().startswith(skip)]
    i = np.flatnonzero(gaia["source_id"] == target["source_id"])
    if not i.size:
        raise ValueError(f"{target['name']}: Gaia source {target['source_id']} is not in the field catalogue")
    row = {k: v[i[0]] for k, v in gaia.items()}
    rv = target.get("rv_kms")
    # numerical origin of the exported offsets.  Gaia publishes no parallax or motion for
    # some binaries: the registry then names another solution
    truth = {k: float(row[k]) for k in ("ra", "dec", "parallax", "pmra", "pmdec")}
    source = "Gaia DR4"
    if not np.isfinite(list(truth.values())).all():
        if "reference_solution" not in target:
            raise ValueError(f"{target['name']}: Gaia DR4 gives no parallax and motion; add a reference_solution")
        ref = target["reference_solution"]
        truth.update({k: float(ref[k]) for k in truth}, epoch_jyear=float(ref["epoch_jyear"]))
        source = ref["source"]
    red = standard.reduce_target(
        exps, gaia, dict(truth, source_id=int(row["source_id"])), rv_kms=float(rv) if rv is not None else 0.0,
        bp_rp=float(row["bp_rp"]), g_mag=float(row["phot_g_mean_mag"]), model=model, identities=target["identities"], config=dict(
            gaia_file=path.name, gaia_sha256=fgs1r_select.sha256(path), raw_dir=f"data/raw/{target['field']}",
            reference_solution=source, created_utc=Time.now().utc.isot, companion=target.get("companion_reason"),
            grade=target["decision"].get("grade"), summary=target["decision"].get("summary"),
            dropped_exposures=",".join(skip) or None, planned_elsewhere=",".join(elsewhere) or None), **kw)
    if elsewhere:
        red.info["planned_elsewhere"] = ",".join(elsewhere)
    return red, row


def split_orbits(red, roles=("target",)) -> list[str]:
    """Orbits whose target exposures, all in lock, lie far apart.  ``roles``: with
    ``target_rej``, also the exposures that did not enter the result."""
    ds, out = red.field.ds, []
    ok = np.isin(red.field.role, roles) & (np.maximum(ds.sigma_x, ds.sigma_y) < standard.SIGMA_GATE_ARCSEC)
    for o in np.unique(ds.orbit_id[ok]):
        i = np.flatnonzero(ok & (ds.orbit_id == o))
        w = np.ptp(ds.x[i]) / science.MAS, np.ptp(ds.y[i]) / science.MAS
        if max(w) > SPLIT_TARGET_MAS:
            out.append(f"{o} ({w[0]:.0f}, {w[1]:.0f}) mas")
    return out


def summarize(target: dict, red: standard.Reduction, row: dict) -> dict:
    j, ds, m = red.joint, red.field.ds, red.product.meta
    pi, sig, gsig = m["plx_check_mas"], m["plx_check_sigma"], float(row["parallax_error"])
    return dict(
        slug=target["slug"], name=target["name"], field=target["field"], targnames=target["targnames"], model=fgs1r_select.path().name,
        n_epochs=len(red.product.orbit_id), n_ref_stars=int(j.offset_source_id.size),
        n_roll_families=int(np.unique(j.family[np.isin(ds.orbit, j.orbit_index)]).size),
        jyear=[round(2000.0 + (float(f(red.product.time_mjd_utc)) - 51544.5) / 365.25, 3) for f in (np.min, np.max)],
        pi_mas=pi, sigma_mas=sig, parallax_measured=m["plx_measured"], chi2red=m["chi2red_5p"], gaia_plx=float(row["parallax"]), gaia_sig=gsig,
        gaia_ruwe=float(row["ruwe"]), gaia_solution=str(row["astrometry_origin"]).strip(),
        companion=target.get("companion_reason") if target.get("companion") else None,
        gaia_g=float(row["phot_g_mean_mag"]), z_gaia=float((pi - row["parallax"]) / np.hypot(sig, gsig)),
        pi_pub=target.get("pi_pub_mas"), sig_pub=target.get("sigma_pub_mas"), bibcode=target.get("bibcode"),
        wedge=bool(np.any(red.field.filter[red.field.role == "target"] == science.ATTENUATOR_FILTER)),
        mislocks=[dict(exposure=str(ds.rootname[r]), star=str(ds.target_id[r]), displacement_mas=np.round(o, 1).tolist())
                  for r, o in zip(j.bad_rows, j.bad_offset_mas)],
        rejected_orbits=j.rejected_orbits, hyper={k: round(v, 3) for k, v in j.hyper.items()},
        reference_offsets={str(s): dict(offset_mas=np.round(o, 2).tolist(), sigma_mas=np.round(e, 2).tolist()) for s, o, e in zip(
            j.offset_source_id, j.offset_mas, 1e3 * np.sqrt(np.diag(j.offset_cov)).reshape(-1, 2))},
        implausible=jointplates.implausible_widths(j), target_apart=split_orbits(red), info=red.info)


def run(target: dict) -> dict:
    warnings.simplefilter("ignore")
    t0 = time.time()
    try:
        red, row = reduce_entry(target)
        res = summarize(target, red, row)
        PRODUCTS.mkdir(parents=True, exist_ok=True)
        export.write_product(red.product, PRODUCTS / f"{target['slug']}_fgs1r.fits")
    except Exception as exc:  # noqa: BLE001 -- a survey: record it and go on
        res = dict(slug=target["slug"], name=target["name"], field=target["field"], error=f"{type(exc).__name__}: {exc}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{target['slug']}.json").write_text(json.dumps(res, indent=1) + "\n")
    return dict(res, seconds=time.time() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("star", nargs="*", help="slugs, as in  python scripts/fields.py list")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    targets = load_targets()
    if unknown := set(args.star) - set(targets):
        ap.error(f"unknown: {', '.join(sorted(unknown))}; see  python scripts/fields.py list")
    todo = [t for s, t in targets.items() if args.all or s in args.star]
    ready = [t for t in todo if raw_dir(t["field"]).is_dir() and gaia_path(t["field"]).is_file()]
    if missing := sorted({t["field"] for t in todo} - {t["field"] for t in ready}):
        print(f"no raw data or Gaia catalogue: {', '.join(missing)}\n  python scripts/fields.py fetch <field>")
    done = set()
    for _ in range(3):  # Apple's BLAS now and then kills a worker; no result is affected
        left = [t for t in ready if t["slug"] not in done]
        try:
            with ProcessPoolExecutor(args.jobs) as pool:
                for r in pool.map(run, left):
                    done.add(r["slug"])
                    show(r)
            return
        except BrokenProcessPool:
            print("a worker process died; repeating what is left", flush=True)
    raise SystemExit("workers keep dying; try --jobs 1")


def show(r: dict) -> None:
    if "error" in r:
        print(f"{r['slug']:<11s} FAILED {r['error'][:150]}", flush=True)
        return
    plx = f"{r['pi_mas']:8.3f} +/- {r['sigma_mas']:.3f}" if r["parallax_measured"] else "    not measured   "
    print(f"{r['slug']:<11s} parallax {plx}  Gaia DR4 {r['gaia_plx']:8.3f}  z {r['z_gaia']:+6.2f}  "
          f"chi2red {r['chi2red']:7.2f}  epochs {r['n_epochs']:3d}  refs {r['n_ref_stars']:2d}  "
          f"mis-locks {len(r['mislocks']):2d}  jitter {r['info']['target_jitter_mas']:.1f}"
          + (f"  SUSPECT {r['implausible']}" if r["implausible"] else "")
          + (f"  SUSPECT target exposures apart: {'; '.join(r['target_apart'])}" if r["target_apart"] else "")
          + ("  target exposures planned elsewhere: " + r["info"]["planned_elsewhere"] if "planned_elsewhere" in r["info"] else "")
          + f"  [{r['seconds']:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
