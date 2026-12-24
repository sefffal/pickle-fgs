"""Build the frozen FGS3 instrument model from the M35 LTSTAB/OFAD series.

Gaia-DR4-anchored fit of the FGS3 calibration history
(`data/fgs3_ltstab`, proposals 4765/5118/5583/5553/5752/6138/6325/6174/6326/
6920/7024/7677/7906/8528/8526, 1993.026-2000.029) by analogy with
`scripts/build_fgs1r_model.py`, but with the FGS3 physics of spec/03 §4-5:

* **per-era OFAD, not one static polynomial.**  FGS3's field geometry evolves
  (third-order desorption from mid-1995, spec/02:196-199; SM1/SM2 moves), and
  McA02 itself carried several coefficient sets.  Each era is an independent
  joint solve (shared OFAD + per-orbit plate/drift + per-LTSTAB-epoch SSE).
* **per-visit-epoch star-selector offsets** (delta-rho_A, delta-kappa_A), the
  FGS1r model's winning structure, evaluated by interpolation at science
  epochs (`sse_mode='interp'`) -- *not* extrapolated by a linear trend, which
  the McA02 LTSTAB history contradicts (`FrozenModel.ss_at` refuses it).
* the fitted offsets are **relative to the era-selected star-selector
  constants** of `geometry.params_for_epoch` (POST_1993_OFAD below 1997.0,
  PMDB_MARCH_2000 above); the consumer must add the same constants back.

Identification (the single biggest accuracy lever here): the 1990s FGS
products carry no `RA_TARG`/`DEC_TARG`, so `crossmatch.MatchRecord` cannot run
its commanded-vs-measured agreement check and a mis-identified close pair goes
straight into the solve.  They *do* carry `PRATGT`/`PDECTGT` ("PRED RA/DEC OF
TARGET"), which this script injects into the `ExposureMedian` before the
cross-match -- restoring the check on every exposure (median commanded-vs-Gaia
separation 0.25", so it is a sharp test).

Run from the repo root with the raw data on disk (data/README.md):

    python scripts/build_fgs3_model.py

Writes `products/fgs3_model.npz` (committed) and the companion report
`docs/fgs3_model.md`.  Per-proposal FitDatasets are cached
under --cache (`ds_fgs3_<prefix>.npz`) so reruns are cheap.
"""

from __future__ import annotations

import argparse
import collections
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time

from picklefgs import crossmatch as cm
from picklefgs import fitdata as fd
from picklefgs import geometry, refframe

REPO = Path(__file__).resolve().parents[1]
GAIA = REPO / "products/gaia_dr4_m35.fits"
RAW = REPO / "data/fgs3_ltstab/raw/mastDownload/HST"

#: obs_id prefix -> proposal id (all proposals live in one MAST tree).
PROPOSALS = {
    "f18y": "4765", "f1jw": "5118", "f26n": "5583", "f2cz": "5553",
    "f2ht": "5752", "f2me": "6138", "f2wz": "6325", "f2zh": "6174",
    "f33i": "6326", "f3fv": "6920", "f3x6": "7024", "f48q": "7677",
    "f4h1": "7906", "f5ko": "8528", "f605": "8526",
}

#: OFAD-era boundaries [decimal Julian year] -- *selected by held-out CV*, not
#: assumed : the data
#: demand exactly one break, at the Fall-1995 delta-OFAD (proposal 6174,
#: 1995.913) -- the desorption epoch of spec/02:196-199.  Splitting the
#: 1993-1995 half again at the Spring-94 mini-OFAD buys nothing (pooled CV
#: 5.07 vs 5.04 mas x for 26 more parameters) and splitting the late half at
#: SM2 (1997.13) is a clear loss (7.31 vs 5.04 mas x) -- which is McA02's own
#: verdict that FGS3 came through SM2 unchanged (spec/03 §5).
ERA_BOUNDS = (1993.0, 1995.9130, 2001.0)

#: Visit epochs are time clusters separated by more than this many days; the
#: OFAD blocks (4765's 1993-01 block, 5553's / 6174's / 7024's single days)
#: therefore collapse to one SSE group each, as 8469 does in the FGS1r model.
EPOCH_GAP_DAYS = 2.0

#: Minimum FineLock samples for an exposure to be used (drops the two
#: truncated TMFMT='AN' exposures in 6174 as well as short aborts).
MIN_SAMPLES = 200

#: Minimum rows an orbit must retain after outlier clipping; thinner orbits
#: are dropped entirely (LTSTAB visits carry only 16-26 usable rows and a
#: clip cascade can otherwise leave a rank-deficient plate).
MIN_ORBIT_ROWS = 14


# --- selection ---------------------------------------------------------------


def survey(raw_dir: Path) -> list[dict]:
    """Header-only scan of the MAST tree: one record per observation."""
    keys = ("FGSID", "PASTMODE", "CAST_FLT", "ACQRESLT", "TARGETID", "PROLV3",
            "PRAV1", "PDECV1", "PRATGT", "PDECTGT")
    out = []
    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        rec = {"obs": sub.name}
        for unit in (1, 2, 3):
            p = sub / f"{sub.name}_a{unit}f.fits"
            if not p.exists():
                continue
            try:
                with fits.open(p) as hdul:
                    h = hdul[0].header
                    d = hdul[0].data
                    if int(h.get("FGSNO", -1)) != int(str(h.get("FGSID", "-1")).strip() or -1):
                        continue
                    rec.update({k: (str(h[k]).strip() if isinstance(h.get(k), str) else h.get(k))
                                for k in keys})
                    rec["n_samples"] = 0 if d is None else int(d.shape[1])
            except Exception as exc:  # header-only aborts, truncated products
                rec["error"] = f"{type(exc).__name__}: {exc}"
        out.append(rec)
    return out


def select(rows: list[dict]) -> tuple[list[dict], collections.Counter]:
    """The usable-exposure cuts with an audit counter."""
    c = collections.Counter()
    keep = []
    for r in rows:
        c["total"] += 1
        if "FGSID" not in r or r.get("n_samples", 0) == 0:
            c["cut_unreadable"] += 1          # 10 header-only aborts
            continue
        if r["FGSID"] != "3":
            c["cut_not_fgs3"] += 1            # 8526 obsets 02/03 are FGS1r
            continue
        if r["PASTMODE"] != "POSITION":
            c["cut_transfer"] += 1
            continue
        if r["CAST_FLT"] != "F583W":
            c["cut_pupil"] += 1               # the 2/3 pupil stop, not F5ND
            continue
        if r["ACQRESLT"] != "Y":
            c["cut_acq"] += 1
            continue
        if r["n_samples"] < MIN_SAMPLES:
            c["cut_short"] += 1               # truncated TMFMT='AN' exposures
            continue
        if r["PDECV1"] is None or float(r["PDECV1"]) > 60.0:
            c["cut_not_m35"] += 1             # UPGREN69 visits at Dec +85
            continue
        keep.append(r)
        c["kept"] += 1
    return keep, c


# --- cross-match -------------------------------------------------------------


def visit_records(rows: list[dict], gaia) -> tuple[list, dict]:
    """Per-visit two-pass cross-match; returns (records, per-visit offsets).

    The FGS3-to-V1 alignment offset drifts from ~(+10.4, +1.5)" in 1993 to
    ~(+7.1, +1.2)" in 1999 and differs between the spring and fall roll
    families, so it is estimated per *visit* (it only enters the
    nearest-neighbour search; `dx/dy_arcsec` never include it).
    """
    from picklefgs import io

    by_visit = collections.defaultdict(list)
    for r in rows:
        by_visit[r["obs"][:6]].append(r)
    records, offsets = [], {}
    for visit in sorted(by_visit):
        meds = []
        for r in sorted(by_visit[visit], key=lambda r: r["obs"]):
            try:
                obs = io.read_observation(RAW / r["obs"])
                med = cm.finelock_median(obs.astrometer)
            except Exception:
                continue
            if med is None:
                continue
            if med.ra_targ_deg is None and r.get("PRATGT") is not None:
                # 1990s products name the commanded target in PRATGT/PDECTGT
                med = replace(med, ra_targ_deg=float(r["PRATGT"]),
                              dec_targ_deg=float(r["PDECTGT"]))
            meds.append(med)
        if not meds:
            continue
        off = (0.0, 0.0)
        for _ in range(2):
            off = cm.alignment_offset([cm.crossmatch_exposure(m, gaia, offset_xy=off) for m in meds])
        records.extend(cm.crossmatch_exposure(m, gaia, offset_xy=off) for m in meds)
        offsets[visit] = off
    return records, offsets


def prep(cache: Path, *, max_matched_sep: float, ruwe_max: float,
         rebuild: bool = False) -> tuple[fd.FitDataset, dict]:
    """Per-proposal FitDatasets under the accepted gates, concatenated."""
    meta_path = cache / "fgs3_prep_meta.json"
    parts, meta = [], {}
    if not rebuild and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        parts = [fd.FitDataset.load(cache / f"ds_fgs3_{p}.npz") for p in sorted(PROPOSALS)
                 if (cache / f"ds_fgs3_{p}.npz").is_file()]
        if len(parts) == len(PROPOSALS):
            return fd.concat_datasets(parts), meta

    gaia = cm.load_gaia_catalog(GAIA)
    rows, counts = select(survey(RAW))
    records, offsets = visit_records(rows, gaia)
    by_prop = collections.defaultdict(list)
    for r in records:
        by_prop[r.median.rootname[:4]].append(r)

    gates = collections.Counter()
    orphans = []
    parts = []
    cache.mkdir(parents=True, exist_ok=True)
    for prefix in sorted(by_prop):
        rs = sorted(by_prop[prefix], key=lambda r: r.median.time.mjd)
        # Differential velocity aberration IS present in the 1990s FGS3
        # telemetry and must be removed -- measured: applying it drops
        # the era-0 fit rms 4.28/2.83 -> 3.16/2.43 mas and the held-out CV
        # 6.62/4.87 -> 4.71/4.14 mas, with a residual-vs-orthogonal-shift
        # slope of -0.8..-1.2 on every proposal.  This contradicts the
        # pre-2001 `apply_dva=False` rule inherited from FGS1r proposal 8469
        # (fitdata module docstring, spec/04 §6.1); that verdict was measured
        # under `drift=0` and does not survive the drift terms (8469 y rms
        # 9.12 -> 13.04 mas at drift=0, but 8.65 -> 8.74 at drift=2 while x
        # improves 4.84 -> 4.38) -- see the report.
        ds = fd.build_fit_dataset(rs, gaia, apply_dva=True)
        gates["n"] += len(ds)
        moving = np.array([np.isfinite(gaia["pmra"][r.matched_index if r.matched_index is not None else r.nn_index]) for r in rs])
        gates["gate_no_motion"] += int((~moving).sum())
        gates["gate_id_disagree"] += int((~ds.use & moving).sum())
        msep = np.array([np.inf if r.matched_sep is None else r.matched_sep for r in rs])
        pre = ds.use.copy()
        ds.use &= msep <= max_matched_sep
        gates["gate_gaia_orphan"] += int((pre & ~ds.use).sum())
        orphans += [str(r.median.target_id) for r, b in zip(rs, pre & ~ds.use) if b]
        pre = ds.use.copy()
        ds.use &= fd.reference_ok(ds, ruwe_max)
        gates["gate_ruwe"] += int((pre & ~ds.use).sum())
        ds.save(cache / f"ds_fgs3_{prefix}.npz")
        parts.append(ds)
    joint = fd.concat_datasets(parts)
    gates["used"] = int(joint.use.sum())
    meta = dict(select=dict(counts), gates=dict(gates),
                alignment_offsets={k: list(v) for k, v in offsets.items()},
                gaia_orphan_targets=sorted(set(orphans)))
    meta_path.write_text(json.dumps(meta, indent=1))
    return joint, meta


# --- model -------------------------------------------------------------------


def orbit_jyear(ds: fd.FitDataset, tdb: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Per-orbit mean epoch [decimal Julian year], UTC-approximate or TDB."""
    orbs = np.unique(ds.orbit_id)
    out = np.empty(orbs.size)
    for i, o in enumerate(orbs):
        t = ds.time_mjd_utc[ds.orbit_id == o]
        out[i] = (float(np.mean(refframe.jyear_tdb(Time(t, format="mjd", scale="utc")))) if tdb
                  else 2000.0 + (float(np.mean(t)) - 51544.5) / 365.25)
    return orbs, out


def epoch_groups(jyear: np.ndarray, gap_days: float = EPOCH_GAP_DAYS) -> np.ndarray:
    """Cluster orbit epochs into visit-epochs (SSE groups), ascending."""
    order = np.argsort(jyear)
    g = np.empty(jyear.size, dtype=int)
    cur = 0
    g[order[0]] = 0
    for k in range(1, jyear.size):
        if (jyear[order[k]] - jyear[order[k - 1]]) * 365.25 > gap_days:
            cur += 1
        g[order[k]] = cur
    return g


def era_dataset(joint: fd.FitDataset, era: int, bounds=ERA_BOUNDS) -> fd.FitDataset:
    orbs, jy = orbit_jyear(joint)
    era_of = np.clip(np.searchsorted(np.asarray(bounds), jy, side="right") - 1, 0, len(bounds) - 2)
    keep = set(orbs[era_of == era])
    return fd.subset_dataset(joint, np.array([o in keep for o in joint.orbit_id]))


def clip_and_compact(ds: fd.FitDataset, *, nsigma: float = 4.0, drift: int = 1,
                     min_rows: int = MIN_ORBIT_ROWS) -> tuple[fd.FitDataset, np.ndarray]:
    """4-sigma clip under the era model, dropping orbits that get too thin.

    `fit_instrument` allocates plate columns for *every* orbit of the dataset,
    so an orbit emptied by the clip makes the solve rank-deficient; the
    dataset is recompacted after each pass instead (measured: 2-3 of the 89
    visits fall below the floor).  Returns (dataset, SSE group map).
    """
    cur = fd.subset_dataset(ds, ds.use)
    for _ in range(20):
        groups = epoch_groups(orbit_jyear(cur)[1])
        # one pass at a time: an orbit emptied *inside* clip_outliers would
        # make the next internal refit rank-deficient before the guard runs
        mask = fd.clip_outliers(cur, nsigma=nsigma, mask=np.ones(len(cur), bool),
                                drift=drift, ss_params=True, ss_groups=groups,
                                max_iter=1)
        keep = mask.copy()
        for o in np.unique(cur.orbit_id):
            if int((mask & (cur.orbit_id == o)).sum()) < min_rows:
                keep &= ~(cur.orbit_id == o)
        if keep.all():
            break
        cur = fd.subset_dataset(cur, keep)
    return cur, epoch_groups(orbit_jyear(cur)[1])


def fit_era(ds: fd.FitDataset, groups: np.ndarray, *, drift: int = 1, skip_cv: bool = False):
    """Joint era solve + floors + leave-one-star-out CV."""
    kw = dict(drift=drift, ss_params=True, ss_groups=groups)
    mask = np.ones(len(ds), dtype=bool)
    fit = fd.fit_instrument(ds, mask=mask, **kw)
    prop = np.array([PROPOSALS[o[:4]] for o in ds.orbit_id])
    labels, ssys, sfit = fd.sigma_sys_grouped(fit, ds, prop)
    out = dict(fit=fit, labels=labels, sigma_sys=ssys, prop=prop, groups=groups, kw=kw)
    if not skip_cv:
        cvx, cvy, sgx, sgy = fd.cross_validate_by_star(ds, errors=True, error_groups=prop, **kw)
        out.update(cvx=cvx, cvy=cvy, sgx=sgx, sgy=sgy)
    return out


def sigma_star(ds, res, ssys, labels, prop) -> np.ndarray:
    """Per-group star-level correlated term (build_fgs1r_model.py:121-141)."""
    cvx, cvy = res["cvx"], res["cvy"]
    ok = np.isfinite(cvx)
    out = np.full((labels.size, 2), np.nan)
    for i, lab in enumerate(labels):
        sel = ok & (prop == lab)
        for axis, cv in enumerate((cvx, cvy)):
            means, ns = [], []
            for s in np.unique(ds.star[sel]):
                m = sel & (ds.star == s)
                if m.sum() >= 2:
                    means.append(cv[m].mean())
                    ns.append(m.sum())
            if not means:
                continue
            v = np.var(means) - ssys[i, axis] ** 2 * np.mean(1.0 / np.asarray(ns))
            out[i, axis] = np.sqrt(max(v, 0.0))
    return out


def rms(a) -> float:
    return float(np.sqrt(np.nanmean(np.square(a))))


# --- main --------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "products/fgs3_model.npz"))
    ap.add_argument("--report", default=str(REPO / "docs/fgs3_model.md"))
    ap.add_argument("--cache", default=str(REPO / "products/cache"))
    ap.add_argument("--drift", type=int, default=1)
    ap.add_argument("--ruwe-max", type=float, default=1.4)
    ap.add_argument("--max-matched-sep", type=float, default=3.0)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()
    cache = Path(args.cache)

    joint, meta = prep(cache, max_matched_sep=args.max_matched_sep,
                       ruwe_max=args.ruwe_max, rebuild=args.rebuild)
    print("selection:", meta.get("select"))
    print("gates:", meta.get("gates"))

    n_era = len(ERA_BOUNDS) - 1
    eras, results = [], []
    for e in range(n_era):
        sub = era_dataset(joint, e)
        cur, groups = clip_and_compact(sub, drift=args.drift)
        res = fit_era(cur, groups, drift=args.drift, skip_cv=args.skip_cv)
        fit = res["fit"]
        line = (f"era {e} [{ERA_BOUNDS[e]:.4f},{ERA_BOUNDS[e+1]:.4f}): {len(cur)} rows, "
                f"{cur.n_orbits} orbits, {cur.n_stars} stars, {groups.max()+1} SSE epochs, "
                f"fit {fit.rms_mas[0]:.2f}/{fit.rms_mas[1]:.2f} mas")
        if not args.skip_cv:
            ok = np.isfinite(res["cvx"])
            chi2 = [float(np.mean((res["cvx"][ok] / res["sgx"][ok]) ** 2)),
                    float(np.mean((res["cvy"][ok] / res["sgy"][ok]) ** 2))]
            res["chi2"] = chi2
            res["cv"] = [rms(res["cvx"][ok]) * 1e3, rms(res["cvy"][ok]) * 1e3]
            line += (f", CV {res['cv'][0]:.2f}/{res['cv'][1]:.2f} mas, "
                     f"chi2red {chi2[0]:.2f}/{chi2[1]:.2f}")
            res["sigma_star"] = sigma_star(cur, res, res["sigma_sys"], res["labels"], res["prop"])
        else:
            res["sigma_star"] = np.full((res["labels"].size, 2), np.nan)
        print(line)
        eras.append(cur)
        results.append(res)

    write_products(joint, eras, results, args, meta)


def write_products(joint, eras, results, args, meta) -> None:
    """Assemble the npz contract + the human-readable report."""
    n_era = len(eras)
    sse_jyear, sse_off, sse_era = [], [], []
    coeffs = np.zeros((n_era, 2, 13))
    for e, (ds, res) in enumerate(zip(eras, results)):
        fit, groups = res["fit"], res["groups"]
        coeffs[e] = fit.coeffs
        orbs, jy_tdb = orbit_jyear(ds, tdb=True)
        for g in range(int(groups.max()) + 1):
            sel = groups == g
            rows = np.isin(ds.orbit_id, orbs[sel])
            sse_jyear.append(float(np.mean(
                refframe.jyear_tdb(Time(ds.time_mjd_utc[rows], format="mjd", scale="utc")))))
            sse_off.append(fit.ss[int(np.flatnonzero(sel)[0])])
            sse_era.append(e)
    sse_jyear = np.asarray(sse_jyear)
    sse_off = np.asarray(sse_off)
    sse_era = np.asarray(sse_era, dtype=int)
    order = np.argsort(sse_jyear)
    sse_jyear, sse_off, sse_era = sse_jyear[order], sse_off[order], sse_era[order]

    # chronological proposal labels (science.py reads sigma_star[-2:] as "most recent")
    prop_first = {}
    for ds in eras:
        for o in np.unique(ds.orbit_id):
            p = PROPOSALS[o[:4]]
            t = float(np.mean(ds.time_mjd_utc[ds.orbit_id == o]))
            prop_first[p] = min(prop_first.get(p, t), t)
    floor_labels = np.array(sorted(prop_first, key=prop_first.get))
    ssys = np.full((floor_labels.size, 2), np.nan)
    sstar = np.full((floor_labels.size, 2), np.nan)
    for res in results:
        for i, lab in enumerate(res["labels"]):
            j = int(np.flatnonzero(floor_labels == lab)[0])
            ssys[j] = res["sigma_sys"][i]
            sstar[j] = res["sigma_star"][i]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        coeffs=coeffs,
        rnorm=np.float64(fd.RNORM),
        sse_mode="interp",
        sse_epoch_jyear=sse_jyear,
        sse_offsets_deg=sse_off,
        sse_era_index=sse_era,
        ofad_era_bounds_jyear=np.asarray(ERA_BOUNDS, dtype=float),
        floor_labels=floor_labels,
        sigma_sys_arcsec=ssys,
        sigma_star_arcsec=sstar,
        n_exposures=np.int64(sum(len(d) for d in eras)),
        n_orbits=np.int64(sum(d.n_orbits for d in eras)),
        n_stars=np.int64(len(np.unique(np.concatenate([d.source_id for d in eras])))),
        fit_rms_mas=np.asarray([r["fit"].rms_mas for r in results]),
        built=str(date.today()),
        apply_dva="all proposals:True",
        gaia_release="DR4",
    )
    print(f"wrote {out}")

    lines = ["# FGS3 instrument model", "",
             f"Built by `scripts/build_fgs3_model.py` from "
             f"`data/fgs3_ltstab` ({meta.get('gates', {}).get('n', '?')} usable exposures).", ""]
    lines += ["## Selection and gates", "", "| stage | exposures |", "|---|---|"]
    for k, v in (meta.get("select") or {}).items():
        lines.append(f"| {k} | {v} |")
    for k, v in (meta.get("gates") or {}).items():
        lines.append(f"| {k} | {v} |")
    lines += ["", f"Gaia-orphan target ids dropped: {meta.get('gaia_orphan_targets')}", ""]
    lines += ["## Per-era fit", "",
              "| era | span (jyear) | rows | orbits | stars | SSE epochs | fit rms x/y (mas) | "
              "CV x/y (mas) | chi2red x/y |", "|---|---|---|---|---|---|---|---|---|"]
    for e, (ds, res) in enumerate(zip(eras, results)):
        cv = res.get("cv", [np.nan, np.nan])
        c2 = res.get("chi2", [np.nan, np.nan])
        lines.append(
            f"| {e} | {ERA_BOUNDS[e]:.4f}-{ERA_BOUNDS[e+1]:.4f} | {len(ds)} | {ds.n_orbits} | "
            f"{ds.n_stars} | {int(res['groups'].max())+1} | "
            f"{res['fit'].rms_mas[0]:.2f}/{res['fit'].rms_mas[1]:.2f} | "
            f"{cv[0]:.2f}/{cv[1]:.2f} | {c2[0]:.2f}/{c2[1]:.2f} |")
    lines += ["", "## Error floors (per proposal, within its era's joint model)", "",
              "| proposal | sigma_sys x/y (mas) | sigma_star x/y (mas) |", "|---|---|---|"]
    for i, lab in enumerate(floor_labels):
        lines.append(f"| {lab} | {ssys[i,0]*1e3:.2f}/{ssys[i,1]*1e3:.2f} | "
                     f"{sstar[i,0]*1e3:.2f}/{sstar[i,1]*1e3:.2f} |")
    lines += ["", "## Consuming this model", """
* select the OFAD era with `ofad_era_bounds_jyear`, then evaluate
  `coeffs[era]` on `fitdata.ofad_basis(x, y, rnorm)`;
* evaluate the star-selector offsets by **interpolating `sse_offsets_deg` in
  `sse_epoch_jyear` within the same era** (`sse_era_index`) and adding them to
  `geometry.params_for_epoch(3, t)`; never extrapolate a trend (the series is
  desorption-shaped, not linear) and never interpolate across an era boundary;
* de-aberrate the measured positions (`apply_dva=True`) before use;
* per-exposure error model: `sigma_sys_arcsec` of the nearest-in-time
  proposal, plus the star-level correlated term `sigma_star_arcsec` for
  multi-epoch use.
"""]
    lines += ["", "## Star-selector offset series (delta relative to the era parameter set)", "",
              "The deltas are offsets from `geometry.params_for_epoch(3, t)` and are only",
              "comparable *within* an era (each era's OFAD absorbs a different mean); the",
              "consumer must interpolate inside an era, never across an era boundary.",
              "rho_A is plate-degenerate at the constant level (median adjacent step",
              "1.8e-4 deg), so only its epoch-to-epoch structure is meaningful.", "",
              "| epoch (jyear TDB) | era | d_rho_A (deg) | d_kappa_A (deg) | abs rho_A | abs kappa_A |",
              "|---|---|---|---|---|---|"]
    for t, off, e in zip(sse_jyear, sse_off, sse_era):
        p = geometry.params_for_epoch(3, float(t))
        lines.append(f"| {t:.4f} | {e} | {off[0]:+.6f} | {off[1]:+.6f} | "
                     f"{p.theta_a_dev_deg + off[0]:.6f} | {p.theta_a_offset_deg + off[1]:+.6f} |")
    rho = np.array([geometry.params_for_epoch(3, float(t)).theta_a_dev_deg + o[0]
                    for t, o in zip(sse_jyear, sse_off)])
    kap = np.array([geometry.params_for_epoch(3, float(t)).theta_a_offset_deg + o[1]
                    for t, o in zip(sse_jyear, sse_off)])
    i = int(np.searchsorted(sse_jyear, geometry.EPOCH_PMDB_JYEAR))
    same = sse_era[1:] == sse_era[:-1]
    lines += ["", "### The provisional 1997.0 parameter-set switch", "",
              f"* absolute kappa_A across the switch: {kap[i-1]:+.5f} -> {kap[i]:+.5f} deg, "
              f"step {kap[i]-kap[i-1]:+.5f} -- **continuous**, versus the {geometry.PMDB_MARCH_2000[3].theta_a_offset_deg - geometry.POST_1993_OFAD[3].theta_a_offset_deg:+.5f} deg "
              f"constant jump it absorbs and a median within-era adjacent step of "
              f"{np.median(np.abs(np.diff(kap)[same])):.5f} deg.  The fitted offsets swallow the "
              "switch essentially exactly, i.e. the physical kappa_A does *not* step at 1997.0.",
              f"* absolute rho_A steps {rho[i]-rho[i-1]:+.5f} deg there -- but rho_A is "
              f"plate-degenerate (median within-era adjacent step {np.median(np.abs(np.diff(rho)[same])):.5f} deg, "
              "much smaller), so the fit has no leverage on its constant and the step is the "
              "parameter-set difference passing straight through, not a measurement.",
              f"* ranges vs McA02 (Figs 3-6): absolute kappa_A {kap.min():+.5f}..{kap.max():+.5f} deg "
              f"(McA02 -0.60..-0.68); absolute rho_A {rho[sse_jyear >= 1997].min():.5f}.."
              f"{rho[sse_jyear >= 1997].max():.5f} deg after the switch (McA02 6.903-6.909), "
              f"{rho[sse_jyear < 1997].min():.5f}..{rho[sse_jyear < 1997].max():.5f} before it "
              "(offset by the constant, per the degeneracy above).",
              "* the series is **not linear** (the desorption-like shape McA02 reports), hence `sse_mode='interp'`.", ""]
    Path(args.report).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
