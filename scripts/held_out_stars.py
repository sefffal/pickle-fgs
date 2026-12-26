#!/usr/bin/env python
"""Are the stated position errors right?  Every reference star, solved as if it were the target.

A reference is taken out of the frame and located with the standard recipe; its mean offset
from its Gaia DR4 place is compared with the error expected of it, separately before and after the
January 2009 realignment.  The expected error is the stated one, Gaia's, and the 0.7 mas by which stars
are off their Gaia places anyway (scripts/noise_widths.py): that belongs to the star, not to its
FGS position.  Two numbers per sample:

error scale   the factor by which these errors should grow (1 = right)
beyond 90%    the fraction of stars outside their own 90% limit (should be 0.10)

The epochs themselves are tested in two parts, because an orbit shows in the difference between
seasons and the mean offset above hardly depends on it:

between seasons   chi2 per degree of freedom of the season means at one roll angle, about their mean
within seasons    the same of the epochs about their season mean; and by how much they really
                  scatter there, next to the scatter that is stated

A star's own mis-locked exposures are removed first, while it still is a reference: the
mis-lock search never uses the target's position, so it could not find them afterwards.
Not scored: probable pairs, stars with Gaia RUWE > 1.4 or no single-star solution, and
offsets known to worse than 30 mas.

    python scripts/held_out_stars.py [field ...] [--jobs N]    # default: every field on disk
    python scripts/held_out_stars.py --no-season-errors --out other.json    # what the season-level errors change

Writes validation/held_out_stars.json.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import reduce_field as rf  # noqa: E402
from picklefgs import duplicity, fgs1r_select, science, standard  # noqa: E402
from picklefgs import jointplates as jp  # noqa: E402
from picklefgs.crossmatch import load_gaia_catalog  # noqa: E402
from picklefgs.latcol import StarTerms  # noqa: E402

OUT = REPO / "validation/held_out_stars.json"
MIN_EXPOSURES, MAX_SIGMA_MAS, RUWE_MAX = 5, 30.0, 1.4


def solve(field, star_terms=False, widths=None):
    """The standard recipe without the target's own jitter, which needs a science target.
    ``star_terms``: False for the default calibration, None for no correction.
    ``widths``: :class:`picklefgs.jointplates.NoiseWidths`; None for the default."""
    if widths is None:
        widths = jp.NoiseWidths.load(fgs1r_select.NOISE_WIDTHS)
    if star_terms is False:
        star_terms = StarTerms.load(fgs1r_select.STAR_TERMS)
    vetting = json.loads(fgs1r_select.VETTING.read_text())
    loose, _ = duplicity.loose_priors(jp._System(field, 3.0).sid, vetting)
    return jp.solve_joint_plates(
        field, max_bad=3, star_priors=loose, plate_shape=jp.PlateShape.load(fgs1r_select.plate_shape_path()),
        target_static=True, thorough=True, star_terms=star_terms, widths=widths)


def epochs(r: np.ndarray, c: np.ndarray, jyear: np.ndarray, family: np.ndarray) -> dict:
    """How a star's epochs scatter within its seasons and between them, about one free place
    per roll family; ``r``, ``c``: residuals and covariance in the detector frame [mas]."""
    lab, m = jp.seasons(jyear, family), jyear.size
    chi2_in, dof_in = jp.season_chi2(r, c, lab)
    x = np.kron((family[:, None] == np.unique(family)).astype(float), np.eye(2))
    ci = np.linalg.inv(c)
    e = r - x @ np.linalg.solve(x.T @ ci @ x, x.T @ ci @ r)
    chi2, dof = float(e @ ci @ e), 2 * m - x.shape[1]
    out = dict(chi2_between=chi2 - chi2_in, dof_between=dof - dof_in, chi2_within=chi2_in, dof_within=dof_in)
    p = np.eye(2 * m) - np.kron((lab[:, None] == lab) / np.bincount(lab)[lab], np.eye(2))  # minus the season mean
    return dict(out, ss_within=float(np.sum((p @ r) ** 2)), ss_stated=float(np.trace(p @ c @ p.T)))


def held_out(field, sid: int, widths=None):
    """Sky residuals [mas] of one reference from its Gaia place, their covariance, the solve,
    and :func:`epochs`."""
    ds, mas = field.ds, science.MAS
    star = (ds.source_id == sid) & (field.role == "ref") & ds.use
    truth = np.stack([ds.xi, ds.eta], 1) + science.frozen_field_terms(ds, field.model, np.ones(len(ds), bool))
    role = np.where(star, "target", np.where(field.role == "target", "ignored", field.role)).astype("<U16")
    f, j = solve(dataclasses.replace(field, ds=dataclasses.replace(ds, use=ds.use & ~star), role=role),
                 widths=widths)
    m = j.orbit_index.size
    r, t = np.empty(2 * m), np.zeros((2 * m, 2 * m))
    for k, o in enumerate(j.orbit_index):
        i = np.flatnonzero((ds.orbit == o) & (f.role == "target"))
        r[2 * k:2 * k + 2] = (j.xi[k] - truth[i].mean(0)) / mas
        one = np.arange(len(ds)) == i[0]
        t[2 * k:2 * k + 2, 2 * k:2 * k + 2] = np.linalg.inv(
            science._sky_offset_jacobian(ds, one, field.ra_v1, field.dec_v1, field.roll_v3)[0])
    year = jp._jyear([ds.time_mjd_utc[ds.orbit == o].mean() for o in j.orbit_index])
    fam = np.array([j.family[ds.orbit == o][0] for o in j.orbit_index])
    return t @ r, t @ (j.cov / mas**2) @ t.T, j, epochs(r, j.cov / mas**2, year, fam)


def gaia_cov(row: dict, dt: np.ndarray, catalogue_mas: float = 0.0) -> np.ndarray:
    """Gaia's position and motion errors at the epochs (the motion term dominates), and the
    offset that a star has from its Gaia place beyond them (NoiseWidths.catalogue_mas)."""
    b = np.zeros((2 * dt.size, 4))
    b[0::2, 0], b[1::2, 1] = row["ra_error"], row["dec_error"]
    b[0::2, 2], b[1::2, 3] = row["pmra_error"] * dt, row["pmdec_error"] * dt
    return b @ b.T + catalogue_mas**2 * np.kron(np.ones((dt.size, dt.size)), np.eye(2))


def fields_of(slug: str) -> list[tuple[str, list]]:
    """(era, exposures) of a field, without its science targets and the exposures its settings drop."""
    exps = [e for e in rf.census(slug) if e.filter == "F583W"]
    for t in (t for t in rf.load_targets().values() if t["field"] == slug):
        names = {*t["targnames"], *t["other_targnames"]}
        bad = tuple(p.lower() for p in t["settings"].get("drop_exposures", ()))
        exps = [e for e in exps if e.targname not in names and not (bad and e.median.rootname.lower().startswith(bad))]
    late = [e.median.time.utc.jyear > fgs1r_select.REALIGNMENT_JYEAR for e in exps]
    return [(name, [dataclasses.replace(e, role="ref") for e, x in zip(exps, late) if x == k])
            for name, k in (("before 2009", False), ("after 2009", True))]


def run(slug: str, widths=None) -> list[dict]:
    warnings.simplefilter("ignore")
    widths = widths or jp.NoiseWidths.load(fgs1r_select.NOISE_WIDTHS)
    gaia = load_gaia_catalog(rf.gaia_path(slug))
    from astropy.table import Table

    tab, out = Table.read(rf.gaia_path(slug)), []
    vetting = json.loads(fgs1r_select.VETTING.read_text())
    known = next((t["identities"] for t in rf.load_targets().values() if t["field"] == slug), {})  # none: a calibration field
    for era, exps in fields_of(slug):
        if not exps:
            continue
        try:
            field = science.reduce_field(exps, gaia, fgs1r_select.load(), drift=1, ruwe_max=standard.RUWE_MAX,
                                         clip_nsigma=None, star_offset_prior_mas=standard.OFFSET_PRIOR_MAS, keep_pairs=True,
                                         drop_thin_orbits=True, identities=known)
            bad = solve(field, widths=widths)[1].bad_rows
        except Exception as exc:  # noqa: BLE001 -- a survey: record it and go on
            out.append(dict(field=slug, era=era, error=f"{type(exc).__name__}: {exc}"))
            continue
        use = field.ds.use.copy()
        use[bad] = False
        field = dataclasses.replace(field, ds=dataclasses.replace(field.ds, use=use))
        ids, n = np.unique(field.ds.source_id[use & (field.role == "ref")], return_counts=True)
        for sid in ids[n >= MIN_EXPOSURES] if ids.size >= 4 else ():
            i = int(np.flatnonzero(gaia["source_id"] == sid)[0])
            rec = dict(field=slug, era=era, source_id=str(sid), ruwe=float(gaia["ruwe"][i]),
                       double=bool(duplicity.loose_priors([sid], vetting)[0]))
            try:
                r, c, j, scatter = held_out(field, sid, widths)
                t = [field.ds.time_mjd_utc[field.ds.orbit == o].mean() for o in j.orbit_index]
                row = {k: float(tab[k][i]) for k in ("ra_error", "dec_error", "pmra_error", "pmdec_error")}
                ci = np.linalg.inv(c + gaia_cov(row, jp._jyear(t) - float(tab["ref_epoch"][i]), widths.catalogue_mas))
                d = np.tile(np.eye(2), (len(t), 1))
                f = np.linalg.inv(d.T @ ci @ d)
                mu = f @ d.T @ ci @ r
                rec.update(offset_mas=mu.tolist(), sigma_mas=np.sqrt(np.diag(f)).tolist(), n_orbits=len(t),
                           n_ref=int(j.offset_source_id.size), q=float(mu @ np.linalg.solve(f, mu)) / 2, **scatter)
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {exc}"
            out.append(rec)
    return out


def summary(recs: list[dict]) -> dict:
    s = [r for r in recs if "q" in r and not r["double"] and r["ruwe"] <= RUWE_MAX and max(r["sigma_mas"]) < MAX_SIGMA_MAS]
    if not s:
        return {}
    q, off, sig = (np.array([r[k] for r in s]) for k in ("q", "offset_mas", "sigma_mas"))
    t = {k: sum(r[k] for r in s) for k in ("chi2_between", "dof_between", "chi2_within", "dof_within", "ss_within", "ss_stated")}
    return dict(n=len(s), n_fields=len({r["field"] for r in s}), expected_mas=float(np.sqrt(np.mean(sig**2))),
                rms_miss_mas=float(np.sqrt(np.mean(off**2))), error_scale=float(np.sqrt(q.mean())),
                beyond_90=float((q > np.log(10.0)).mean()), largest_sigma=float(np.sqrt(2 * q.max())),
                between_seasons=t["chi2_between"] / t["dof_between"], dof_between=t["dof_between"],
                within_seasons=t["chi2_within"] / t["dof_within"], dof_within=t["dof_within"],
                scatter_within_mas=float(np.sqrt(t["ss_within"] / t["dof_within"])),
                stated_within_mas=float(np.sqrt(t["ss_stated"] / t["dof_within"])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("field", nargs="*")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-season-errors", action="store_true")
    args = ap.parse_args()
    fields = args.field or sorted(p.name for p in (REPO / "data/raw").iterdir() if rf.gaia_path(p.name).is_file())
    widths = jp.NoiseWidths.load(fgs1r_select.NOISE_WIDTHS)
    if args.no_season_errors:
        widths = widths.without_seasons()
    done = {}
    for _ in range(4):  # Apple's BLAS now and then kills a worker; no result is affected
        left = [f for f in fields if f not in done]
        try:
            with ProcessPoolExecutor(args.jobs) as pool:
                for f, v in zip(left, pool.map(partial(run, widths=widths), left)):
                    done[f] = v
            break
        except BrokenProcessPool:
            print(f"a worker process died; repeating what is left after {len(done)} fields", flush=True)
    else:
        raise SystemExit("workers keep dying; try --jobs 1")
    recs = [r for f in fields for r in done[f]]
    out = dict(summary={era: summary([r for r in recs if r["era"] == era]) for era in ("before 2009", "after 2009")}, stars=recs)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for era, s in out["summary"].items():
        print(era, " ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
    for r in recs:
        if "error" in r:
            print("  failed:", r["field"], r["era"], r.get("source_id", ""), r["error"][:100])


if __name__ == "__main__":
    main()
