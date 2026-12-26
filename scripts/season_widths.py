#!/usr/bin/env python
"""How much of a star's error is common to all orbits of a season (spec/06 §5).

Two widths: ``season``, by which a star is displaced on the detector throughout one season
[mas], and ``season_shape``, by which the field's scale and shear change from season to season
[mas/100"].  Only a field that returns to a roll angle can measure them, and most do so once or
twice.  So the reduction needs to know what is usual: a log-normal distribution over fields per
width, fitted here to all fields together.

For every field the likelihood is tabulated on a grid of the two widths, all others refitted at each
point; the distributions are those that make the tables most probable.  Science targets are left
out: they carry no information about these widths, and an orbit cannot be taken for one.

Writes products/fgs1r_season_widths.json.

    python scripts/season_widths.py [--jobs N]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import RectBivariateSpline  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import held_out_stars as hs  # noqa: E402
import reduce_field as rf  # noqa: E402
from picklefgs import duplicity, fgs1r_select, science, standard  # noqa: E402
from picklefgs import jointplates as jp  # noqa: E402
from picklefgs.crossmatch import load_gaia_catalog  # noqa: E402
from picklefgs.latcol import StarTerms  # noqa: E402

GRID = {"season": np.array([0.03, 0.2, 0.4, 0.6, 0.85, 1.2, 1.7, 2.6, 4.5]),
        "season_shape": np.array([0.01, 0.1, 0.2, 0.35, 0.55, 0.85, 1.4, 2.5])}
FIXED = 0.02  #: how tightly a width is held at a grid point, in ln
MIN_SD = 0.25  #: the scatter from field to field is not taken to be smaller than this, in ln


def table(slug: str) -> list[dict]:
    """ln L of a field on the grid, one entry per side of the 2009 realignment."""
    warnings.simplefilter("ignore")
    gaia, out = load_gaia_catalog(rf.gaia_path(slug)), []
    known = next(t["identities"] for t in rf.load_targets().values() if t["field"] == slug)
    vetting, shape = json.loads(fgs1r_select.VETTING.read_text()), jp.PlateShape.load(fgs1r_select.plate_shape_path())
    for era, exps in hs.fields_of(slug):
        try:
            f = science.reduce_field(exps, gaia, fgs1r_select.load(), drift=1, ruwe_max=standard.RUWE_MAX, clip_nsigma=None,
                                     star_offset_prior_mas=standard.OFFSET_PRIOR_MAS, keep_pairs=True, drop_thin_orbits=True,
                                     identities=known)
            joint = hs.solve(f, season_widths=False)[1]
        except (ValueError, RuntimeError, np.linalg.LinAlgError, IndexError):
            continue
        sy = jp._System(f, 3.0, None, shape, StarTerms.load(fgs1r_select.STAR_TERMS), jp.SeasonWidths({}, {}))
        out_orbit = np.isin(f.ds.orbit_id[sy.rows], joint.rejected_orbits)
        if sy.season.max() == sy.fam.max():  # no roll angle was used twice: nothing to compare
            continue
        prior = sy.star_priors(standard.OFFSET_PRIOR_MAS, duplicity.loose_priors(sy.sid, vetting)[0])
        good = ~np.isin(sy.rows, joint.bad_rows) & ~out_orbit
        a, b = GRID["season"], GRID["season_shape"]
        lnl, h0 = np.empty((a.size, b.size)), {**joint.hyper}
        for i, x in enumerate(a):
            h = h0
            for k, y in enumerate(b):
                sy.season_widths = jp.SeasonWidths({"season": np.log(x), "season_shape": np.log(y)}, {"season": FIXED, "season_shape": FIXED})
                h = sy.fit(prior, good, {**h, "season": x, "season_shape": y})
                h = {**h, "season": x, "season_shape": y}
                lnl[i, k] = sy.loglike(h, prior, good) - 0.5 * sum(
                    ((np.log(v) - np.log(2.0)) / 3.0) ** 2 for q, v in h.items() if q in jp.HYPER)
                if k == 0:
                    h0 = h
        out.append(dict(field=slug, era=era, n_orbits=sy.no, n_seasons=int(sy.season.max()) + 1, n_families=sy.nf, n_stars=sy.ns, lnl=lnl))
    return out


def fine(tables: list[dict], n: int = 90):
    """The tables on a fine grid in ln(width); below the coarse grid they are flat."""
    a, b = (np.log(GRID[k]) for k in ("season", "season_shape"))
    u, v = np.linspace(a[0], a[-1], n), np.linspace(b[0], b[-1], n)
    return u, v, np.array([RectBivariateSpline(a, b, t["lnl"] - t["lnl"].max(), kx=2, ky=2)(u, v) for t in tables])


def population(tables: list[dict]):
    """({name: (mean, sd)} in ln, ln evidence relative to widths of zero)."""
    u, v, lnl = fine(tables)

    def weight(x, mean, sd):
        w = np.exp(-0.5 * ((x - mean) / sd) ** 2)
        w = w / (sd * np.sqrt(2 * np.pi)) * (x[1] - x[0])
        w[0] += norm.cdf((x[0] - mean) / sd)  # everything narrower counts as zero
        return w

    def cost(p):
        w = weight(u, p[0], np.exp(p[1]))[:, None] * weight(v, p[2], np.exp(p[3]))
        return -np.sum(np.log(np.einsum("tij,ij->t", np.exp(lnl), w) + 1e-300))
    low = np.log(MIN_SD)
    best = min((minimize(cost, [m, s, q, s], method="L-BFGS-B", bounds=[(-3.5, 1.5), (low, 1.0), (-4.6, 0.9), (low, 1.0)])
                for m in (-1.0, 0.0) for q in (-2.0, -1.0) for s in (-0.7, 0.0)), key=lambda r: r.fun)
    p = best.x
    return dict(season=(p[0], np.exp(p[1])), season_shape=(p[2], np.exp(p[3]))), float(-best.fun - lnl[:, 0, 0].sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=6)
    jobs = ap.parse_args().jobs
    slugs = sorted({t["field"] for t in rf.load_targets().values() if rf.raw_dir(t["field"]).is_dir() and rf.gaia_path(t["field"]).is_file()})
    with ProcessPoolExecutor(jobs) as pool:
        tables = [t for v in pool.map(table, slugs) for t in v]
    out = {}
    for era in ("before 2009", "after 2009", "all"):
        some = [t for t in tables if era in ("all", t["era"])]
        w, gain = population(some)
        out[era] = dict(n_fields=len(some), gain_lnl=round(gain, 1), **{k: dict(ln_mean=round(m, 4), ln_sd=round(s, 4)) for k, (m, s) in w.items()})
        print(f"{era:12s} {len(some):3d} fields  ln evidence {gain:+.1f}  " + "  ".join(
            f"{k} {np.exp(m):.2f} (x/ {np.exp(s):.2f})" for k, (m, s) in w.items()))
    fgs1r_select.SEASON_WIDTHS.write_text(json.dumps(dict(
        widths={k: out["all"][k] for k in jp.SEASON_HYPER}, units=dict(season="mas", season_shape="mas per 100 arcsec"),
        convention="log-normal over fields: mean and scatter of ln(width)", by_era=out,
        fields=[{k: v if k != "lnl" else (v - v[0, 0]).round(2).tolist() for k, v in t.items()} for t in tables],
        grid={k: v.tolist() for k, v in GRID.items()}), indent=1) + "\n")


if __name__ == "__main__":
    main()
