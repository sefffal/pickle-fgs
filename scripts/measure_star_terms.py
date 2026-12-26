#!/usr/bin/env python
"""How FGS1r's measured positions depend on a star's colour and brightness (spec/05 (e)).

Every field's reference exposures are solved with the standard recipe plus four free numbers:
a colour and a brightness coefficient per axis (picklefgs.latcol.StarTerms).  One field hardly
constrains them; the information of all fields is added up.  Errors come from resampling whole
fields.  Science targets are left out, so their parallaxes remain an independent test.

Writes products/fgs1r_star_terms.json.

    python scripts/measure_star_terms.py [--jobs N]      # about a minute on 6 cores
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

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import held_out_stars as hs  # noqa: E402
import reduce_field as rf  # noqa: E402
from picklefgs import duplicity, fgs1r_select, science, standard  # noqa: E402
from picklefgs import jointplates as jp  # noqa: E402
from picklefgs.crossmatch import load_gaia_catalog  # noqa: E402
from picklefgs.latcol import StarTerms  # noqa: E402

FREE_MAS = 10.0  #: width of the prior on the coefficients in one field
MIN_EXPOSURES = 12


def information(slug: str) -> list[tuple]:
    """(field, era, normal matrix, right-hand side, exposures) of the four coefficients, x first."""
    warnings.simplefilter("ignore")
    gaia = load_gaia_catalog(rf.gaia_path(slug))
    known = next(t["identities"] for t in rf.load_targets().values() if t["field"] == slug)
    vetting, shape = json.loads(fgs1r_select.VETTING.read_text()), jp.PlateShape.load(fgs1r_select.plate_shape_path())
    unit, out = StarTerms(np.zeros((2, 2)), np.zeros((2, 2, 2))), []
    for era, exps in hs.fields_of(slug):
        if len(exps) < MIN_EXPOSURES:
            continue
        try:
            f = science.reduce_field(exps, gaia, fgs1r_select.load(), drift=1, ruwe_max=standard.RUWE_MAX, clip_nsigma=None,
                                     star_offset_prior_mas=standard.OFFSET_PRIOR_MAS, keep_pairs=True, drop_thin_orbits=True,
                                     identities=known)
            joint = hs.solve(f, star_terms=None, season_widths=False)[1]  # measured later, with these terms removed
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        sy = jp._System(f, 3.0, None, shape, unit)
        prior = sy.star_priors(standard.OFFSET_PRIOR_MAS, duplicity.loose_priors(sy.sid, vetting)[0])
        good = ~np.isin(sy.rows, joint.bad_rows) & ~np.isin(f.ds.orbit_id[sy.rows], joint.rejected_orbits)
        sigma, local, wide = sy.widths(joint.hyper, prior)
        n = sy.term_rows.shape[2]
        sy.ag = np.concatenate([sy.ag, -sy._pad(sy.term_rows)], 2)
        sy.ng += n
        w, wl, li, k, s = sy.factor(sigma, local, np.concatenate([wide, np.full(n, FREE_MAS)]), good)
        si = np.linalg.inv(s)
        best = sy._means(sy.y, w, wl, li, k, si)[1][-n:]
        inverse = np.linalg.inv(si[-n:, -n:])
        out.append((slug, era, inverse - np.eye(n) / FREE_MAS**2, inverse @ best, int(good.sum())))
    return out


def combine(parts: list[tuple], n_boot: int = 1000):
    """Coefficients (2 axes, 2 terms), their covariance per axis, gain in ln L."""
    a, v = np.array([p[2] for p in parts]), np.array([p[3] for p in parts])
    name = np.array([p[0] for p in parts])
    rows = [np.flatnonzero(name == f) for f in np.unique(name)]
    best, rng, boot = np.linalg.solve(a.sum(0), v.sum(0)), np.random.default_rng(0), []
    for _ in range(n_boot):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        boot.append(np.linalg.solve(a[i].sum(0), v[i].sum(0)))
    c = np.cov(np.array(boot).T)
    return best.reshape(2, 2), np.stack([c[:2, :2], c[2:, 2:]]), 0.5 * float(v.sum(0) @ best)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=6)
    jobs = ap.parse_args().jobs
    slugs = sorted({t["field"] for t in rf.load_targets().values() if rf.raw_dir(t["field"]).is_dir() and rf.gaia_path(t["field"]).is_file()})
    with ProcessPoolExecutor(jobs) as pool:
        parts = [p for v in pool.map(information, slugs) for p in v]
    out = {}
    for era in ("before 2009", "after 2009", "all"):
        some = [p for p in parts if era in ("all", p[1])]
        b, c, gain = combine(some)
        e = np.sqrt(np.stack([np.diag(q) for q in c]))
        out[era] = dict(coef=b.round(4).tolist(), sigma=e.round(4).tolist(), n_exposures=sum(p[4] for p in some),
                        n_fields=len({p[0] for p in some}), gain_lnl=round(gain, 1))
        print(f"{era:12s} colour x {b[0, 0]:+.2f} +- {e[0, 0]:.2f}, y {b[1, 0]:+.2f} +- {e[1, 0]:.2f} mas/mag;  "
              f"faintness x {b[0, 1]:+.3f} +- {e[0, 1]:.3f}, y {b[1, 1]:+.3f} +- {e[1, 1]:.3f} mas at G 14;  "
              f"ln L +{gain:.1f}, {out[era]['n_exposures']} exposures")
    old = json.loads((REPO / "products/latcol.json").read_text())  # scripts/build_lateral_color.py
    fgs1r_select.STAR_TERMS.write_text(json.dumps(dict(
        coef=b.tolist(), cov=c.tolist(), pivot_mag=StarTerms.pivot_mag, sd_f5nd_mas_per_mag=old["sigma_f5nd_mas_per_mag"],
        terms=["Gaia BP-RP minus pivot [mag]", "10^(0.4 (min(G, 15) - 14))"], axes=["x", "y"],
        convention="measured = true + coef @ terms, ideal frame, mas", by_era=out), indent=1) + "\n")


if __name__ == "__main__":
    main()
