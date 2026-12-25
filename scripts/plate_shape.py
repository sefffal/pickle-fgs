"""Scale, plus and cross terms of the FGS1r field, from the M35 calibration orbits.

The frozen model leaves these three linear terms free (every calibration orbit had its
own plate), so a science field must supply them.  With five references that is what
limits the frame.  The M35 orbits measure them to ~0.4 mas/100" each, with ~30 stars:

    each term = value + rate * (t - 2004.0), + orbit-to-orbit scatter

Writes products/fgs1r_plate_shape.json.  Run after scripts/build_fgs1r_model.py, whose
cached datasets it reads (rebuilt from the raw data if absent):

    python scripts/plate_shape.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import build_fgs1r_model as bm  # noqa: E402
from picklefgs import fgs1r_select as fs  # noqa: E402
from picklefgs import jointplates as jp  # noqa: E402
from picklefgs import science as sc  # noqa: E402

TERMS = ("scale", "plus", "cross")


def m35_orbits(cache: Path) -> list[dict]:
    """Affine + quadratic drift per axis of every calibration orbit, frozen terms removed."""
    model, out = fs.load(), []
    for name in bm.PROPOSALS:
        ds = bm.prep_proposal(name, cache)
        frozen = sc.frozen_field_terms(ds, model, np.ones(len(ds), bool))
        for o in np.unique(ds.orbit[ds.use]):
            i = np.flatnonzero(ds.use & (ds.orbit == o))
            if i.size < 12:
                continue
            xy = np.stack([ds.x[i], ds.y[i]], 1)
            z = (np.stack([ds.xi[i], ds.eta[i]], 1) - frozen[i] - xy) / sc.MAS
            u = (xy - xy.mean(0)) / 100.0
            t = (ds.time_mjd_utc[i] - ds.time_mjd_utc[i].mean()) * 144.0
            a = np.stack([np.ones_like(t), u[:, 0], u[:, 1], t, t**2], 1)
            n = np.linalg.inv(a.T @ a)
            c = n @ a.T @ z  # (5, 2)
            s = np.sqrt(((z - a @ c) ** 2).sum(0) / (i.size - 5))
            (xx, yx), (xy_, yy) = c[1], c[2]
            diag = 0.5 * np.hypot(s[0] * np.sqrt(n[1, 1]), s[1] * np.sqrt(n[2, 2]))
            out.append(dict(
                proposal=name, orbit=str(ds.orbit_id[i[0]]), n=int(i.size),
                jyear=2000.0 + (float(ds.time_mjd_utc[i].mean()) - 51544.5) / 365.25,
                value=[0.5 * (xx + yy), 0.5 * (xx - yy), 0.5 * (xy_ + yx)],
                sigma=[diag, diag, 0.5 * np.hypot(s[0] * np.sqrt(n[2, 2]), s[1] * np.sqrt(n[1, 1]))]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=REPO / "products/cache")
    orb = m35_orbits(ap.parse_args().cache)
    t, v, e = (np.array([o[k] for o in orb]) for k in ("jyear", "value", "sigma"))
    ps = jp.fit_plate_shape(t, v, e)
    print(f"M35: {len(orb)} orbits, {t.min():.1f}-{t.max():.1f}")
    for k, n in enumerate(TERMS):
        print(f"  {n:6s} {ps.value[k]:+8.2f} {ps.rate_per_yr[k]:+.3f}/yr, orbit scatter {ps.sd[k]:.2f} mas/100\"")
    fs.PLATE_SHAPE.write_text(json.dumps(dict(
        value=ps.value.tolist(), rate_per_yr=ps.rate_per_yr.tolist(), sd=ps.sd.tolist(), epoch_jyear=ps.epoch_jyear,
        terms=TERMS, units="mas per 100 arcsec, per year", model=fs.path().name, model_sha256=fs.sha256(fs.path()),
        valid_jyear=[float(t.min()), float(t.max())], n_orbits=len(orb)), indent=1) + "\n")


if __name__ == "__main__":
    main()
