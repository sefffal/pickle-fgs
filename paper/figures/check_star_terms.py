"""Numbers quoted in Section 5 on the colour and brightness terms and on the numerical origin; draws nothing.

    python paper/figures/check_star_terms.py [slug ...]     # about seven minutes for the 61 comparison stars
    python paper/figures/check_star_terms.py --origin ru_peg

Reduces the stars of validation/summary.json with and without the terms and compares their parallaxes with Gaia.
Without the terms the cross-filter model is refitted from samples that keep their brightness shift.
"""

from style import *

import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import build_crossfilter_wedge as bw
import reduce_field as rf
from picklefgs import crossfilter, standard
from picklefgs.latcol import StarTerms
from picklefgs.science import census_field

LOAD_TERMS, LOAD_WEDGE = StarTerms.load.__func__, crossfilter.WedgeModel.load.__func__
RAW = REPO / "data/cross_filter/raw/mastDownload/HST"


def no_terms(cls, path):
    t = LOAD_TERMS(cls, path)
    return StarTerms(0 * t.coef, 0 * t.cov, t.pivot_mag, t.sd_f5nd)


def both(job):
    """(parallax, error, Gaia, error, seen through F5ND) with and without the terms."""
    slug, wedge = job
    warnings.simplefilter("ignore")
    target, out = rf.load_targets()[slug], []
    for on in (True, False):
        StarTerms.load = classmethod(LOAD_TERMS if on else no_terms)
        crossfilter.WedgeModel.load = classmethod(LOAD_WEDGE if on else lambda cls, path: wedge)
        red, row = rf.reduce_entry(target)
        m = red.product.meta
        f5nd = (red.field.filter[red.field.role == "target"] == "F5ND").any()
        out.append((m["plx_check_mas"], m["plx_check_sigma"], row["parallax"], row["parallax_error"], f5nd))
    return out


def origin(slug):
    warnings.simplefilter("ignore")
    original, shift = standard.reduce_target, {}
    standard.reduce_target = lambda e, g, truth, **kw: original(e, g, {k: v + shift.get(k, 0.0) for k, v in truth.items()}, **kw)
    out = []
    for d in ({}, dict(parallax=20.0, pmra=10.0, pmdec=-10.0, ra=30 / 3.6e6, dec=-30 / 3.6e6)):
        shift.clear()
        shift.update(d)
        out.append(rf.reduce_entry(rf.load_targets()[slug])[0].product.meta["plx_check_mas"])
    print(f"{slug}: parallax {out[0]:.4f} mas from Gaia's path, {out[1]:.4f} from the shifted one, difference {out[1] - out[0]:+.4f}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--origin" in sys.argv:
        return [origin(s) for s in args or ["ru_peg"]]
    names = {s["name"] for s in json.loads((REPO / "validation/summary.json").read_text())["sample"]}
    slugs = args or [s for s, t in rf.load_targets().items() if t["name"] in names]
    samples = [s for s in crossfilter.measure_wedge_blocks(census_field(RAW, set()), drift_deg=1)
               if s.targname not in bw.COLOR_EXTREMES and s.t_mjd_utc <= bw.T_MAX_MJD]
    wedge = crossfilter.fit_wedge_model(samples, terms_x=("1", "x"), terms_y=("1", "x"))
    with ProcessPoolExecutor(2) as pool:
        v = np.array(list(pool.map(both, [(s, wedge) for s in slugs])), float)
    for k, name in ((1, "without the terms"), (0, "with the terms")):
        p, e, g, eg, nd = v[:, k].T
        z, nd = (p - g) / np.hypot(e, eg), nd > 0
        print(f"{name}: {len(z)} stars, scatter of z {z.std(ddof=1):.2f}, mean z F5ND {z[nd].mean():+.2f} ({nd.sum()}), F583W {z[~nd].mean():+.2f} "
              f"({(~nd).sum()}), rms difference {np.sqrt(np.mean((p - g) ** 2)):.2f} mas")


if __name__ == "__main__":
    main()
