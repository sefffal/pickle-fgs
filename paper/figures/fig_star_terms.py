"""Where FGS1r measures a star depends slightly on its colour and brightness.

The estimator of scripts/measure_star_terms.py, with the two smooth terms per axis replaced by one free offset per bin
of colour and one per bin of magnitude, all fitted together to the reference stars of all target fields.  Errors: resampling
of whole fields.  Lines: the adopted terms (products/fgs1r_star_terms.json).

    python paper/figures/fig_star_terms.py [--recompute]    # about four minutes; else figures/data/star_terms.npz
"""

from style import *

from concurrent.futures import ProcessPoolExecutor

import measure_star_terms as mst
import reduce_field as rf
from picklefgs import fgs1r_select
from picklefgs.crossmatch import load_gaia_catalog
from picklefgs.latcol import FAINTEST_G, StarTerms

COLOR = np.array([-0.5, 0.6, 0.75, 0.9, 1.05, 1.25, 1.6, 4.0])  # edges, BP-RP
MAG = np.array([5.0, 11.0, 12.0, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 18.0])  # edges, G
NC, NG = COLOR.size - 1, MAG.size - 1
CACHE = HERE / "data/star_terms.npz"


class Bins:
    """Stands in for StarTerms: one column per bin."""

    def __init__(self, *_):
        self.coef = np.zeros((2, NC + NG))

    def values(self, bp_rp, g):
        c, m = np.nan_to_num(bp_rp, nan=0.9), np.nan_to_num(g, nan=14.0)
        return np.concatenate([np.eye(NC)[np.clip(np.digitize(c, COLOR) - 1, 0, NC - 1)],
                               np.eye(NG)[np.clip(np.digitize(m, MAG) - 1, 0, NG - 1)]], 1)


def information(slug):
    mst.StarTerms = Bins
    return mst.information(slug)


def stars(slug):
    """(BP-RP, G) of every reference exposure, for the mean of each bin."""
    known = next(t["identities"] for t in rf.load_targets().values() if t["field"] == slug)
    gaia = load_gaia_catalog(rf.gaia_path(slug))
    row = {int(s): i for i, s in enumerate(gaia["source_id"])}
    names = [e.targname for _, exps in mst.hs.fields_of(slug) for e in exps]
    i = [row[known[n]] for n in names if known.get(n) in row]
    return np.stack([gaia["bp_rp"][i], gaia["phot_g_mean_mag"][i]], 1)


def compute():
    slugs = sorted({t["field"] for t in rf.load_targets().values() if rf.raw_dir(t["field"]).is_dir() and rf.gaia_path(t["field"]).is_file()})
    with ProcessPoolExecutor(2) as pool:
        parts = [p for v in pool.map(information, slugs) for p in v]
        phot = np.concatenate(list(pool.map(stars, slugs)))
    np.savez_compressed(CACHE, field=[p[0] for p in parts], a=[p[2] for p in parts], v=[p[3] for p in parts], n=[p[4] for p in parts], phot=phot)


def combine(a, v):
    """Offsets per bin, (2 axes, bins); the free zero points are held by a wide prior."""
    return np.linalg.solve(a.sum(0) + np.eye(a.shape[1]) / 100.0, v.sum(0)).reshape(2, -1)


def main():
    if "--recompute" in sys.argv or not CACHE.is_file():
        compute()
    d = np.load(CACHE)
    a, v, field, phot = d["a"], d["v"], d["field"], d["phot"]
    terms = StarTerms.load(fgs1r_select.STAR_TERMS)
    phot = phot[np.isfinite(phot).all(1)]
    center = [np.array([phot[np.digitize(phot[:, k], e) - 1 == j, k].mean() for j in range(e.size - 1)]) for k, e in ((0, COLOR), (1, MAG))]
    model = [terms.coef[:, :1] * (center[0] - terms.pivot_mag), terms.coef[:, 1:] * 10 ** (0.4 * (np.minimum(center[1], FAINTEST_G) - 14.0))]

    def aligned(best):
        """Colour and magnitude parts, each moved to the zero point of the adopted terms (weights: the final errors)."""
        out = [best[:, :NC], best[:, NC:]]
        return [o - ((o - m) * w).sum(1, keepdims=True) / w.sum(1, keepdims=True) for o, m, w in zip(out, model, weight)]

    names = np.unique(field)
    rows, rng = [np.flatnonzero(field == f) for f in names], np.random.default_rng(0)
    draws = [np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))]) for _ in range(1000)]
    boots = [combine(a[i], v[i]) for i in draws]
    weight = [np.ones_like(m) for m in model]
    for _ in range(3):
        sd = [np.std([aligned(b)[k] for b in boots], axis=0) for k in (0, 1)]
        weight = [1 / s**2 for s in sd]
    best = aligned(combine(a, v))
    print(f"{int(d['n'].sum())} exposures, {names.size} fields; adopted {terms.coef.round(3).tolist()} +- {np.sqrt([np.diag(c) for c in terms.cov]).round(3).tolist()}")
    for k, name in enumerate(("colour", "magnitude")):
        z2 = ((best[k] - model[k]) ** 2 * weight[k]).sum(1)
        print(name, "bin means", center[k].round(2), "\n x", best[k][0].round(2), "+-", sd[k][0].round(2), "\n y", best[k][1].round(2), "+-", sd[k][1].round(2),
              "\n chi2 about the adopted terms, x and y:", z2.round(1), "for", best[k].shape[1] - 1)

    fig, axes = plt.subplots(2, 2, figsize=(WIDE, 3.3), sharex="col", sharey=True)
    grids = [np.linspace(0.2, 2.6, 100), np.linspace(9.3, 16.4, 200)]
    basis = [grids[0] - terms.pivot_mag, 10 ** (0.4 * (np.minimum(grids[1], FAINTEST_G) - 14.0))]
    for r, (color, pale, axis) in enumerate(((XAX, LIGHT["x"], "x"), (YAX, LIGHT["y"], "y"))):
        for k in (0, 1):
            ax, c, s = axes[r, k], terms.coef[r, k], np.sqrt(terms.cov[r][k, k])
            ax.fill_between(grids[k], (c - s) * basis[k], (c + s) * basis[k], color=pale, lw=0)
            ax.plot(grids[k], c * basis[k], color=color, lw=1.2)
            ax.errorbar(center[k], best[k][r], sd[k][r], fmt="o", color=color, ms=4.5, lw=1.0, mec="white", mew=0.4)
            ax.axhline(0, color=AXIS, lw=0.7, zorder=0)
            text = f"{c:+.2f} \u00b1 {s:.2f} mas ".replace("-", "\u2212") + ("per magnitude" if k == 0 else "at $G$ 14")
            ax.text(0.03, 0.93, text, transform=ax.transAxes, va="top", fontsize=7.5)
        axes[r, 0].set_ylabel(f"shift along ${axis}$ [mas]")
    axes[0, 0].set(title="(a) Color", ylim=(-1.6, 2.3), xlim=(0.2, 2.6))
    axes[0, 1].set(title="(b) Brightness", xlim=(9.3, 16.4))
    axes[1, 0].set_xlabel("Gaia $G_{\\rm BP}-G_{\\rm RP}$ [mag]:  blue to red")
    axes[1, 1].set_xlabel("Gaia $G$ [mag]:  bright to faint")
    save(fig, "star_terms")


if __name__ == "__main__":
    main()
