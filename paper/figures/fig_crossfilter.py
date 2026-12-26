"""The shift of a star's measured position when the F5ND filter is moved in.

(a): one HST orbit (f9j703, 2005 October 26) that alternates the two filters on the star Upgren 69: median position of
every exposure along x, with the fitted linear drift and constant offset (picklefgs.crossfilter).
(b): the offset of all 24 calibration sequences against detector x, less the brightness term, with the adopted
model and its 1 sigma prediction error; open symbols, six sequences after the 2009 realignment, not in the fit.
"""

from style import *

import build_crossfilter_wedge as bw
from picklefgs import crossfilter as cf
from picklefgs import fgs1r_select, io
from picklefgs.latcol import StarTerms
from picklefgs.science import census_field

ORBIT = "f9j703"


def tree(name):
    return next(p for p in (REPO / "data/cross_filter" / name).glob("**/HST") if p.is_dir())


def counts(name, rootnames):
    """Mean counts of the four tubes in FineLock."""
    out = []
    for r in rootnames:
        f = io.read_observation(tree(name) / r.lower()).astrometer
        m = f.finelock_dv_mask()
        out.append(sum(float(np.mean(p[m])) for p in f.pmt))
    return np.mean(out)


def later_samples():
    """(x, offset (n, 2), sigma (n, 2)) of the sequences since 2009, less the brightness term."""
    exps = census_field(tree("post2009"), set())
    wide = {e.median.rootname for e in exps if e.filter == "F583W"}
    samples = cf.measure_wedge_blocks(exps, drift_deg=1)
    flux = [counts("post2009", [r for r in s.rootnames if r in wide]) for s in samples]
    known = [k for k, s in enumerate(samples) if s.targname == "UPGREN69"][0]
    terms, out = StarTerms.load(fgs1r_select.STAR_TERMS), []
    for s, c in zip(samples, flux):
        g = bw.GAIA["UPGREN69"][0] - 2.5 * np.log10(c / flux[known])  # G from the counts: two of the stars are not in bw.GAIA
        shift = terms.coef @ (terms.values(0.9, g + cf.F5ND_MAG) - terms.values(0.9, g))[0]
        out.append((s.x_arcsec, *(np.array([s.wx_mas, s.wy_mas]) - shift), s.sx_mas, s.sy_mas))
    out = np.array(out)
    return out[:, 0], out[:, 1:3], out[:, 3:5]


def main():
    model = cf.WedgeModel.load(REPO / "products/fgs1r_crossfilter_wedge.npz")
    exps = [e for e in census_field(tree("raw"), set()) if e.median.rootname.lower().startswith(ORBIT) and e.targname == "UPGREN69"]
    (sample,) = cf.measure_wedge_blocks(exps, drift_deg=1)
    exps = sorted((e for e in exps if e.median.rootname in sample.rootnames), key=lambda e: e.median.time.mjd)
    xy = cf._deaberrated_xy(exps) * 1e3
    t = np.array([e.median.time.utc.mjd for e in exps]) * 1440.0
    nd = np.array([e.filter == "F5ND" for e in exps])
    t -= t[0]
    a = np.column_stack([np.ones_like(t), t, nd])
    coef = np.linalg.lstsq(a, xy, rcond=None)[0]
    xy, coef = xy - coef[0] - coef[1] * t.mean(), np.vstack([-coef[1] * t.mean(), coef[1:]])
    print(f"{ORBIT}: {(~nd).sum()} F583W and {nd.sum()} F5ND, offset x {sample.wx_mas:.2f} +- {sample.sx_mas:.2f}, y {sample.wy_mas:.2f} +- {sample.sy_mas:.2f}, "
          f"year {2000 + (sample.t_mjd_utc - 51544.5) / 365.25:.2f}")

    p = model.provenance
    x, w = p["x_arcsec"], np.stack([p["wx_mas"], p["wy_mas"]], 1)
    s = np.stack([p["sx_mas"], p["sy_mas"]], 1)
    late = later_samples()
    print(f"model: x {model.coef_x}, y {model.coef_y}, scatter {model.scatter_x_mas:.2f} {model.scatter_y_mas:.2f}, {model.n_samples} samples; at (-2, 727): {model.at(-2.0, 727.0)}")
    print("slope errors", np.sqrt(model.cov_x[1, 1]), np.sqrt(model.cov_y[1, 1]))
    at = np.array([model.at(q, 727.0)[0] for q in late[0]])
    e2 = late[2] ** 2 + np.array([model.scatter_x_mas, model.scatter_y_mas]) ** 2
    print("after 2009, measured - model:", ((late[1] - at) / e2).sum(0) / (1 / e2).sum(0), "+-", (1 / e2).sum(0) ** -0.5, "chi2", ((late[1] - at) ** 2 / e2).sum(0), "of", len(at))

    fig, (ax, b) = plt.subplots(1, 2, figsize=(WIDE, 2.7), width_ratios=[1, 1.35])
    line = np.array([t[0] - 0.8, t[-1] + 0.8])
    ax.plot(t, xy[:, 0], color=AXIS, lw=0.7, zorder=1)
    for f in (False, True):
        ax.plot(line, coef[0, 0] + coef[1, 0] * line + f * coef[2, 0], color=XAX, lw=1.0, ls=(0, (4, 2)) if f else "-", zorder=2)
        ax.plot(t[nd == f], xy[nd == f, 0], "s" if f else "o", ms=5, color=XAX, mfc="white" if f else XAX, mew=1.2, zorder=3)
    ax.set(xlim=(line[0] - 0.4, line[1] + 0.4), ylim=(-3.2, 10.8), yticks=[0, 2, 4, 6, 8, 10], ylabel="measured $x$ [mas]", xlabel="time [min]",
           title="(a) One star, two filters, one orbit")
    ax.text(0.2, coef[2, 0] + 1.6, "with F5ND", ha="left", va="center", fontsize=7.5)
    ax.text(0.2, -1.9, "with F583W", ha="left", va="center", fontsize=7.5)

    grid = np.linspace(-450, 450, 91)
    m = np.array([np.concatenate(model.at(q, 727.0)) for q in grid])
    for k, color, pale, name, at_y in ((0, XAX, LIGHT["x"], "shift along $x$", 10.6), (1, YAX, LIGHT["y"], "shift along $y$", 1.9)):
        b.fill_between(grid, m[:, k] - m[:, 2 + k], m[:, k] + m[:, 2 + k], color=pale, lw=0, zorder=1)
        b.plot(grid, m[:, k], color=color, lw=1.2, zorder=2)
        b.errorbar(x, w[:, k], s[:, k], fmt="o", color=color, ms=3.6, lw=0.8, mec="white", mew=0.3, zorder=4)
        b.errorbar(late[0], late[1][:, k], late[2][:, k], fmt="o", color=color, mfc="white", ms=3.8, lw=0.8, mew=1.0, zorder=5)
        b.text(120, at_y, name, fontsize=7.5, ha="left", va="center")
    b.axhline(0, color=AXIS, lw=0.7, zorder=0)
    b.set(xlim=(-450, 450), ylim=(-4.4, 11.6), xlabel="detector $x$ [arcsec]", ylabel="F5ND minus F583W [mas]", title="(b) Every calibration sequence")
    save(fig, "crossfilter")


if __name__ == "__main__":
    main()
