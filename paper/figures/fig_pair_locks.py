"""Pairs among the reference stars: how they show, and which star of a pair FGS takes.

(a)  Depth of the fringe relative to single stars at the same detector position, for the 768
     stars in products/reference_vetting.json, with the fitted population: single stars scatter
     normally, pairs are spread evenly between 0.4 and 1.
(b)  The reference star ZG-3 of the zeta Gem field.  Gaia DR4 resolves it into two stars 0.35 arcsec
     apart.  Dots: where FGS locked in each of ten orbits, from plates fixed by the other reference
     stars, relative to the fainter star's DR4 place at that epoch."""

import dataclasses

from fringe_data import *  # first: it puts scripts/ on the path
import field_report as fr
import reduce_field as rf
from matplotlib.patches import Ellipse
from picklefgs import jointplates, science
from picklefgs.crossmatch import load_gaia_catalog
from scipy.stats import norm

EXAMPLE = 5164708210779799168  # 9167_105 = EPS-ERI-REF-105
LOCKED, OTHER = 3366754224008630528, 3366754219714547968  # ZG-3: the fainter and the brighter star


def lock_places() -> list:
    """ZG-3 solved as if it were the target: per orbit (year, place minus Gaia on the sky [mas], covariance,
    other star minus this one on the sky and on the detector [mas], rootnames)."""
    entry = rf.load_targets()["zeta_gem"]
    field = rf.reduce_entry(entry)[0].field
    ds = field.ds
    star = (ds.source_id == LOCKED) & (field.role == "ref") & ds.use
    role = field.role.astype("<U16").copy()
    role[np.isin(field.role, ("target", "target_rej"))] = "ignored"
    role[star] = "target"
    ids = np.setdiff1d(np.unique(ds.source_id[ds.use & (field.role == "ref")]), [LOCKED])
    f, j = jointplates.solve_joint_plates(dataclasses.replace(
        field, ds=dataclasses.replace(ds, use=ds.use & ~star), role=role, joint=None), **fr.solve_kw(ids, entry["settings"]))
    truth = np.stack([ds.xi, ds.eta], 1) + science.frozen_field_terms(ds, field.model, np.ones(len(ds), bool))
    g = load_gaia_catalog(rf.gaia_path("zeta_gem"))
    a, b = (int(np.flatnonzero(g["source_id"] == s)[0]) for s in (LOCKED, OTHER))
    out = []
    for k, o in enumerate(j.orbit_index):
        i = np.flatnonzero((ds.orbit == o) & (f.role == "target"))
        one = np.zeros(len(ds), bool)
        one[i[0]] = True
        to_detector = science._sky_offset_jacobian(ds, one, field.ra_v1, field.dec_v1, field.roll_v3)[0]
        to_sky = np.linalg.inv(to_detector)
        year = 2000.0 + (ds.time_mjd_utc[i].mean() - 51544.5) / 365.25
        dt = year - 2017.5
        sep = np.array([(g["ra"][b] - g["ra"][a]) * np.cos(np.radians(g["dec"][a])) * 3.6e6 + (g["pmra"][b] - g["pmra"][a]) * dt,
                        (g["dec"][b] - g["dec"][a]) * 3.6e6 + (g["pmdec"][b] - g["pmdec"][a]) * dt])
        c = j.cov[2 * k:2 * k + 2, 2 * k:2 * k + 2] / science.MAS**2
        out.append((year, to_sky @ (j.xi[k] - truth[i].mean(0)) / science.MAS, to_sky @ c @ to_sky.T, sep, to_detector @ sep,
                    [str(r) for r in ds.rootname[i]]))
    print("ZG-3: G", *(round(float(g["phot_g_mean_mag"][k]), 2) for k in (a, b)))
    return out


fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.7), width_ratios=[1.12, 1])

# (a)
r, s, p = (np.array([v[k] for v in VETTING["stars"]]) for k in ("depth", "depth_sigma", "p_double"))
pop, pair = VETTING["population"], p > 0.9
trouble = np.array([v["gaia_trouble"] for v in VETTING["stars"]])
print(f"{r.size} stars, {pair.sum()} pairs (P > 0.9), Gaia trouble in {(pair & trouble).sum()} of them and {(~pair & trouble).sum()} "
      f"of the others; {(pair & ~trouble).sum()} pairs Gaia does not flag; population {pop}")
near = np.array([v["neighbour_arcsec"] < 1.0 for v in VETTING["stars"]])
print(f"pairs with a DR4 neighbour within 1 arcsec: {(pair & near).sum()}; not pairs but with one: {(~pair & near).sum()}")
step = 0.025
bins = np.arange(0.375, 1.301, step)
a.hist(r, bins, color=LIGHT["ref"], ec="white", lw=0.4)
a.hist(r[pair], bins, color=REF, ec="white", lw=0.4)
print(f"outside the histogram: {((r < bins[0]) | (r > bins[-1])).sum()}")
x = np.linspace(0.38, 1.3, 400)
f, w = pop["fraction"], np.hypot(pop["scatter"], s)
single = (1 - f) * norm.pdf(x[:, None], pop["centre"], w).sum(1) * step
double = f * (norm.cdf((x[:, None] - 0.4) / s) - norm.cdf((x[:, None] - 1.0) / s)).sum(1) / 0.6 * step
a.plot(x, single, color=INK2, lw=0.9)
a.plot(x, double, color=INK, lw=1.1)
a.set(yscale="symlog", xlim=(0.375, 1.3), ylim=(0, 330), xlabel="fringe depth relative to single stars at the same place",
      ylabel="stars", yticks=(0, 1, 3, 10, 30, 100), yticklabels=("0", "1", "3", "10", "30", "100"))
a.minorticks_off()
a.set_title("(a) shallow fringes betray pairs")
ex = next(v for v in VETTING["stars"] if v["source_id"] == EXAMPLE)
print(f"example: depth {ex['depth']:.2f} +/- {ex['depth_sigma']:.2f}, P {ex['p_double']:.3f}, G {ex['g']:.1f}, RUWE {ex['ruwe']:.2f}")
a.annotate("a reference star\nof $\\epsilon$ Eri", (ex["depth"], 5.4), (0.57, 17), fontsize=7, color=INK, ha="center", va="bottom",
           arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9))
note(a, "single stars", (1.045, 85), (1.13, 170))
note(a, "pairs, P > 0.9", (0.81, 7.2), (0.77, 38), ha="center")
for q, t in ((1.0, "1"), (0.5, "0.5"), (0.2, "0.2")):
    a.plot([1 / (1 + q)] * 2, [255, 330], color=MUTED, lw=0.8)
    a.text(1 / (1 + q), 245, t, ha="center", va="top", fontsize=6.8, color=INK2)
a.text(0.385, 245, "flux ratio", ha="left", va="top", fontsize=6.8, color=INK2)

# (b)
orbits = lock_places()
sep = np.mean([o[3] for o in orbits], axis=0)
b.plot(*sep, "*", ms=13, color=GAIA, mec="white", zorder=3)
b.plot(0, 0, "*", ms=11, color=GAIA, mec="white", zorder=3)
b.plot([0, sep[0]], [0, sep[1]], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
b.text(*(sep / 2 + [0, 16]), "0.36 arcsec", ha="center", va="bottom", fontsize=7, color=INK2, rotation=np.degrees(np.arctan(-sep[1] / sep[0])),
       rotation_mode="anchor")
b.text(sep[0], sep[1] - 24, "brighter star,\nnever measured", ha="center", va="top", fontsize=7, color=INK2)
b.text(-6, 26, "fainter star,\nlocked on in\nall ten orbits", ha="center", va="bottom", fontsize=7, color=INK2)
b.set(xlim=(62, -412), ylim=(-262, 172), aspect="equal", xlabel="RA offset (mas)", ylabel="Dec offset (mas)",
      xticks=(0, -100, -200, -300, -400), yticks=(-200, -100, 0, 100))
b.set_title("(b) FGS measures one star of a pair")
i = b.inset_axes([0.40, 0.07, 0.40, 0.44])
for o in orbits:
    v, w_ = np.linalg.eigh(o[2])
    i.add_patch(Ellipse(o[1], *(2 * np.sqrt(v)), angle=np.degrees(np.arctan2(w_[1, 0], w_[0, 0])), fc=REF, ec="none", alpha=0.13))
for o in orbits:
    i.plot(*o[1], "o", ms=3.6, color=REF, mec="white", mew=0.4)
i.plot(0, 0, "*", ms=9, color=GAIA, mec="white", zorder=1)
i.set(xlim=(9.5, -9.5), ylim=(-9.5, 9.5), aspect="equal", xticks=(5, 0, -5), yticks=(-5, 0, 5))
i.tick_params(labelsize=6.5, length=2, pad=1.5)
i.set_title("enlarged 10 times", fontsize=6.8, fontweight="normal", color=INK2, loc="center", pad=2)
for s_ in i.spines.values():
    s_.set(visible=True, color=MUTED)
b.annotate("", (-128, -40), (-5, -9), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
d = np.array([o[1] for o in orbits])
print("offsets from the fainter star: mean", d.mean(0).round(1), "scatter", d.std(0, ddof=1).round(1), "largest", np.hypot(*d.T).max().round(1))
for o in orbits:
    start = [np.ptp(t.x[t.approach]) and (t.x[t.approach][0] - np.median(t.x[t.lock])) for t in (telemetry("zeta_gem", r) for r in o[5])]
    print(f"  {o[0]:.2f}  offset {o[1].round(1)}  other star on the detector {o[4].round()}  approach along x starts at {np.round(start)}")
save(fig, "pair_locks")
