"""Two stars, two fringes: a drawing of how they add up, and the double white dwarf WD 1639+153 at
four epochs.

(a-c)  Schematic, but made from a real curve: the fringe of a single star along x (Transfer-mode scan
       fb7k8101m of HIP 106924), added to a copy of itself that is fainter and displaced.
(d-g)  Position-mode approach scans of WD 1639+153 along x.  Model: the fringe template and the light
       ratio of scripts/pair_orbit.py, separations from the orbit in fields/decisions/wd1639_153.json.
       Nothing is adjusted to the scans shown."""

import copy

from fringe_data import *  # first: it puts scripts/ on the path
import pair_orbit as po
import reduce_field as rf
from matplotlib.gridspec import GridSpec

A_COL, B_COL = BLUE, ORANGE
RATIO = 0.7  # light of B over light of A
ORBIT = dict(period=3.81, e=0.41, t0=2004.18, a=96.0, i=85.0, node=85.0, w=185.0)  # of B about A
#: orbit and the exposures summed; of the visit of 2006.52 the one that locked on A along x
EPOCHS = [(("f9260102m", "f9260108m", "f926010bm"), "A"), (("f9dy0202m", "f9dy0208m", "f9dy020bm"), "A"),
          (("f9pe0107m",), "A"), (("fa390202m", "fa390207m", "fa39020bm"), "A")]


def separation(year: float, ideal_to_sky) -> np.ndarray:
    """B minus A on the detector axes [mas]."""
    x, y = po.kepler(year, ORBIT["period"], ORBIT["e"], ORBIT["t0"])
    w, o, ci = np.radians(ORBIT["w"]), np.radians(ORBIT["node"]), np.cos(np.radians(ORBIT["i"]))
    ra = x * (np.cos(w) * np.sin(o) + np.sin(w) * np.cos(o) * ci) + y * (-np.sin(w) * np.sin(o) + np.cos(w) * np.cos(o) * ci)
    dec = x * (np.cos(w) * np.cos(o) - np.sin(w) * np.sin(o) * ci) + y * (-np.sin(w) * np.cos(o) - np.cos(w) * np.sin(o) * ci)
    return np.linalg.solve(ideal_to_sky, ORBIT["a"] * np.array([ra, dec]))


entry = copy.deepcopy(rf.load_targets()["wd1639_153"])
entry["settings"].pop("drop_exposures")  # here also the visits in which an axis was on B
product = rf.reduce_entry(entry)[0].product
visit = {str(o).lower(): k for k, o in enumerate(product.orbit_id)}

plt.rcParams["figure.constrained_layout.use"] = False
fig = plt.figure(figsize=(WIDE, 4.7))
gl = GridSpec(3, 1, fig, left=0.068, right=0.455, top=0.945, bottom=0.09, hspace=0.36)
gr = GridSpec(4, 1, fig, left=0.535, right=0.992, top=0.945, bottom=0.09, hspace=0.42)
left, right = ([fig.add_subplot(g[k]) for k in range(n)] for g, n in ((gl, 3), (gr, 4)))

# schematic
pos, s = transfer_curve("hip106924", "fb7k8101m")
grid = np.arange(-150.0, 210.0, 0.5)


def one(x):
    return np.interp(x, pos, s[0])


for p, (sep, q, title, says) in zip(left, (
        (12, 0.7, "(a) 12 mas apart", "one fringe, slightly\nwider and shallower"),
        (45, 0.7, "(b) 45 mas apart", "the second star fills\nthe first star's dip"),
        (110, 0.35, "(c) 110 mas apart, second star fainter", "two fringes,\neach diluted"))):
    a_, b_ = one(grid) / (1 + q), q * one(grid - sep) / (1 + q)
    p.axhline(0, color=AXIS, lw=0.7)
    p.plot(grid, one(grid), color=MUTED, lw=0.8, ls=(0, (2, 2)))
    p.fill_between(grid, a_, color=LIGHT["target"], lw=0)
    p.fill_between(grid, b_, color=LIGHT["y"], lw=0, alpha=0.85)
    p.plot(grid, a_ + b_, color=INK, lw=1.5)
    p.plot(0, 0.66, "*", ms=11, color=A_COL, mec="white", mew=0.5, clip_on=False)
    p.plot(sep, 0.66, "*", ms=6.5 if q > 0.5 else 5, color=B_COL, mec="white", mew=0.5, clip_on=False)
    total = a_ + b_
    z = np.flatnonzero((total[:-1] > 0) & (total[1:] <= 0) & (np.abs(grid[:-1]) < 30))
    lock = grid[z[0]] + 0.5 * total[z[0]] / (total[z[0]] - total[z[0] + 1])
    light = q * sep / (1 + q)
    p.plot(lock, 0, "o", ms=6, mfc="none", mec=INK, mew=1.0, zorder=5)
    p.plot(light, 0, "D", ms=4, color=GAIA, mec="white", mew=0.5, zorder=5)
    print(f"{title}: FGS locks at {lock:.1f} mas, photocenter at {light:.1f} mas")
    p.set_title(title)
    p.text(207, 0.62, says, ha="right", va="top", fontsize=7, color=INK2)
    p.set(xlim=(-150, 210), ylim=(-0.65, 0.76), yticks=(-0.5, 0, 0.5), xticks=(-100, 0, 100, 200))
    p.grid(axis="y", visible=False)
    print(title, "flux ratio", q, "depth of the first dip relative to a single star: %.2f" % (
        (a_ + b_)[np.abs(grid - 20) < 25].min() / one(grid).min()))
note(left[0], "a single star", (14, -0.50), (-8, -0.52), ha="right")
note(left[2], "FGS locks\nhere", (-2, -0.02), (-32, -0.32), ha="right")
note(left[2], "photocenter,\nmeasured by Gaia", (29.5, -0.03), (66, -0.47))
for p in left[:2]:
    p.set_xticklabels([])
for p in left:
    p.set_ylabel("$S_x$")
left[2].set_xlabel("x from the brighter star (mas)")

# WD 1639+153
near = np.arange(-60.0, 60.01, 0.5)
for k, (p, (roots, _)) in enumerate(zip(right, EPOCHS)):
    v = visit[roots[0][:6]] if roots[0][:6] in visit else next(i for o, i in visit.items() if roots[0].startswith(o))
    year, roll = product.jyear_tdb[v], product.roll_v3[v]
    sep = separation(year, product.ideal_to_sky[v])
    prof = [q for q in (du.fringe_profile(io.read_observation(vr.raw_dir("wd1639_153") / r).astrometer) for r in roots) if q is not None]
    value, sigma = po.scan_curve(sum(prof))
    f = (po.fringe(0, near) + RATIO * po.fringe(0, near - sep[0])) / (1 + RATIO)
    j = np.flatnonzero((f[:-1] > 0) & (f[1:] <= 0))
    lock = near[j[np.argmin(np.abs(near[j]))]]  # the zero FineLock holds
    a_, b_ = po.fringe(0, grid) / (1 + RATIO), RATIO * po.fringe(0, grid - sep[0]) / (1 + RATIO)
    ok = np.isfinite(value[0]) & (sigma[0] < 0.3) & (du.MID > -3) & (du.MID + lock < 208)
    x, y, e = du.MID[ok] + lock, value[0][ok], sigma[0][ok]
    chi2 = (((y - np.interp(x, grid, a_ + b_)) / np.hypot(e, po.FLOOR))[x < 160] ** 2).sum()
    null = (((y - po.fringe(0, x)) / np.hypot(e, po.FLOOR))[x < 160] ** 2).sum()
    print(f"{roots} {year:.2f} roll {roll:.0f}: B - A on the detector {sep.round()}, lock {lock:+.1f}, scans {len(prof)}; "
          f"chi2 double {chi2:.0f}, single {null:.0f}, bins {(x < 160).sum()}")
    p.axhline(0, color=AXIS, lw=0.7)
    p.axvspan(-150, lock, color="#f4f3ef", lw=0, zorder=0)
    p.fill_between(grid, a_, color=LIGHT["target"], lw=0)
    p.fill_between(grid, b_, color=LIGHT["y"], lw=0, alpha=0.85)
    p.errorbar(x, y, e, fmt="o", ms=2.7, color=INK2, lw=0.6, mec="white", mew=0.2, zorder=3)
    p.plot(grid, a_ + b_, color=INK, lw=1.4, zorder=4)
    p.plot(0, 0.78, "*", ms=11, color=A_COL, mec="white", mew=0.5, clip_on=False, zorder=5)
    p.plot(sep[0], 0.78, "*", ms=6.5, color=B_COL, mec="white", mew=0.5, clip_on=False, zorder=6)
    p.set(xlim=(-150, 210), ylim=(-0.72, 0.92), yticks=(-0.5, 0, 0.5), xticks=(-100, 0, 100, 200))
    p.grid(axis="y", visible=False)
    where = f"{sep[0]:+.0f} mas".replace("-", "\u2212")
    p.set_title(f"({'defg'[k]}) {year:.1f}: " + ("both stars at one place, one full fringe", f"fainter star at {where}, not reached",
                f"fainter star at {where}, both fringes seen", f"fainter star at {where}, fringes merge")[k])
    p.set_ylabel("$S_x$")
    if k < 3:
        p.set_xticklabels([])
right[0].text(-146, -0.67, "not scanned", fontsize=7, color=INK2, va="bottom")
right[3].set_xlabel("x from the brighter star (mas)")
save(fig, "fringe_double")
