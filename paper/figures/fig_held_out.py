"""Are the stated errors right?  Every reference star of the science fields, solved as if it were the target.

Left: offsets from Gaia DR4 in units of the stated error, both axes together, before and after the
January 2009 realignment, against the unit normal.  Right: the actual offsets against the stated
error, in bins of the stated error.  Data: validation/held_out_stars.json (scripts/held_out_stars.py).
"""

import json

from style import *

ERAS = (("before 2009", REF, "o", "Before the 2009 realignment"), ("after 2009", YELLOW, "s", "After it"))
N_BINS = {"before 2009": 7, "after 2009": 5}

stars = json.loads((REPO / "validation/held_out_stars.json").read_text())["stars"]
# the same rules as held_out_stars.summary(): single stars with an offset known to 30 mas
stars = [s for s in stars if "q" in s and not s["double"] and s["ruwe"] <= 1.4 and max(s["sigma_mas"]) < 30]

fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.75), width_ratios=(1.5, 1))
edges = np.arange(-5, 5.01, 0.5)
mid = 0.5 * (edges[1:] + edges[:-1])
grid = np.linspace(-5, 5, 400)
a.fill_between(grid, np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi), color=GRID, lw=0, zorder=1)
a.plot(grid, np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi), color=INK2, lw=1, zorder=2)
rng = np.random.default_rng(1)
for era, colour, mark, name in ERAS:
    s = [r for r in stars if r["era"] == era]
    off, sig = (np.array([r[k] for r in s]) for k in ("offset_mas", "sigma_mas"))
    z = (off / sig).ravel()
    p = np.histogram(z, edges)[0] / z.size / 0.5
    a.stairs(p, edges, color=colour, lw=1.6, zorder=3)
    print(era, len(s), "stars, rms z %.2f, beyond 3 sigma: %s" % (np.sqrt(np.mean(z**2)), np.round(z[abs(z) > 3], 1)))
    order = np.argsort(sig.ravel())
    for i in np.array_split(order, N_BINS[era]):
        o, g = off.ravel()[i], sig.ravel()[i]
        draws = np.sqrt(np.mean(o[rng.integers(0, i.size, (2000, i.size))] ** 2, 1))
        x, y, e = np.sqrt(np.mean(g**2)), np.sqrt(np.mean(o**2)), draws.std()
        b.errorbar(x, y, yerr=e, fmt=mark, color=colour, ms=5, lw=1.2, zorder=3)
        print("   stated %.2f actual %.2f +- %.2f (%d)" % (x, y, e, i.size))

a.set(xlim=(-5, 5), ylim=(0, 0.56), xlabel="Offset from Gaia, in units of the stated error", ylabel="Fraction of offsets per unit")
note(a, "what correct errors\nwould give", (1.42, 0.146), (2.2, 0.27))
n = {e[0]: sum(r["era"] == e[0] for r in stars) for e in ERAS}
for k, (era, colour, mark, name) in enumerate(ERAS):
    a.plot([-4.8, -4.35], [0.52 - 0.05 * k] * 2, color=colour, lw=1.8)
    a.text(-4.2, 0.52 - 0.05 * k, f"{name}: {n[era]} stars", fontsize=7, va="center")
a.set_title("(a) Offsets from Gaia are a little smaller than stated")

lim = np.array([1.0, 6.6])
b.plot(lim, lim, color=INK2, lw=1)
b.fill_between(lim, lim, 10, color=LIGHT["bad"], alpha=0.45, lw=0, zorder=0)
b.text(1.12, 5.4, "errors too small", fontsize=7, color=INK2)
b.text(3.3, 1.12, "errors too large", fontsize=7, color=INK2)
b.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Stated error (mas)", ylabel="Actual rms offset from Gaia (mas)")
b.set_xticks([1, 2, 3, 4, 6], ["1", "2", "3", "4", "6"])
b.set_yticks([1, 2, 3, 4, 6], ["1", "2", "3", "4", "6"])
b.minorticks_off()
b.set_aspect("equal")
b.set_title("(b) The largest errors are too large")
save(fig, "held_out")
