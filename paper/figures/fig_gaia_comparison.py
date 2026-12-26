"""FGS parallaxes against Gaia DR4: this work and the published values.

Left: difference from Gaia against the stated error of the FGS value.  Honest errors fill the wedge
(68 % within the dark part, 95 % within the light one).  Right: the same differences in units of the
combined error.  Data: validation/summary.json (scripts/compare_with_gaia.py), 61 stars, 48 of them
with a published FGS parallax.
"""

import json

from style import *

rows = json.loads((REPO / "validation/summary.json").read_text())["sample"]
ours = [(r["name"], r["sigma_mas"], r["pi_mas"] - r["gaia_mas"], r["z"]) for r in rows]
pub = [(r["name"], r["published_sigma_mas"], r["published_mas"] - r["gaia_mas"], r["z_published"])
       for r in rows if r["published_mas"] is not None]
SETS = ((pub, "Published", INK2, "s", dict(mfc="white", ms=4, mew=0.9)), (ours, "This work", TARGET, "o", dict(ms=4.2, mew=0)))

fig = plt.figure(figsize=(WIDE, 3.1))
grid = fig.add_gridspec(2, 2, width_ratios=(1.35, 1))
a = fig.add_subplot(grid[:, 0])
x = np.array([0, 3.0])
a.fill_between(x, -2 * x, 2 * x, color="#f3f2ec", lw=0, zorder=0)
a.fill_between(x, -x, x, color=GRID, lw=0, zorder=0)
a.axhline(0, color=GAIA, lw=1, zorder=1)
for rows_, name, colour, mark, kw in SETS:
    a.plot([r[1] for r in rows_], [r[2] for r in rows_], mark, color=colour, zorder=3, **kw)
at = {n: {r[0]: r for r in s} for s, n, *_ in SETS}
for which, star, to, ha in (("Published", "VY Pyx", (0.5, 2.95), "left"), ("Published", "GU Boo", (0.8, -3.2), "left"),
                            ("Published", "EX Hya", (0.06, -2.9), "left"), ("This work", "XO-2S", (1.8, 3.9), "left"),
                            ("This work", "GU Boo", (2.25, 1.8), "left")):
    r = at[which][star]
    note(a, star, r[1:3], to, ha=ha, fontsize=6.5)
for k, (rows_, name, colour, mark, kw) in enumerate(SETS[::-1]):
    a.plot(1.72, -3.45 - 0.6 * k, mark, color=colour, **kw)
    a.text(1.79, -3.45 - 0.6 * k, ("this work", "published from FGS data")[k], fontsize=7, va="center")
a.text(2.96, -0.28, "Gaia DR4", fontsize=6.5, color=INK2, ha="right")
a.text(2.93, 2.35, "1 error", fontsize=6.5, color=MUTED, ha="right", rotation=0)
a.text(2.28, 4.05, "2 errors", fontsize=6.5, color=MUTED, ha="left")
a.set(xlim=(0, 3), ylim=(-4.6, 4.6), xlabel="Stated error of the FGS parallax (mas)", ylabel="FGS minus Gaia parallax (mas)")
a.grid(False)
a.set_title("(a) Difference from Gaia against stated error")

edges = np.arange(-8, 12.01, 1.0) - 0.0
g = np.linspace(-8, 12, 500)
for k, (rows_, name, colour, mark, kw) in enumerate(SETS[::-1]):
    b = fig.add_subplot(grid[k, 1])
    z = np.array([r[3] for r in rows_])
    b.fill_between(g, z.size * np.exp(-0.5 * g**2) / np.sqrt(2 * np.pi), color=GRID, lw=0)
    b.stairs(np.histogram(z, edges)[0], edges, color=colour, lw=1.6)
    b.set(xlim=(-8, 12), ylim=(0, 29))
    b.grid(False)
    b.text(11.8, 26, f"{name}, {z.size} stars", fontsize=7.5, ha="right", va="top", weight="bold")
    b.text(11.8, 21.5, f"spread {z.std(ddof=1):.2f}\n{(abs(z) > 3).sum() or 'none'} beyond 3 errors", fontsize=7, ha="right", va="top", color=INK2)
    b.set_ylabel("Stars")
    b.set_xticks(range(-8, 13, 4))
    if k == 0:
        b.tick_params(labelbottom=False)
        b.set_title("(b) The same in units of the error")
        note(b, "correct\nerrors", (-1.35, 9.0), (-7.4, 15), fontsize=6.5)
    else:
        b.set_xlabel("(FGS minus Gaia) / combined error")
    print(name, z.size, "mean %.2f spread %.2f median|d| %.2f rms %.2f >3: %d" % (
        z.mean(), z.std(ddof=1), np.median(np.abs([r[2] for r in rows_])), np.sqrt(np.mean(np.square([r[2] for r in rows_]))), (abs(z) > 3).sum()))
save(fig, "gaia_comparison")
