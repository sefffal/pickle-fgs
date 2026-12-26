"""The 114 released stars: where they are, how bright, and when FGS observed them compared with Gaia.

(a) Sky positions (equatorial, Mollweide), filled by grade.  (b) Magnitudes.  (c) One row per star,
sorted by first epoch; every dot is an epoch (one HST orbit).  Data: release/v1.0/index.json, the epochs in the
released files, and the planet hosts listed in fields/registry.json.  Gaia DR4 rests on data
from 2014 July 25 to 2020 January 20.
"""

import json

from astropy.io import fits

from style import *

stars = json.loads((REPO / "release/v1.0/index.json").read_text())["stars"]
planets = {t["name"] for t in json.loads((REPO / "fields/registry.json").read_text())["targets"] if t.get("planets")}
for s in stars:
    with fits.open(REPO / "release/v1.0" / s["file"]) as h:
        s["t"] = np.sort(h["EPOCHS"].data["JYEAR_TDB"])
    s["kind"] = "planet" if s["name"] in planets else "binary" if s["companion"] else "single"
stars.sort(key=lambda s: s["t"][0])
GRADES = {"A": dict(fc="#123f78", ec="#123f78"), "B": dict(fc="#8db8ea", ec="#123f78"), "C": dict(fc="white", ec="#123f78")}
KINDS = (("single", "no orbital motion expected", TARGET), ("binary", "binary or accelerating", YELLOW), ("planet", "planet host", MAGENTA))
GAIA_SPAN = 2014.56, 2020.05

fig = plt.figure(figsize=(WIDE, 4.5))
grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.02), height_ratios=(1.45, 1))
a = fig.add_subplot(grid[0, 0], projection="mollweide")
for g, kw in GRADES.items():
    s = [x for x in stars if x["grade"] == g]
    lon = -np.radians((np.array([x["ra_deg"] for x in s]) + 180) % 360 - 180)
    a.scatter(lon, np.radians([x["dec_deg"] for x in s]), s=17, lw=0.6, zorder=3, label=f"{g}: {len(s)}", **kw)
a.set_xticks(np.radians([-120, -60, 0, 60, 120]), [])
for lon, hour in zip((-120, -60, 0, 60, 120), (8, 4, 0, 20, 16)):
    a.text(np.radians(lon), np.radians(-44), f"{hour}h", fontsize=6.5, color=INK2, ha="center", va="center", zorder=1)
a.set_yticks(np.radians([-60, -30, 0, 30, 60]), ["−60°", "−30°", "0°", "30°", "60°"], fontsize=6.5)
a.spines["geo"].set(color=AXIS, linewidth=0.7)
a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, title="Grade", title_fontsize=7, handletextpad=0.1, columnspacing=1.2)
a.set_title(f"(a) The {len(stars)} stars")

b = fig.add_subplot(grid[1, 0])
edges, base = np.arange(2, 18.1, 1), np.zeros(16)
for g, kw in GRADES.items():
    n = np.histogram([x["gaia_g"] for x in stars if x["grade"] == g], edges)[0]
    b.bar(edges[:-1] + 0.5, n, 0.86, bottom=base, lw=0.6, zorder=2, **kw)
    base += n
b.set(xlabel="Gaia G magnitude", ylabel="Stars", xlim=(2, 18))
b.set_yticks([0, 5, 10])
b.grid(axis="x", visible=False)
b.set_title("(b) From G = 3 to 17")

c = fig.add_subplot(grid[:, 1])
c.axvspan(*GAIA_SPAN, color=GRID, lw=0, zorder=0)
c.text(np.mean(GAIA_SPAN), 119, "Gaia DR4", fontsize=7.5, ha="center", va="center")
c.plot([2009.0592] * 2, [-2, 113], color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
c.text(2009.3, 44, "FGS1r realigned\n2009 January 22", fontsize=6.5, color=INK2, va="center")
for k, s in enumerate(stars):
    colour = dict((q[0], q[2]) for q in KINDS)[s["kind"]]
    c.plot([s["t"][0], s["t"][-1]], [k, k], color=colour, lw=0.5, alpha=0.55, zorder=2)
    c.plot(s["t"], np.full(s["t"].size, k), "o", color=colour, ms=2.1, mew=0, zorder=3)
row = {s["name"]: k for k, s in enumerate(stars)}
for name, x, y in (("eps Eri", 2000.15, 45), ("ups And", 2001.1, 61), ("mu Ara", 2004.3, 93)):
    note(c, name, (stars[row[name]]["t"][0], row[name]), (x, y), fontsize=6.5)
for name in ("G 107-69", "V1334 Cyg", "Muzzio 10"):
    c.text(stars[row[name]]["t"][-1] + 0.4, row[name], name, fontsize=6.5, va="center", color=INK2)
for k, (kind, name, colour) in enumerate(KINDS):
    c.plot(2000.4, 119 - 6 * k, "o", color=colour, ms=4, mew=0)
    c.text(2000.8, 119 - 6 * k, f"{name}: {sum(s['kind'] == kind for s in stars)}", fontsize=7, va="center")
c.set(xlim=(2000, 2020.3), ylim=(-2, 123), xlabel="Year", ylabel="Stars, sorted by first epoch")
c.set_yticks([])
c.set_xticks(range(2000, 2021, 4))
c.set_title("(c) FGS observed them a decade before Gaia")
save(fig, "sample")
first = np.array([s["t"][0] for s in stars])
print("before Gaia: median %.1f yr; stars whose first epoch is before 2014.56: %d" % (np.median(GAIA_SPAN[0] - first), (first < GAIA_SPAN[0]).sum()))
