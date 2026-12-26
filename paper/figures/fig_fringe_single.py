"""The fringe of a single star on both detector axes, before and after the mirror adjustment of
2009 January 22, and how deep it is over the field of view.

(a, b)  Lines: Transfer-mode scans of HIP 106924 near the field center, exposures fb7k8101m
        (2008 December) and fbkb8101m (2010 December).  Dots: approach scans of ordinary Position-mode
        exposures of single stars within 60 arcsec of the same place, 2005 to the adjustment, and after it.
(c)     Depth of the fringe (picklefgs.duplicity.depth) of single stars brighter than G 14.5 in cells
        of 60 arcsec, median over stars, per axis and era."""

import collections

from fringe_data import *

BEFORE, AFTER = "#1c5cab", "#b9b7ae"
CELL = 60.0  # arcsec

exps = [e for e in scans() if is_single(e.star) and e.star["g"] < 14.5 and not e.bad]
stars = {e.star["source_id"] for e in exps}


def depth_map(sel) -> dict:
    """{cell center: (depth on x and y, stars)}; one vote per star."""
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in sel:
        cells[round(e.x / CELL) * CELL, round(e.y / CELL) * CELL][e.star["source_id"]].append(e)
    out = {}
    for k, v in cells.items():
        d = np.array([du.depth(sum(e.profile for e in w), background=np.mean([e.background for e in w], axis=0))[0]
                      for w in v.values()])
        d = d[np.isfinite(d).all(1)]
        if len(d):
            out[k] = np.median(d, axis=0), len(d)
    return out


plt.rcParams["figure.constrained_layout.use"] = False
fig = plt.figure(figsize=(WIDE, 2.7))
ax = [fig.add_axes([left, 0.155, 0.268, 0.755]) for left in (0.066, 0.362)]

old, new = (transfer_curve("hip106924", r) for r in ("fb7k8101m", "fbkb8101m"))
near = [e for e in exps if np.hypot(e.x, e.y - 745.0) < 60.0]
pos_old = [e for e in near if 2005.0 < e.t < SPLIT]
pos_new = [e for e in near if e.t > SPLIT]
c_old, c_new = stack(pos_old)[0], stack(pos_new)[0]
print(f"{len(exps)} exposures of {len(stars)} single stars; near the center {len(pos_old)} exposures before, {len(pos_new)} after")
show = (du.MID > 5) & (du.MID < 190)
for a in (0, 1):
    p = ax[a]
    p.axhline(0, color=AXIS, lw=0.8, zorder=1)
    p.plot(new[0], new[1][a], color=AFTER, lw=1.8, zorder=2)
    p.plot(old[0], old[1][a], color=BEFORE, lw=1.4, zorder=3)
    p.plot(du.MID[show], c_new[a][show], "o", ms=2.6, mfc="white", mec=MUTED, mew=0.7, zorder=4)
    p.plot(du.MID[show], c_old[a][show], "o", ms=2.4, color=BEFORE, mec="white", mew=0.3, zorder=5)
    p.plot(0, 0, "o", ms=6, mfc="none", mec=INK, mew=1.0, zorder=6)
    p.set(xlim=(-130, 195), ylim=(-0.68, 0.74), xticks=(-100, 0, 100), yticks=(-0.5, 0, 0.5),
          xlabel=f"{'xy'[a]} from the star (mas)")
    p.set_title(f"({'ab'[a]}) along {'xy'[a]}")
    print("xy"[a], "transfer before/after: max %.2f/%.2f min %.2f/%.2f" % (
        np.nanmax(old[1][a]), np.nanmax(new[1][a]), np.nanmin(old[1][a]), np.nanmin(new[1][a])),
        "outer falling zero before", crossing(old[0], old[1][a], 40, 100), "after", crossing(new[0], new[1][a], 40, 100))
ax[0].set_ylabel(r"$S=(A-B)/(A+B)$")
ax[1].set_yticklabels([])
note(ax[0], "null: FineLock\nholds the sensor\nhere", (5, 0.03), (40, 0.42))
ax[0].annotate("", (105, -0.36), (185, -0.36), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))
ax[0].text(190, -0.41, "the approach scan\ncomes from this\nside only", ha="right", va="top", fontsize=6.8, color=INK2)
note(ax[1], "Dec 2008", (-34, 0.30), (-122, 0.44))
note(ax[1], "Dec 2010", (-14, 0.55), (22, 0.62))
ax[1].text(-124, -0.24, "lines: one star,\nboth directions\ndots: many stars,\napproach only", ha="left", va="top", fontsize=6.8, color=INK2)
note(ax[1], "a second zero,\ngone after 2009", (72, 0.02), (72, 0.36))

norm = matplotlib.colors.Normalize(0.15, 0.55)
maps = [depth_map([e for e in exps if (e.t > SPLIT) == late]) for late in (False, True)]
for a in (0, 1):
    for late in (0, 1):
        m = fig.add_axes([0.683 + 0.160 * late, 0.545 - 0.300 * a, 0.156, 0.30])
        for (x, y), (d, _) in maps[late].items():
            m.add_patch(plt.Rectangle((x - CELL / 2, y - CELL / 2), CELL * 0.94, CELL * 0.94, color=SEQ(norm(d[a])), lw=0))
        m.set(xlim=(-520, 520), ylim=(400, 940), aspect="equal", xticks=[], yticks=[])
        m.grid(False)
        for s in m.spines.values():
            s.set_visible(False)
        if a == 0:
            m.text(0, 1010, ("before 2009", "after 2009")[late], ha="center", va="bottom", fontsize=7, color=INK2)
        m.text(-505, 935, "xy"[a], ha="left", va="top", fontsize=8, color=INK, style="italic")
        if a == 1 and late == 0:
            m.plot([-200, 200], [470, 470], color=INK2, lw=1)
            m.text(0, 455, "400 arcsec", ha="center", va="top", fontsize=6.5, color=INK2)
        v = {k: d[0][a] for k, d in maps[late].items() if d[1] >= 5}
        left, mid, right = (np.median([d for k, d in v.items() if lo < k[0] < hi]) for lo, hi in ((-330, -150), (-90, 90), (150, 330)))
        print("depth", "xy"[a], ("before", "after")[late], "x<-150 %.2f, center %.2f, x>150 %.2f" % (left, mid, right))
fig.text(0.683, 0.927, "(c) depth over the field", fontsize=8.5, fontweight="bold", va="baseline")
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, SEQ), cax=fig.add_axes([0.73, 0.165, 0.22, 0.032]), orientation="horizontal")
cb.set_ticks([0.2, 0.3, 0.4, 0.5])
cb.outline.set_visible(False)
cb.ax.tick_params(length=2, labelsize=6.5)
cb.set_label("fringe depth", fontsize=7, labelpad=1)
save(fig, "fringe_single")
