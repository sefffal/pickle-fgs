"""One target field, DT Cyg, at two opposite rolls, and the time line of one HST orbit.

(a), (b): stars at their Gaia places and the pickle under the commanded attitude of orbits f8rp10 (2003 November 5)
and f8rp11 (2004 May 7), to scale; the thin line joins the stars in the order in which they were visited.
(c): the telemetry of every exposure of orbit f8rp10, with the part in FineLock.
"""

from style import *

import reduce_field as rf
from astropy.time import Time
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from picklefgs import dva, io, refframe
from picklefgs.crossmatch import load_gaia_catalog

SLUG, ORBITS = "dt_cyg", ("f8rp10", "f8rp11")
REJECTED, LOOSE = "3", ("1", "7")  # Gaia calls the surroundings of 3 disturbed; 1 and 7: position not trusted to 2 mas


def exposures(orbit):
    """[(number of the star or None for the target, start, end, FineLock start, end [min], header)] in time order."""
    out = []
    for p in sorted(rf.raw_dir(SLUG).glob(f"{orbit}*")):
        f = io.read_observation(p).astrometer
        t = f.time_mjd_utc() * 1440.0
        lock = f.finelock_dv_mask()
        name = str(f.header["TARGNAME"]).strip()
        n = name.split("REF")[1] if "REF" in name else None
        out.append((n, t[0], t[-1], t[lock][0] if lock.sum() > 50 else np.nan, t[lock][-1] if lock.sum() > 50 else np.nan, f.header))
    return sorted(out, key=lambda e: e[1])


def main():
    target = rf.load_targets()[SLUG]
    gaia = load_gaia_catalog(rf.gaia_path(SLUG))
    row = {int(s): i for i, s in enumerate(gaia["source_id"])}
    t0 = row[target["source_id"]]
    cosd = np.cos(np.radians(gaia["dec"][t0]))
    place = lambda ra, dec: np.stack([(ra - gaia["ra"][t0]) * cosd * 60.0, (dec - gaia["dec"][t0]) * 60.0], -1)  # noqa: E731  arcmin
    star = {n.split("REF")[1]: place(gaia["ra"][row[s]], gaia["dec"][row[s]]) for n, s in target["identities"].items()}
    visits = {o: exposures(o) for o in ORBITS}
    red, _ = rf.reduce_entry(target)
    used = {str(n) for n in np.unique(red.field.ds.source_id[red.field.ds.use])}
    print("references used:", sorted(int(n.split("REF")[1]) for n, s in target["identities"].items() if str(s) in used))

    fig = plt.figure(figsize=(WIDE, 3.75))
    g = fig.add_gridspec(2, 2, height_ratios=[2.7, 1.0])
    r, q = np.array([600.0, 840.0]), np.radians(np.linspace(-41.6, 41.6, 60))
    edge = np.concatenate([np.stack([r[1] * np.sin(q), r[1] * np.cos(q)], 1), np.stack([r[0] * np.sin(q[::-1]), r[0] * np.cos(q[::-1])], 1)])
    for k, o in enumerate(ORBITS):
        ax, v = fig.add_subplot(g[0, k]), visits[o]
        h = v[0][5]
        att = float(h["PRAV1"]), float(h["PDECV1"]), float(h["PROLV3"])
        ax.add_patch(Polygon(place(*dva.xy_to_sky(*edge.T, *att, 1)), fc="#f3f2ec", ec=AXIS, lw=0.9, zorder=0))
        way = np.array([star[e[0]] if e[0] else (0.0, 0.0) for e in v])
        ax.plot(*way.T, color=AXIS, lw=0.6, zorder=1)
        for n, p in star.items():
            bad = n == REJECTED
            ax.plot(*p, "o", ms=11, mfc=LIGHT["bad"] if bad else (LIGHT["ref"] if n in LOOSE else REF), mec=BAD if bad else REF, mew=1.0, zorder=3)
            ax.text(*p, n, ha="center", va="center_baseline", fontsize=7, color=INK if bad or n in LOOSE else "white", fontweight="bold", zorder=4)
        ax.plot(0, 0, "*", color=TARGET, ms=15, mec="white", mew=0.6, zorder=5)
        # detector +x and the direction of the Sun
        c = place(*dva.xy_to_sky(np.array([0.0, 60.0]), np.array([720.0, 720.0]), *att, 1))
        ux = (c[1] - c[0]) / np.hypot(*(c[1] - c[0]))
        day = 0.5 * (v[0][1] + v[-1][2]) / 1440.0
        s = refframe.observer_state(Time(day, format="mjd"))
        sun = s.sun_pos_au - s.pos_au
        p_east, p_north = refframe.tangent_basis(gaia["ra"][t0], gaia["dec"][t0])
        us = np.array([sun @ p_east, sun @ p_north])
        us /= np.hypot(*us)
        print(o, Time(v[0][1] / 1440.0, format="mjd").isot, f"roll keyword {att[2]:.1f}, +x at PA {np.degrees(np.arctan2(*ux)) % 360:.1f}, "
              f"Sun at PA {np.degrees(np.arctan2(*us)) % 360:.1f}, exposures {len(v)}, in FineLock {sum(np.isfinite(e[3]) for e in v)}, "
              f"of the target {sum(e[0] is None for e in v)}, minutes {v[-1][2] - v[0][1]:.1f}")
        base = np.array([0.0, -5.15 if k == 0 else 5.0])
        for u, color, text in ((ux, XAX, "detector $+x$"), (us, YELLOW, "Sun")):
            a = base + 1.0 * u
            ax.add_patch(FancyArrowPatch(a, a + 2.0 * u, arrowstyle="-|>", mutation_scale=8, color=color, lw=1.5, shrinkA=0, shrinkB=0))
            ax.text(*(a + 2.3 * u), text, ha="right" if u[0] > 0 else "left", va="center", fontsize=7)
        ax.set(xlim=(10.2, -10.2), ylim=(-6.3, 6.6), xlabel="east of the target [arcmin]", ylabel="north [arcmin]" if k == 0 else "",
               xticks=[-8, -4, 0, 4, 8], yticks=[-4, 0, 4])
        ax.set_aspect("equal")
        ax.set_title(f"({'ab'[k]}) " + Time(v[0][1] / 1440.0, format="mjd").strftime("%Y %B %-d"))
        if k == 0:
            note(ax, "field of view\n(\"pickle\")", (6.6, 1.35), (9.6, 4.9), ha="left")
            note(ax, "DT Cyg", (-0.1, 0.35), (-1.0, 3.4), ha="center")

    ax, v = fig.add_subplot(g[1, :]), visits[ORBITS[0]]
    zero = v[0][1]
    for n, a, b, c, d, _ in v:
        color, pale = (TARGET, LIGHT["target"]) if n is None else (BAD, LIGHT["bad"]) if n == REJECTED else (REF, LIGHT["ref"])
        ax.add_patch(Rectangle((a - zero, 0), b - a, 1, fc=pale, ec="none"))
        if np.isfinite(c):
            ax.add_patch(Rectangle((c - zero, 0), d - c, 1, fc=color, ec="none"))
        if n is None:
            ax.plot(0.5 * (a + b) - zero, 1.4, "*", color=TARGET, ms=8, mec="none")
        else:
            ax.text(0.5 * (a + b) - zero, 1.4, n, ha="center", va="center", fontsize=7)
    end = v[-1][2] - zero
    ax.set(xlim=(-0.3, end + 0.3), ylim=(-0.05, 1.8), xlabel="minutes since the start of the visit", yticks=[])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_title("(c) The visit of panel (a): solid, tracking the fringe; pale, finding the star")
    save(fig, "field")


if __name__ == "__main__":
    main()
