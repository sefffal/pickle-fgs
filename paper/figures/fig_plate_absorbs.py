"""How a wrong lock on one reference star hides in the plate and displaces the target instead.

Orbit f8q504 of eps Eri, real data.  (a) The five reference stars, one of them measured 65 mas off in x.
(b) A free plate (offset, four linear terms, linear drift) fitted to the seven reference exposures of this orbit
alone bends to meet it.  (c) The target rides along.  (d) The same residuals against the plate whose shape is
shared by all orbits of the field."""

from solver_tools import *
from matplotlib.patches import Rectangle
from picklefgs.crossfilter import WedgeModel
from picklefgs.science import fit_target_astrometry
from picklefgs.standard import WEDGE

ORBIT = "f8q504"
MAG = 1.45  # arcsec on the map per mas of displacement
LIM = (-75, 560, 541, 850)


def compute():
    red, sy = reduce_star("eps_eri")
    ds, h = red.field.ds, red.joint.hyper
    good = sy.good & ~sy.rejected[sy.o]
    sol = sy.solve(h, sy.prior, good)
    ns, nf, k = sy.ns, sy.nf, int(np.flatnonzero(sy.orbit_ids == ORBIT)[0])
    # data (true minus measured) with the fitted star offsets taken out, so that both plates see the same numbers
    stars = sol["mg"].copy()
    stars[2 * ns:2 * ns + 3 * nf] = 0.0
    stars[sy.n_static:sy.n_static + sy.n_shape] = 0.0
    z = sy._unpad(sy.y - sy.ag @ stars)
    xy = np.stack([ds.x[sy.rows], ds.y[sy.rows]], 1)
    r = np.flatnonzero((sy.o == k) & ~sy.is_t)
    t = np.flatnonzero((sy.o == k) & sy.is_t)
    c = xy[r].mean(0)
    free = free_plate((xy[r] - c) / 100, sy.t[r], z[r])

    def shared(p, s=0.0):
        """The plate of the joint solution at places ``p`` (units of 100 arcsec about c)."""
        m = sol["ml"][k]
        shape = m[5:8] + sol["mg"][2 * ns + 3 * sy.fam[k]:2 * ns + 3 * sy.fam[k] + 3]
        shape = shape + sol["mg"][sy.n_static + 3 * sy.season[k]:sy.n_static + 3 * sy.season[k] + 3]
        ux, uy = np.asarray(p, float).T
        lin = np.stack([-uy * m[4] + ux * shape[0] + ux * shape[1] + uy * shape[2],
                        ux * m[4] + uy * shape[0] - uy * shape[1] + ux * shape[2]], 1)
        s = np.broadcast_to(s, len(lin))[:, None]
        return m[0:2] + lin + s * m[2:4]

    ut = (xy[t] - c) / 100
    target = (free(ut, sy.t[t]) - z[t]).mean(0) - sol["ml"][k, 8:10]
    res_free = -(z[r] - free((xy[r] - c) / 100, sy.t[r]))  # measured minus true
    res_joint = -sol["res"][r]
    a = np.column_stack([np.ones(len(r)), (xy[r] - c) / 100, sy.t[r]])
    lev = np.diag(a @ np.linalg.pinv(a))
    # is the joint solution right?  The target's own track through all orbits, which the solve never used
    track = fit_target_astrometry(red.field, wedge="model", wedge_model=WedgeModel.load(WEDGE), rv_kms=red.product.meta["rv_kms"])
    q = int(np.flatnonzero(red.product.orbit_id == ORBIT)[0])
    # what is typical: residual rms (4 numbers per axis taken off) of orbits with seven good exposures
    rms = []
    for o in range(sy.no):
        i = np.flatnonzero((sy.o == o) & ~sy.is_t)
        if len(i) == 7 and good[i].all():
            p = (xy[i] - xy[i].mean(0)) / 100
            d = z[i] - free_plate(p, sy.t[i], z[i])(p, sy.t[i])
            rms.append(np.abs(d).max(0))
    print("exposure star  free(x, y)  joint(x, y)  leverage")
    for i, e in enumerate(r):
        print(rootnames(red, sy)[e], sy.names[e], res_free[i].round(1), res_joint[i].round(1), round(lev[i], 2), "WRONG" if not good[e] else "")
    print("target: free minus joint", target.round(1), "| joint, off the target's own track:", track.res_mas[q].round(1))
    print(f"largest residual of {len(rms)} clean orbits: median {np.median(rms, 0).round(1)}, 90 % {np.percentile(rms, 90, axis=0).round(1)}")
    return dict(xy=xy[r], names=[sy.names[i][-3:] for i in r], bad=~good[r], res_free=res_free, res_joint=res_joint,
                tgt=xy[t].mean(0), target=target, track=track.res_mas[q], field=lambda p: free((p - c) / 100) - shared((p - c) / 100))


def pickle_outline(n=200):
    """10 to 14 arcmin from the axis, 83 degrees wide (Instrument Handbook, section 2.6.1)."""
    f = np.radians(np.linspace(-41.5, 41.5, n))
    return np.r_[600 * np.sin(f), 840 * np.sin(f[::-1])], np.r_[600 * np.cos(f), 840 * np.cos(f[::-1])]


HALO = dict(boxstyle="round,pad=0.12", fc="#f6f5f1", ec="none")


def base(ax, d, title, labels):
    ax.set_title(title)
    fov, = ax.fill(*pickle_outline(), fc="#f6f5f1", ec=AXIS, lw=0.8, zorder=0)
    ax.set(xlim=LIM[:2], ylim=LIM[2:], aspect="equal", xticks=[], yticks=[])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for n in sorted(set(d["names"])):
        i = d["names"].index(n)
        ax.plot(*d["xy"][i], "o", color=REF, mec="white", mew=0.6, ms=6.5, zorder=5)
        if labels:
            side = n in ("109", "112")
            ax.annotate(labels[n], d["xy"][i], (8, -1) if side else (0, 6), textcoords="offset points",
                        ha="left" if side else "center", va="center" if side else "bottom", fontsize=7, color=INK2, zorder=7, bbox=HALO)
    return fov


def grid(ax, d, fov, color, lw=0.8):
    """The plate's pull on a square grid, magnified, inside the field of view."""
    gx, gy = np.arange(-100, 601, 50.0), np.arange(550, 901, 50.0)
    s = np.linspace(0, 1, 60)[:, None]
    lines = [np.array([x, gy[0]]) + s * [0, np.ptp(gy)] for x in gx] + [np.array([gx[0], y]) + s * [np.ptp(gx), 0] for y in gy]
    for p in lines:
        for q, c, w in ((p, "#e4e3dc", 0.8), (p + MAG * d["field"](p), color, lw)):
            line, = ax.plot(*q.T, color=c, lw=w, zorder=1 if q is p else 2)
            line.set_clip_path(fov)


def arrow(ax, a, b, color, lw=1.8, z=6):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9), zorder=z)


def main():
    d = compute()
    fig, ax = plt.subplots(2, 2, figsize=(WIDE, 4.2))
    b = int(np.flatnonzero(d["bad"])[0])
    star, off = d["xy"][b], d["res_joint"][b]
    seen = star + MAG * off
    left = {n: np.hypot(*d["res_free"][[i for i, q in enumerate(d["names"]) if q == n]].T).max() for n in set(d["names"])}

    a = ax[0, 0]
    base(a, d, "(a)  One star is measured in the wrong place", {n: n for n in d["names"]})
    a.plot(*d["tgt"], "*", color=TARGET, ms=12, mec="white", mew=0.6, zorder=6)
    a.text(d["tgt"][0], d["tgt"][1] + 16, "target", ha="center", fontsize=7, color=INK2)
    arrow(a, star, seen, BAD, 2.0)
    a.plot(*seen, "X", color=BAD, mec="white", mew=0.5, ms=8, zorder=7)
    a.text((star[0] + seen[0]) / 2, star[1] - 16, f"{off[0]:.0f} mas", ha="center", va="top", fontsize=8.5, weight="bold")
    a.plot([-60, 40], [546, 546], color=INK, lw=1.2, clip_on=False)
    a.text(-10, 551, '100" on the sky', ha="center", va="bottom", fontsize=6.5, color=INK2)
    a.plot([75, 75 + 50 * MAG], [546, 546], color=BAD, lw=2.0, clip_on=False)
    a.text(75 + 25 * MAG, 551, "50 mas shift", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ins = a.inset_axes([0.66, 0.70, 0.34, 0.28])
    ins.fill(*pickle_outline(), fc="#f6f5f1", ec=AXIS, lw=0.8)
    ins.add_patch(Rectangle((LIM[0], LIM[2]), LIM[1] - LIM[0], LIM[3] - LIM[2], fc="none", ec=INK2, lw=0.8))
    ins.set(xlim=(-600, 600), ylim=(430, 870), aspect="equal")
    ins.axis("off")

    a = ax[0, 1]
    fov = base(a, d, "(b)  A plate of its own bends to hide it", {n: f"{v:.0f} mas" for n, v in left.items()})
    grid(a, d, fov, MUTED)
    a.plot(*seen, "X", color=BAD, mec="white", mew=0.5, ms=8, zorder=6, alpha=0.45)
    arrow(a, seen, star + MAG * d["res_free"][b], INK, 1.6, z=7)
    a.text(-68, 544, "numbers: misfit left at each star", fontsize=7, color=INK2, va="bottom")

    a = ax[1, 0]
    fov = base(a, d, "(c)  The target is carried along", None)
    grid(a, d, fov, "#cfcec6", 0.7)
    new = d["tgt"] + MAG * d["target"]
    a.plot(*d["tgt"], "*", mfc="white", mec=TARGET, ms=12, mew=1.0, zorder=6)
    a.plot(*new, "*", color=TARGET, ms=12, mec="white", mew=0.6, zorder=8)
    arrow(a, d["tgt"] - [9, 0], new + [9, 0], TARGET, 1.8)
    a.text((d["tgt"][0] + new[0]) / 2, d["tgt"][1] + 14, f"{abs(d['target'][0]):.0f} mas", ha="center", va="bottom", fontsize=8.5,
           weight="bold", bbox=HALO, zorder=7)
    a.text(d["tgt"][0] + 24, d["tgt"][1], "true place", va="center", fontsize=7, color=INK2, bbox=HALO, zorder=5)
    a.text(new[0] - 17, new[1], "place found", ha="right", va="center", fontsize=7, color=INK2, bbox=HALO, zorder=5)

    a = ax[1, 1]
    a.set_title("(d)  A shared plate shape exposes it")
    free, joint = np.r_[d["res_free"][:, 0], d["track"][0] + d["target"][0]], np.r_[d["res_joint"][:, 0], d["track"][0]]
    y = np.r_[np.arange(len(d["bad"]))[::-1] + 1.4, 0.0]
    for i in range(len(y)):
        a.plot([free[i], joint[i]], [y[i]] * 2, color=GRID, lw=2.5, zorder=1, solid_capstyle="round")
    a.plot(free[:-1], y[:-1], "o", mfc="white", mec=INK2, mew=1.0, ms=5.5, zorder=3)
    a.plot(free[-1], 0, "*", mfc="white", mec=INK2, mew=1.0, ms=10, zorder=3)
    g = np.flatnonzero(~d["bad"])
    a.plot(joint[g], y[g], "o", color=REF, mec="white", mew=0.5, ms=6.5, zorder=4)
    a.plot(joint[b], y[b], "X", color=BAD, mec="white", mew=0.5, ms=8.5, zorder=4)
    a.plot(joint[-1], 0, "*", color=TARGET, mec="white", mew=0.5, ms=12, zorder=4)
    a.axvline(0, color=AXIS, lw=0.8, zorder=0)
    a.axhline(0.7, color=AXIS, lw=0.6)
    a.set(yticks=y, ylim=(-0.75, y.max() + 0.7), xlim=(-55, 74), xlabel="measured minus expected position along x [mas]")
    seen_before = [q in d["names"][:i] for i, q in enumerate(d["names"])]
    a.set_yticklabels([f"star {q}" + (" again" if s else "") for q, s in zip(d["names"], seen_before)] + ["target"])
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", length=0)
    note(a, "open: plate of\nthis orbit alone", (free[4] - 1, y[4]), (-52, y[2] + 0.1))
    note(a, "filled: plate shape shared\nby all orbits of the field", (joint[4] + 1.5, y[4]), (24, y[2] - 0.6))
    save(fig, "plate_absorbs")


if __name__ == "__main__":
    main()
