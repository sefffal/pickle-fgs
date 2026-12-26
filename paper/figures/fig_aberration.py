"""Differential aberration across the pickle in one real visit, relative to the alignment point.

Displacement (seen minus true) of a star anywhere in the field of view, in detector axes, for the first exposure of the orbit
f8rp10 of DT Cyg, and how much it changes until the last one 39 minutes later.  Exact special-relativistic formula
with the velocity of the Earth and of HST; the alignment point is the one in the header.
"""

from style import *

import reduce_field as rf
from astropy.time import Time
from matplotlib.patches import Polygon
from picklefgs import dva, io, refframe

SLUG, ORBIT = "dt_cyg", "f8rp10"


def shift(f, x, y):
    """(displacement (n, 2) [mas], alignment point [arcsec], velocity along the line of sight [km/s])."""
    h = f.header
    pos, vel = f.state_vector()
    t = Time(f.time_mjd_utc()[f.finelock_dv_mask()].mean(), format="mjd", scale="utc")
    v = refframe.observer_state(t, pos, vel).vel_km_s
    q = dva.attitude_quaternion(float(h["PRAV1"]), float(h["PDECV1"]), float(h["PROLV3"]), 1)
    point = dva.alignment_point(1, float(h["FGSOFFV2"]), float(h["FGSOFFV3"]), mjd_utc=t.mjd)
    ax, ay = dva.aberrate_xy(x, y, v, q, point, fgs=1, astfgs=1)
    axis = refframe.unit_vectors(float(h["PRAV1"]), float(h["PDECV1"]))
    return np.stack([ax - x, ay - y], 1) * 1e3, point, float(v @ axis), t


def main():
    paths = sorted(rf.raw_dir(SLUG).glob(f"{ORBIT}*"))
    files = [f for f in (io.read_observation(p).astrometer for p in paths) if f.finelock_dv_mask().sum() > 50]
    first, last = files[0], files[-1]
    q = np.radians(np.linspace(-41.6, 41.6, 60))
    edge = np.concatenate([np.stack([840 * np.sin(q), 840 * np.cos(q)], 1), np.stack([600 * np.sin(q[::-1]), 600 * np.cos(q[::-1])], 1)])
    r, p = np.meshgrid([640.0, 720.0, 800.0], np.radians(np.linspace(-38, 38, 9)))
    x, y = (r * np.sin(p)).ravel(), (r * np.cos(p)).ravel()
    d0, point, v0, t0 = shift(first, x, y)
    d1, _, v1, t1 = shift(last, x, y)
    at_edge = [shift(f, *edge.T)[0] for f in (first, last)]
    print(f"{first.rootname} {last.rootname}: {(t1 - t0).to_value('min'):.1f} min, alignment point {point}, velocity along the line of sight {v0:.1f}, {v1:.1f} km/s")
    print(f"largest displacement {np.hypot(*at_edge[0].T).max():.1f} mas, largest change {np.hypot(*(at_edge[1] - at_edge[0]).T).max():.1f} mas")

    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.1), sharex=True)
    for ax, d, scale, title in ((axes[0], d0, 4.5, f"(a) At the start: receding at {-v0:.1f} km/s"),
                                (axes[1], d1 - d0, 4.5, f"(b) Added within {(t1 - t0).to_value('min'):.0f} minutes: now at {-v1:.1f} km/s")):
        ax.add_patch(Polygon(edge, fc="#f3f2ec", ec=AXIS, lw=0.8, zorder=0))
        ax.quiver(x, y, *d.T, angles="xy", scale_units="xy", scale=1 / scale, width=0.006, color=TARGET, headwidth=4, headlength=4.5, headaxislength=4)
        ax.plot(*point, "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=5)
        ax.quiver([-150], [480], [20], [0], angles="xy", scale_units="xy", scale=1 / scale, width=0.006, color=INK, headwidth=4, headlength=4.5, headaxislength=4)
        ax.text(-50, 480, "20 mas", va="center", fontsize=7)
        ax.set(xlim=(-640, 640), ylim=(430, 900), ylabel="$y$ [arcsec]", title=title, yticks=[500, 600, 700, 800])
        ax.set_aspect("equal")
        ax.grid(False)
    note(axes[0], "alignment point", point, (240, 872))
    axes[1].set_xlabel("$x$ [arcsec]")
    save(fig, "aberration")


if __name__ == "__main__":
    main()
