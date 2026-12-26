"""One exposure from the previous star to fine lock: f6cs070am, a reference star of
G = 12.3 in the field of AM CVn, 2001 November 9 (F583W).

Top: path of the 5 arcsec aperture relative to the star at three scales.  Bottom: total
counts of the four tubes, and the fringe signals S_x and S_y during the walk-down.
Colors: the stage reported by the status flags of the telemetry."""

from instrument_tools import *

from matplotlib.patches import ConnectionPatch, Rectangle

ROOT = "f6cs070am"
COLOR = (MUTED, YELLOW, GREEN, MAGENTA, INK)

f = io.read_fgs_fits(REPO / f"data/raw/am_cvn/mastDownload/HST/{ROOT}/{ROOT}_a1f.fits")
s, t = stages(f), np.arange(f.n_samples) / 40.0
x, y = geometry.ss_to_xy(f.ssenca, f.ssencb, 1)
x, y = x - np.median(x[s == 4]), y - np.median(y[s == 4])
ax_, bx, ay, by = tubes(f)
total = sum(p.astype(float) for p in f.pmt)  # dark included
first = [np.flatnonzero(s == k)[0] for k in range(5)]
print(f.header["TARGNAME"], f.filter, f.obs_start_time().isot)
for k, name in enumerate(STAGES):
    m = s == k
    print(f"{name}: {m.sum() / 40:.1f} s, from t = {t[first[k]]:.1f} s, starts {np.hypot(x[first[k]], y[first[k]]):.2f} arcsec from the star, "
          f"median counts {np.median(total[m]):.0f}")


def path(ax, scale=1.0, **kw):
    for k in range(5):
        m = np.where(s == k, 1.0, np.nan)
        ax.plot(x * m * scale, y * m * scale, color=COLOR[k], **kw)


def zoom(a, box, b):
    """Mark ``box`` (x0, y0, width, height) in axes ``a`` and tie its right side to axes ``b``."""
    a.add_patch(Rectangle(box[:2], box[2], box[3], fc="none", ec=INK2, lw=0.8, zorder=7))
    for k in (0, 1):
        fig.add_artist(ConnectionPatch((box[0] + box[2], box[1] + k * box[3]), (0, k), "data", "axes fraction",
                                       axesA=a, axesB=b, color=AXIS, lw=0.7, zorder=0))


fig = plt.figure(figsize=(WIDE, 4.25))
gs = fig.add_gridspec(2, 6, height_ratios=[1.32, 1])
a, b, c = (fig.add_subplot(gs[0, 2 * k:2 * k + 2]) for k in range(3))
d, e = fig.add_subplot(gs[1, :3]), fig.add_subplot(gs[1, 3:])

path(a, lw=1.6)
a.set(xlim=(-10, 56), ylim=(-13, 53), title="(a) Slew", xlabel="x [arcsec]", ylabel="y [arcsec]")
a.text(26, 12, "from the\nprevious star", fontsize=7, color=INK2)

path(b, lw=1.0)
b.set(xlim=(-5, 6), ylim=(-4, 7), title="(b) Search, CoarseTrack", xlabel="x [arcsec]", ylabel="y [arcsec]")
b.text(3.6, 6.1, "slew ends", fontsize=7, color=INK2, ha="right")
note(b, "spiral\nsearch", (x[first[1] + 12], y[first[1] + 12]), (-4.8, 4.6))
note(b, "circles close in\non the star", (2.3, -0.9), (1.9, -3.2))

m = np.where(s == 2, 1e3, np.nan)
c.plot(x * m, y * m, color=GREEN, lw=0.8, alpha=0.5)
for k in (3, 4):
    c.plot(x[s == k] * 1e3, y[s == k] * 1e3, ".-", color=COLOR[k], lw=0.8, ms=2.5)
c.set(xlim=(-330, 520), ylim=(-90, 900), title="(c) WalkDown, FineLock", xlabel="x [mas]", ylabel="y [mas]")
c.text(150, 760, "steps along\nboth axes", ha="right", fontsize=7, color=INK2)
note(c, "x fringe found", (8, 500), (-310, 560))
note(c, "y fringe found:\nlocked", (-12, 5), (-310, 235), bbox=dict(fc="white", ec="none", pad=0.5))
c.text(272, 400, "from the last\ncircle", fontsize=7, color=INK2)
zoom(a, (-5, -4, 11, 11), b)
zoom(b, (-0.33, -0.09, 0.85, 0.99), c)

for k in range(5):
    m = s == k
    d.plot(t[m], total[m], ".", ms=1.6, mew=0, color=COLOR[k])
d.set(yscale="log", ylim=(6, 6000), xlim=(0, 79), xlabel="time [s]", ylabel="counts in 25 ms", title="(d) Light on the four tubes")
edge = [t[i] for i in first] + [79]
for k, name in enumerate(STAGES):
    d.axvspan(edge[k], edge[k + 1], ymin=0.955, color=COLOR[k], lw=0)
for k, name, at in ((0, "slew", 13), (1, "search", 25.6), (2, "CoarseTrack", 33.4), (4, "FineLock", 61)):
    d.text(at, 2900, name, ha="right" if k == 1 else "center", va="center", fontsize=7)
note(d, "WalkDown", (40.7, 1100), (42.5, 1900))
note(d, "empty sky", (15.6, 12), (1.2, 9.5))
d.text(1.2, 90, "previous star", fontsize=7, color=INK2)
d.text(31.8, 160, "half the light:\naperture circles\naround the star", fontsize=7, color=INK2, va="top")

w0 = first[3]
near = np.arange(w0, w0 + 40 * 5)
for (p, q), color in (((ax_, bx), XAX), ((ay, by), YAX)):
    v = (p - q) / (p + q)
    v = v - v[w0:w0 + 16].mean()  # the sensor does the same with the first 0.4 s
    e.plot(t[near] - t[w0], v[near], ".", ms=2, color=color, alpha=0.4, mew=0)
    e.plot(t[near] - t[w0], np.convolve(v, np.ones(3) / 3, "same")[near], color=color, lw=1.2)
lock = t[first[4]] - t[w0]
for k, u, v in ((3, 0, lock), (4, lock, 5)):
    e.axvspan(u, v, ymin=0.955, color=COLOR[k], lw=0)
    e.text((u + v) / 2, 0.69, STAGES[k], ha="center", va="center", fontsize=7)
e.set(xlim=(0, 5), ylim=(-0.9, 0.9), xlabel="time since the start of the WalkDown [s]", ylabel=r"fringe signal $S$", title="(e) First the x fringe, then the y fringe")
e.text(1.05, -0.55, r"$S_x$", ha="right", fontsize=9)
e.text(2.6, -0.6, r"$S_y$", ha="right", fontsize=9)
e.text(3.92, -0.62, "the servo holds\nboth signals near zero", ha="center", va="center", fontsize=7, color=INK2)
save(fig, "acquisition")
