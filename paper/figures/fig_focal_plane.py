"""From the whole focal plane to one interference fringe, in four steps of scale.

(a) The three pickles around HST's optical axis (Instrument Handbook sections 1.4.5, 2.6.1), in
the detector axes of FGS1r; the full Moon for scale.  (b) FGS1r and every position-mode
exposure of this unit in the fields of the release.  (c) The 5 x 5 arcsec aperture.
(d) The measured x fringe of the single star Upgren 69 (as in fig_interferometer.py)."""

from instrument_tools import *

from matplotlib.patches import Circle, ConnectionPatch, Polygon, Rectangle


def frame(ax):
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    for s in ax.spines.values():
        s.set(visible=True, color=AXIS, lw=0.8)


def bar(ax, x, y, length, text, **kw):
    ax.plot([x, x + length], [y, y], color=INK, lw=1.6, solid_capstyle="butt", zorder=8)
    ax.text(x + length / 2, y, text, ha="center", va="bottom", fontsize=7, zorder=8, **kw)


def zoom(fig, a, xy, b, corners, zorder=0):
    """Two thin lines from a small box in axes ``a`` to the corners of axes ``b``."""
    for c in corners:
        fig.add_artist(ConnectionPatch(xy, c, "data", "axes fraction", axesA=a, axesB=b, color=MUTED, lw=0.7, zorder=zorder))


x, y, filt = map(np.array, zip(*((m.x_arcsec, m.y_arcsec, f) for f, m in exposures())))
nd = filt == "F5ND"
spot = np.median(x[nd]), np.median(y[nd])
r, az = np.hypot(x, y), np.degrees(np.arctan2(x, y))
print(f"{x.size} exposures at {len(np.unique(np.c_[x, y].round(), axis=0))} places, {nd.sum()} through F5ND; radius {r.min():.0f}-{r.max():.0f} arcsec, azimuth {az.min():.1f} to {az.max():.1f} deg")
near = np.hypot(x[nd] - spot[0], y[nd] - spot[1]) < 10
print(f"F5ND spot ({spot[0]:.0f}, {spot[1]:.0f}), {100 * near.mean():.0f}% of the F5ND exposures within 10 arcsec of it")

fig = plt.figure(figsize=(WIDE, 3.35), layout="none")
A = fig.add_axes([0.005, 0.03, 0.44, 0.9])
B = fig.add_axes([0.475, 0.53, 0.52, 0.4])
C = fig.add_axes([0.475, 0.04, 0.1605, 0.34])
E = fig.add_axes([0.735, 0.145, 0.25, 0.235])
ox, oy = outline()

# (a) focal plane [arcmin]
A.add_patch(Circle((0, 0), 31.1 / 2, fc="#f6f5f0", ec="none"))
A.text(0, -4.6, "gray disk: the full Moon", ha="center", fontsize=7, color=INK2)
for turn, name, use in ((0, "FGS1r", "measures"), (-90, "FGS2", "guides"), (180, "FGS3", "guides")):
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    A.add_patch(Polygon(np.c_[c * ox - s * oy, s * ox + c * oy] / 60, fc=LIGHT["target"] if use == "measures" else "white",
                        ec=BLUE if use == "measures" else MUTED, lw=1))
    px, py = -s * 12, c * 12
    A.text(px, py, f"{name}\n{use}", ha="center", va="center", fontsize=7.5, rotation=turn if turn == -90 else 0,
           fontweight="bold" if use == "measures" else "normal")
A.plot(0, 0, "+", ms=9, color=INK, mew=1.2)
A.text(0.7, 0.5, "optical axis", fontsize=7, color=INK2)
for dx, dy, n in ((3.2, 0, "x"), (0, 3.2, "y")):
    A.annotate("", (-7 + dx, 1.5 + dy), (-7, 1.5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=8, shrinkA=0, shrinkB=0))
    A.text(-7 + 1.2 * dx, 1.5 + 1.2 * dy, n, ha="center", va="center", fontsize=8)
bar(A, -15.3, -14.9, 5, "5 arcmin")
A.set(xlim=(-15.9, 15.9), ylim=(-15.9, 15.9), aspect="equal")
A.axis("off")
A.set_title("(a) Focal plane", y=0.985)

# (b) FGS1r [arcsec]
B.add_patch(Polygon(np.c_[ox, oy], fc="white", ec=BLUE, lw=1))
places = np.unique(np.c_[x, y].round(), axis=0)  # repeated exposures of a star fall on one point
B.plot(*places.T, "o", ms=0.9, mew=0, color=BLUE, alpha=0.6)
B.plot(*spot, "o", ms=9, mfc="none", mec=INK, mew=1.1)
note(B, "usual spot for\nbright targets", (spot[0], spot[1] - 22), (-60, 540), ha="left")
B.add_patch(Rectangle((-302, 422), 5, 5, color=INK, lw=0))
B.text(-285, 424, "one aperture, to scale", ha="left", va="center", fontsize=7, color=INK2)
bar(B, 450, 440, 120, "2 arcmin")
B.set(xlim=(-600, 600), ylim=(410, 860), aspect="equal")
B.axis("off")
B.set_title("(b) FGS1r and the stars it measured", y=0.985)

# (c) aperture [arcsec]
frame(C)
C.set_facecolor("none")
C.add_patch(Rectangle((-0.1, -0.1), 0.2, 0.2, fc="none", ec=INK, lw=0.8, zorder=6))
C.text(-0.25, 0.3, "star", ha="right", fontsize=7, color=INK2)
C.plot(0, 0, "o", ms=2, color=BLUE)
bar(C, -2.1, -2.2, 1, "1 arcsec")
C.set(xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), aspect="equal")
C.set_title("(c) The aperture", y=1.0, bbox=dict(fc="white", ec="none", pad=1.5))

# (d) fringe [mas]
xs, a, b, _ = single_star_fringe(0)
E.axhline(0, color=AXIS, lw=0.7)
E.plot(xs, (a - b) / (a + b), color=XAX, lw=1.7)
E.set(xlim=(-100, 100), ylim=(-0.8, 0.8), xlabel="x [mas]", ylabel=r"$S_x$", yticks=[-0.5, 0, 0.5])
E.annotate("", (-16, 0.69), (21, 0.69), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
E.text(25, 0.67, "about 40 mas", fontsize=7, va="center")
E.set_title("(d) The fringe", y=1.02)

zoom(fig, A, (9.46, 10.32), B, ((0.0, 0.95), (0.0, 0.12)), zorder=10)
zoom(fig, B, (-299.5, 420), C, ((1.0, 1.0), (0.0, 1.0)))
zoom(fig, C, (0.1, 0.1), E, ((0.0, 1.0),))
zoom(fig, C, (0.1, -0.1), E, ((0.0, 0.0),))
save(fig, "focal_plane")
