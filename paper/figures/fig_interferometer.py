"""From the tilt of a wavefront to the S-curve.

Top (schematic): a Koesters prism seen from the side for three tilts of the star's
wavefront.  The paths follow the geometry of a 60-degree prism; the shading of the two
exit beams is the interference of the two halves of the pupil at 583 nm.  Bottom (real):
counts of the two x tubes and their normalized difference S_x while the field of view
was swept across the single star Upgren 69 (f6b20102m, 12 co-added scans, F583W).  Dashed:
S_x computed for a perfect 2.4 m telescope with HST's central obscuration."""

from instrument_tools import *

from matplotlib.patches import Polygon, Rectangle

TUBE_A, TUBE_B = MAGENTA, GREEN
TILTS = (-20.0, 0.0, 20.0)  # sky offset [mas]
D, LAM = 2.4, 583e-9  # aperture [m], wavelength [m]
LIGHT_MAP = matplotlib.colors.LinearSegmentedColormap.from_list("light", ["#f1f0ea", "#f6d98c", "#eda100"])


def phase(u, mas, lam=LAM):
    """Phase between the rays at +u and -u [m] from the prism's coated plane."""
    return 4 * np.pi * u * np.radians(mas / 3.6e6) / lam


def ideal(mas):
    """S for a perfect wavefront through the obscured circular aperture, averaged over the band
    (flat star, tube efficiency falling from 18% at 400 nm to 2% at 700 nm)."""
    u = np.linspace(0, D / 2, 400)
    chord = np.sqrt((D / 2) ** 2 - u**2) - np.sqrt(np.maximum((0.33 * D / 2) ** 2 - u**2, 0))
    lam = np.linspace(460e-9, 700e-9, 60)
    eff = np.interp(lam, [400e-9, 700e-9], [0.18, 0.02])
    s = np.sin(phase(u[:, None, None], mas[None, :, None], lam[None, None, :]))
    return -(s * chord[:, None, None] * eff).sum((0, 2)) / (chord.sum() * eff.sum())


def prism(ax, mas):
    """The prism, apex at the origin; pupil half-width = 1 on the drawing."""
    s30, c30 = 0.5, np.sqrt(3) / 2
    top = 1.25 / np.tan(np.radians(30))
    ax.add_patch(Polygon([(0, 0), (1.25, top), (-1.25, top)], fc="#eef4fc", ec=INK2, lw=0.9, zorder=3))
    ax.plot([0, 0], [0, top], color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=4)
    # exit beams, strip by strip: brightness against distance from the apex
    n = 40
    for k in range(n):
        u0, u1 = k / n, (k + 1) / n
        d = np.sin(phase((u0 + u1) / 2 * D / 2, mas))
        for sign, bright in ((-1, 1 - d), (1, 1 + d)):  # left tube A, right tube B
            q = [np.array([sign * s30 * u, c30 * u]) for u in (u0, u1)]
            out = np.array([sign * c30, -s30]) * 1.15
            ax.add_patch(Polygon([q[0], q[1], q[1] + out, q[0] + out], fc=LIGHT_MAP(bright / 2), ec=LIGHT_MAP(bright / 2), lw=0.3, zorder=2))
    # one pair of rays
    for sign in (-1, 1):
        u = 0.72 * sign
        x = [u, u, 0, -s30 * u]
        lead = -np.tan(np.radians(9 * np.sign(mas))) * u
        y = [top + 0.55 + lead, abs(u) / np.tan(np.radians(30)), abs(u) * 2 / np.sqrt(3), c30 * abs(u)]
        ax.plot(x, y, color=INK, lw=0.9, zorder=5)
        ax.plot([0, s30 * u], [y[2], y[3]], color=INK, lw=0.9, zorder=5)
        ax.annotate("", (u, top - 0.25), (u, top + 0.2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=7), zorder=5)
    # wavefront
    w = np.array([-1.05, 1.05])
    ax.plot(w, top + 0.55 - np.tan(np.radians(9 * np.sign(mas))) * w, color=XAX, lw=2.4, zorder=6, solid_capstyle="round")
    if mas:
        ax.plot(w, [top + 0.55] * 2, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=5)
    # tubes, filled to the total light
    u = np.linspace(0, 1, 200)
    d = np.mean(np.sin(phase(u * D / 2, mas)))
    for sign, level, color, name in ((-1, 1 - d, TUBE_A, "A"), (1, 1 + d, TUBE_B, "B")):
        x0 = 1.9 * sign - 0.2
        ax.add_patch(Rectangle((x0, -0.55), 0.4, 1.3, fc="white", ec=INK2, lw=0.8, zorder=7))
        ax.add_patch(Rectangle((x0, -0.55), 0.4, 1.3 * level / 2, fc=color, ec="none", zorder=7))
        ax.text(x0 + 0.2, 0.84, name, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set(xlim=(-2.25, 2.25), ylim=(-1.05, 3.2), aspect="equal")
    ax.axis("off")


x, A, B, n_scan = single_star_fringe(0)
S = (A - B) / (A + B)
S0 = np.nanmedian(S[np.abs(x) > 120])  # unequal tubes
print(f"{n_scan} scans; S from {np.nanmax(S):.2f} at {x[np.nanargmax(S)]:.0f} mas to {np.nanmin(S):.2f} at {x[np.nanargmin(S)]:.0f} mas")
grid = np.linspace(-150, 150, 601)
curve = ideal(grid)
print(f"ideal: {curve.max():.2f} at {grid[curve.argmax()]:.0f} mas; a tilt of 20 mas puts one edge of the pupil "
      f"{D * np.radians(20 / 3.6e6) * 1e6:.2f} um ahead of the other")

fig = plt.figure(figsize=(WIDE, 3.95))
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.18])
for k, (mas, ax) in enumerate(zip(TILTS, top.subplots(1, 3))):
    prism(ax, mas)
    ax.set_title(f"({'abc'[k]}) " + ("Star 20 mas to one side", "Star on axis", "Star 20 mas to the other side")[k], loc="center")
    ax.text(0, -1.0, ("A bright, B faint", "A = B", "A faint, B bright")[k], ha="center", fontsize=7.5, color=INK2)
    if k == 0:
        ax.text(-1.1, 2.86, "wavefront", ha="right", fontsize=7, color=INK2)
        ax.text(1.2, 1.72, "Koesters\nprism", ha="left", va="center", fontsize=7, color=INK2)

left, right = bottom.subplots(1, 2, sharex=True)
left.plot(x, A, color=TUBE_A)
left.plot(x, B, color=TUBE_B)
left.set(ylabel="counts in 25 ms", ylim=(0, None), title="(d) Real star: the two tubes")
left.text(-33, np.nanmax(A), "tube A", ha="right", va="center", fontsize=8)
left.text(33, np.nanmax(B), "tube B", ha="left", va="center", fontsize=8)
right.axhline(0, color=AXIS, lw=0.7)
right.plot(grid, curve, color=MUTED, lw=1, ls=(0, (3, 2)))
right.plot(x, S, color=XAX, lw=1.8)
right.set(ylabel=r"$S_x=(A-B)/(A+B)$", ylim=(-0.85, 0.85), title="(e) Real star: the S-curve")
for k, mas in enumerate(TILTS):
    v = np.interp(mas, x, S)
    right.plot(mas, v, "o", ms=11, mfc="white", mec=XAX, mew=1.1, zorder=5)
    right.text(mas, v - 0.005, "abc"[k], ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=6)
note(right, "perfect telescope\n(computed)", (-38, np.interp(-38, grid, curve)), (-140, 0.55))
note(right, "null: where FGS locks", (4, 0.0), (52, 0.42))
for ax in (left, right):
    ax.set(xlim=(-150, 150), xlabel="offset of the field of view from the star, x [mas]")
save(fig, "interferometer")
