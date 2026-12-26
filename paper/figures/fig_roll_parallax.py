"""Why an error that is constant on the detector turns into a false parallax.

(a), (b): schematic.  HST keeps the same side to the Sun, so detector +x points away from the Sun in every
season, while parallax moves a star towards the Sun.  (c), (d): measured, from the epoch tables of all released
stars: the parallax factor of every orbit in detector axes, and the change of the fitted parallax for an
error of +1 mas along x or y at all epochs (generalised least squares with each file's own covariance).
"""

from style import *

from astropy.io import fits
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle


def released():
    """(parallax factors in detector axes (n, 2), response of the parallax to +1 mas in x and y per star, its error)."""
    factor, slope, sigma, n_short = [], [], [], 0
    for path in sorted((REPO / "products/epoch_astrometry").glob("*.fits")):
        with fits.open(path) as h:
            e, c, measured = h["EPOCHS"].data, np.asarray(h["COV_MARG"].data, float), h[0].header.get("PLXOK", True)
            m = np.stack([np.stack([e["M11"], e["M12"]], 1), np.stack([e["M21"], e["M22"]], 1)], 1).astype(float)
            sky = np.stack([e["PLXFAC_X"], e["PLXFAC_Y"]], 1).astype(float)
            t = np.asarray(e["JYEAR_TDB"], float)
        factor.append(np.einsum("nij,nj->ni", np.linalg.inv(m), sky))  # sky -> detector
        if not measured:
            n_short += 1
            continue
        a = np.zeros((2 * t.size, 5))
        for k in (0, 1):
            a[k::2, k], a[k::2, 2 + k], a[k::2, 4] = 1.0, t - t.mean(), sky[:, k]
        ci = np.linalg.inv(c)
        cov = np.linalg.inv(a.T @ ci @ a)
        slope.append([(cov @ a.T @ ci @ m[:, :, k].ravel())[4] for k in (0, 1)])
        sigma.append(np.sqrt(cov[4, 4]))
    return np.concatenate(factor), np.array(slope), np.array(sigma), n_short


def arrow(ax, a, b, color, lw=1.6, size=9, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=size, color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def bare(ax, xlim, ylim):
    ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[])
    ax.set_aspect("equal")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def from_above(ax):
    """The Earth's orbit, HST at two seasons, and the star between it and the background."""
    bare(ax, (-1.52, 1.52), (-0.62, 3.0))
    ax.add_patch(Ellipse((0, 0), 2.0, 0.42, fill=False, ec=AXIS, lw=0.9))
    ax.add_patch(Circle((0, 0), 0.13, fc=YELLOW, ec="none"))
    ax.text(0, -0.36, "Sun", ha="center", va="center", fontsize=7, color=INK2)
    star, sky = np.array([0, 1.55]), 2.62
    ax.plot([-1.4, 1.4], [sky, sky], color=AXIS, lw=0.9)
    ax.text(0, sky - 0.24, "distant sky", ha="center", va="center", fontsize=7, color=INK2)
    for side, name in ((-1, "season 1"), (1, "season 2")):
        at = np.array([side * 1.0, 0.0])
        way = star - at
        end = at + way * (sky - at[1]) / way[1]
        ax.plot([at[0], end[0]], [at[1], end[1]], color=TARGET, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.plot(*end, "*", color=TARGET, ms=8, mfc="white", mew=1.0, zorder=4)
        ax.text(end[0], sky + 0.25, name, ha="center", va="center", fontsize=7.5, color=INK)
        # the telescope: a tube along the line of sight, its lit side painted
        u = way / np.hypot(*way)
        v = np.array([-u[1], u[0]]) * (1 if side > 0 else -1)  # towards the Sun
        p = lambda s, w: at + s * u + w * v  # noqa: E731
        ax.add_patch(Polygon([p(-0.22, -0.11), p(0.30, -0.11), p(0.30, 0.11), p(-0.22, 0.11)], fc="#dcdad2", ec=INK2, lw=0.8, zorder=3))
        ax.add_patch(Polygon([p(-0.22, 0.05), p(0.30, 0.05), p(0.30, 0.11), p(-0.22, 0.11)], fc=YELLOW, ec="none", zorder=4))
        arrow(ax, p(0.04, -0.11), p(0.04, -0.48), XAX, size=8, zorder=5)
        ax.text(*(p(0.04, -0.48) + [side * 0.0, 0.14]), "$+x$", ha="center", va="center", fontsize=8, color=INK)
        ax.text(at[0], -0.46, name, ha="center", va="center", fontsize=7.5, color=INK)
    ax.plot(*star, "*", color=TARGET, ms=11, zorder=5)
    ax.text(star[0] + 0.17, star[1], "star", ha="left", va="center", fontsize=7, color=INK2)


def on_sky(ax, sun, name):
    """What the detector sees in one season.  ``sun``: +1 if the Sun is to the right."""
    bare(ax, (-6.3, 6.3), (-3.0, 1.5) if sun > 0 else (-1.5, 3.0))
    r, half = np.array([6.0, 8.4]), np.radians(41.6)  # 10' and 14' from the axis, to scale
    q = np.linspace(-half, half, 60)
    edge = np.concatenate([np.stack([r[1] * np.sin(q), r[1] * np.cos(q)], 1), np.stack([r[0] * np.sin(q[::-1]), r[0] * np.cos(q[::-1])], 1)])
    edge[:, 1] -= 7.28
    # +x away from the Sun; y up when the Sun is to the right, down otherwise (V2 = V3 x V1): a half turn
    ax.add_patch(Polygon(edge * sun, fc="#f3f2ec", ec=AXIS, lw=0.8, zorder=0))
    at = lambda x, y: (sun * x, sun * y)  # noqa: E731
    plx, err = 2.7, 1.15  # drawn lengths
    ax.plot(*zip(at(0, 0.95), at(0, -1.1)), color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.plot(*zip(at(plx, 0.15), at(plx, -0.7)), color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.plot(*at(plx, 0.15), "*", color=TARGET, ms=10, zorder=5)
    arrow(ax, at(0, 0.15), at(plx - 0.35, 0.15), TARGET, size=8)
    arrow(ax, at(plx, -0.5), at(plx - err, -0.5), BAD, size=8)
    arrow(ax, at(-1.5, -0.5), at(-3.4, -0.5), XAX, size=8)
    text = lambda x, y, t, **kw: ax.text(*at(x, y), t, **{**dict(ha="center", va="center", fontsize=7, color=INK), **kw})  # noqa: E731
    text(1.3, 0.62, "parallax")
    text(2.15, -1.05, "+1 mas error")
    text(-2.35, 0.03, "detector $+x$")
    text(0, -2.5, f"{name}: Sun at {'right' if sun > 0 else 'left'}")
    if sun > 0:
        ax.text(0, -4.05, "In both seasons the error shortens the shift:\nthe parallax comes out 1 mas too small.", ha="center",
                va="center", fontsize=7, color=INK2)


def main():
    factor, slope, sigma, n_short = released()
    angle = np.degrees(np.arctan2(factor[:, 1], -factor[:, 0]))
    q = np.percentile(slope, [5, 16, 50, 84, 95], axis=0)
    print(f"{len(factor)} orbits of {len(slope) + n_short} stars; angle between parallax and -x: 68 % within {np.percentile(abs(angle), 68):.1f}, "
          f"95 % within {np.percentile(abs(angle), 95):.1f}, largest {abs(angle).max():.1f} deg")
    print(f"length of the parallax factor: median {np.median(np.hypot(*factor.T)):.2f}")
    print(f"{len(slope)} stars with a measured parallax ({n_short} without)")
    print("d(parallax)/d(x): 5, 16, 50, 84, 95 %", q[:, 0].round(3), "\nd(parallax)/d(y):", q[:, 1].round(3))
    good = sigma < 3
    print(f"{good.sum()} stars with an error below 3 mas: x {slope[good, 0].min():.2f} .. {slope[good, 0].max():.2f}, median "
          f"{np.median(slope[good, 0]):.3f}; y {slope[good, 1].min():.2f} .. {slope[good, 1].max():.2f}, median {np.median(slope[good, 1]):.3f}")

    fig = plt.figure(figsize=(WIDE, 3.25))
    g = fig.add_gridspec(2, 3, width_ratios=[2.0, 2.45, 2.35], height_ratios=[1.5, 1])
    a = fig.add_subplot(g[:, 0])
    from_above(a)
    a.set_title("(a) From above (schematic)")
    b = g[:, 1].subgridspec(2, 1, hspace=0.02)
    b1, b2 = fig.add_subplot(b[0]), fig.add_subplot(b[1])
    on_sky(b1, 1, "season 1")
    on_sky(b2, -1, "season 2")
    b1.set_title("(b) On the sky (schematic)")

    c = fig.add_subplot(g[0, 2])
    c.add_patch(Circle((0, 0), 1, fill=False, ec=AXIS, lw=0.7, ls=(0, (3, 2))))
    c.plot(*factor.T, "o", ms=2.2, mfc=TARGET, mec="none", alpha=0.35)
    c.plot(0, 0, "+", color=INK2, ms=6, mew=0.8)
    c.set(xlim=(-1.17, 0.28), ylim=(-0.55, 0.55), xlabel="parallax factor along $x$", ylabel="along $y$",
          xticks=[-1, -0.5, 0], yticks=[-0.5, 0, 0.5])
    c.set_aspect("equal")
    c.set_title(f"(c) The {len(factor)} real epochs")
    c.text(0.26, 0.42, "parallax always moves\nthe star along $-x$", ha="right", va="center", fontsize=7, color=INK,
           bbox=dict(fc="white", ec="none", pad=1))

    d = fig.add_subplot(g[1, 2])
    bins = np.arange(-1.525, 0.62, 0.05)
    d.hist(slope[good, 0], bins, color=XAX)
    d.hist(slope[good, 1], bins, color=YAX)
    d.set(xlim=(-1.56, 0.62), xlabel="change of the parallax [mas]", ylabel="stars", xticks=[-1.5, -1, -0.5, 0, 0.5])
    d.grid(axis="x", visible=False)
    d.set_title(f"(d) Effect of a +1 mas error, {good.sum()} stars")
    top = d.get_ylim()[1]
    d.text(-1.12, 0.75 * top, "along $x$", fontsize=7.5, ha="right", va="center")
    d.text(0.12, 0.6 * top, "along $y$", fontsize=7.5, ha="left", va="center")
    save(fig, "roll_parallax")


if __name__ == "__main__":
    main()
