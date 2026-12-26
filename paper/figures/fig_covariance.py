"""Epochs share their errors: the correlation matrix of the 52 epochs of ups And, from the released file.

Epochs are ordered by roll family, first all right ascensions, then all declinations."""

from style import *
from astropy.io import fits
from picklefgs.jointplates import roll_families, seasons


def main():
    with fits.open(REPO / "products/epoch_astrometry/ups_and_fgs1r.fits") as h:
        ep, c = h["EPOCHS"].data, np.array(h["COV_MARG"].data, float)
        roll, t = np.array(ep["ROLL_V3_DEG"], float), np.array(ep["JYEAR_TDB"], float)
    m, fam = roll.size, roll_families(roll)
    order = np.lexsort((t, roll))
    i = np.r_[2 * order, 2 * order + 1]
    s = np.sqrt(np.diag(c))
    r = (c / np.outer(s, s))[np.ix_(i, i)]
    f = fam[order]
    same, off = f[:, None] == f[None], ~np.eye(m, dtype=bool)
    ra, dec, cross = r[:m, :m], r[m:, m:], r[:m, m:]
    lab = seasons(t, fam)[order]
    season = lab[:, None] == lab[None]
    means = {"same roll": [q[same & off].mean() for q in (ra, dec)], "same season": [q[season & off].mean() for q in (ra, dec)],
             "same roll, other season": [q[same & ~season].mean() for q in (ra, dec)], "other roll": [q[~same].mean() for q in (ra, dec)],
             "RA with Dec": [cross.mean(), np.abs(cross).max()]}
    print(m, "epochs, rolls", [f"{roll[fam == k].mean():.0f} ({(fam == k).sum()})" for k in np.unique(fam)], means,
          "sigma", s[0::2].mean().round(2), s[1::2].mean().round(2), "min", r.min().round(2))

    fig, ax = plt.subplots(figsize=(COL, 2.95))
    ax.grid(False)
    im = ax.imshow(r, cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
    edge = [0] + [int(np.flatnonzero(f == k)[-1]) + 1 for k in np.unique(f)]
    for k in range(2):
        ax.axhline(m - 0.5, color="white", lw=2.2)
        ax.axvline(m - 0.5, color="white", lw=2.2)
    for b in (0, m):
        for a, z, k in zip(edge[:-1], edge[1:], np.unique(f)):
            ax.plot([-3.0] * 2, [b + a + 0.3, b + z - 1.3], color=INK2, lw=1.0, clip_on=False)
            ax.text(-5, b + (a + z - 1) / 2, f"{roll[fam == k].mean():.0f}°", ha="right", va="center", fontsize=6.5, color=INK2)
    for b, name in ((0, "right ascension"), (m, "declination")):
        ax.text(b + m / 2, -3, name, ha="center", va="bottom", fontsize=7.5)
        ax.text(-19, b + m / 2, name, ha="center", va="center", rotation=90, fontsize=7.5)
    ax.text(-5, -3, "roll", ha="right", va="bottom", fontsize=6.5, color=INK2)

    def mark(row, col, text, xy):
        ax.annotate(text, (col, row), xy, fontsize=7, color=INK, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.92), arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
        ax.plot(col, row, "o", color=INK, ms=2.2, zorder=6)

    q = [0.5 * (a + z - 1) for a, z in zip(edge[:-1], edge[1:])]
    big = int(np.argmax(np.diff(edge)))
    mark(m + edge[big] + 17, m + edge[big] + 3, f"same roll:\n{means['same roll, other season'][1]:.2f}", (m + 13, m + 43))
    mark(m + edge[big] + 1, m + edge[big] + 4, f"same season:\n{means['same season'][1]:.2f}", (m + 39, m + 8))
    mark(q[1] + 4, edge[-1] - 5, f"other roll:\n{means['other roll'][0]:.2f}", (31, 7))
    ax.text(m * 0.5, m * 1.5, "RA with Dec:\nalmost none", ha="center", va="center", fontsize=7)
    ax.set(xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02, aspect=22)
    cb.outline.set_visible(False)
    cb.set_label("correlation of two epochs' errors", fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=0)
    save(fig, "covariance")


if __name__ == "__main__":
    main()
