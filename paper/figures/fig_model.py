"""Who shares what in the joint solve: the real design matrix of a small field (XO-1), x equations only.

Rows are exposures, grouped by orbit; columns are unknowns, grouped by meaning.  A filled cell means that the
exposure depends on that unknown.  The number of steps in each staircase is the number of separate values."""

from solver_tools import *
from matplotlib.colors import ListedColormap

SLUG = "xo1"
GAP = 3.0
SHADE = ["#b7d3f2", "#74aae6", "#2a78d6", "#123f78"]  # one value per orbit, per season, per roll family, for all orbits


def main():
    red, sy = reduce_star(SLUG)
    ns, nf, no = sy.ns, sy.nf, sy.no
    al = np.stack([sy.al[sy.o[i], 2 * sy.pos[i]] for i in range(sy.n)])  # x rows: (n, per-orbit columns)
    ag = np.stack([sy.ag[sy.o[i], 2 * sy.pos[i]] for i in range(sy.n)])
    roll = np.array([red.field.roll_v3[sy.rows[sy.o == k]][0] for k in range(no)])
    orbits = np.lexsort((np.arange(no), sy.fam))  # orbits of one roll family together
    order = np.concatenate([[i for i in np.flatnonzero(sy.o == k)[np.argsort(sy.is_t[sy.o == k], kind="stable")]] for k in orbits])
    row_o = np.array([int(np.flatnonzero(orbits == sy.o[i])[0]) for i in order])

    def local(cols):
        out = np.zeros((sy.n, no * len(cols)))
        for r, i in enumerate(order):
            out[r, row_o[r] * len(cols) + np.arange(len(cols))] = al[i, cols]
        return out

    def glob(cols):
        return ag[order][:, cols]

    here = np.unique(np.stack([sy.star, sy.season[sy.o]], 1)[~sy.is_t], axis=0)  # the (star, season) pairs, in the solver's order
    turn = list(dict.fromkeys(sy.season[orbits].tolist()))  # seasons in the order in which the figure shows them
    seasonal = [sy.n_static + sy.n_shape + 2 * i for i in np.lexsort((here[:, 0], [turn.index(k) for k in here[:, 1]]))]
    static = [2 * ns + 3 * nf + 2 * (nf * s + f) for f in range(nf) for s in range(ns)]
    groups = [("position", local([0]), 0), ("rotation", local([4]), 0), ("drift", local([2, 10]), 0),
              ("place of the target", local([8]), 0), ("small change of shape", local([5, 6, 7]), 0),
              ("scatter of each star", local([12 + 2 * s for s in range(ns + 1)]), 0),
              ("change of shape", glob([sy.n_static + 3 * k + c for k in turn for c in range(3)]), 1), ("shift of each star", glob(seasonal), 1),
              ("scale and shear", glob([2 * ns + c for f in range(nf) for c in range(3 * f, 3 * f + 3)]), 2),
              ("distortion at each star", glob(static), 2), ("error of the catalog", glob(list(range(2 * ns))), 3)]
    print(SLUG, "orbits", no, "rolls", roll[orbits].round(0), "families", sy.fam[orbits], "references", ns, "x rows", sy.n,
          "of the target", int(sy.is_t.sum()), "columns", sum(g[1].shape[1] for g in groups))

    fig, ax = plt.subplots(figsize=(WIDE, 3.75))
    ax.grid(False)
    y = np.arange(sy.n) + 1.6 * row_o + 2.5 * np.r_[0, np.cumsum(np.diff(sy.fam[orbits][row_o]) != 0)]
    x, spans = 0.0, []
    for g, (name, a, level) in enumerate(groups):
        if g and level != groups[g - 1][2]:
            x += 2.2 * GAP
        n = a.shape[1]
        for k in range(no):
            r = np.flatnonzero(row_o == k)
            ax.fill_between([x, x + n], y[r[0]] - 0.5, y[r[-1]] + 0.5, color="#f3f2ec", lw=0, zorder=0)
        rr, cc = np.nonzero(np.abs(a) > 1e-12)
        ax.bar(x + cc + 0.5, 1.0, width=1.0, bottom=y[rr] - 0.5, color=SHADE[level], ec="white", lw=0.15, zorder=2)
        spans.append((x, x + n, name, level))
        x += n + GAP
    ax.set(xlim=(-19, x), ylim=(y[-1] + 11, -26), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    for a, b, name, _ in spans:
        ax.plot([a, b], [-1.8, -1.8], color=INK2, lw=0.8)
        ax.text((a + b) / 2 - 1.0, -3.2, name, rotation=32, ha="left", va="bottom", fontsize=7.2, color=INK, rotation_mode="anchor")
    for level, text in enumerate(("a new value in every orbit", "one value\nper season", "one value per\nroll family", "one value\nfor all orbits")):
        a, b = min(s[0] for s in spans if s[3] == level), max(s[1] for s in spans if s[3] == level)
        ax.plot([a, b], [y[-1] + 2.6] * 2, color=SHADE[level], lw=2.4, solid_capstyle="butt")
        ax.text((a + b) / 2, y[-1] + 4.0, text, ha="center", va="top", fontsize=8, color=INK, weight="bold")
    for k in range(no):
        r = np.flatnonzero(row_o == k)
        t = sy.is_t[order[r]]
        for m, c in ((~t, REF), (t, TARGET)):
            ax.fill_between([-3.4, -1.6], y[r[m][0]] - 0.5, y[r[m][-1]] + 0.5, color=c, lw=0)
        ax.text(-4.4, y[r].mean(), f"orbit {k + 1}", ha="right", va="center", fontsize=7, color=INK2)
    for f in np.unique(sy.fam):
        r = np.flatnonzero(sy.fam[orbits][row_o] == f)
        ax.plot([-13.2] * 2, [y[r[0]] - 0.5, y[r[-1]] + 0.5], color=INK2, lw=0.8)
        ax.text(-14.4, y[r].mean(), f"roll {roll[sy.fam == f].mean():.0f}°", rotation=90, ha="right", va="center", fontsize=7, color=INK2)
    for dy, c, text in ((5.0, REF, "reference stars"), (9.0, TARGET, "target")):
        ax.fill_between([-3.4, -1.6], y[-1] + dy - 1.2, y[-1] + dy + 1.2, color=c, lw=0)
        ax.text(-4.4, y[-1] + dy, text, ha="right", va="center", fontsize=7, color=INK2)
    save(fig, "model")


if __name__ == "__main__":
    main()
