"""How the search finds wrong locks: one real orbit (f6bm02 of eps Eri) with two of them.

(a) The log evidence of all 231 sets of exposures that the search tried to leave out, relative to the best.
(b), (c) Residuals in y of the orbit's exposures with everything kept, and with the best set left out."""

from solver_tools import *

ORBIT = "f6bm02"


def spread(v, width, step):
    """Horizontal offsets that keep dots of nearly equal height side by side."""
    x, taken = np.zeros(len(v)), {}
    for q in np.argsort(-v):
        k = int(np.round(v[q] / step))
        n = taken.get(k, 0)
        taken[k] = n + 1
        x[q] = ((n + 1) // 2) * (1 if n % 2 else -1)
    return np.clip(x * width, -0.42, 0.42)


def main():
    red, sy = reduce_star("eps_eri")
    rows, subs, score, residuals = score_subsets(red, sy, ORBIT)
    names, stars = rootnames(red, sy)[rows], [n[-3:] for n in sy.names[rows]]
    is_t, minutes = sy.is_t[rows], sy.t[rows] * 10.0
    minutes = minutes - minutes.min()
    best = int(np.argmax(score))
    rel, bad = score - score[best], set(subs[best])
    p = 1.0 / np.exp(rel).sum()
    assert np.isclose(p, red.joint.subset_prob[ORBIT], atol=1e-4)
    print(len(subs), "sets; best leaves out", [names[a] for a in bad], f"p = {p:.5f}")
    have = np.array([len(bad & set(s)) for s in subs])
    size = np.array([len(s) for s in subs])
    for n in range(3):
        print(f"  {n} of the two left out: {(have == n).sum()} sets, ln p from {rel[have == n].max():.0f} to {rel[have == n].min():.0f}")
    before, after = residuals(()), residuals(subs[best])
    for a in range(len(rows)):
        print("  ", names[a], stars[a], f"{minutes[a]:.1f} min", before[a].round(1), after[a].round(1), "WRONG" if a in bad else "")

    fig, ax = plt.subplots(1, 3, figsize=(WIDE, 2.75), width_ratios=[1.5, 1, 1])
    a = ax[0]
    a.set_title("(a)  Every set is tried")
    for n, c, z in ((0, "#bdbbb1", 2), (1, MUTED, 3), (2, INK, 4)):
        for s in np.unique(size):
            m = (have == n) & (size == s)
            m[best] = False
            a.plot(s + spread(rel[m], 0.055, 9.0), rel[m], "o", color=c, ms=2.9, mec="white", mew=0.25, zorder=z)
    a.plot(size[best], 0, "X", color=BAD, mec="white", mew=0.5, ms=9, zorder=6)
    a.set(xlim=(-0.75, 6.1), ylim=(-440, 45), xticks=range(5), xlabel="exposures left out", ylabel="log posterior, relative to the best")
    a.grid(axis="x", visible=False)
    a.text(1.72, 4, f"the best set:\nprobability {p:.4f}", ha="right", va="center", fontsize=7, color=INK)
    a.text(4.5, 38, "left out:", va="center", fontsize=7, color=INK2)
    for y, t, c in ((-14, "both wrong\nlocks", INK), (-243, "one of them", MUTED), (-372, "neither", "#bdbbb1")):
        a.plot(4.6, y, "o", color=c, ms=4.5, mec="white", mew=0.3)
        a.text(4.78, y, t, va="center", fontsize=7, color=INK2, linespacing=1.0)
    note(a, "everything\nkept", (0, rel[subs.index(())] + 8), (-0.6, -325))

    for a, res, title in ((ax[1], before, "(b)  All exposures kept"), (ax[2], after, "(c)  The best set left out")):
        a.set_title(title)
        a.axhline(0, color=AXIS, lw=0.8, zorder=0)
        shown = bad if res is after else set()
        for q in range(len(rows)):
            if q in shown:
                a.plot(minutes[q], res[q, 1], "X", color=BAD, mec="white", mew=0.5, ms=8.5, zorder=4)
            else:
                a.plot(minutes[q], res[q, 1], "*" if is_t[q] else "o", color=TARGET if is_t[q] else REF, mec="white", mew=0.5,
                       ms=10 if is_t[q] else 6.5, zorder=3)
        a.set(xlim=(-2, minutes.max() + 3), ylim=(-32, 82), xlabel="minutes into the orbit")
        a.grid(axis="x", visible=False)
    ax[1].set_ylabel("measured minus expected y [mas]")
    lab = {i: stars[i] for i in range(len(rows)) if not is_t[i]}
    for i, n in lab.items():
        up = before[i, 1] > 10
        ax[1].annotate(n, (minutes[i], before[i, 1]), (0, 6 if up else -6), textcoords="offset points", ha="center",
                       va="bottom" if up else "top", fontsize=6.5, color=INK2)
        if i in bad:
            ax[2].annotate(n, (minutes[i], after[i, 1]), (0, 6), textcoords="offset points", ha="center", fontsize=6.5, color=INK2)
    t0 = int(np.flatnonzero(is_t)[1])
    note(ax[1], "target", (minutes[t0], before[t0, 1] + 2), (minutes[t0] - 1, 30), ha="center")
    ax[2].text(0.03, 0.5, "all others\nwithin 2.5 mas", transform=ax[2].transAxes, fontsize=7, color=INK2, va="center")
    save(fig, "mislock_search")


if __name__ == "__main__":
    main()
