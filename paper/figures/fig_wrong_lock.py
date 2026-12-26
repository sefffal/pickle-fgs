"""One wrong lock, sample by sample: the same star at the same place in one orbit, locked on its null
in one exposure and 70 mas away in the next.

Reference star EXHYA-REF-177 (G 11.2), 2000 July 1, exposures f63j0104m (right) and f63j010am (wrong).
Positions are object-space y relative to the lock point of f63j0104m; nothing but the median is
removed.  Grey: mean scan of single stars within 100 arcsec, 2000-2003."""

from fringe_data import *

FIELD, RIGHT, WRONG = "ex_hya", "f63j0104m", "f63j010am"
r, w = (telemetry(FIELD, k) for k in (RIGHT, WRONG))
zero = np.median(r.y[r.lock])
place = np.median(r.x[r.lock]) / 1e3, zero / 1e3
for name, d in ((RIGHT, r), (WRONG, w)):
    d.dy = d.y - zero
    d.m = np.median(d.dy[d.lock])
    d.k = np.flatnonzero(d.approach)
    d.end = d.k[-1] + 1
    far = d.k[d.dy[d.k] > 200]
    d.S = d.s[1] - d.s[1][far].mean()
    d.err = 1 / np.sqrt(np.median((d.counts[2] + d.counts[3])[d.lock]))
    d.scatter = 1.4826 * np.median(np.abs(d.dy[d.lock] - d.m))
    walk = d.k[(d.dy[d.k] > 120) & (d.dy[d.k] < 400)]
    print(f"{name}: place ({np.median(d.x[d.lock]) / 1e3:.0f}, {np.median(d.y[d.lock]) / 1e3:.0f}) arcsec, lock at y {d.m:+.1f}, "
          f"x {np.median(d.x[d.lock]) - np.median(r.x[r.lock]):+.1f} mas, scatter {d.scatter:.2f}, {d.lock.sum() / 40:.0f} s, "
          f"error per sample {d.err:.3f}, walk step {-np.median(np.diff(d.dy[walk])):.1f} mas")
near = [e for e in scans() if is_single(e.star) and not e.bad and 2000 < e.t < 2003 and np.hypot(e.x - place[0], e.y - place[1]) < 100]
mean = stack(near)[0][1]
show = (du.MID > 8) & (du.MID < 160)
print(f"mean scan: {len(near)} exposures of {len({e.star['source_id'] for e in near})} stars, falls through zero at",
      np.round(crossing(du.MID, mean, 40, 120), 1), "rises at", np.round([-c for c in crossing(-du.MID[::-1], mean[::-1], -60, -30)], 1))

plt.rcParams["figure.constrained_layout.use"] = False
fig = plt.figure(figsize=(WIDE, 3.35))
a, b = fig.add_axes([0.068, 0.125, 0.52, 0.80]), fig.add_axes([0.672, 0.61, 0.32, 0.315])
c = [fig.add_axes([0.672, y, 0.32, 0.13]) for y in (0.275, 0.125)]

a.axhline(0, color=AXIS, lw=0.8, zorder=1)
a.plot(du.MID[show], mean[show], color="#d5d3cb", lw=6, solid_capstyle="round", zorder=1)
for d, col, mk in ((r, REF, "o"), (w, BAD, "X")):
    k = d.k[(d.dy[d.k] < 152) & (d.dy[d.k] > -4)]
    a.plot(d.dy[k], d.S[k], mk, ms=5 if mk == "o" else 5.6, color=col, mec="white", mew=0.5, zorder=4 if mk == "X" else 3)
a.errorbar(143, 0.24, r.err, fmt="none", color=INK2, lw=1)
a.text(140, 0.24, "error of\none sample", ha="right", va="center", fontsize=6.8, color=INK2)
for m, col, says, xy in ((0, REF, "true null:\nright exposure\nlocks here", (6, 0.30)), (w.m, BAD, "false null:\nwrong exposure\nstops here", (76, 0.33))):
    a.plot(m, 0, "o", ms=11, mfc="none", mec=col, mew=2, zorder=5)
    a.annotate(says, (m, 0.035), xy, fontsize=7.2, color=INK, ha="left", va="center",
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkB=5))
for x0, x1 in ((-14, -6), (38, 8), (51, 62), (108, 78)):
    a.annotate("", (x1, -0.70), (x0, -0.70), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, shrinkA=0, shrinkB=0))
a.text(156, -0.70, "way the\nservo pushes", ha="right", va="center", fontsize=7, color=INK2)
a.annotate("", (118, 0.115), (158, 0.115), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
a.text(138, 0.10, "scan", ha="center", va="top", fontsize=7, color=INK2)
a.set(xlim=(-16, 160), ylim=(-0.78, 0.46), yticks=(-0.5, 0), xlabel="y from the star (mas)", ylabel="$S_y$, far level removed")
a.set_title("(a) the fringe has a second stable zero")

t0 = {id(d): d.end for d in (r, w)}
for d, col in ((r, REF), (w, BAD)):
    k = np.arange(d.end - 60, d.end + 42)
    k = k[d.ok[k]]
    b.plot((k - d.end) / 40, d.dy[k], "o-", ms=2, lw=0.7, color=col)
b.set(ylim=(-16, 170), xlim=(-0.85, 1.05), yticks=(0, 50, 100, 150), xlabel="time (s)", ylabel="y (mas)")
b.set_title("(b) the approach, sample by sample")
b.text(1.0, w.m + 6, "wrong", ha="right", va="bottom", fontsize=7.2, color=INK)
b.text(1.0, 8, "right", ha="right", va="bottom", fontsize=7.2, color=INK)
note(b, "the steps shrink:\nthe loop has closed", (-0.155, 82), (0.12, 128))
for p, d, col, says in zip(c, (w, r), (BAD, REF), ("wrong", "right")):
    k = np.flatnonzero(d.lock)
    k = k[k < k[0] + 2000]
    p.plot((k - k[0]) / 40, d.dy[k] - d.m, color=col, lw=0.45)
    p.set(ylim=(-13, 13), xlim=(0, 50), yticks=(-10, 0, 10))
    p.text(49.5, 12.5, f"{says} exposure, scatter {d.scatter:.1f} mas", ha="right", va="top", fontsize=6.8, color=INK,
           bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.8))
c[0].set_xticklabels([])
c[0].set_title("(c) in lock, both equally quiet")
c[1].set(xlabel="time since lock (s)")
c[1].set_ylabel("y (mas)", y=1.05)
save(fig, "wrong_lock")
