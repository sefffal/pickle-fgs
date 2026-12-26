"""Displacement of every exposure the 114 released reductions set aside (validation/results/*.json),
against the fringe along y: the wrong locks sit where the fringe before 2009 fell through zero a second time.

Prints the statistics quoted in the text: counts per kind, rate by magnitude and by place in the
field, and the number expected after 2009 had the rate not changed."""

from fringe_data import *

BEFORE, AFTER = "#1c5cab", "#b9b7ae"
ALL = scans()
released = {json.loads(p.read_text())["field"] for p in (REPO / "validation/results").glob("*.json")}
EXP = [e for e in ALL if e.field in released]
by_root = {e.root: e for e in EXP}
moved = mislocks()
rows = []
for root, (slug, star, dx, dy) in moved.items():
    e = by_root.get(root)
    year = e.t if e else telemetry(json.loads((REPO / f"validation/results/{slug}.json").read_text())["field"], root).file.epoch_jyear
    rows.append((root, slug, star, dx, dy, kind(dx, dy), year, e.star if e else None, e.x if e else np.nan))
n = {k: sum(r[5] == k for r in rows) for k in ("y", "x", "small", "far")}
print(len(rows), "exposures set aside:", n)
Y = [r for r in rows if r[5] == "y"]
dy = np.array([r[4] for r in Y])
print(f"along y: {len(Y)}, median {np.median(dy):+.1f}, scatter {dy.std():.1f}, range {dy.min():.0f} to {dy.max():.0f}, stars {len({(r[1], r[2]) for r in Y})}, "
      f"latest {max(r[6] for r in Y):.2f}")
print("along x:", [(r[0], r[2], r[3], round(r[7]["p_double"], 2)) for r in rows if r[5] == "x"])
far = [r for r in rows if r[5] == "far"]
print("far, on stars with a DR4 neighbour within 1 arcsec:", sum(bool(r[7] and r[7]["neighbour_arcsec"] < 1) for r in far), "of", len(far),
      "| others:", sorted({(r[1], r[2]) for r in far if not (r[7] and r[7]["neighbour_arcsec"] < 1)}))
small = [r for r in rows if r[5] == "small"]
print("small, on probable pairs:", sum(bool(r[7] and r[7]["p_double"] > 0.9) for r in small), "of", len(small))

wrong = {r[0] for r in Y}
t, g, x = (np.array(v) for v in zip(*((e.t, e.star["g"], e.x) for e in EXP)))
hit = np.array([e.root in wrong for e in EXP])
old = t < SPLIT
print(f"\n{old.sum()} exposures before the adjustment with {hit[old].sum()} wrong locks, {(~old).sum()} after with {hit[~old].sum()}")
for lo, hi in ((0, 13), (13, 14), (14, 15), (15, 18)):
    k = (g > lo) & (g <= hi)
    print(f"  G {lo}-{hi}: {hit[k & old].sum()} of {(k & old).sum()} = {100 * hit[k & old].mean():.2f} %; after 0 of {(k & ~old).sum()}")
expected = sum(hit[k & old].mean() * (k & ~old).sum() for lo, hi in ((0, 13), (13, 14), (14, 15), (15, 18)) for a, b in ((-600, -150), (-150, 0), (0, 150), (150, 600))
               for k in [(g > lo) & (g <= hi) & (x > a) & (x <= b)] if (k & old).any())
print(f"expected after 2009 at the earlier rate, magnitude for magnitude and place for place: {expected:.1f}")
singles = [e for e in ALL if is_single(e.star) and e.star["g"] < 14.5 and not e.bad]
for lo, hi in ((-600, -150), (-150, -50), (-50, 50), (50, 150), (150, 600)):
    m = stack([e for e in singles if e.t < SPLIT and lo < e.x <= hi])[0][1]
    late = stack([e for e in singles if e.t > SPLIT and lo < e.x <= hi])[0][1]
    d = [r[4] for r in Y if r[7] and lo < r[8] <= hi]
    k = (x > lo) & (x <= hi) & old & (g > 14)
    print(f"  x {lo} to {hi}: crest {m[(du.MID > 45) & (du.MID < 75)].max():+.2f}, zero at {crossing(du.MID, m, 45, 90)}, trough {m[(du.MID > 70) & (du.MID < 105)].min():+.2f}; "
          f"wrong locks {len(d)}, median {np.median(d) if d else np.nan:.1f}; rate at G > 14 {100 * hit[k].mean():.1f} %; after 2009 crest {late[(du.MID > 45) & (du.MID < 75)].max():+.2f}")

fig, (a, b, c) = plt.subplots(3, 1, figsize=(COL, 4.35), sharex=True, height_ratios=[1.0, 0.75, 1.15])
old_c, new_c = (transfer_curve("hip106924", r) for r in ("fb7k8101m", "fbkb8101m"))
peak = np.median(dy)
for p in (a, b, c):
    p.axvspan(peak - dy.std(), peak + dy.std(), color=LIGHT["bad"], alpha=0.6, lw=0, zorder=0)
a.axhline(0, color=AXIS, lw=0.8)
a.plot(new_c[0], new_c[1][1], color=AFTER, lw=1.8)
a.plot(old_c[0], old_c[1][1], color=BEFORE, lw=1.5)
a.plot([0, crossing(old_c[0], old_c[1][1], 40, 100)[0]], [0, 0], "o", ms=6.5, mfc="none", mec=INK, mew=1.1, zorder=5)
a.set(ylim=(-0.17, 0.21), yticks=(-0.1, 0, 0.1, 0.2), ylabel="$S_y$")
a.set_title("(a) the fringe along y")
a.text(7, 0.10, "null", fontsize=7, color=INK2)
note(a, "false null", (71, 0.02), (78, 0.165))
note(a, "2008", (47.5, 0.085), (31, 0.165), ha="center")
note(a, "2010", (88, 0.012), (99, 0.085), ha="center")
a.text(-55, -0.045, "no zero on this side", fontsize=7, color=INK2, ha="center", va="top")
b.hist(dy, np.arange(-110, 111, 5), color=BAD, ec="white", lw=0.4)
b.set(ylabel="exposures", yticks=(0, 10, 20))
b.set_title("(b) wrong locks along y")
b.text(-105, 19, f"{len(Y)} before the mirror was\nadjusted in January 2009,\nnone in the {(~old).sum()} exposures after", fontsize=7, color=INK2, va="top")
c.axhline(0, color=AXIS, lw=0.8)
pair = [bool(r[7] and r[7]["p_double"] > 0.9) for r in rows]
near = [r[5] != "far" for r in rows]
sel = lambda ks, q: np.array([(r[4], r[3]) for r, p_, n_ in zip(rows, pair, near) if n_ and r[5] in ks and p_ == q]).reshape(-1, 2).T  # noqa: E731
c.plot(*sel(("small",), False), "o", ms=2.8, color=MUTED, mec="white", mew=0.3)
c.plot(*sel(("x", "y"), False), "x", ms=3.6, mew=0.9, color=BAD)
c.plot(*sel(("x", "y", "small"), True), "o", ms=4.2, mfc="none", mec=INK2, mew=0.9)
c.set(xlim=(-110, 110), ylim=(-45, 88), xlabel="displacement along y (mas)", ylabel="along x (mas)", xticks=(-100, -50, 0, 50, 100), yticks=(-40, 0, 40, 80))
c.set_title("(c) both axes")
note(c, "stars that are\nunresolved pairs", (-5, 60), (-95, 58))
note(c, "small displacements,\ncause unknown", (-14, -9), (-100, -28))
save(fig, "wrong_lock_stats")
