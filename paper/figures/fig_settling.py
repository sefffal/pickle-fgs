"""One exposure in which FGS reported FineLock long before it reached the star.

Exposure f8q5150am, reference star EPS-ERI-REF-115 (G 15.5), 2004 February.  Position along y of
every 40 Hz sample with the FineLock and DataValid flags set, relative to the median of the samples
the pipeline keeps (picklefgs.crossmatch.settled).

    python paper/figures/fig_settling.py --survey     # count such exposures among all on disk (minutes)"""

import sys
from concurrent.futures import ProcessPoolExecutor

from fringe_data import *
from picklefgs.crossmatch import MIN_FINELOCK, settled

FIELD, ROOT = "eps_eri", "f8q5150am"


def shift_of_median(path) -> tuple | None:
    """(samples cut, shift of the median [mas], pause above the final level [mas] or NaN); None: not locked.
    Samples cut is -1 if the sensor never settled."""
    d = telemetry(*path)
    k = np.flatnonzero(d.file.finelock_dv_mask() & np.isfinite(d.x) & np.isfinite(d.y))
    if d.file.fgs_no != 1 or k.size < MIN_FINELOCK:
        return None
    x, y = d.x[k], d.y[k]
    on = settled(x / 1e3, y / 1e3)
    if on is None:
        return -1, np.nan, np.nan
    shift = max(abs(np.median(p) - np.median(p[on])) for p in (x, y))
    # pause: at least two 2-s windows at rest 30 to 130 mas above the level of the last third
    n, pause = k.size // 80, np.nan
    if not on.all() and n > 2:
        bx, by = (np.median(p[: n * 80].reshape(n, 80), 1) - np.median(p[-(k.size // 3):]) for p in (x, y))
        lo, hi = np.percentile(y[: n * 80].reshape(n, 80), (10, 90), axis=1)
        rest = (np.abs(bx) < 20) & (by > 30) & (by < 130) & (np.r_[np.abs(np.diff(by)), 99.0] < 4) & (hi - lo < 20)
        pause = float(np.median(by[rest])) if rest.sum() >= 2 else np.nan
    return int((~on).sum()), float(shift), pause


def survey() -> None:
    todo = [(f, p.name) for f in sorted({s["field"] for s in VETTING["stars"]})
            for p in sorted(vr.raw_dir(f).iterdir()) if p.is_dir() and p.name.startswith("f")]
    with ProcessPoolExecutor(2) as pool:
        got = [r for r in pool.map(shift_of_median, todo, chunksize=50) if r is not None]
    cut, shift, pause = np.array(got).T
    print(f"{len(got)} exposures with {MIN_FINELOCK}+ locked samples; never settled {(cut < 0).sum()}, partly cut {(cut > 0).sum()}")
    print(f"median moved by more than 1 mas: {(shift > 1).sum()}, 3 mas: {(shift > 3).sum()}, 15 mas: {(shift > 15).sum()}")
    print(f"paused on the way: {np.isfinite(pause).sum()}, at {np.nanmedian(pause):.0f} mas (median), scatter {np.nanstd(pause):.0f}")


def draw() -> None:
    d = telemetry(FIELD, ROOT)
    k = np.flatnonzero(d.lock)
    on = settled(d.x[k] / 1e3, d.y[k] / 1e3)
    t, y = (k - k[0]) / 40.0, d.y[k] - np.median(d.y[k][on])
    naive = np.median(y)
    error = 1.2533 * 1.4826 * np.median(np.abs(y - naive)) / np.sqrt(y.size)
    start = t[on][0]
    rest = (t > 12) & (t < 44)
    print(f"{ROOT} {d.file.target_id} {d.file.epoch_jyear:.2f}: {y.size} samples, {(~on).sum()} cut; naive median {naive:+.1f} mas, "
          f"its formal error {error:.2f}; rests at {np.median(y[rest]):.1f} mas; locked over {t[-1]:.0f} s, kept from {start:.0f} s")

    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 3.3), sharex=True, height_ratios=[1.45, 1])
    for p in (a, b):
        p.axvspan(0, start, color=LIGHT["bad"], alpha=0.65, lw=0)
        p.axhline(0, color=AXIS, lw=0.8)
        p.plot(t, y, color=YAX, lw=0.6)
    a.set(ylim=(-25, 215), ylabel="y from the star (mas)", yticks=(0, 50, 100, 150, 200))
    a.set_title("(a) flagged FineLock throughout")
    a.text(start / 2 + 3, 203, "cut", ha="center", va="top", fontsize=8, color=INK)
    a.text((start + t[-1]) / 2, 203, "kept", ha="center", va="top", fontsize=8, color=INK)
    note(a, "slides in", (4.5, 130), (13, 150))
    note(a, "rests on the false null,\n%.0f mas from the star" % np.median(y[rest]), (30, 70), (16, 108))
    note(a, "falls onto\nthe star", (48.6, 30), (58, 62))
    b.set(ylim=(-14, 21), xlim=(0, t[-1]), xlabel="time since the lock flag was set (s)", ylabel="y (mas)", yticks=(-10, 0, 10, 20))
    b.set_title("(b) the same, enlarged")
    b.axhline(naive, color=BAD, lw=1.3, ls=(0, (4, 2)))
    b.text(2, naive + 1.6, "median of all samples: %.1f mas off" % naive, fontsize=7, color=INK, va="bottom")
    save(fig, "settling")


if __name__ == "__main__":
    survey() if "--survey" in sys.argv else draw()
