"""Did the on-board lock constants change in 2001, when wrong locks became rarer?

    python paper/figures/check_lock_threshold.py

Reads K1X, K1Y, K3X and K3Y from the header of every vetted exposure before 2003 and of a sample of later ones, dates
the change from separate to equal values for x and y, and compares the rate of wrong locks before and after it."""

from concurrent.futures import ProcessPoolExecutor

from astropy.io import fits
from fringe_data import *

KEYS = ("K1X", "K1Y", "K3X", "K3Y", "TGT_MAG")


def constants(job):
    field, root = job
    for f in sorted((vr.raw_dir(field) / root).glob("*_a1f.fits")):
        h = fits.getheader(f, 0)
        try:
            return [float(h[k]) for k in KEYS]
        except (KeyError, TypeError, ValueError, fits.VerifyError):
            pass
    return [np.nan] * len(KEYS)


def main():
    released = {json.loads(p.read_text())["field"] for p in (REPO / "validation/results").glob("*.json")}
    exp = [e for e in scans() if e.field in released and e.t < SPLIT]
    wrong = {r for r, (_, _, dx, dy) in mislocks().items() if kind(dx, dy) == "y"}
    with ProcessPoolExecutor(6) as pool:
        k = np.array(list(pool.map(constants, [(e.field, e.root) for e in exp], chunksize=64)))
    t, g, x = (np.array(v) for v in zip(*((e.t, e.star["g"], e.x) for e in exp)))
    hit = np.array([e.root in wrong for e in exp])
    known = np.isfinite(k[:, 3])
    apart = known & (np.abs(k[:, 2] / k[:, 3] - 1) > 0.01)
    print(f"{known.sum()} of {len(exp)} exposures with constants; x and y differ in {apart.sum()}: {t[apart].min():.3f} to {t[apart].max():.3f}; "
          f"equal from {t[known & ~apart].min():.3f}")
    change = 0.5 * (t[apart].max() + t[known & ~apart & (t > t[apart].max())].min())
    print("last with different and first with equal constants:", sorted(e.root for e, a in zip(exp, apart) if a and e.t == t[apart].max())[-1],
          sorted((e.t, e.root) for e, a, q in zip(exp, apart, known) if q and not a and e.t > t[apart].max())[0], f"change at {change:.3f}")
    old, new = t < change, t >= change
    for lo, hi in ((9, 13), (13, 14), (14, 15), (15, 17)):
        m = (g > lo) & (g <= hi)
        print(f"  G {lo}-{hi}: K3Y median {np.nanmedian(k[m & old, 3]):.3f} -> {np.nanmedian(k[m & new, 3]):.3f}, K3X {np.nanmedian(k[m & old, 2]):.3f} -> "
              f"{np.nanmedian(k[m & new, 2]):.3f}; wrong {hit[m & old].sum()} of {(m & old).sum()} = {100 * hit[m & old].mean():.2f} %  ->  "
              f"{hit[m & new].sum()} of {(m & new).sum()} = {100 * hit[m & new].mean():.2f} %")
    print(f"all: {hit[old].sum()} of {old.sum()} -> {hit[new].sum()} of {new.sum()}; last wrong lock before the change {t[hit & old].max():.3f}, first after it {t[hit & new].min():.3f}")
    for a, b in ((change, 2004), (2004, 2006), (2006, SPLIT)):
        m = (t >= a) & (t < b) & (g > 14)
        print(f"  {a:.1f}-{b:.1f}, G > 14: {hit[m].sum()} of {m.sum()} = {100 * hit[m].mean():.2f} %")
    late = [e for e in scans() if e.field in released and e.t > SPLIT]
    gl, xl = np.array([e.star["g"] for e in late]), np.array([e.x for e in late])
    cells = [(lo, hi, a, b) for lo, hi in ((0, 13), (13, 14), (14, 15), (15, 18)) for a, b in ((-600, -150), (-150, 0), (0, 150), (150, 600))]
    inside = lambda G, X, c: (G > c[0]) & (G <= c[1]) & (X > c[2]) & (X <= c[3])  # noqa: E731
    print(f"expected after 2009 at the rate since the change: {sum(hit[new & inside(g, x, c)].mean() * inside(gl, xl, c).sum() for c in cells if (new & inside(g, x, c)).any()):.1f}")


if __name__ == "__main__":
    main()
