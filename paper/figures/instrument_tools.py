"""Shared by the figures of the instrument section: the pickle's outline, the stages of an
exposure, and the measured fringe of a single star.

Run it to print the numbers quoted in the section that no figure script prints."""

import pickle

from style import *

import reduce_field as rf
from picklefgs import duplicity, geometry, io
from picklefgs.dejitter import FLAG_CT, FLAG_DV, FLAG_FL, FLAG_SR, FLAG_SSM
from picklefgs.walkdown import BACKGROUND_DEFAULTS

#: pickle outline from the Instrument Handbook, section 2.6.1: radii [arcsec], half angles [deg]
R1, R2, AZ1, AZ2 = 600.0, 840.0, 83.3 / 2, 85.0 / 2

STAGES = ("slew", "spiral search", "CoarseTrack", "WalkDown", "FineLock")

#: Transfer-mode scans of the single standard star Upgren 69 at the center of the pickle, 2000-11-28
SINGLE_STAR = REPO / "data/cross_filter/raw/mastDownload/HST/f6b20102m/f6b20102m_a1f.fits"


def exposures():
    """FineLock medians of every FGS1r position-mode exposure of the science fields:
    [(filter, crossmatch.ExposureMedian), ...], from the pipeline's cache where there is one."""
    out = []
    for field in sorted({t["field"] for t in rf.load_targets().values()}):
        kept = rf.CACHE / f"census_{field}.pkl"
        rows = pickle.loads(kept.read_bytes())[1] if kept.is_file() else rf.census(field)
        out += [(e.filter, e.median) for e in rows if e.median.fgs == 1]
    return out


def outline(r1=R1, r2=R2):
    a, b = np.radians(np.linspace(-AZ1, AZ1, 80)), np.radians(np.linspace(AZ2, -AZ2, 80))
    x, y = np.r_[r1 * np.sin(a), r2 * np.sin(b)], np.r_[r1 * np.cos(a), r2 * np.cos(b)]
    return np.r_[x, x[0]], np.r_[y, y[0]]


def stages(f):
    """Index into STAGES per 40 Hz sample, up to the end of FineLock; -1 elsewhere."""
    w = f.flags_40hz()
    fl, dv = (w & FLAG_FL) != 0, (w & FLAG_DV) != 0
    s = np.full(f.n_samples, -1)
    for k, on in enumerate(((w & FLAG_SSM) != 0, (w & FLAG_SR) != 0, (w & FLAG_CT) != 0, fl & ~dv, fl & dv)):
        s[on] = k
    s[~f.valid_mask() | (w < 0) | (w == io.FILL_SENTINEL) | (w == io.END_OF_DATA_SENTINEL)] = -1
    s[np.flatnonzero(s == 4)[-1] + 1:] = -1
    return s


def tubes(f):
    """Counts per 25 ms of the four tubes (x: A, B; y: A, B), dark removed."""
    return [p.astype(float) - b for p, b in zip(f.pmt, BACKGROUND_DEFAULTS[f.fgs_no])]


def single_star_fringe(axis=0, step=2.5, half=170.0):
    """Offset from the null [mas], counts of tubes A and B per 25 ms, and the number of scans,
    from the co-added Transfer-mode scans of SINGLE_STAR along one axis.

    The telescope moves by some mas between and within scans, so each scan is shifted to fit
    the median of all; zero is where the median curve crosses S = 0."""
    f = io.read_fgs_fits(SINGLE_STAR)
    ok = f.valid_mask()
    p = np.array(geometry.ss_to_xy(f.ssenca, f.ssencb, 1)[axis]) * 1e3
    a, b = tubes(f)[2 * axis:2 * axis + 2]
    s = (a - b) / np.maximum(a + b, 1.0)
    p -= np.median(p[ok])
    # one scan = one crossing of the middle, well after the acquisition
    side = np.sign(np.convolve(np.where(ok, p, 0.0), np.ones(41) / 41, "same"))
    scans = []
    for i in np.flatnonzero(np.diff(side) != 0):
        j = np.arange(max(i - 480, 0), min(i + 480, p.size))
        j = j[ok[j] & (np.abs(p[j]) < half + 120)]
        q = j[np.argsort(p[j])]
        smooth = np.convolve(s[q], np.ones(9) / 9, "same")
        if i > 2000 and smooth.max() > 0.3 and smooth.min() < -0.3 and smooth.argmax() < smooth.argmin():
            scans.append((j, -0.5 * (p[q[smooth.argmax()]] + p[q[smooth.argmin()]])))
    grid, shift = np.arange(-half, half + step / 2, step), np.array([c for _, c in scans])
    mid = 0.5 * (grid[1:] + grid[:-1])

    def middle(*v):
        """Median of each quantity in every bin of the offset."""
        x = np.concatenate([p[j] + c for (j, _), c in zip(scans, shift)])
        k = np.digitize(x, grid) - 1
        v = [np.concatenate([w[j] for j, _ in scans]) for w in v]
        return [np.array([np.median(w[k == i]) for i in range(mid.size)]) for w in v]

    trial = np.arange(-6, 6.01, 0.25)
    for _ in range(8):
        curve = middle(s)[0]
        for k, (j, _) in enumerate(scans):
            near = j[np.abs(p[j] + shift[k]) < 60]
            cost = [np.abs(s[near] - np.interp(p[near] + shift[k] + t, mid, curve)).sum() for t in trial]
            shift[k] += trial[int(np.argmin(cost))]
    curve = middle(s)[0]
    k = np.flatnonzero((np.abs(mid) < 25) & (curve > 0))[-1]
    shift -= mid[k] + step * curve[k] / (curve[k] - curve[k + 1])
    return (mid, *middle(a, b), len(scans))


def fringe_depth_over_field():
    """{azimuth range [deg] in the pickle: (mean depth of the x and y fringe, exposures)} of the
    M35 calibration stars, 2000-2008; the depth is the mean of |S| 12-33 mas from the null."""
    out = {}
    for root in ("data/ofad_calibration/raw", "data/m35_ltstab"):
        for p in sorted((REPO / root).glob("**/*_a1f.fits")):
            f = io.read_fgs_fits(p)
            if (f.astrometer_fgs, f.filter, f.mode) != (1, "F583W", "POSITION") or f.epoch_jyear > 2009.05:
                continue
            q, lock = duplicity.fringe_profile(f), f.finelock_dv_mask() & f.valid_mask()
            if q is not None:
                x, y = (np.median(v[lock]) for v in geometry.ss_to_xy(f.ssenca, f.ssencb, 1))
                k = int(np.floor(np.degrees(np.arctan2(x, y)) / 10) * 10)
                out.setdefault(k, []).append(q)
    return {k: (duplicity.depth(np.sum(v, 0))[0], len(v)) for k, v in sorted(out.items())}


def approach_side(n=400):
    """Start of the WalkDown relative to the lock [arcsec], (x, y) of up to ``n`` random science exposures."""
    files = sorted((REPO / "data/raw").glob("*/mastDownload/HST/*/*_a1f.fits"))
    out = []
    for i in np.random.default_rng(1).choice(len(files), n, replace=False):
        f = io.read_fgs_fits(files[i])
        if f.astrometer_fgs != 1 or f.mode != "POSITION" or not (f.finelock_dv_mask() & f.valid_mask()).any():
            continue
        s, p = stages(f), np.array(geometry.ss_to_xy(f.ssenca, f.ssencb, 1))
        if (s == 3).any():
            out.append(p[:, np.flatnonzero(s == 3)[0]] - np.median(p[:, s == 4], axis=1))
    return np.array(out)


if __name__ == "__main__":
    d = approach_side()
    print(f"WalkDown starts at positive x and y in {(d > 0).all(1).sum()} of {len(d)} random exposures, median {np.median(d, 0).round(2)} arcsec")
    med = [m for _, m in exposures()]
    print(f"{len(med)} exposures; FineLock lasts {np.percentile([m.n_finelock / 40 for m in med], [5, 50, 95]).round(0)} s (5, 50, 95%); "
          f"median 40 Hz scatter x {1482.6 * np.median([m.mad_x_arcsec for m in med]):.1f}, y {1482.6 * np.median([m.mad_y_arcsec for m in med]):.1f} mas")
    for ax in (0, 1):
        x, A, B, n = single_star_fringe(ax)
        s = (A - B) / (A + B)
        far = np.nanmedian(s[np.abs(x) > 120])
        print("xy"[ax], f"{n} scans, extremes {s[np.nanargmax(s)]:.2f} at {x[np.nanargmax(s)]:.0f}, {np.nanmin(s):.2f} at "
              f"{x[np.nanargmin(s)]:.0f} mas, far level {far:.3f}, counts per 25 ms A+B {np.nanmedian((A + B)[np.abs(x) > 120]):.0f}")
    for k, (d, n) in fringe_depth_over_field().items():
        print(k, f"mean depth x {d[0]:.2f}, y {d[1]:.2f}  ({n} exposures)")
