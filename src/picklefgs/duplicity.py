"""Unresolved pairs among the reference stars, from the fringes of the approach scan.

While FGS1r walks onto a star it sweeps through the star's interference fringe
(the "S-curve", spec/01 §4).  A companion a few tens of mas away adds a second,
displaced fringe: the main one is diluted, by q/(1+q) for a flux ratio q, and a
second dip appears on the side the scan covers.  FGS locks on the brighter star
while Gaia reports the blended light, so the pair sits up to q/(1+q) x separation
from its catalogue place, constant on the sky.

:func:`fringe_profile` bins one exposure's scan; :func:`depth` reduces summed
profiles to the fringe depth on each axis.  The depth varies over the field of view,
so it means something only relative to other stars seen at the same detector
position: :func:`relative_depths`.  scripts/vet_references.py applies this to every
F583W reference star on disk.

Limits: pairs closer than ~15 mas, or fainter than q ~ 0.15, do not show.  Both axes
are scanned from their positive side only, so the second dip is seen at one of two
opposite rolls; the dilution is seen at both.
"""

from __future__ import annotations

import numpy as np

from . import geometry, io
from .walkdown import BACKGROUND_DEFAULTS, walkdown_mask

#: bin edges, distance from the lock point along one axis [mas]
EDGES = np.arange(-7.5, 253.0, 5.0)
MID = 0.5 * (EDGES[1:] + EDGES[:-1])
NEAR = (MID > 12.5) & (MID < 32.5)  # the fringe's main lobe
FAR = MID > 150.0  # no fringe left: the pure imbalance of the two tubes


def fringe_profile(f: io.FgsFile) -> np.ndarray | None:
    """(2 axes, 3, bins): counts of tube A, counts of tube B, samples.

    Approach scan only, i.e. from the first WalkDown sample to fine lock.  Raw
    counts, background included.  None if the exposure has no usable scan."""
    lock = f.finelock_dv_mask() & f.valid_mask()
    x, y = geometry.ss_to_xy(f.ssenca, f.ssencb, f.fgs_no)
    ok = np.isfinite(x) & np.isfinite(y) & f.valid_mask()
    start = np.flatnonzero(walkdown_mask(f) & f.valid_mask())
    if not start.size or not (lock & ok).any():
        return None
    end = np.flatnonzero(lock & (np.arange(f.n_samples) > start[0]))
    scan = np.zeros(f.n_samples, bool)
    scan[start[0]:end[0] if end.size else f.n_samples] = True
    scan &= ok
    out = np.zeros((2, 3, MID.size))
    for a, p in enumerate((x, y)):
        d = (p[scan] - np.median(p[lock & ok])) * 1e3
        for j, w in enumerate((f.pmt[2 * a], f.pmt[2 * a + 1], None)):
            out[a, j] = np.histogram(d, EDGES, weights=None if w is None else w[scan].astype(float))[0]
    return out


def curve(profile: np.ndarray, fgs: int = 1, background=None):
    """Normalized difference (A-B)/(A+B) per bin, far level removed: (value, sigma), each (2, bins)."""
    bg = np.asarray(BACKGROUND_DEFAULTS[fgs] if background is None else background, float).reshape(2, 2)
    raw = profile[:, 0] + profile[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = profile[:, 0] - profile[:, 2] * bg[:, :1]
        b = profile[:, 1] - profile[:, 2] * bg[:, 1:]
        value, sigma = (a - b) / (a + b), np.sqrt(raw) / (a + b)
    w = np.where(FAR & np.isfinite(value) & (sigma > 0), 1.0 / sigma**2, 0.0)
    level = (np.nan_to_num(value) * w).sum(1) / np.where(w.sum(1) > 0, w.sum(1), np.nan)
    return value - level[:, None], sigma


def depth(profile: np.ndarray, fgs: int = 1, background=None):
    """Fringe depth per axis: (value, sigma), each (2,)."""
    bg = np.asarray(BACKGROUND_DEFAULTS[fgs] if background is None else background, float).reshape(2, 2)
    val, var = np.zeros(2), np.zeros(2)
    for sel, sign in ((NEAR, -1.0), (FAR, 1.0)):
        a, b, n = profile[..., sel].sum(-1).T
        with np.errstate(divide="ignore", invalid="ignore"):
            s = a + b - n * bg.sum(1)
            val += sign * (a - b - n * (bg[:, 0] - bg[:, 1])) / s
            var += (a + b) / s**2
    return val, np.sqrt(var)


def relative_depths(profiles, xy_arcsec, star, background, against=None, radius_arcsec: float = 90.0,
                    min_neighbours: int = 5):
    """Depth of each star relative to *other* stars at the same detector position.

    ``profiles``: summed :func:`fringe_profile` arrays, one per (star, detector
    position), with their positions, star labels and background (4 tubes, dark plus
    sky).  The comparison is the median over the other stars seen within
    ``radius_arcsec``, one vote per star however often it was observed.  Returns
    ({star: (depth, sigma)}, sample); pass the sample as ``against`` to measure
    subsets (e.g. half the exposures) against the same comparison."""
    d, e = (np.array(v) for v in zip(*(depth(p, background=b) for p, b in zip(profiles, background))))
    xy, star = np.asarray(xy_arcsec, float), np.asarray(star)
    fine = np.isfinite(d).all(1)
    ref = against or tuple(v[fine & (e.max(1) < 0.05)] for v in (star, xy, d))
    out = {}
    for s in np.unique(star):
        num = den = 0.0
        for i in np.flatnonzero((star == s) & fine):
            k = (np.hypot(*(ref[1] - xy[i]).T) < radius_arcsec) & (ref[0] != s)
            names = np.unique(ref[0][k])
            if names.size < min_neighbours:
                continue
            med = np.median([np.median(ref[2][k & (ref[0] == t)], axis=0) for t in names], axis=0)
            var = ((e[i] / med) ** 2).sum() / 4.0
            num, den = num + (d[i] / med).mean() / var, den + 1.0 / var
        if den:
            out[s] = (num / den, 1.0 / np.sqrt(den))
    return out, ref


def double_probability(depth_rel: np.ndarray, sigma: np.ndarray, lowest: float = 0.4):
    """P(unresolved pair) per star from its relative depth, population fitted to the sample.

    Single stars scatter normally about a common depth; pairs are uniform between
    ``lowest`` (two equal stars dilute to 0.5) and 1.  The fraction of pairs and the
    single-star centre and scatter are maximum likelihood.  Returns
    (probability, dict(fraction, centre, scatter))."""
    from scipy.optimize import minimize
    from scipy.stats import norm

    r, s = np.asarray(depth_rel, float), np.asarray(sigma, float)

    def parts(x):
        f, w = 1.0 / (1.0 + np.exp(-x[0])), np.hypot(np.exp(x[2]), s)
        # the uniform convolved with the measurement error
        pair = (norm.cdf((r - lowest) / s) - norm.cdf((r - 1.0) / s)) / (1.0 - lowest)
        return f * pair, (1.0 - f) * norm.pdf(r, x[1], w)

    def cost(x):
        a, b = parts(x)
        return -np.log(a + b + 1e-300).sum()

    x = minimize(cost, [-2.0, 1.0, np.log(0.05)], method="Nelder-Mead", options=dict(maxiter=2000)).x
    a, b = parts(x)
    return a / (a + b + 1e-300), dict(fraction=float(1 / (1 + np.exp(-x[0]))), centre=float(x[1]),
                                      scatter=float(np.exp(x[2])))


#: prior width of the sky offset of a pair [mas].  Pairs only the fringe shows are
#: < ~150 mas apart (measured offsets 4-16 mas); pairs Gaia resolves reach 360 mas.
FRINGE_PAIR_MAS = 20.0
GAIA_PAIR_MAS = 500.0


def loose_priors(reference_ids, vetting: dict, p_min: float = 0.9) -> tuple[dict, list]:
    """``star_priors`` for :func:`picklefgs.jointplates.solve_joint_plates`.

    A wide position prior for every reference that the vetting record
    (products/reference_vetting.json) calls a pair with probability > ``p_min`` or
    that has a Gaia neighbour within 1 arcsec.  Also returns the ids the record does
    not cover (or saw only once): those stars are trusted without having been looked at."""
    known = {int(s["source_id"]): s for s in vetting["stars"]}
    short = {int(s["source_id"]): s["neighbour_arcsec"] for s in vetting.get("too_few_exposures", [])}
    priors, unvetted = {}, []
    for sid in np.unique(reference_ids).tolist():
        s = known.get(sid)
        if s is None:
            if short.get(sid, np.inf) < 1.0:
                priors[sid] = GAIA_PAIR_MAS
            unvetted.append(sid)
        elif s["neighbour_arcsec"] < 1.0:
            priors[sid] = GAIA_PAIR_MAS
        elif s["p_double"] > p_min:
            priors[sid] = FRINGE_PAIR_MAS
    return priors, unvetted
