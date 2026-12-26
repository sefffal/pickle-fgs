"""WD 1639+153 (LHS 3236): do the FGS fringe scans agree with the published Keck positions?

    python paper/figures/check_wd1639.py

Harris et al. (2013, ApJ 779, 21) resolved the pair twice with Keck and published an orbit with a period of 4.03 yr and an
eccentricity of 0.74.  This refits our orbit (scripts/pair_orbit.py) with the two Keck positions added, then with the
eccentricity held at a series of values, and compares the star on which each axis was locked.  Prints the numbers quoted
in Sections 3 and 8.  The Keck positions get 1 mas of error, more than published (0.2-0.4 mas).
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

from style import REPO  # noqa: F401  (sets the path to scripts/ and src/)

import pair_orbit as po

RATIO = po.RATIOS.index(0.7)
KECK = ((2008.323, 30.5, 276.1), (2010.331, 123.9, 88.32))  # epoch, separation [mas], position angle [deg] of B from A


def keck_chi2(u, error=1.0):
    total = 0.0
    for t, s, pa in KECK:
        x, y = po.kepler(np.array([t]), np.exp(u[0]), 1 / (1 + np.exp(-u[1])), u[2])
        east_north = 100 * np.array([u[3] * x[0] + u[4] * y[0], u[5] * x[0] + u[6] * y[0]])
        total += (((east_north - s * np.array([np.sin(np.radians(pa)), np.cos(np.radians(pa))])) / error) ** 2).sum()
    return total


def start(period, e, t0, axis, i, node, w, f=0.5):
    i, n, w = np.radians([i, node, w])
    a = axis / 100 * np.array([
        np.cos(w) * np.sin(n) + np.sin(w) * np.cos(n) * np.cos(i), -np.sin(w) * np.sin(n) + np.cos(w) * np.cos(n) * np.cos(i),
        np.cos(w) * np.cos(n) - np.sin(w) * np.sin(n) * np.cos(i), -np.sin(w) * np.cos(n) - np.cos(w) * np.sin(n) * np.cos(i)])
    return np.array([np.log(period), np.log(e / (1 - e)), t0, *a, f])


def fit(job):
    """Best orbit from one start; ``e`` fixes the eccentricity."""
    pair, v, e, keck = job
    free = np.array([k for k in range(8) if not (k == 1 and e is not None)])

    def full(p):
        out = v.copy()
        out[free] = p
        if e is not None:
            out[1] = np.log(e / (1 - e))
        return out

    def cost(p):
        w = full(p)
        return pair.joint(w, RATIO) + (keck_chi2(w[:7]) if keck else 0.0)

    p = v[free]
    for size in (1.0, 3.0, 1.0, 3.0, 1.0):
        step = size * np.array([0.03, 0.3, 0.03 * np.exp(v[0]), 0.1, 0.1, 0.1, 0.1, 0.05])[free]
        p = minimize(cost, p, method="Nelder-Mead", options=dict(maxfev=1200, xatol=1e-3, fatol=1e-2, adaptive=True,
                                                                 initial_simplex=p + np.vstack([np.zeros(p.size), np.diag(step)]))).x
    return cost(p), full(p)


def best(pool, pair, e=None, keck=True):
    grid = [start(p, e or q, t, 98, 90, 88, w) for p in (3.8, 3.9, 4.03) for q in ((0.4, 0.7) if e is None else (0,))
            for w in (150, 185, 220) for t in (2004.0, 2004.2, 2004.4)]
    jobs = sorted(((pair, v, e, keck) for v in grid), key=lambda j: pair.joint(j[1], RATIO) + keck * keck_chi2(j[1][:7]))
    return min(pool.map(fit, jobs[:12]), key=lambda r: r[0])


def main():
    pair = po.Pair("wd1639_153", ["f9pe030am:y"], 6)
    with ProcessPoolExecutor(8) as pool:
        alone, both = best(pool, pair, keck=False), best(pool, pair)
        fixed = {e: best(pool, pair, e) for e in (0.2, 0.3, 0.5, 0.6, 0.74)}
    print("fit                 total   scans+positions   Keck   period  e  periastron  a[mas]  i  node  omega_B  mass fraction  parallax")
    axes = []
    for name, (x, v) in (("FGS alone", alone), ("with Keck", both), *((f"with Keck, e={e}", r) for e, r in fixed.items())):
        total, _, on_b, plx = pair.positions(v[:7], RATIO, v[7])
        axes.append((on_b, np.abs(pair.separation(v[:7])) > po.BLEND_MAS))
        print(f"{name:18s} {x:6.1f} {total:12.1f} {keck_chi2(v[:7]):12.1f}  ", " ".join(f"{q:8.2f}" for q in po.elements(v)), f"{v[7]:6.2f} {plx:6.1f}")
    (a, apart), (b, apart2) = axes[:2]
    k = apart & apart2
    print(f"axes with the stars more than {po.BLEND_MAS:.0f} mas apart in both fits: {k.sum()}; on another star: {(a != b)[k].sum()}")


if __name__ == "__main__":
    main()
