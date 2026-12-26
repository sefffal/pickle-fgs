#!/usr/bin/env python
"""Which star of a close pair was FGS on?  The orbit of a pair from its fringe scans.

    python scripts/pair_orbit.py wd1639_153 --skip f9pe030am:y

FGS locks on one star of a pair, separately on each axis, and not always on the same one.  Before
each exposure it scans about 250 mas along each axis to the lock point, across the fringes of both
stars.  The scan shows how far away the other star is along that axis, and on which side.

1. Each scan is compared with two fringes a separation s apart: chi2 as a function of s, with the
   sensor on the brighter star (A) or on the fainter one (B).
2. A Kepler orbit of B about A is fitted to these curves alone.  Each axis of each exposure may be on
   either star.  Many random starting orbits; every distinct solution is kept.
3. Each solution is refined with the positions of the exposures added.  Beyond the relative orbit
   only the pair's mean position, motion and parallax and the mass fraction are free.

If one orbit is far better in both steps, the assignment is known, and the exposures with an axis on B
can be left out of the reduction (drop_exposures in fields/decisions/<star>.json).  --skip leaves out
an exposure, or one axis of it (a lock on the wrong fringe).  Only for pairs closer than 0.24 arcsec.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import reduce_field as rf  # noqa: E402
from picklefgs import duplicity, io  # noqa: E402
from picklefgs.walkdown import BACKGROUND_DEFAULTS  # noqa: E402

#: fringe of a single star, (A-B)/(A+B) every 5 mas from its center, per axis: mean over reference
#: stars brighter than G 14.5 within 100 arcsec of the target's place in the field.  The scans do not
#: reach the innermost 10 mas; there a straight line through the lock point is drawn.
FRINGE = np.array([
    [0, -.2, -.35, -.477, -.435, -.323, -.211, -.118, -.076, -.063, -.061, -.078, -.083, -.083, -.076, -.056, -.039, -.023,
     -.009, -.016, -.005, .008, -.010, -.004, -.001, .009, -.016, -.009, -.021, -.019, -.013],
    [0, -.24, -.40, -.472, -.512, -.471, -.389, -.237, -.085, .029, .093, .109, .061, .032, -.034, -.058, -.067, -.060,
     -.052, -.022, -.015, -.006, -.011, -.018, -.036, -.037, -.039, -.036, -.023, -.028, -.024]])
STEP = 4.0
SEP = np.arange(-240.0, 241.0, STEP)  # separations tried [mas]
USE = (duplicity.MID > 7) & (duplicity.MID < 230)
FLOOR = 0.04  #: error of the fringe model
RATIOS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  #: light of B over light of A
CAP = 30.0  #: a scan cannot count for more than this
BLEND_MAS = 35.0  #: closer than this the two fringes are one
LOCK_MAS = 4.0  #: error of a position beyond its own: overlap of the two fringes


def fringe(axis: int, x) -> np.ndarray:
    x = np.asarray(x, float)
    return np.sign(x) * np.interp(np.abs(x), 5.0 * np.arange(FRINGE.shape[1]), FRINGE[axis], right=0.0)


def scan_curve(profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A-B)/(A+B) per bin and its error, far level removed.  Unlike :func:`duplicity.curve` the
    sum is the star's mean count rate: in a 5 mas bin a white dwarf gives a few counts only."""
    bg = np.asarray(BACKGROUND_DEFAULTS[1], float).reshape(2, 2)
    n = profile[:, 2]
    a, b = profile[:, 0] - n * bg[:, :1], profile[:, 1] - n * bg[:, 1:]
    rate = (a + b).sum(1, keepdims=True) / n.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = (a - b) / (rate * n)
        sigma = np.sqrt(np.maximum(n * (rate + bg.sum(1, keepdims=True)), 1.0)) / (rate * n)
    w = np.where(duplicity.FAR & np.isfinite(value), 1.0 / sigma**2, 0.0)
    return value - (np.nan_to_num(value) * w).sum(1, keepdims=True) / w.sum(1, keepdims=True), sigma


def scan_chi2(folder: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """(2 axes, 2 stars, ratios, separations): chi2 of one exposure's scan above its best, and the
    distance of the lock point from the star.  Separation: the other star's place minus the locked one's."""
    p = duplicity.fringe_profile(io.read_observation(folder).astrometer)
    if p is None:
        return None
    value, sigma = scan_curve(p)
    near = np.arange(-60.0, 60.01, 0.5)
    chi2, shift = np.zeros((2, 2, len(RATIOS), SEP.size)), np.zeros((2, 2, len(RATIOS), SEP.size))
    for a in (0, 1):
        ok = USE & np.isfinite(value[a]) & (sigma[a] < 0.5)
        if ok.sum() < 15:
            continue  # no scan on this axis: every separation is as good
        x, err = duplicity.MID[ok], np.hypot(sigma[a][ok], FLOOR)
        for star in (0, 1):
            for i, r in enumerate(RATIOS):
                q = r if star == 0 else 1.0 / r
                for j, s in enumerate(SEP):
                    f = (fringe(a, near) + q * fringe(a, near - s)) / (1 + q)
                    k = np.flatnonzero((f[:-1] > 0) & (f[1:] <= 0))
                    if not k.size:
                        chi2[a, star, i, j] = np.nan
                        continue
                    k = k[np.argmin(np.abs(near[k]))]
                    n = near[k] + 0.5 * f[k] / (f[k] - f[k + 1])
                    m = (fringe(a, x + n) + q * fringe(a, x + n - s)) / (1 + q)
                    chi2[a, star, i, j], shift[a, star, i, j] = (((value[a][ok] - m) / err) ** 2).sum(), n
        chi2[a] = np.where(np.isfinite(chi2[a]), chi2[a] - np.nanmin(chi2[a]), 2 * CAP)
    return chi2, shift


def one_exposure_per_orbit(job) -> list[dict]:
    """The field reduced with only the k-th exposure of the target in each orbit."""
    slug, k, orbits = job
    warnings.simplefilter("ignore")
    entry = copy.deepcopy(rf.load_targets()[slug])
    entry["settings"] = dict(entry["settings"], target_jitter_mas=0.6,
                             drop_exposures=[r for v in orbits.values() for i, r in enumerate(v) if i != k])
    red, _ = rf.reduce_entry(entry)
    p, ds = red.product, red.field.ds
    out = []
    for i, o in enumerate(p.orbit_id):
        r = np.flatnonzero((red.field.role == "target") & (ds.orbit_id == o))
        c = slice(2 * i, 2 * i + 2)
        inv = np.linalg.inv(p.ideal_to_sky[i])
        out.append(dict(name=str(ds.rootname[r[0]]).lower(), orbit=str(o), t=p.jyear_tdb[i], to_detector=inv, plx=p.plx_factor[i],
                        place=inv @ p.dxy_mas[i], error=np.sqrt(np.diag(inv @ p.cov_marg[c, c] @ inv.T)),
                        plx_ref=p.ref_solution["parallax"]))
    return out


def kepler(t, period, e, t0):
    m = np.mod(2 * np.pi * (t - t0) / period + np.pi, 2 * np.pi) - np.pi
    u = m + e * np.sin(m)
    for _ in range(25):
        u = u - (u - e * np.sin(u) - m) / (1 - e * np.cos(u))
    return np.cos(u) - e, np.sqrt(1 - e**2) * np.sin(u)


class Pair:
    """The scans and positions of every exposure.  An orbit is (ln period, logit e, periastron, and
    four Thiele-Innes constants of B about A in units of 100 mas: B, G, A, F)."""

    def __init__(self, slug: str, skip: list[str], jobs: int):
        entry = rf.load_targets()[slug]
        orbits = collections.defaultdict(list)
        for e in rf.census(entry["field"]):
            if e.targname in entry["targnames"] and e.filter == "F583W" and e.median.rootname.lower() not in skip:
                orbits[e.median.rootname[:6].lower()].append(e.median.rootname.lower())
        most = max(map(len, orbits.values()))
        with ProcessPoolExecutor(jobs) as pool:
            rows = [r for v in pool.map(one_exposure_per_orbit, [(slug, k, dict(orbits)) for k in range(most)]) for r in v]
            self.rows = rows = sorted(rows, key=lambda r: (round(r["t"], 3), r["name"]))
            scans = list(pool.map(scan_chi2, [rf.raw_dir(entry["field"]) / r["name"] for r in rows]))
        blank = np.zeros((2, 2, len(RATIOS), SEP.size))
        shift = next(s[1] for s in scans if s is not None)
        self.chi2 = np.array([blank if s is None else s[0] for s in scans])
        self.shift = np.array([shift if s is None else s[1] for s in scans])
        self.t, self.to_detector, self.place = (np.array([r[k] for r in rows]) for k in ("t", "to_detector", "place"))
        n = collections.Counter(r["orbit"] for r in rows)  # exposures of one orbit say the same thing
        self.weight = np.repeat([[1.0 / n[r["orbit"]]] for r in rows], 2, 1)
        self.pos_weight = self.weight / (np.array([r["error"] for r in rows]) ** 2 + LOCK_MAS**2)
        for i, a in ((i, "xy".index(s[-1])) for s in skip if ":" in s for i, r in enumerate(rows) if r["name"] == s[:-2]):
            self.weight[i, a] = self.pos_weight[i, a] = 0.0
        tau, z, o = self.t - self.t.mean(), np.zeros(len(rows)), np.ones(len(rows))
        f = np.array([r["plx"] for r in rows])
        self.design = np.einsum("ijk,ikl->ijl", self.to_detector, np.stack(
            [np.stack([o, z, f[:, 0], tau, z], 1), np.stack([z, o, f[:, 1], z, tau], 1)], 1))

    def separation(self, u):
        """B minus A on the detector axes, (..., exposures, 2)."""
        u = np.asarray(u, float)
        x, y = kepler(self.t, np.exp(u[..., :1]), 1 / (1 + np.exp(-u[..., 1:2])), u[..., 2:3])
        sky = 100 * np.stack([u[..., 3:4] * x + u[..., 4:5] * y, u[..., 5:6] * x + u[..., 6:7] * y], -1)
        return np.einsum("ijk,...ik->...ij", self.to_detector, sky)

    def look(self, table, star, ratio, sep):
        x = np.clip((sep - SEP[0]) / STEP, 0, SEP.size - 1.001)
        j, i, a = x.astype(int), np.arange(self.t.size)[:, None], np.array([0, 1])
        return table[i, a, star, ratio, j] * (1 - x + j) + table[i, a, star, ratio, j + 1] * (x - j)

    def scans(self, u, ratio):
        """chi2 with the lock on A and on B, (..., exposures, 2) each, capped."""
        s = self.separation(u)
        return np.minimum(self.look(self.chi2, 0, ratio, s), CAP), np.minimum(self.look(self.chi2, 1, ratio, -s), CAP)

    def cost(self, u, ratio):
        a, b = self.scans(u, ratio)
        size = 100 * np.sqrt((np.asarray(u)[..., 3:7] ** 2).sum(-1))
        return (np.minimum(a, b) * self.weight).sum((-2, -1)) + 0.5 * ((size - 120.0) / 80.0) ** 2  # weak: a pair this wide

    def positions(self, u, ratio, f):
        """(chi2 of scans and positions, that of the positions, axes on B, parallax) for mass fraction ``f`` of B."""
        s, (a, b) = self.separation(u), self.scans(u, ratio)
        pa = self.look(self.shift, 0, ratio, s) - f * s
        pb = self.look(self.shift, 1, ratio, -s) + (1 - f) * s
        w, on_b, best = np.sqrt(self.pos_weight), a > b, (np.inf,)
        for _ in range(10):  # each axis on the star that suits its scan and place best, given the pair's motion
            y = self.place - np.where(on_b, pb, pa)
            c = np.linalg.lstsq((self.design * w[..., None]).reshape(-1, 5), (y * w).ravel(), rcond=None)[0]
            m = self.design @ c
            da, db = ((self.place - m - p) ** 2 * self.pos_weight for p in (pa, pb))
            ka, kb = a * self.weight + da, b * self.weight + db
            new = ka > kb
            if (x := np.minimum(ka, kb).sum()) < best[0]:
                best = float(x), float(np.where(new, db, da).sum()), new, float(self.rows[0]["plx_ref"] + c[2])
            if (new == on_b).all():
                break
            on_b = new
        return best

    def joint(self, v, ratio):
        size, f = 100 * np.sqrt((v[3:7] ** 2).sum()), v[7]
        return self.positions(v[:7], ratio, f)[0] + 0.5 * ((size - 120.0) / 80.0) ** 2 + 1e3 * max(0.0, -f, f - 1.0)


def random_orbits(rng, n: int, t_mid: float) -> np.ndarray:
    p = np.exp(rng.uniform(np.log(0.9), np.log(14.0), n))
    e = rng.beta(1, 2.5, n) * 0.85 + 0.02
    size, node, w, ci = rng.uniform(0.4, 1.8, n), *rng.uniform(0, 2 * np.pi, (2, n)), rng.uniform(-1, 1, n)
    a = np.cos(w) * np.cos(node) - np.sin(w) * np.sin(node) * ci
    b = np.cos(w) * np.sin(node) + np.sin(w) * np.cos(node) * ci
    f = -np.sin(w) * np.cos(node) - np.cos(w) * np.sin(node) * ci
    g = -np.sin(w) * np.sin(node) + np.cos(w) * np.cos(node) * ci
    return np.stack([np.log(p), np.log(e / (1 - e)), t_mid + rng.uniform(-0.5, 0.5, n) * p, size * b, size * g, size * a, size * f], 1)


def polish(job):
    pair, u, ratio, n = job
    step = np.array([0.05, 0.4, 0.06 * np.exp(u[0]), 0.2, 0.2, 0.2, 0.2])
    z = minimize(pair.cost, u, args=(ratio,), method="Nelder-Mead", options=dict(
        maxfev=n, xatol=1e-3, fatol=1e-2, adaptive=True, initial_simplex=u + np.vstack([np.zeros(7), np.diag(step)])))
    return float(z.fun), z.x


def refine(job):
    """One solution with the positions added: its orbit and mass fraction."""
    pair, u, ratio = job
    v = min((np.append(u, f) for f in np.arange(0.1, 0.95, 0.1)), key=lambda v: pair.joint(v, ratio))
    for size in (1.0, 3.0, 1.0, 3.0, 1.0):  # the valleys are long and narrow: start the simplex afresh
        step = size * np.array([0.03, 0.3, 0.03 * np.exp(v[0]), 0.1, 0.1, 0.1, 0.1, 0.05])
        v = minimize(pair.joint, v, args=(ratio,), method="Nelder-Mead", options=dict(
            maxfev=1200, xatol=1e-3, fatol=1e-2, adaptive=True, initial_simplex=v + np.vstack([np.zeros(8), np.diag(step)]))).x
    return v


def elements(u):
    """Period, eccentricity, periastron, and semi-major axis [mas], inclination, node, argument of periastron of B [deg]."""
    b, g, a, f = 100 * u[3:7]
    k, m = (a * a + b * b + f * f + g * g) / 2, a * g - b * f
    axis = np.sqrt(k + np.sqrt(max(k * k - m * m, 0.0)))
    s, d = np.arctan2(b - f, a + g), np.arctan2(-b - f, a - g)
    w, node = (s + d) / 2, (s - d) / 2
    if node % (2 * np.pi) >= np.pi:
        node, w = node - np.pi, w - np.pi
    return (np.exp(u[0]), 1 / (1 + np.exp(-u[1])), u[2], axis, np.degrees(np.arccos(np.clip(m / axis**2, -1, 1))),
            np.degrees(node) % 360, np.degrees(w) % 360)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("star")
    ap.add_argument("--skip", nargs="*", default=[], help="exposures, or axes of them (name:x), to leave out")
    ap.add_argument("--ratio", type=float, default=0.7, choices=RATIOS, help="light of B over light of A")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--starts", type=int, default=480)
    args = ap.parse_args()
    pair, ratio = Pair(args.star, args.skip, args.jobs), RATIOS.index(args.ratio)
    rng = np.random.default_rng(1)
    pool = np.concatenate([random_orbits(rng, 5000, pair.t.mean()) for _ in range(30)])
    start = pool[np.argsort(np.concatenate([pair.cost(p, ratio) for p in np.array_split(pool, 30)]))[: args.starts]]
    with ProcessPoolExecutor(args.jobs) as workers:
        found = sorted(workers.map(polish, [(pair, u, ratio, 900) for u in start], chunksize=8), key=lambda v: v[0])
        found = sorted(workers.map(polish, [(pair, u, ratio, 3000) for _, u in found[:160]], chunksize=4), key=lambda v: v[0])
        solutions = []
        for x, u in found:  # one per period: the assignment follows from it
            if not any(abs(u[0] - v[0]) < 0.05 for _, v in solutions):
                solutions.append((x, u))
        joint = list(workers.map(refine, [(pair, u, ratio) for _, u in solutions[:16]]))
    print(f"{args.star}: {pair.t.size} exposures of {len({r['orbit'] for r in pair.rows})} orbits, light ratio {args.ratio}")
    print("scans alone          scans and positions")
    print("chi2  period     chi2 (positions)  period     e  periastron  a[mas]    i  node  omega_B  mass fraction of B  parallax  axes on the other star")
    order = sorted(range(len(joint)), key=lambda k: pair.positions(joint[k][:7], ratio, joint[k][7])[0])
    best = joint[order[0]]
    apart = np.abs(pair.separation(best[:7])) > BLEND_MAS
    on_b = pair.positions(best[:7], ratio, best[7])[2]
    for k in order[:8]:
        (x, u), v = solutions[k], joint[k]
        total, chi2, other, plx = pair.positions(v[:7], ratio, v[7])
        p = elements(v)
        print(f"{x:5.1f} {np.exp(u[0]):6.2f}   {total:6.1f} ({chi2:9.1f}) {p[0]:7.2f}  {p[1]:4.2f}  {p[2]:10.2f}  {p[3]:6.0f} {p[4]:4.0f} {p[5]:5.0f}"
              f"  {p[6]:7.0f}  {v[7]:18.2f}  {plx:8.1f}  {int(((on_b != other) & apart).sum()):4d} of {int(apart.sum())}")
    s = pair.separation(best[:7])
    print("\nbest orbit: the star each axis was on (- where the two blend), B minus A on the detector axes [mas]")
    for i, r in enumerate(pair.rows):
        star = "".join("-" if abs(s[i, k]) < BLEND_MAS else "AB"[int(on_b[i, k])] for k in (0, 1))
        print(f"  {r['name']}  {r['t']:.2f}  {star}  ({s[i, 0]:+6.0f},{s[i, 1]:+6.0f})")


if __name__ == "__main__":
    main()
