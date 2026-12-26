"""Helpers for the figures about the joint solve: reduce a star in memory and get at its linear system."""

import warnings

from style import *  # noqa: F401,F403  (sets the paths)

import reduce_field as rf  # noqa: E402
from picklefgs import jointplates as jp  # noqa: E402


def reduce_star(slug):
    """(Reduction, solved _System) of one star; nothing is written.

    The system is the one the solver used, before any exposure is removed:
    ``sy.rows`` are the dataset rows, ``red.joint.bad_rows`` the removed ones."""
    seen, solve = {}, jp.solve_joint_plates

    def spy(field, **kw):
        seen.update(field=field, kw=kw)
        return solve(field, **kw)

    jp.solve_joint_plates = spy
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            red, _ = rf.reduce_entry(rf.load_targets()[slug])
    finally:
        jp.solve_joint_plates = solve
    kw = seen["kw"]
    sy = jp._System(seen["field"], 3.0, None, kw["plate_shape"], kw["star_terms"], kw["widths"])
    sy.prior = sy.star_priors(kw["widths"].catalogue_mas, kw["star_priors"])
    sy.max_bad, sy.names = kw["max_bad"], np.array([str(t) for t in seen["field"].ds.target_id[sy.rows]])
    sy.orbit_ids = np.array([str(seen["field"].ds.orbit_id[seen["field"].ds.orbit == o][0]) for o in sy.orbits])
    sy.good = ~np.isin(sy.rows, red.joint.bad_rows)
    sy.rejected = np.isin(sy.orbit_ids, red.joint.rejected_orbits)
    return red, sy


def rootnames(red, sy):
    return np.array([str(r) for r in red.field.ds.rootname[sy.rows]])


def free_plate(xy, t, z):
    """The plate of one orbit from its references alone: position, linear terms, and drift per axis.

    ``xy`` (n, 2) in units of 100 arcsec about any center, ``t``, ``z`` (n, 2) in mas (true minus
    measured).  Returns a function giving the fitted correction at other places and times."""
    c = np.linalg.lstsq(np.column_stack([np.ones(len(t)), xy, t]), z, rcond=None)[0]
    return lambda p, s=0.0: np.column_stack([np.ones(len(p)), p, np.broadcast_to(s, len(p))]) @ c


def score_subsets(red, sy, orbit, mislock_rate=0.04, box_mas=150.0):
    """Log evidence of every set of exposures the search tries in one orbit (jointplates._System.search,
    final widths, global terms held at the solution).  Returns (rows, sets, score, residuals of a set)."""
    from itertools import combinations

    h, j = red.joint.hyper, int(np.flatnonzero(sy.orbit_ids == orbit)[0])
    good = sy.good & ~sy.rejected[sy.o]
    mg = sy.solve(h, sy.prior, good)["mg"]
    sig, loc, _ = sy.widths(h, sy.prior)
    i = np.flatnonzero(sy.o == j)
    m = i.size
    refs, tgts = [a for a in range(m) if not sy.is_t[i[a]]], [a for a in range(m) if sy.is_t[i[a]]]
    top = min(sy.max_bad, len(refs) - 2)
    subs = {s for r in range(top + 1) for s in combinations(refs, r)}
    subs |= {s + t for k in (1, 2) if len(tgts) > k for t in combinations(tgts, k)
             for r in range(min(top, 3 - k) + 1) for s in combinations(refs, r)}
    for k in {sy.star[i[a]] for a in refs}:  # whole stars
        mine = tuple(a for a in refs if sy.star[i[a]] == k)
        rest = [a for a in refs if a not in mine]
        subs |= {tuple(sorted(mine + s)) for r in range(min(top, 2) + 1) for s in combinations(rest, r)
                 if len(rest) - len(s) >= 2}
    subs = sorted((s for s in subs if not s or len({sy.star[i[a]] for a in refs if a not in s}) >= 2), key=lambda s: (len(s), s))
    a2 = sy.al[j].reshape(sy.nr, 2, sy.nl)[:m]
    y2 = (sy.y - sy.ag @ mg)[j].reshape(sy.nr, 2)[:m]
    price = np.log(mislock_rate / (1 - mislock_rate)) - 2 * np.log(2 * box_mas)

    def fit(s):
        w = np.ones((m, 2)) / sig[i] ** 2
        w[list(s)] = 0.0
        lam = np.einsum("mi,mia,mib->ab", w, a2, a2) + np.diag(loc[j])
        x = np.linalg.solve(lam, np.einsum("mi,mia,mi->a", w, a2, y2))
        r = y2 - np.einsum("mia,a->mi", a2, x)
        return w, lam, x, r

    score = np.empty(len(subs))
    for q, s in enumerate(subs):
        w, lam, x, r = fit(s)
        used = np.ones(m, bool)
        used[list(s)] = False
        score[q] = (-0.5 * ((w * r**2).sum() + (x**2 * loc[j]).sum() + np.linalg.slogdet(lam)[1] - np.log(loc[j]).sum())
                    + 0.5 * np.log(1 / (sig[i][used] ** 2 * 2 * np.pi)).sum() + len(s) * price
                    + jp._fringe_gain(-r[~used], box_mas).sum())
    return i, subs, score, lambda s: -fit(s)[3]
