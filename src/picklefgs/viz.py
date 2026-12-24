"""Shared visualization helpers: residual frame math + house style.

Frame convention: fit residuals live in the FGS/detector-fixed frame --
``xi/eta`` are the
star's natural place *under the commanded attitude*, so every orbit's plate
solves to ~identity rotation regardless of roll.  A per-star SKY-anchored
offset ``o_sky`` (catalog / photocentre error) therefore appears in the
detector frame ROTATED by the roll,

    res_fgs = R(sign * roll) @ o_sky ,

while a detector-fixed error does not rotate.  Mapping residuals back to the
sky frame makes a sky-anchored offset a constant vector and scrambles a
detector-fixed one -- the lever the two-frame quiver figures visualize.

Preferred path: :func:`sky_jacobians` + :func:`solve_sky_offsets` -- the exact
per-visit Jacobian of the pipeline's own sky -> ideal-FGS mapping under the
commanded attitude, yielding TRUE (dalpha*cosdelta, ddelta) components with no
free parity or rotation.  The pure-rotation model ``res_fgs = R(sign*roll) @
o_sky`` (:func:`derotate_to_sky`, sign scanned by :func:`best_sky_sign`) is
retained for synthetic work and datasets without attitude keywords; measured
caveat: the residual-fitted sign is ill-determined on the real
fields -- the 91/269 roll families are 178 deg apart (nearly parity-blind) and
the only multi-roll epoch (8469) has ~no per-star term to constrain it.

Plot style: the light-mode reference palette of the dataviz house rules
(surface/ink/grid tokens + 8 fixed-order categorical hues).
"""

from __future__ import annotations

import numpy as np

# --- house palette (light mode) --------------------------------------------

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
#: fixed-order categorical slots: blue, aqua, yellow, green, violet, red,
#: magenta, orange -- assign by entity, never cycle past 8.
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
          "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]

RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "text.color": INK,
    "font.size": 9,
    "axes.titlesize": 10,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def apply_style() -> None:
    """Install the house rc style (call once per script)."""
    import matplotlib

    matplotlib.rcParams.update(RC)


# --- residual frame math -----------------------------------------------------


def derotate_to_sky(res_xy: np.ndarray, roll_rad: np.ndarray, sign: int) -> np.ndarray:
    """Map FGS-frame residuals to the sky-anchored frame (module docstring).

    Inverts ``res_fgs = R(sign*roll) @ o_sky``: returns ``R(sign*roll)^T @
    res_fgs``, shape (n, 2), same units as ``res_xy``.
    """
    th = sign * np.asarray(roll_rad, dtype=float)
    c, s = np.cos(th), np.sin(th)
    x, y = res_xy[:, 0], res_xy[:, 1]
    return np.stack([c * x + s * y, -s * x + c * y], axis=1)


def group_mean_vectors(
    res_xy: np.ndarray,
    star: np.ndarray,
    group: np.ndarray,
    min_n: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean residual vector per (star, group) cell with >= ``min_n`` rows.

    Returns ``(star_idx, group_idx, mean_xy, n)`` flat arrays, one entry per
    kept cell.  ``group`` is any hashable-comparable label array (e.g. roll
    rounded to a degree); groups are the roll families of the quiver figures.
    """
    star = np.asarray(star)
    group = np.asarray(group)
    stars, cells_s = np.unique(star, return_inverse=True)
    groups, cells_g = np.unique(group, return_inverse=True)
    cell = cells_s * len(groups) + cells_g
    order = np.argsort(cell, kind="stable")
    out_s, out_g, out_v, out_n = [], [], [], []
    for c0 in np.split(order, np.flatnonzero(np.diff(cell[order])) + 1):
        if c0.size >= min_n:
            out_s.append(star[c0[0]])
            out_g.append(group[c0[0]])
            out_v.append(res_xy[c0].mean(axis=0))
            out_n.append(c0.size)
    return (np.asarray(out_s), np.asarray(out_g),
            np.asarray(out_v).reshape(-1, 2), np.asarray(out_n))


def sky_jacobians(
    ra0_deg: float,
    dec0_deg: float,
    ra_v1_deg: np.ndarray,
    dec_v1_deg: np.ndarray,
    roll_v3_deg: np.ndarray,
    fgs: np.ndarray,
    eps_arcsec: float = 1.0,
) -> np.ndarray:
    """Exact per-row Jacobian of the sky -> ideal-FGS mapping, shape (n, 2, 2).

    ``J = d(x, y)/d(Δα·cosδ, Δδ)`` (dimensionless, ~orthogonal) of
    :func:`picklefgs.dva.sky_to_xy` under each row's commanded attitude
    (PRAV1/PDECV1/PROLV3, spec/04 §6.1), by central differences at the field
    center ``(ra0, dec0)``.  This replaces the guessed-parity ``R(sign*roll)``
    model of :func:`derotate_to_sky` with the pipeline's own frame convention:
    a catalog error ``o_sky`` enters the fit residual (data = xi/eta) as
    ``res ≈ J @ o_sky``, so ``o_sky = solve(J, res)`` -- in TRUE (Δα·cosδ, Δδ)
    components, no free rotation left.
    """
    from picklefgs import dva

    de = eps_arcsec / 3600.0
    da = de / np.cos(np.radians(dec0_deg))
    att = np.stack([np.asarray(ra_v1_deg, dtype=float),
                    np.asarray(dec_v1_deg, dtype=float),
                    np.asarray(roll_v3_deg, dtype=float),
                    np.asarray(fgs, dtype=float)], axis=1)
    uniq, inv = np.unique(att, axis=0, return_inverse=True)
    J = np.empty((len(uniq), 2, 2))
    for i, (rv, dv, ro, fg) in enumerate(uniq):
        args = (rv, dv, ro, int(fg))
        xa1, ya1 = dva.sky_to_xy(ra0_deg + da, dec0_deg, *args)
        xa0, ya0 = dva.sky_to_xy(ra0_deg - da, dec0_deg, *args)
        xd1, yd1 = dva.sky_to_xy(ra0_deg, dec0_deg + de, *args)
        xd0, yd0 = dva.sky_to_xy(ra0_deg, dec0_deg - de, *args)
        J[i] = [[(xa1 - xa0) / (2 * eps_arcsec), (xd1 - xd0) / (2 * eps_arcsec)],
                [(ya1 - ya0) / (2 * eps_arcsec), (yd1 - yd0) / (2 * eps_arcsec)]]
    return J[inv]


def solve_sky_offsets(res_xy: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Per-row sky components ``solve(J, res)`` (docstring of
    :func:`sky_jacobians`): residuals mapped to (Δα·cosδ, Δδ), same units."""
    return np.linalg.solve(J, np.asarray(res_xy, dtype=float)[:, :, None])[:, :, 0]


def cluster_rolls(roll_deg: np.ndarray, tol: float = 3.0) -> np.ndarray:
    """Group nearly-identical commanded rolls (e.g. 268.9/269.6/271.7).

    Single-linkage clustering of the unique rolls: adjacent values closer
    than ``tol`` degrees merge.  Returns an int label per row -- the cluster
    mean rounded to a degree -- so equal labels mean "same roll family".
    (No 0/360 wraparound handling: commanded rolls in this project span
    42-340 deg; a cluster straddling 0 would need it.)
    """
    roll_deg = np.asarray(roll_deg, dtype=float)
    uniq = np.unique(roll_deg)
    breaks = np.flatnonzero(np.diff(uniq) > tol)
    label_of = {}
    for grp in np.split(uniq, breaks + 1):
        lab = int(round(grp.mean()))
        for u in grp:
            label_of[u] = lab
    return np.array([label_of[u] for u in roll_deg])


def vector_coherence(vectors: np.ndarray) -> float:
    """Coherence of a set of 2-vectors: ``|mean v| / mean |v|`` in [0, 1].

    1 = identical direction and length across groups (a static offset in this
    frame); ~0 = directions scramble (the offset lives in the other frame, or
    it's noise).
    """
    v = np.asarray(vectors, dtype=float).reshape(-1, 2)
    norms = np.linalg.norm(v, axis=1)
    if v.shape[0] < 2 or norms.mean() == 0:
        return np.nan
    return float(np.linalg.norm(v.mean(axis=0)) / norms.mean())


def per_star_coherence(
    star_idx: np.ndarray, mean_xy: np.ndarray, min_groups: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Coherence per star over its group-mean vectors (>= ``min_groups``).

    Returns ``(stars, coherence)`` for the qualifying stars.
    """
    out_s, out_c = [], []
    for s in np.unique(star_idx):
        v = mean_xy[star_idx == s]
        if v.shape[0] >= min_groups:
            out_s.append(s)
            out_c.append(vector_coherence(v))
    return np.asarray(out_s), np.asarray(out_c)


def best_sky_sign(
    res_xy: np.ndarray,
    roll_rad: np.ndarray,
    star: np.ndarray,
) -> tuple[int, float, float]:
    """Roll-parity sign minimizing within-star variance in the de-rotated frame.

    Fitting one static sky offset per star and scoring the leftover residual
    is an equivalent formulation -- rotations preserve norms, so
    the post-fit residual IS the within-star scatter about the per-star mean
    in the de-rotated frame.  Uses every row (no per-cell threshold), unlike a
    coherence-based scan, which two 180-deg-apart roll families cannot decide.
    Returns ``(sign, score(+1), score(-1))``, scores in squared input units
    per row (lower = better).
    """
    score = {}
    n = len(res_xy)
    for sign in (+1, -1):
        sky = derotate_to_sky(res_xy, roll_rad, sign)
        tot = 0.0
        for s in np.unique(star):
            v = sky[star == s]
            tot += float(((v - v.mean(axis=0)) ** 2).sum())
        score[sign] = tot / n
    sign = +1 if score[+1] <= score[-1] else -1
    return sign, score[+1], score[-1]
