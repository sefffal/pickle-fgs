"""Lock-state mixture over FineLock wrong-lock crossings.

Replaces the hard target wrong-lock gate (whole-orbit z > 5 rejection)
with a per-orbit **two-state mixture**: each target orbit
is either *clean* or *displaced* by a constant ideal-frame offset delta --
the measured wrong-lock signature (exposure-constant, star-specific value,
re-acquired to ~1.5 mas across years; products/lock_priors.json).
Displaced orbits are not dropped: orbits sharing one crossing (single-linkage
cluster of their clean-model residuals) carry one shared free offset in the
GLS (:func:`picklefgs.science.fit_target_astrometry` ``lock_assign``), so
they keep their parallax/PM leverage -- an x-displaced orbit's y datum stays
fully informative, and n clustered orbits retain 2n - (active axes) data.

State posteriors are empirical-Bayes, per orbit i with clean-model residual
r_i and marginal normal-point covariance Sigma_i:

    p(flip_i) = w1 L1(r_i) / [(1 - w1) N(r_i; 0, Sigma_i) + w1 L1(r_i)]

with w1 the measured target-orbit flip rate (8/333 ~ 2.4%) and L1 the
displaced-state marginal likelihood under the measured crossing slab prior:
axis-type mixture (x-only : y-only : oblique = 10 : 22 : 9) of sign-symmetric
per-axis lognormal |delta| slabs (x: mu 4.11 sigma 1.05, y: mu 3.96 sigma
0.63 in ln mas; medians ~63 mas).  The slab has negligible mass below ~10 mas
(P(|delta_x| < 10 mas) ~ 4%), so few-mas astrophysical residuals (planets,
frame error) cannot be laundered into lock flips -- the mixture only moves
when a residual is both many-sigma *and* slab-sized.  Design constraints and
the anchoring caveat (family-coherent flips alias into parallax; a multimodal
posterior is the honest output there) apply.

The EM/enumeration loop (:func:`mixture_target_fit`) alternates hard state
assignment (posterior > 1/2) with the shared-offset GLS refit, starting from
the all-clean fit; it converges in ~2-3 sweeps on the measured fields.  The
existing gates are retained as validation cross-checks, not deleted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from . import science as sc

__all__ = [
    "LockPriors",
    "load_lock_priors",
    "flip_logmarg",
    "clean_logmarg",
    "mixture_target_fit",
    "LockMixtureFit",
    "mixture_ref_fit",
    "LockRefFit",
    "mixture_ref_rows_fit",
    "LockRefRowsFit",
    "refit_with_locks",
]

_DEFAULT_PRIORS = Path(__file__).resolve().parents[2] / "products/lock_priors.json"


@dataclass(frozen=True)
class LockPriors:
    """Empirical lock-state priors (products/lock_priors.json)."""

    mu_x: float  # lognormal mu of |delta_x| [ln mas]
    sigma_x: float
    mu_y: float
    sigma_y: float
    w_axis: tuple[float, float, float]  # normalized (x-only, y-only, oblique)
    flip_rate_target: float  # prior P(orbit displaced)
    flip_rate_ref: float  # prior P(ref (star,family,slot) row displaced)
    state_width_mas: float  # within-crossing repeat width (median)


def load_lock_priors(path: str | Path | None = None) -> LockPriors:
    with open(path or _DEFAULT_PRIORS) as fh:
        pri = json.load(fh)
    mix = pri["axis_mix"]
    tot = float(mix["x"] + mix["y"] + mix["oblique"])
    return LockPriors(
        mu_x=float(pri["slab_x"]["lognormal_mu"]),
        sigma_x=float(pri["slab_x"]["lognormal_sigma"]),
        mu_y=float(pri["slab_y"]["lognormal_mu"]),
        sigma_y=float(pri["slab_y"]["lognormal_sigma"]),
        w_axis=(mix["x"] / tot, mix["y"] / tot, mix["oblique"] / tot),
        flip_rate_target=float(pri["target_orbit_flip"]["rate"]),
        flip_rate_ref=float(pri["ref_flip_rate_overall"]),
        state_width_mas=float(pri["state_width_mas"]["median"]),
    )


# --- displaced-state marginal likelihood ---------------------------------------

#: |delta| quadrature grid [mas]: the slabs put < 1e-4 of their mass outside
#: 0.5-2000 mas (worst axis: P(>2000) ~ 4e-4 on the wide x slab)
_LGRID = np.geomspace(0.5, 2000.0, 161)
_LOGDL = np.gradient(np.log(_LGRID))  # trapezoid in ln L


def _slab_logpdf(L: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """log lognormal pdf of |delta| = L [mas] (density in L, not ln L)."""
    z = (np.log(L) - mu) / sigma
    return -0.5 * z**2 - np.log(L * sigma * np.sqrt(2 * np.pi))


def _log_n2(v: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """log bivariate normal density N(v; 0, cov); v (..., 2), cov (2, 2) [mas]."""
    prec = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(cov)
    q = np.einsum("...i,ij,...j->...", v, prec, v)
    return -0.5 * (q + logdet) - np.log(2 * np.pi)


def clean_logmarg(r_mas: np.ndarray, cov_mas2: np.ndarray) -> float:
    """log N(r; 0, Sigma) of one orbit's clean-model residual [mas]."""
    return float(_log_n2(np.asarray(r_mas, float), cov_mas2))


def flip_logmarg(r_mas: np.ndarray, cov_mas2: np.ndarray, priors: LockPriors) -> float:
    """log L1(r): displaced-state marginal likelihood of one orbit (module
    docstring) -- axis-type mixture of sign-symmetric lognormal slabs,
    integrated against the orbit's Gaussian noise by log-trapezoid quadrature.
    """
    r = np.asarray(r_mas, float)
    L = _LGRID
    # per-axis slab log-weights on the magnitude grid: pdf * L * dlnL, sign-split
    lw_x = _slab_logpdf(L, priors.mu_x, priors.sigma_x) + np.log(L) + np.log(_LOGDL) - np.log(2.0)
    lw_y = _slab_logpdf(L, priors.mu_y, priors.sigma_y) + np.log(L) + np.log(_LOGDL) - np.log(2.0)

    parts = []
    signs = np.array([1.0, -1.0])
    # x-only: delta = (s L, 0)
    d = np.stack([np.multiply.outer(signs, L), np.zeros((2, L.size))], axis=-1)
    parts.append(np.log(priors.w_axis[0]) + logsumexp(lw_x[None, :] + _log_n2(r - d, cov_mas2)))
    # y-only: delta = (0, s L)
    d = np.stack([np.zeros((2, L.size)), np.multiply.outer(signs, L)], axis=-1)
    parts.append(np.log(priors.w_axis[1]) + logsumexp(lw_y[None, :] + _log_n2(r - d, cov_mas2)))
    # oblique: independent per-axis slabs, coarser grid (accuracy set by the
    # smooth slab, not the narrow Gaussian: the logsumexp picks up the
    # near-r nodes whose spacing is << the slab scale)
    Lc = _LGRID[::4]
    lwx = lw_x[::4] + np.log(4.0)  # compensate the coarser dlnL
    lwy = lw_y[::4] + np.log(4.0)
    dx = np.multiply.outer(signs, Lc).ravel()  # (2 nc,)
    wx = np.tile(lwx, 2)
    dy = np.multiply.outer(signs, Lc).ravel()
    wy = np.tile(lwy, 2)
    d = np.stack([np.repeat(dx, dy.size), np.tile(dy, dx.size)], axis=-1)
    w = np.repeat(wx, wy.size) + np.tile(wy, wx.size)
    parts.append(np.log(priors.w_axis[2]) + logsumexp(w + _log_n2(r - d, cov_mas2)))
    return float(logsumexp(parts))


# --- EM / enumeration loop ------------------------------------------------------


@dataclass
class LockMixtureFit:
    """Converged lock-state mixture fit of one target (module docstring).

    ``p_flip``/``r_clean_mas`` align with the normal points (``orbit_id``);
    ``assign`` is the converged hard state (-1 clean, else cluster index into
    ``clusters``).  Each cluster dict: orbit_ids, axes ("x"/"y" subset),
    delta_mas + sigma_mas per active axis (from the joint GLS covariance).
    """

    af: sc.AstroFit
    orbit_id: np.ndarray
    roll_v3: np.ndarray
    time_mjd_utc: np.ndarray
    p_flip: np.ndarray
    r_clean_mas: np.ndarray  # (m, 2) residuals vs the lock-free part of the model
    assign: np.ndarray
    clusters: list[dict] = dc_field(default_factory=list)
    n_sweeps: int = 0
    converged: bool = True


def _canonical(assign: np.ndarray) -> tuple:
    """Relabel clusters by first-member order so assignments compare stably."""
    out = np.full(assign.size, -1)
    nxt = 0
    seen: dict[int, int] = {}
    for i, c in enumerate(assign):
        if c < 0:
            continue
        if c not in seen:
            seen[c] = nxt
            nxt += 1
        out[i] = seen[c]
    return tuple(out)


def _cluster_flips(r: np.ndarray, flips: np.ndarray, link_mas: float,
                   axis_tol_mas: float) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Single-linkage clusters of the flipped orbits' residual vectors +
    per-cluster active axes (|cluster mean| > axis_tol on that axis)."""
    m = r.shape[0]
    assign = np.full(m, -1)
    idx = np.flatnonzero(flips)
    if idx.size == 0:
        return assign, []
    # union-find single linkage at link_mas
    parent = {int(i): int(i) for i in idx}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ii, a in enumerate(idx):
        for b in idx[ii + 1:]:
            if np.hypot(*(r[a] - r[b])) <= link_mas:
                parent[find(int(b))] = find(int(a))
    roots: dict[int, int] = {}
    for i in idx:
        rt = find(int(i))
        if rt not in roots:
            roots[rt] = len(roots)
        assign[i] = roots[rt]
    axes = []
    for c in range(len(roots)):
        mean = r[assign == c].mean(axis=0)
        act = tuple(a for a in (0, 1) if abs(mean[a]) > axis_tol_mas) or (0, 1)
        axes.append(act)
    return assign, axes


def mixture_target_fit(
    field: sc.ScienceField,
    wedge: str = "model",
    wedge_model=None,
    latcol_model=None,
    target_color: float | None = None,
    rv_kms: float = 0.0,
    priors: LockPriors | None = None,
    link_mas: float = 8.0,
    axis_tol_mas: float = 8.0,
    max_sweeps: int = 8,
) -> LockMixtureFit:
    """EM/enumeration lock-state mixture fit of the field's target (module
    docstring).  ``link_mas``: single-linkage radius merging flipped orbits
    into one shared crossing (measured within-crossing repeat width 1.5 mas
    median / 2.9 p95 + normal-point noise; 8 mas = the historical gate
    tolerance).  ``axis_tol_mas``: a cluster's axis is *active* (displaced,
    free offset) only when the mean residual exceeds this -- the other axis
    stays clean-modeled and keeps its astrometric information.
    """
    if priors is None:
        priors = load_lock_priors()
    np_ = sc.target_normal_points(field)
    m = np_.time_mjd_utc.size
    if np_.cov is not None:
        blocks = [np_.cov[2 * i:2 * i + 2, 2 * i:2 * i + 2] * 1e6 for i in range(m)]
    else:
        blocks = [np.diag(np_.sig[i] ** 2) * 1e6 for i in range(m)]

    log_prior_odds = np.log(priors.flip_rate_target) - np.log1p(-priors.flip_rate_target)
    assign = np.full(m, -1)
    axes: list[tuple[int, ...]] = []
    history = {_canonical(assign)}
    converged = False
    af = p_flip = r_clean = None
    for sweep in range(1, max_sweeps + 1):
        af = sc.fit_target_astrometry(
            field, wedge=wedge, wedge_model=wedge_model,
            latcol_model=latcol_model, target_color=target_color,
            rv_kms=rv_kms,
            lock_assign=assign if (assign >= 0).any() else None,
            lock_axes=axes if (assign >= 0).any() else None,
        )
        # residuals vs the lock-free part of the model
        applied = np.zeros((m, 2))
        for c, ax in enumerate(axes):
            for a in ax:
                j = af.param_names.index(f"lock{c}_d{'xy'[a]}_mas")
                applied[assign == c, a] += af.params[j]
        r_clean = af.res_mas + applied
        logl0 = np.array([clean_logmarg(r_clean[i], blocks[i]) for i in range(m)])
        logl1 = np.array([flip_logmarg(r_clean[i], blocks[i], priors) for i in range(m)])
        logodds = log_prior_odds + logl1 - logl0
        p_flip = 1.0 / (1.0 + np.exp(-np.clip(logodds, -700, 700)))
        new_assign, new_axes = _cluster_flips(r_clean, p_flip > 0.5, link_mas, axis_tol_mas)
        key = _canonical(new_assign)
        if key == _canonical(assign):
            converged = True
            break
        if key in history:  # oscillation: keep the current fitted state
            break
        history.add(key)
        assign, axes = new_assign, new_axes

    clusters = []
    for c, ax in enumerate(axes):
        mem = assign == c
        entry = dict(
            orbit_ids=[str(o) for o in np_.orbit_id[mem]],
            axes="".join("xy"[a] for a in ax),
            n_orbits=int(mem.sum()),
        )
        for a in ax:
            j = af.param_names.index(f"lock{c}_d{'xy'[a]}_mas")
            entry[f"delta_{'xy'[a]}_mas"] = float(af.params[j])
            entry[f"sigma_{'xy'[a]}_mas"] = float(np.sqrt(af.cov[j, j]))
        clusters.append(entry)
    return LockMixtureFit(
        af=af,
        orbit_id=np_.orbit_id.copy(),
        roll_v3=np_.roll_v3.copy(),
        time_mjd_utc=np_.time_mjd_utc.copy(),
        p_flip=p_flip,
        r_clean_mas=r_clean,
        assign=assign,
        clusters=clusters,
        n_sweeps=sweep,
        converged=converged,
    )


# --- reference side: whole-(star, roll family) capture arbitration --------------


def refit_with_locks(field: sc.ScienceField, lock_rows: np.ndarray | None,
                     lock_prior_mas: float = 300.0) -> sc.ScienceField:
    """Re-solve a reduced field's joint plate + star-offset system with
    lock-offset groups (``lock_rows``: int per dataset row, -1 = clean).

    Requires the production constant-per-star :class:`StarOffsets` recipe
    (PM/epoch/subgroup nuisance variants are not plumbed).  Returns a shallow
    copy of the field with the refit ``fit``/``star_offsets``; the flagged
    rows stay in the solve, anchored through their shared free crossing
    offsets, and every downstream consumer (propagation, normal-point dense
    covariance, export design rows) sees the lock parameters through
    ``StarOffsets.cov`` automatically.
    """
    import copy

    so = field.star_offsets
    if so is None:
        raise ValueError("refit_with_locks needs a field reduced with star offsets")
    if so.pm_mas_yr is not None or (so.epoch_jyear is not None and
                                    np.unique(so.stars).size != so.stars.size):
        raise ValueError("lock refit supports the constant per-star offset recipe only")
    ds = field.ds
    drift = field.fit.drift.shape[2] if field.fit.drift is not None else 0
    jac = sc._sky_offset_jacobian(ds, ds.use, field.ra_v1, field.dec_v1, field.roll_v3)
    fit, offsets = sc._fit_plates_with_offsets(
        ds, ds.use, drift, jac, so.prior_mas,
        rnorm=field.fit.rnorm, lock_rows=lock_rows, lock_prior_mas=lock_prior_mas,
        # carry the lateral-color term of the input reduction through the
        # lock refit (color_row is the pivoted per-row regressor; older
        # cached pickles may lack the attributes)
        color_rows=getattr(so, "color_row", None),
        color_prior=getattr(so, "color_prior", None),
    )
    out = copy.copy(field)
    out.fit = fit
    out.star_offsets = offsets
    return out


@dataclass
class LockRefFit:
    """Converged reference-side lock-state mixture (module docstring).

    One row per (star, roll family) group of fitted reference rows; the
    flagged groups' rows remain in the plate solve carrying shared free
    crossing offsets.  ``field`` is the final refit :class:`ScienceField`
    (identical to the input when nothing flipped).
    """

    field: sc.ScienceField
    source_id: np.ndarray  # (n_grp,)
    family: np.ndarray  # (n_grp,) rounded roll [deg]
    n_rows: np.ndarray
    p_flip: np.ndarray
    r_clean_mas: np.ndarray  # (n_grp, 2) group-mean residual vs lock-free model
    flagged: np.ndarray  # bool
    delta_mas: np.ndarray  # (n_grp, 2) fitted crossing offset (NaN when clean)
    sigma_mas: np.ndarray
    n_sweeps: int = 0
    converged: bool = True


@dataclass
class LockRefRowsFit:
    """Converged ROW-level reference lock-state mixture (gate-1 fold-
    back; :func:`mixture_ref_rows_fit`).  Arrays align with ``field.ds``
    rows; entries are NaN / -1 for rows outside the plate solve.  Each
    groups[] dict: source_id, family, n_rows, delta_mas, sigma_mas.
    ``field`` is the final refit :class:`ScienceField` with the flagged rows
    anchored through their shared free crossing offsets.
    """

    field: sc.ScienceField
    p_flip: np.ndarray
    r_clean_mas: np.ndarray  # (n_rows, 2) residual vs the lock-free model
    lock_rows: np.ndarray  # (n_rows,) final group label, -1 = clean
    groups: list[dict] = dc_field(default_factory=list)
    n_sweeps: int = 0
    converged: bool = True


def mixture_ref_rows_fit(
    field: sc.ScienceField,
    priors: LockPriors | None = None,
    family_deg: float = 8.0,
    link_mas: float = 8.0,
    lock_prior_mas: float = 300.0,
    max_sweeps: int = 12,
    init_lock_rows: np.ndarray | None = None,
) -> LockRefRowsFit:
    """EM lock-state mixture over individual reference ROWS -- the
    replacement for wrong-lock gate 1 (fold flagged exposures back in as
    priced lock groups instead of dropping them).

    ``init_lock_rows``: optional starting assignment (per dataset row, -1 =
    clean), e.g. seeded from the gate-1 flag list.  Default is all-clean;
    the E-step sees partially plate-absorbed residuals on the first sweep,
    so a seed can matter where few rows per visit leave the plate free to
    swallow a lone crossing (a blind start converges in practice).

    Unlike :func:`mixture_ref_fit` (whole-(star, roll family) capture, the
    gate-blind mode), the state here is per exposure: the crossing survey
    measured that a
    (family, star, slot) group can *straddle* -- some re-acquisitions land
    the clean crossing, others the displaced one
    (a sizeable share of gate flags are the clean complement of straddled
    groups).  Flipped rows of one (star, family) sharing a crossing VALUE
    (single-linkage of their lock-free residuals at ``link_mas``) share one
    free offset in the joint plate + offset + lock solve, so they keep their
    anchoring leverage; the laundering guard is the slab prior's ~10 mas
    floor exactly as in the target mixture (module docstring).

    Per sweep: refit, evaluate every used reference row's lock-free residual
    under the slab mixture (row covariance = white sigma_fit^2 + measured
    state width^2), flip rows with posterior > 1/2, re-cluster, repeat to a
    fixed point.  The E-step ignores plate leverage (conservative for the
    few-row visits this is meant to recover; the GLS refit sets the final
    weights).
    """
    if priors is None:
        priors = load_lock_priors()
    ds = field.ds
    use = ds.use
    fam_key = np.round(field.roll_v3 / family_deg).astype(int)
    log_prior_odds = np.log(priors.flip_rate_ref) - np.log1p(-priors.flip_rate_ref)

    n = len(ds)
    lock_rows = (np.asarray(init_lock_rows, dtype=int).copy()
                 if init_lock_rows is not None else np.full(n, -1))
    history = {tuple(lock_rows)}
    converged = False
    fld = field
    p_flip = np.full(n, np.nan)
    r_clean = np.full((n, 2), np.nan)
    for sweep in range(1, max_sweeps + 1):
        fld = (refit_with_locks(field, lock_rows, lock_prior_mas)
               if (lock_rows >= 0).any() else field)
        so = fld.star_offsets
        sw = fld.fit.sigma_fit / sc.MAS  # [mas]
        res = np.stack([fld.fit.res_x, fld.fit.res_y], axis=1) / sc.MAS
        r_clean = res.copy()
        lrow = getattr(so, "lock_row", None)
        if lrow is not None and so.lock_delta_mas is not None:
            has = (lrow >= 0) & use
            r_clean[has] -= so.lock_delta_mas[lrow[has]]
        cov_row = np.diag(sw**2 + priors.state_width_mas**2)
        p_flip = np.full(n, np.nan)
        for i in np.flatnonzero(use & np.isfinite(r_clean[:, 0])):
            l0 = clean_logmarg(r_clean[i], cov_row)
            l1 = flip_logmarg(r_clean[i], cov_row, priors)
            lo = np.clip(log_prior_odds + l1 - l0, -700, 700)
            p_flip[i] = 1.0 / (1.0 + np.exp(-lo))
        flips = np.flatnonzero(use & (p_flip > 0.5))
        # cluster flipped rows: same (star, family), residuals within link_mas
        new_rows = np.full(n, -1)
        parent = {int(i): int(i) for i in flips}

        def _find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for ii, a in enumerate(flips):
            for b in flips[ii + 1:]:
                if (ds.star[a] == ds.star[b] and fam_key[a] == fam_key[b]
                        and np.hypot(*(r_clean[a] - r_clean[b])) <= link_mas):
                    parent[_find(int(b))] = _find(int(a))
        roots: dict[int, int] = {}
        for i in flips:
            rt = _find(int(i))
            if rt not in roots:
                roots[rt] = len(roots)
            new_rows[i] = roots[rt]
        key = tuple(new_rows)
        if key == tuple(lock_rows):
            converged = True
            break
        if key in history:
            break
        history.add(key)
        lock_rows = new_rows

    so = fld.star_offsets
    groups: list[dict] = []
    lrow = getattr(so, "lock_row", None)
    n_grp = int(lock_rows.max()) + 1 if (lock_rows >= 0).any() else 0
    for g in range(n_grp):
        rows_g = np.flatnonzero((lock_rows == g) & use)
        rec = dict(
            source_id=int(ds.source_id[rows_g[0]]),
            family=float(fam_key[rows_g[0]] * family_deg),
            n_rows=int(rows_g.size),
            rootnames=sorted(str(r) for r in ds.rootname[rows_g]),
        )
        if lrow is not None and so.lock_delta_mas is not None:
            lid = int(lrow[rows_g[0]])
            if lid >= 0:
                rec["delta_mas"] = [float(v) for v in so.lock_delta_mas[lid]]
                rec["sigma_mas"] = [float(v) for v in so.lock_sigma_mas[lid]]
        groups.append(rec)
    return LockRefRowsFit(
        field=fld,
        p_flip=p_flip,
        r_clean_mas=r_clean,
        lock_rows=lock_rows,
        groups=groups,
        n_sweeps=sweep,
        converged=converged,
    )


def mixture_ref_fit(
    field: sc.ScienceField,
    priors: LockPriors | None = None,
    family_deg: float = 8.0,
    lock_prior_mas: float = 300.0,
    max_sweeps: int = 10,
) -> LockRefFit:
    """EM lock-state mixture over (star, roll family) reference groups --
    the family-capture mode (calfgs-findings F6: RU Peg, W Sgr) that the
    row-level gate 1 is structurally blind to (all group members flip
    together, so nothing deviates from the group median).

    Per sweep: refit the joint plate + offset + lock system, evaluate each
    group's mean residual against the lock-free model with the slab mixture
    (group covariance = white sigma^2 / n + measured state width^2 -- the
    plate-leverage part is neglected here, which overstates z slightly for
    small-n groups; the GLS refit, not this E-step, sets the final weights),
    flag groups with flip posterior > 1/2, repeat to a fixed point.

    Anchoring caveat: when every star of one family flips, that
    family's plate zero point rides on the broad ``lock_prior_mas`` and its
    epochs contribute only differential information -- the honest outcome;
    the flip-count prior (flips are ~2% rare) is what arbitrates the
    captured-family vs clean-family ambiguity, and the complement
    configuration should be reported alongside (driver's job).
    """
    if priors is None:
        priors = load_lock_priors()
    ds = field.ds
    use = ds.use
    fam_key = np.round(field.roll_v3 / family_deg).astype(int)
    keys = sorted({(int(ds.star[i]), int(fam_key[i])) for i in np.flatnonzero(use)})
    key_index = {k: g for g, k in enumerate(keys)}
    n_grp = len(keys)
    row_grp = np.full(len(ds), -1)
    for i in np.flatnonzero(use):
        row_grp[i] = key_index[(int(ds.star[i]), int(fam_key[i]))]

    log_prior_odds = np.log(priors.flip_rate_ref) - np.log1p(-priors.flip_rate_ref)
    flagged = np.zeros(n_grp, bool)
    history = {tuple(flagged)}
    converged = False
    fld = field
    p_flip = r_mean = None
    for sweep in range(1, max_sweeps + 1):
        if flagged.any():
            lock_rows = np.full(len(ds), -1)
            lock_of_grp = np.full(n_grp, -1)
            lock_of_grp[flagged] = np.arange(int(flagged.sum()))
            sel = row_grp >= 0
            lock_rows[sel] = lock_of_grp[row_grp[sel]]
            fld = refit_with_locks(field, lock_rows, lock_prior_mas)
        else:
            fld = field
        so = fld.star_offsets
        sw = fld.fit.sigma_fit / sc.MAS  # [mas]
        res = np.stack([fld.fit.res_x, fld.fit.res_y], axis=1) / sc.MAS
        # residual vs the lock-free model: res = r_clean + delta_applied
        r_clean = res.copy()
        lrow = getattr(so, "lock_row", None)
        if lrow is not None and so.lock_delta_mas is not None:
            has = (lrow >= 0) & use
            r_clean[has] -= so.lock_delta_mas[lrow[has]]
        r_mean = np.zeros((n_grp, 2))
        n_rows = np.zeros(n_grp, int)
        for g in range(n_grp):
            rows_g = (row_grp == g) & use
            n_rows[g] = int(rows_g.sum())
            r_mean[g] = np.nanmean(r_clean[rows_g], axis=0)
        logodds = np.empty(n_grp)
        for g in range(n_grp):
            cov_g = np.diag(sw**2 / n_rows[g] + priors.state_width_mas**2)
            l0 = clean_logmarg(r_mean[g], cov_g)
            l1 = flip_logmarg(r_mean[g], cov_g, priors)
            logodds[g] = log_prior_odds + l1 - l0
        p_flip = 1.0 / (1.0 + np.exp(-np.clip(logodds, -700, 700)))
        new = p_flip > 0.5
        if tuple(new) == tuple(flagged):
            converged = True
            break
        if tuple(new) in history:
            break
        history.add(tuple(new))
        flagged = new

    so = fld.star_offsets
    delta = np.full((n_grp, 2), np.nan)
    sig = np.full((n_grp, 2), np.nan)
    lrow = getattr(so, "lock_row", None)
    if lrow is not None and so.lock_delta_mas is not None:
        for g in np.flatnonzero(flagged):
            rows_g = np.flatnonzero((row_grp == g) & use)
            lid = int(lrow[rows_g[0]])
            if lid >= 0:
                delta[g] = so.lock_delta_mas[lid]
                sig[g] = so.lock_sigma_mas[lid]
    src = np.array([int(ds.source_id[np.flatnonzero((row_grp == g) & use)[0]])
                    for g in range(n_grp)])
    n_rows = np.array([int(((row_grp == g) & use).sum()) for g in range(n_grp)])
    return LockRefFit(
        field=fld,
        source_id=src,
        family=np.array([k[1] * family_deg for k in keys]),
        n_rows=n_rows,
        p_flip=p_flip,
        r_clean_mas=r_mean,
        flagged=flagged,
        delta_mas=delta,
        sigma_mas=sig,
        n_sweeps=sweep,
        converged=converged,
    )
