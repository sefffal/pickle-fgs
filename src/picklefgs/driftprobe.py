"""Detector-frame drift probe for science-field target residuals.

Motivation (spec/06 §4).  A sky-frame constant + linear term is exactly position +
proper motion and is absorbed by the 5-parameter fit; an *ideal-frame* (detector-frame)
constant + drift is not.  Any long-period harmonic therefore reads a detector-frame drift
as signal: as P -> infinity the harmonic degenerates into {constant, linear-in-t} per axis.

This module measures the honest decomposition instead:

    residual = [ideal-frame constant + linear drift]  +  [sky-frame signal]

The ideal-frame terms are identified by the roll flip (on two roll families
~180° apart an ideal-frame vector maps to opposite-sign sky vectors) and are *not*
degenerate with a sky-frame orbit.

All projections are whitened by the dense normal-point covariance
(:attr:`picklefgs.science.NormalPoints.cov`) — the reference-frame error does not
average down across orbits, so per-point sigmas would misstate every Δχ².
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dva
from . import science as sc

__all__ = [
    "normal_point_jacobian",
    "whitener",
    "ideal_basis",
    "sky_basis",
    "project",
    "DriftResult",
    "probe_drift",
]


def normal_point_jacobian(field: "sc.ScienceField", npts: "sc.NormalPoints") -> np.ndarray:
    """d(ideal)/d(sky tangent offset) per normal point, ``(m, 2, 2)``.

    Finite-differenced through :func:`picklefgs.dva.sky_to_xy` at each orbit's
    commanded attitude, exactly as :func:`picklefgs.science._sky_offset_jacobian`
    does for reference rows — the frame conventions (parity, roll sense) are
    inherited from the anchoring chain, never re-derived here.  A pure rotation
    up to O(field angle²); ``det ≈ 1``.
    """
    ds = field.ds
    rows = field.role == "target"
    idx = np.flatnonzero(rows)
    out = np.empty((npts.time_mjd_utc.size, 2, 2))
    eps = 1.0 / 3600.0  # 1 arcsec, in degrees
    for k, oid in enumerate(npts.orbit_id):
        sel = idx[ds.orbit_id[idx] == oid]
        if sel.size == 0:
            raise ValueError(f"no target rows for orbit {oid!r}")
        i = sel[0]  # exposures of one orbit share the commanded attitude
        att = (float(field.ra_v1[i]), float(field.dec_v1[i]), float(field.roll_v3[i]))
        fgs = int(ds.fgs[i])
        ra, dec = dva.xy_to_sky(float(ds.x[i]), float(ds.y[i]), *att, fgs)
        cosd = np.cos(np.radians(dec))
        x0, y0 = dva.sky_to_xy(ra, dec, *att, fgs)
        xa, ya = dva.sky_to_xy(ra + eps / cosd, dec, *att, fgs)
        xd, yd = dva.sky_to_xy(ra, dec + eps, *att, fgs)
        out[k, 0] = (xa - x0, xd - x0)
        out[k, 1] = (ya - y0, yd - y0)
    return out


def whitener(npts: "sc.NormalPoints"):
    """Return ``whiten(v)`` mapping an ``(m, 2)`` [mas] field to a whitened vector.

    Uses the dense normal-point covariance when present (the honest path: shared
    reference-star offsets correlate the orbits), else the per-point sigmas.
    """
    if npts.cov is not None:
        chol = np.linalg.cholesky(npts.cov * 1e6)  # arcsec^2 -> mas^2

        def whiten(v):
            return np.linalg.solve(chol, np.asarray(v, float).ravel())
    else:
        sig = npts.sig * 1e3

        def whiten(v):
            return (np.asarray(v, float) / sig).ravel()

    return whiten


def _pair(vals: np.ndarray) -> list[np.ndarray]:
    """A time series -> one ``(m, 2)`` basis element per axis."""
    m = vals.size
    out = []
    for ax in (0, 1):
        b = np.zeros((m, 2))
        b[:, ax] = vals
        out.append(b)
    return out


def ideal_basis(npts: "sc.NormalPoints", kind: str, period_d: float | None = None):
    """Ideal (detector) frame basis pairs: ``'const'``, ``'drift'``, ``'harmonic'``."""
    t = npts.time_mjd_utc
    if kind == "const":
        return _pair(np.ones_like(t))
    if kind == "drift":
        return _pair((t - t.mean()) / 365.25)  # per year
    if kind == "harmonic":
        ph = 2 * np.pi * (t - t.mean()) / float(period_d)
        return _pair(np.cos(ph)) + _pair(np.sin(ph))
    raise ValueError(f"unknown kind {kind!r}")


def sky_basis(npts: "sc.NormalPoints", J: np.ndarray, kind: str,
              period_d: float | None = None):
    """Sky-frame basis pairs, mapped into the ideal frame through ``J``."""
    return [np.einsum("kij,kj->ki", J, b) for b in ideal_basis(npts, kind, period_d)]


def project(whiten, resid_mas: np.ndarray, basis: list[np.ndarray]):
    """Whitened least-squares projection.  Returns ``(dchi2, beta, cov_beta)``."""
    A = np.stack([whiten(b) for b in basis], axis=1)
    r = whiten(resid_mas)
    beta, *_ = np.linalg.lstsq(A, r, rcond=None)
    r1 = r - A @ beta
    gram = A.T @ A
    return float(r @ r - r1 @ r1), beta, np.linalg.inv(gram)


@dataclass
class DriftResult:
    """Ideal-frame drift decomposition of one field's target residuals."""

    n_normal_points: int
    baseline_yr: float
    chi2: float
    #: ideal-frame linear drift [mas/yr] and its 1-sigma, jointly with the
    #: ideal-frame constant (and the sky signal, when ``period_d`` is given)
    drift_mas_yr: np.ndarray
    drift_sigma_mas_yr: np.ndarray
    #: ideal-frame constant [mas] (the cross-filter wedge residual channel)
    const_mas: np.ndarray
    const_sigma_mas: np.ndarray
    #: incremental Delta chi^2 of the 2-dof drift over everything else
    dchi2_drift: float
    #: incremental Delta chi^2 of the 2-dof ideal constant over everything else
    dchi2_const: float
    #: incremental Delta chi^2 of the 4-dof sky harmonic over the ideal terms
    dchi2_sky: float = float("nan")
    #: sky harmonic per-axis amplitude [mas]
    sky_amp_mas: np.ndarray | None = None
    roll_families: int = 0


def probe_drift(field: "sc.ScienceField", af: "sc.AstroFit",
                period_d: float | None = None,
                roll_family_deg: float = 45.0) -> DriftResult:
    """Decompose a target's normal-point residuals into ideal-frame const + drift
    (+ an optional fixed-period sky-frame harmonic, fitted jointly).

    ``af`` must be the fit whose ``res_mas`` are the residuals of ``field``'s
    target normal points (i.e. the production 5-parameter + wedge fit).  Every
    Δχ² reported is *incremental over the rest of the model*, so the drift number
    is not inflated by the signal it is separated from.
    """
    npts = sc.target_normal_points(field)
    J = normal_point_jacobian(field, npts)
    whiten = whitener(npts)
    r = af.res_mas
    t = npts.time_mjd_utc

    blocks = {
        "const": ideal_basis(npts, "const"),
        "drift": ideal_basis(npts, "drift"),
    }
    if period_d is not None:
        blocks["sky"] = sky_basis(npts, J, "harmonic", period_d)

    full = [b for k in blocks for b in blocks[k]]
    d2_full, beta, cov_b = project(whiten, r, full)

    def incremental(name):
        rest = [b for k in blocks if k != name for b in blocks[k]]
        d2_rest = project(whiten, r, rest)[0] if rest else 0.0
        return d2_full - d2_rest

    order = list(blocks)
    off = {k: sum(len(blocks[j]) for j in order[:i]) for i, k in enumerate(order)}
    ic, idr = off["const"], off["drift"]
    sig = np.sqrt(np.diag(cov_b))

    # roll-family count: an ideal-frame term is only identified by a roll flip
    roll = np.asarray(npts.roll_v3, float) % 360.0
    fams = 1
    if roll.size:
        srt = np.sort(roll)
        gaps = np.diff(np.concatenate([srt, srt[:1] + 360.0]))
        fams = max(1, int((gaps > roll_family_deg).sum()))

    out = DriftResult(
        n_normal_points=int(t.size),
        baseline_yr=float((t.max() - t.min()) / 365.25),
        chi2=float(whiten(r) @ whiten(r)),
        drift_mas_yr=beta[idr:idr + 2].copy(),
        drift_sigma_mas_yr=sig[idr:idr + 2].copy(),
        const_mas=beta[ic:ic + 2].copy(),
        const_sigma_mas=sig[ic:ic + 2].copy(),
        dchi2_drift=incremental("drift"),
        dchi2_const=incremental("const"),
        roll_families=fams,
    )
    if period_d is not None:
        isk = off["sky"]
        out.dchi2_sky = incremental("sky")
        out.sky_amp_mas = np.hypot(beta[isk:isk + 2], beta[isk + 2:isk + 4])
    return out
