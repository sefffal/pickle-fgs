"""F583W <-> F5ND cross-filter differential-pair reduction (spec/05 (f)).

The cleanest possible wedge measurement is the DHB pp.110-111 test geometry
(proposal 6148, FGS3; FGS1r repeat = proposal 10012 visit 02): one star
observed back-to-back through both filters within one orbit at one pickle
position.  The pointing drift is constrained by the bracketing F583W
exposures, so each F5ND exposure yields the detector-frame wedge at that
(x, y) with **no plate, catalog, or OFAD dependence**: static field terms
(OFAD, star-selector offsets, the star's own position) cancel exactly in the
same-star difference, and the OFAD gradient over the <= 10 mas wedge
displacement itself is < 0.01 mas.

Model, per star per contiguous exposure block, per axis:

    pos(t) = drift poly(t; deg) + w * [filter == F5ND]

solved by unweighted LSQ over the block's deaberrated FineLock medians (the
science-path convention -- same DVA v1-mode treatment as
science._dataset_from_medians -- so w lives in the same frame and sign
convention as the wedge parameters of science.fit_target_astrometry and the
witness offsets of science.wedge_witness: w = F5ND measured - F583W-frame
prediction).  Parameter sigma is the residual-scaled LSQ covariance; the
residual rms doubles as the block's empirical per-exposure noise (drift
misfit included), which is the honest error at n ~ 10 exposures.

Units: detector/ideal positions arcsec; wedge and sigmas mas; times MJD UTC.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import dva, refframe
from .science import MAS, FieldExposure


#: how far the wedge may have moved at the 2009 realignment [mas], (x, y).  Six star-orbits
#: of 2009.3-2014.0 agree with the earlier model (chi2 2.6 and 5.3 for 6), with a shift of
#: -0.30 +/- 0.36 and -0.68 +/- 0.33: priced, not applied.  x is what matters, because
#: the parallax of a target seen at two opposite rolls follows it one to one.
LATE_WEDGE_SD_MAS = (0.4, 0.7)
#: what the F5ND attenuator takes away, from the counts of nine stars seen through both
#: filters (5.0 for red ones, 5.3 for blue)
F5ND_MAG = 5.2


@dataclass
class WedgeSample:
    """One drift-corrected differential wedge measurement (one star, one block)."""

    targname: str
    orbit_id: str  # rootname[:6] (visit/orbit prefix)
    rootnames: tuple  # exposures used, time-ordered
    t_mjd_utc: float  # mean exposure time of the block
    roll_v3_deg: float  # commanded roll (identical across the block)
    x_arcsec: float  # mean detector position = the pickle position sampled
    y_arcsec: float
    n_f583w: int
    n_f5nd: int
    drift_deg: int
    wx_mas: float
    wy_mas: float
    sx_mas: float  # residual-scaled LSQ sigma
    sy_mas: float
    rms_x_mas: float  # per-exposure residual rms about the block model
    rms_y_mas: float


def _deaberrated_xy(exposures: list[FieldExposure]) -> np.ndarray:
    """(n, 2) ideal-frame positions [arcsec] via the science-path DVA treatment."""
    out = np.empty((len(exposures), 2))
    for i, e in enumerate(exposures):
        m = e.median
        obs = refframe.observer_state(m.time, m.hst_pos_km, m.hst_vel_km_s)
        q = dva.attitude_quaternion(m.ra_v1_deg, m.dec_v1_deg, m.roll_v3_deg, m.fgs)
        out[i] = dva.deaberrate_xy(
            m.x_arcsec, m.y_arcsec, obs.vel_km_s, q, fgs=m.fgs, astfgs=m.fgs, v1_mode=True
        )
    return out


def _blocks(times_mjd: np.ndarray, max_gap_min: float) -> list[np.ndarray]:
    """Index groups of a sorted time series split at gaps > max_gap_min."""
    order = np.argsort(times_mjd)
    gaps = np.diff(times_mjd[order]) * 1440.0 > max_gap_min
    return [g for g in np.split(order, np.flatnonzero(gaps) + 1)]


def measure_wedge_blocks(
    exposures: list[FieldExposure],
    drift_deg: int = 1,
    max_gap_min: float = 6.0,
    min_f583w: int = 3,
    min_f5nd: int = 2,
    apply_dva: bool = True,
    trim_unbracketed: bool = True,
) -> list[WedgeSample]:
    """Differential wedge from every usable alternation block (module docstring).

    ``exposures`` come from :func:`science.census_field` (POSITION mode,
    FineLock-gated); only F583W/F5ND exposures participate.  F5ND exposures
    outside a block's F583W time span are dropped (an unbracketed wedge would
    alias drift) -- the LATCOL-series alternations start and/or end on F5ND,
    so trimming the block ends, rather than rejecting the block, is what lets
    the witness network contribute.  Blocks then needing fewer than
    ``min_f583w`` bracket exposures or ``min_f5nd`` (bracketed) F5ND
    exposures are skipped.  Exposures of different stars never share a block
    (grouping is per TARGNAME).

    ``trim_unbracketed`` (default True, the frozen-model path) drops F5ND
    exposures outside the F583W span.  Setting it False keeps every F5ND in
    the block and fits one drift poly + one wedge over all of them -- valid
    only for dense, clean single-pointing alternation visits (the LATCOL/
    UPGREN69 per-epoch stability monitor, spec/05 (f)), where the extra
    F5ND at the block edges tighten the wedge and the drift is over-determined
    by the interior F583W; not for the messy general witness network, where
    the trim guards against drift aliasing.  Validated against the trimmed
    path on UPGREN69 (agreement <= 0.05 mas where both are well-determined).
    """
    out = []
    by_star: dict[str, list[FieldExposure]] = {}
    for e in exposures:
        if e.filter in ("F583W", "F5ND"):
            by_star.setdefault(e.targname, []).append(e)
    for targ in sorted(by_star):
        exps = by_star[targ]
        t = np.array([e.median.time.utc.mjd for e in exps])
        for idx in _blocks(t, max_gap_min):
            is_f5 = np.array([exps[i].filter == "F5ND" for i in idx])
            if not (~is_f5).any():
                continue
            if trim_unbracketed:
                w_pos = np.flatnonzero(~is_f5)
                keep = slice(w_pos[0], w_pos[-1] + 1)  # trim unbracketed end F5ND
                idx, is_f5 = idx[keep], is_f5[keep]
            block = [exps[i] for i in idx]
            n5, nw = int(is_f5.sum()), int((~is_f5).sum())
            if n5 < min_f5nd or nw < min_f583w:
                continue
            if len(block) - (drift_deg + 2) <= 0:
                continue  # no residual dof -> no honest sigma
            tb = t[idx]
            rolls = {round(e.median.roll_v3_deg, 3) for e in block}
            if len(rolls) != 1:
                raise ValueError(f"{targ}: block spans rolls {sorted(rolls)}")
            xy = (
                _deaberrated_xy(block)
                if apply_dva
                else np.array([[e.median.x_arcsec, e.median.y_arcsec] for e in block])
            )
            tmin = (tb - tb.mean()) * 1440.0  # minutes, centred
            a = np.column_stack(
                [tmin**k for k in range(drift_deg + 1)] + [is_f5.astype(float)]
            )
            gram_inv = np.linalg.inv(a.T @ a)
            coef = gram_inv @ a.T @ xy
            res = xy - a @ coef
            dof = len(block) - a.shape[1]
            s2 = (res**2).sum(axis=0) / dof
            sig = np.sqrt(gram_inv[-1, -1] * s2)
            out.append(
                WedgeSample(
                    targname=targ,
                    orbit_id=block[0].median.rootname[:6],
                    rootnames=tuple(e.median.rootname for e in block),
                    t_mjd_utc=float(tb.mean()),
                    roll_v3_deg=block[0].median.roll_v3_deg,
                    x_arcsec=float(xy[:, 0].mean()),
                    y_arcsec=float(xy[:, 1].mean()),
                    n_f583w=nw,
                    n_f5nd=n5,
                    drift_deg=drift_deg,
                    wx_mas=float(coef[-1, 0] / MAS),
                    wy_mas=float(coef[-1, 1] / MAS),
                    sx_mas=float(sig[0] / MAS),
                    sy_mas=float(sig[1] / MAS),
                    rms_x_mas=float(np.sqrt((res[:, 0] ** 2).mean()) / MAS),
                    rms_y_mas=float(np.sqrt((res[:, 1] ** 2).mean()) / MAS),
                )
            )
    return out


# --- frozen wedge model (spec/05 (f)) -----------------------------------------

#: provenance columns serialized with the model (one row per WedgeSample)
_PROV_FIELDS = ("targname", "orbit_id", "t_mjd_utc", "roll_v3_deg",
                "x_arcsec", "y_arcsec", "n_f583w", "n_f5nd",
                "wx_mas", "wy_mas", "sx_mas", "sy_mas")


def _basis(terms: tuple, x, y) -> np.ndarray:
    """Design columns for the low-order field model; x/y in arcsec."""
    x = np.atleast_1d(np.asarray(x, float))
    y = np.atleast_1d(np.asarray(y, float))
    cols = {"1": np.ones_like(x), "x": x, "y": y}
    try:
        return np.column_stack([cols[t] for t in terms])
    except KeyError as e:  # pragma: no cover - config error
        raise ValueError(f"unknown wedge-model term {e}; use subset of {tuple(cols)}")


@dataclass
class WedgeModel:
    """Frozen field-dependent F5ND cross-filter wedge w(x, y) for FGS1r.

    Per axis, a weighted LSQ polynomial (``terms``, arcsec basis) over the
    differential-pair :class:`WedgeSample` set with an intrinsic per-sample
    scatter floor iterated so chi^2 = dof (the epoch/spot scatter the smooth
    model cannot represent -- e.g. the UPGREN69 two-epoch spread).  ``at``
    returns the prediction with the full parameter covariance *plus* that
    floor, so a science fit using it as a wedge prior prices both the model
    uncertainty and the residual scatter of a single target spot/epoch mix.
    """

    terms_x: tuple
    terms_y: tuple
    coef_x: np.ndarray  # mas (mas/arcsec for the x/y terms)
    coef_y: np.ndarray
    cov_x: np.ndarray  # parameter covariance, scatter floor included in weights
    cov_y: np.ndarray
    scatter_x_mas: float
    scatter_y_mas: float
    chi2_x: float  # at the fitted floor (== dof when floor > 0)
    chi2_y: float
    n_samples: int
    provenance: dict = field(repr=False, default_factory=dict)

    def at(self, x_arcsec: float, y_arcsec: float):
        """Wedge prior at a detector position: (mean_mas[2], sigma_mas[2])."""
        out_m, out_s = np.empty(2), np.empty(2)
        for i, (terms, coef, cov, sc) in enumerate(
            ((self.terms_x, self.coef_x, self.cov_x, self.scatter_x_mas),
             (self.terms_y, self.coef_y, self.cov_y, self.scatter_y_mas))
        ):
            b = _basis(terms, x_arcsec, y_arcsec)[0]
            out_m[i] = b @ coef
            out_s[i] = np.sqrt(b @ cov @ b + sc**2)
        return out_m, out_s

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            terms_x=np.array(self.terms_x), terms_y=np.array(self.terms_y),
            coef_x=self.coef_x, coef_y=self.coef_y,
            cov_x=self.cov_x, cov_y=self.cov_y,
            scatter_x_mas=self.scatter_x_mas, scatter_y_mas=self.scatter_y_mas,
            chi2_x=self.chi2_x, chi2_y=self.chi2_y, n_samples=self.n_samples,
            **{f"prov_{k}": np.asarray(v) for k, v in self.provenance.items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> "WedgeModel":
        with np.load(path) as f:
            prov = {k[5:]: f[k] for k in f.files if k.startswith("prov_")}
            return cls(
                terms_x=tuple(str(t) for t in f["terms_x"]),
                terms_y=tuple(str(t) for t in f["terms_y"]),
                coef_x=f["coef_x"], coef_y=f["coef_y"],
                cov_x=f["cov_x"], cov_y=f["cov_y"],
                scatter_x_mas=float(f["scatter_x_mas"]),
                scatter_y_mas=float(f["scatter_y_mas"]),
                chi2_x=float(f["chi2_x"]), chi2_y=float(f["chi2_y"]),
                n_samples=int(f["n_samples"]), provenance=prov,
            )


def _fit_axis(w, s, a):
    """Weighted LSQ with an intrinsic scatter floor bisected to chi^2 = dof.

    Returns (coef, cov, scatter, chi2_at_floor).  The floor is the honest
    per-sample systematic beyond the smooth model; when the model already
    over-fits (chi^2 <= dof at floor 0) it is 0.
    """
    dof = len(w) - a.shape[1]
    if dof <= 0:
        raise ValueError("wedge model has no residual dof")

    def solve(floor):
        sig = np.hypot(s, floor)
        aw, ww = a / sig[:, None], w / sig
        coef, *_ = np.linalg.lstsq(aw, ww, rcond=None)
        cov = np.linalg.inv(aw.T @ aw)
        chi2 = float(((ww - aw @ coef) ** 2).sum())
        return coef, cov, chi2

    coef, cov, chi2 = solve(0.0)
    if chi2 <= dof:
        return coef, cov, 0.0, chi2
    lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if solve(mid)[2] > dof:
            lo = mid
        else:
            hi = mid
    coef, cov, chi2 = solve(hi)
    return coef, cov, hi, chi2


def fit_wedge_model(
    samples: list[WedgeSample],
    terms_x: tuple = ("1", "x"),
    terms_y: tuple = ("1",),
) -> WedgeModel:
    """Fit the frozen w(x, y) from differential-pair samples (class docstring)."""
    x = np.array([s.x_arcsec for s in samples])
    y = np.array([s.y_arcsec for s in samples])
    coef_x, cov_x, sc_x, chi2_x = _fit_axis(
        np.array([s.wx_mas for s in samples]),
        np.array([s.sx_mas for s in samples]), _basis(terms_x, x, y))
    coef_y, cov_y, sc_y, chi2_y = _fit_axis(
        np.array([s.wy_mas for s in samples]),
        np.array([s.sy_mas for s in samples]), _basis(terms_y, x, y))
    prov = {k: np.array([getattr(s, k) for s in samples]) for k in _PROV_FIELDS}
    return WedgeModel(
        terms_x=tuple(terms_x), terms_y=tuple(terms_y),
        coef_x=coef_x, coef_y=coef_y, cov_x=cov_x, cov_y=cov_y,
        scatter_x_mas=sc_x, scatter_y_mas=sc_y,
        chi2_x=chi2_x, chi2_y=chi2_y,
        n_samples=len(samples), provenance=prov,
    )
