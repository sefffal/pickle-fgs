"""Sparse science-field reduction against the frozen FGS1r instrument model.

The M35 calibration (spec/03 §7; exported by scripts/build_fgs1r_model.py)
fixes the field-dependent instrument: the shared 13x2 OFAD polynomial and the
per-epoch star-selector offsets delta-rho_A/delta-kappa_A evaluated on their
measured secular trend.  A *science* field (a bright target + ~5 Gaia
reference stars) then only needs per-orbit
plate + intra-orbit drift parameters, solved from the reference stars alone:

    xi_gaia - OFAD(x, y) - J(x, y) @ dss(t)  =  plate_orbit(x, y, t)

with (x, y) the DVA-corrected FineLock medians and xi/eta the references'
Gaia DR4 natural places in the ideal FGS frame under the commanded attitude
(the crossmatch conventions, spec/04 §6.1).  The science target's exposures are
then propagated through the same frozen terms + fitted plates to per-exposure
natural-place positions with an honest per-exposure error (white floor from
the science fit itself + FineLock scatter + plate-parameter leverage,
spec/06 R2/R4), and a 5-parameter astrometric model (position, proper motion,
parallax) is fitted by Gauss-Newton directly against the same
:func:`picklefgs.crossmatch.natural_place` forward model that anchored the
references -- frame-consistent by construction.

Cross-filter (F5ND) handling, spec/05 (f) option (1): POS-mode bright targets
are observed through F5ND while the references use F583W; the filter wedge is
a constant offset in the *detector* frame (<= ~7 mas, field-dependent, no
public model).  Two treatments, both implemented:

* free wedge -- two extra parameters in the astrometric fit, one constant
  ideal-frame offset applied to all F5ND exposures.  The sky rotates under
  roll while the wedge does not, so >= 2 well-separated rolls identify it
  (report the parameter correlations!);
* witness wedge -- when the field contains a Gaia-anchored reference observed
  *in F5ND* (e.g. zeta Gem's ZG-8), the wedge is measured directly as the
  mean ideal-frame offset (model prediction - Gaia) of those exposures and
  enters the target fit as a Gaussian prior.  Its uncertainty must include
  the witness star's own star-level term (spec/06 §4, sigma_star ~1.3 mas):
  a single witness star's persistent offset is 100% degenerate with the
  wedge.

The ideal-frame wedge equals the detector-frame wedge to < ~1% (the plate
linear part deviates from identity by < ~1%; a <= 7 mas wedge is preserved to
< 0.1 mas).

Units: all FGS-frame positions are arcsec; wedge and astrometric parameters
are reported in mas (documented per interface).  Times are MJD UTC in
datasets and TDB Julian years in the astrometric model (refframe
conventions, spec/04).
"""

from __future__ import annotations

import csv
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.linalg import solve_triangular

from . import dva, io, refframe
from .crossmatch import (
    MIN_FINELOCK,
    ExposureMedian,
    MatchRecord,
    alignment_offset,
    close_pairs,
    crossmatch_exposure,
    finelock_median,
    natural_place,
)
from .fitdata import (
    FitDataset,
    InstrumentFit,
    build_fit_dataset,
    concat_datasets,
    subset_dataset,
    fit_instrument,
    ofad_basis,
    orbital_phase,
    predict,
    predict_errors,
    ss_jacobian,
)

MAS = 1e-3  # arcsec per mas
#: smallest per-exposure noise the preliminary plate solve will believe [arcsec]
MIN_NOISE_ARCSEC = 5e-4
#: a longer pause within a visit means that it continues in another HST orbit [min]
ORBIT_GAP_MIN = 30.0
#: error given to combinations of parameters that a fit cannot measure [mas]
UNMEASURED_MAS = 1e6


# --- field catalog (per-field CSV format) ------------------------------------


def load_field_catalog(path: str | Path) -> dict[str, np.ndarray]:
    """Load a science-field Gaia catalog CSV into the crossmatch dict.

    Accepts the per-field export format
    (``data/archive_targets/preprocessed_*/gaia_catalog.csv``: columns
    ``source_id, ra_deg, dec_deg, parallax_mas, pmra_mas_yr, pmdec_mas_yr,
    radial_velocity, bp_rp, gmag, *_error_mas, cov_*``), mapping names to the
    :data:`picklefgs.crossmatch.GAIA_CORE` convention.  Per-star formal errors
    are kept under their CSV names (Octofitter export inputs); RUWE is absent from
    this format and filled with NaN (the references were hand-selected).
    """
    rename = {
        "ra_deg": "ra",
        "dec_deg": "dec",
        "parallax_mas": "parallax",
        "pmra_mas_yr": "pmra",
        "pmdec_mas_yr": "pmdec",
        "gmag": "phot_g_mean_mag",
    }
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: empty catalog")
    out: dict[str, np.ndarray] = {}
    for col in rows[0]:
        vals = [r[col] for r in rows]
        if col == "source_id":
            out[col] = np.array([int(v) for v in vals], dtype=np.int64)
        else:
            out[rename.get(col, col)] = np.array(
                [float(v) if v not in ("", "nan") else np.nan for v in vals]
            )
    out["ruwe"] = np.full(out["ra"].shape, np.nan)
    return out


# --- frozen instrument model ---------------------------------------------------

#: How far outside the fitted SSE epoch table :meth:`FrozenModel.ss_at` will
#: still evaluate the secular trend [years].  Set by production practice, not
#: taste: the validation span is 2000.45-2006.25
#: against an M35 support from 2000.98, i.e. up to 0.53 yr of deliberate,
#: documented extrapolation, and the per-epoch scatter about the trend is
#: largely plate-absorbable in a science solve (spec/03 §4.1 "Frozen-model
#: export").  One year admits that practice with margin while refusing the
#: 8+ yr reach back into the FGS3 era.
SS_EXTRAPOLATION_MARGIN_YEAR = 1.0


@dataclass(frozen=True)
class FrozenModel:
    """A frozen FGS field model (FGS1r and FGS3, both from M35).

    ``coeffs`` OFAD coefficients on :func:`picklefgs.fitdata.ofad_basis`
    columns [arcsec]; SSE offsets delta-rho_A/delta-kappa_A [deg]; per-proposal
    white floors and star-level terms [arcsec] for the error model
    (spec/06 §4).

    **SSE evaluation modes** (``sse_mode``), because the two detectors'
    star-selector geometry evolves differently (spec/02 §6, spec/03 §4.1):

    * ``"trend"`` -- a linear secular model about
      ``sse_t0_jyear``.  FGS1r's delta-rho_A/delta-kappa_A run +0.45/+2.01
      mdeg/yr over 2000.98-2005.62 and are linear to within 0.16/1.17 mdeg
      rms, so a trend *is* our version of McA02's LTSTAB interpolation
      (spec/03 §4.1 "Frozen-model export").  The per-epoch scatter about the
      trend is almost entirely plate-absorbable in a science solve -- each
      science orbit carries its own plate, which absorbs the rotation-like
      part of an SSE error.
    * ``"interp"`` (FGS3) -- **piecewise-linear interpolation between the two
      nearest LTSTAB epochs**, McA02 p.379's actual rule (spec/03 §4.2).
      FGS3's 1993-2000 evolution is not linear and its secular rho_A runs the
      *opposite* way from FGS1r's (spec/03 §4.1), so a trend is not an
      acceptable stand-in there.  ``sse_offsets_deg`` (n_ep, 2) is then
      required and ``sse_epoch_jyear`` must be strictly increasing.
    * ``"smooth"`` -- a least-squares
      polynomial of degree ``sse_poly_deg`` (default 2) in time, fitted per
      axis to the stored per-epoch ``sse_offsets_deg`` at construction.  The
      LTSTAB baseline (2000.98-2008.69) shows real curvature in rho_A
      (leave-one-epoch-out rms 0.23 -> 0.15 mdeg, linear -> quadratic) .
    * ``"gp"`` (FGS1r production default) -- the posterior mean
      of a Gaussian process (quadratic mean + squared-exponential term +
      per-epoch white noise, hyperparameters by maximum marginal likelihood;
      :mod:`picklefgs.sse_gp`) fitted per axis to ``sse_offsets_deg``.  Beats
      linear / quadratic / interpolation on held-out LTSTAB epochs with
      calibrated leave-one-out z (std 1.00), and supplies the posterior
      covariance :meth:`ss_cov` that :func:`sse_np_cov` propagates into the
      normal-point covariance when ``sse_propagate`` is set.

    **Per-era OFAD blocks.**  FGS3's distortion polynomial was recalibrated at
    physical breakpoints (Spring 1993 / post-SM1 Spring 1994 delta / Fall 1995
    delta -- McA02 coefficient sets 1/2/3, spec/03 §5 table), so an FGS3 model
    carries one (2, 13) block per era: ``coeffs`` has shape (n_era, 2, 13) and
    ``ofad_era_bounds_jyear`` (n_era + 1,) gives the epoch bin edges, selected
    by :meth:`coeffs_at`.  ``sse_era_index`` (n_ep,) tags each LTSTAB epoch
    with the OFAD era it was reduced against; interpolation happens only
    *within* an era, because offsets fitted against different OFAD blocks are
    not comparable across a breakpoint (McA02 p.377 reduced boundary-era
    LTSTABs under both adjacent sets for exactly this reason).

    All of the per-era fields are optional: a model without them is a
    single-era trend model.
    """

    coeffs: np.ndarray  # (2, 13) legacy, or (n_era, 2, 13) when era bounds given
    rnorm: float
    sse_t0_jyear: float
    sse_const_deg: np.ndarray  # (2,) at t0
    sse_rate_deg_yr: np.ndarray  # (2,)
    sse_epoch_jyear: np.ndarray  # measured per-epoch support (validity range)
    floor_labels: np.ndarray
    sigma_sys_arcsec: np.ndarray  # (n_prop, 2)
    sigma_star_arcsec: np.ndarray  # (n_prop, 2)
    # --- per-era (FGS3) extensions; all optional ---
    #: "trend" (linear secular, FGS1r) or "interp" (LTSTAB piecewise linear, FGS3)
    sse_mode: str = "trend"
    sse_offsets_deg: np.ndarray | None = None  # (n_ep, 2), required for "interp"
    sse_era_index: np.ndarray | None = None  # (n_ep,) int OFAD era per LTSTAB epoch
    ofad_era_bounds_jyear: np.ndarray | None = None  # (n_era + 1,) bin edges
    #: out-of-window SSE handling:
    #: "strict" (default) raises outside sse_valid_jyear; "linear" extends the
    #: trend; "clamp" holds the window-edge value.  Set via dataclasses.replace;
    #: never stored in the .npz -- a per-reduction choice, not a calibration.
    #: The export records the mode whenever it is not "strict".
    sse_extrap: str = "strict"
    #: polynomial degree for sse_mode="smooth" (per-reduction choice, like sse_extrap)
    sse_poly_deg: int = 2
    #: sse_mode="gp" hyperparameters (2, 3) per axis (amp [mdeg], ell [yr],
    #: white [mdeg]); None -> fitted at construction (deterministic)
    sse_gp_hyp: np.ndarray | None = None
    #: (2, K, 4) per-axis [weight, amp, ell, white] length-scale grid; when
    #: present the gp mean/covariance are the hyperparameter-marginalized
    #: mixture moments (sse_gp.posterior_mixture), else the ML point.
    #: With ``sse_era_index`` both arrays gain a leading era axis.
    sse_gp_grid: np.ndarray | None = None
    #: propagate the gp posterior SSE covariance into target normal points
    #: (science.sse_np_cov); only meaningful in gp mode
    sse_propagate: bool = False

    def __post_init__(self) -> None:
        if self.sse_mode not in ("trend", "interp", "smooth", "gp"):
            raise ValueError(
                f"FrozenModel.sse_mode must be 'trend', 'interp', 'smooth' or 'gp', "
                f"got {self.sse_mode!r}"
            )
        ep = np.asarray(self.sse_epoch_jyear, dtype=np.float64)
        if self.sse_propagate and self.sse_mode != "gp":
            raise ValueError("sse_propagate requires sse_mode='gp' (its posterior covariance)")
        if self.sse_mode == "gp":
            from . import sse_gp

            if self.sse_offsets_deg is None:
                raise ValueError("sse_mode='gp' requires sse_offsets_deg")
            off = np.asarray(self.sse_offsets_deg, dtype=np.float64) * 1e3  # mdeg
            one = self.sse_era_index is None
            idx = np.zeros(ep.size, int) if one else np.asarray(self.sse_era_index, int)
            parts = []
            for k in range(int(idx.max()) + 1):
                e, o = ep[idx == k], off[idx == k]
                hyp = self.sse_gp_hyp if one or self.sse_gp_hyp is None else self.sse_gp_hyp[k]
                if hyp is None:
                    hyp = np.stack([sse_gp.fit_hyper(e, o[:, j]) for j in (0, 1)])
                grid = self.sse_gp_grid if one or self.sse_gp_grid is None else self.sse_gp_grid[k]
                parts.append((e, o, np.asarray(hyp, float), grid))
            if self.sse_gp_hyp is None:
                object.__setattr__(self, "sse_gp_hyp", parts[0][2] if one else np.stack([p[2] for p in parts]))
            object.__setattr__(self, "_sse_gp", parts)
        if self.sse_mode == "smooth":
            if self.sse_offsets_deg is None or self.sse_era_index is not None:
                raise ValueError("sse_mode='smooth' requires sse_offsets_deg and a single OFAD era")
            off = np.asarray(self.sse_offsets_deg, dtype=np.float64)
            if off.shape != (ep.size, 2) or ep.size <= self.sse_poly_deg + 1:
                raise ValueError("sse_mode='smooth' needs > sse_poly_deg + 1 epochs of (n_ep, 2) offsets")
            t0 = float(ep.mean())
            coef = np.stack([np.polyfit(ep - t0, off[:, j], self.sse_poly_deg) for j in (0, 1)])
            object.__setattr__(self, "_sse_poly", (t0, coef))
        if self.sse_mode == "interp":
            if self.sse_offsets_deg is None:
                raise ValueError("sse_mode='interp' requires sse_offsets_deg (n_ep, 2)")
            off = np.asarray(self.sse_offsets_deg)
            if off.shape != (ep.size, 2):
                raise ValueError(
                    f"sse_offsets_deg shape {off.shape} does not match "
                    f"sse_epoch_jyear ({ep.size},) x 2"
                )
            if ep.size < 2 or not np.all(np.diff(ep) > 0):
                raise ValueError(
                    "sse_mode='interp' requires >= 2 strictly increasing sse_epoch_jyear"
                )
        if self.sse_era_index is not None:
            if np.asarray(self.sse_era_index).shape != (ep.size,):
                raise ValueError("sse_era_index must have one entry per sse_epoch_jyear")
        b = self.ofad_era_bounds_jyear
        c = np.asarray(self.coeffs)
        if b is None:
            if c.ndim != 2:
                raise ValueError(
                    f"coeffs must be (2, 13) without ofad_era_bounds_jyear, got {c.shape}"
                )
        else:
            b = np.asarray(b, dtype=np.float64)
            if b.ndim != 1 or b.size < 2 or not np.all(np.diff(b) > 0):
                raise ValueError(
                    "ofad_era_bounds_jyear must be >= 2 strictly increasing edges"
                )
            if c.ndim != 3 or c.shape[0] != b.size - 1:
                raise ValueError(
                    f"coeffs shape {c.shape} does not match {b.size - 1} OFAD era(s) "
                    f"implied by ofad_era_bounds_jyear"
                )

    @classmethod
    def load(cls, path: str | Path) -> "FrozenModel":
        """Load a frozen model .npz (see the class docstring for the format).

        Backward compatible: the nine legacy keys alone give the FGS1r trend
        model.  The per-era keys (``sse_mode``, ``sse_offsets_deg``,
        ``sse_era_index``, ``ofad_era_bounds_jyear``) are optional, and the
        trend keys may be absent when ``sse_mode='interp'`` (they are then
        NaN placeholders -- an interp model has no secular trend to report).

        Note ``sse_offsets_deg`` is written by the FGS1r builder too and is
        *not* what selects interp mode: only an explicit ``sse_mode`` key does.
        """
        with np.load(path) as f:
            keys = set(f.files)

            def opt(key, default):
                return f[key] if key in keys else default

            mode = "trend"
            if "sse_mode" in keys:
                raw = np.asarray(f["sse_mode"]).item()
                mode = raw.decode() if isinstance(raw, bytes) else str(raw)
            nan2 = np.full(2, np.nan)
            era_idx = opt("sse_era_index", None)
            bounds = opt("ofad_era_bounds_jyear", None)
            return cls(
                coeffs=f["coeffs"],
                rnorm=float(f["rnorm"]),
                sse_t0_jyear=float(opt("sse_trend_t0_jyear", np.nan)),
                sse_const_deg=np.asarray(opt("sse_trend_const_deg", nan2), dtype=np.float64),
                sse_rate_deg_yr=np.asarray(
                    opt("sse_trend_rate_deg_per_yr", nan2), dtype=np.float64
                ),
                sse_epoch_jyear=f["sse_epoch_jyear"],
                floor_labels=f["floor_labels"],
                sigma_sys_arcsec=f["sigma_sys_arcsec"],
                sigma_star_arcsec=f["sigma_star_arcsec"],
                sse_mode=mode,
                # only meaningful in interp mode, but carried either way
                sse_offsets_deg=(
                    None if "sse_offsets_deg" not in keys else np.asarray(
                        f["sse_offsets_deg"], dtype=np.float64
                    )
                ),
                sse_era_index=(
                    None if era_idx is None else np.asarray(era_idx, dtype=np.int64)
                ),
                sse_gp_hyp=(
                    None if "sse_gp_hyp" not in keys else np.asarray(f["sse_gp_hyp"], float)
                ),
                sse_gp_grid=(
                    None if "sse_gp_grid" not in keys else np.asarray(f["sse_gp_grid"], float)
                ),
                ofad_era_bounds_jyear=(
                    None if bounds is None else np.asarray(bounds, dtype=np.float64)
                ),
            )

    # --- OFAD era selection (spec/03 §5 calibration history) -------------------

    @property
    def n_ofad_era(self) -> int:
        """Number of OFAD coefficient blocks (1 for a legacy single-era model)."""
        return 1 if self.ofad_era_bounds_jyear is None else len(self.ofad_era_bounds_jyear) - 1

    def _ofad_era_index(self, t: np.ndarray) -> np.ndarray:
        """Era index per epoch; bins left-closed, last era closed at the top edge.

        Raises for epochs outside the era coverage (including non-finite ones):
        each block is tied to a physical OFAD calibration and there is simply
        no block to apply outside them.
        """
        b = np.asarray(self.ofad_era_bounds_jyear, dtype=np.float64)
        bad = ~np.isfinite(t) | (t < b[0]) | (t > b[-1])
        if bad.any():
            off = t[bad & np.isfinite(t)]
            where = (
                f"{np.min(off):.3f}..{np.max(off):.3f}"
                if off.size
                else "(non-finite)"
            )
            raise ValueError(
                f"frozen-model OFAD coefficients requested at epoch(s) {where} "
                f"outside the model's OFAD era coverage {b[0]:.3f}..{b[-1]:.3f} "
                f"({self.n_ofad_era} era(s), edges "
                f"{', '.join(f'{v:.3f}' for v in b)}).  Each block is tied to a "
                "physical OFAD calibration (spec/03 §5); there is no block to apply "
                "outside them, and non-finite epochs cannot be assigned to one."
            )
        return np.clip(np.searchsorted(b, t, side="right") - 1, 0, self.n_ofad_era - 1)

    def coeffs_at(self, jyear_tdb):
        """OFAD coefficient block [(2, 13) arcsec] valid at TDB epoch(s).

        FGS3's polynomial changed at the Spring-1993 / Spring-1994 (post-SM1)
        / Fall-1995 calibrations (McA02 coefficient sets 1/2/3, spec/03 §5),
        so an FGS3 model stores one block per era and selects by epoch; bins
        are left-closed, ``era k = [bounds[k], bounds[k+1])``, with the final
        era closed at ``bounds[-1]``.  A legacy single-era (FGS1r) model
        returns its one (2, 13) block for any epoch, including NaN.

        Scalar epoch -> (2, 13); array of m epochs -> (m, 2, 13).
        """
        scalar = np.ndim(jyear_tdb) == 0
        if self.ofad_era_bounds_jyear is None:
            c = np.asarray(self.coeffs)
            if scalar:
                return c
            m = np.atleast_1d(np.asarray(jyear_tdb)).size
            return np.broadcast_to(c, (m,) + c.shape)
        t = np.atleast_1d(np.asarray(jyear_tdb, dtype=np.float64))
        k = self._ofad_era_index(t)
        return self.coeffs[k[0]] if scalar else self.coeffs[k]

    @property
    def sse_support_jyear(self) -> tuple[float, float]:
        """(first, last) epoch of the fitted SSE table [Julian year, TDB].

        Derived from ``sse_epoch_jyear`` (already in every shipped .npz — no
        format change): the measured support of the secular trend.
        """
        e = np.asarray(self.sse_epoch_jyear, dtype=np.float64)
        return float(np.min(e)), float(np.max(e))

    @property
    def sse_valid_jyear(self) -> tuple[float, float]:
        """Epoch range over which :meth:`ss_at` will evaluate the trend.

        The fitted support widened by :data:`SS_EXTRAPOLATION_MARGIN_YEAR`, twice that
        when the growing uncertainty is propagated (:meth:`ss_cov`).
        """
        lo, hi = self.sse_support_jyear
        margin = SS_EXTRAPOLATION_MARGIN_YEAR * (2.0 if self.sse_propagate else 1.0)
        return lo - margin, hi + margin

    def _sse_era_index(self, t: np.ndarray) -> np.ndarray:
        """Which OFAD era each query epoch's SSE interpolation belongs to.

        Uses ``ofad_era_bounds_jyear`` when present (clamped to the first/last
        era rather than raising -- :meth:`ss_at` polices its own validity range
        with its own clamp, which is the tighter and more meaningful one).
        Without era bounds the era is taken from the nearest LTSTAB epoch,
        which partitions the axis at the midpoints between eras.
        Non-finite epochs get era 0 and are masked out by the caller.
        """
        era = np.asarray(self.sse_era_index, dtype=np.int64)
        out = np.zeros(t.shape, dtype=np.int64)
        finite = np.isfinite(t)
        if not finite.any():
            return out
        if self.ofad_era_bounds_jyear is not None:
            b = np.asarray(self.ofad_era_bounds_jyear, dtype=np.float64)
            k = np.searchsorted(b, t[finite], side="right") - 1
            out[finite] = np.clip(k, 0, max(len(b) - 2, 0))
        else:
            ep = np.asarray(self.sse_epoch_jyear, dtype=np.float64)
            near = np.abs(t[finite, None] - ep[None, :]).argmin(axis=1)
            out[finite] = era[near]
        return out

    def ss_cov(self, jyear_tdb) -> np.ndarray:
        """GP posterior covariance of the SSE offsets, shape (2, n, n) [deg^2].

        Axis 0 = delta-rho_A, 1 = delta-kappa_A (independent).  Only defined
        for ``sse_mode='gp'``; the validity window is policed by :meth:`ss_at`,
        which every reduction calls first."""
        t = np.atleast_1d(np.asarray(jyear_tdb, dtype=np.float64))
        if self.sse_mode != "gp":
            raise ValueError("ss_cov needs sse_mode='gp'")
        return np.stack([self._gp_post(j, t)[1] for j in (0, 1)]) * 1e-6

    def _gp_post(self, axis: int, t: np.ndarray):
        """GP posterior (mean, cov) [mdeg] for one axis: grid mixture when
        ``sse_gp_grid`` is set, else the ML point.  Each era is predicted from its
        own epochs, so the covariance is zero across a boundary."""
        from . import sse_gp

        era = np.zeros(t.size, int) if self.sse_era_index is None else self._sse_era_index(t)
        mean, cov = np.empty(t.size), np.zeros((t.size, t.size))
        for k in np.unique(era):
            i = np.flatnonzero(era == k)
            ep, off, hyp, grid = self._sse_gp[k]
            if grid is not None:
                mean[i], cov[np.ix_(i, i)] = sse_gp.posterior_mixture(ep, off[:, axis], grid[axis], t[i])
            else:
                mean[i], cov[np.ix_(i, i)] = sse_gp.posterior(ep, off[:, axis], hyp[axis], t[i])
        return mean, cov

    def ss_at(self, jyear_tdb, allow_extrapolation: bool = False) -> np.ndarray:
        """(delta-rho_A, delta-kappa_A) [deg] at TDB epoch(s), shape (m, 2).

        ``sse_mode='trend'`` (FGS1r) evaluates the *linear secular* model
        fitted to the epochs in ``sse_epoch_jyear``.  ``sse_mode='interp'``
        (FGS3) piecewise-linearly interpolates the stored per-epoch
        ``sse_offsets_deg`` between the two nearest LTSTAB epochs -- McA02
        p.379's rule for science reductions (spec/03 §4.2; the underlying
        desorption-driven rho_A/kappa_A evolution is spec/02 §6).  When
        ``sse_era_index`` is present the interpolation is confined to the
        query epoch's OFAD era: offsets fitted against different OFAD blocks
        are not comparable across a calibration breakpoint, so the model must
        not straddle one (spec/03 §5).

        Evaluating either model far outside its support is not an
        approximation but a different answer.  The FGS1r rho_A drift is
        +0.45 mdeg/yr and FGS3's secular rho_A sign is **opposite**
        (spec/03 §4.1, McA02) — extrapolating this FGS1r model back into the
        1990s FGS3 archive gives a wrong-signed correction of order the
        correction itself, silently.  Outside :attr:`sse_valid_jyear` this
        raises unless ``allow_extrapolation=True`` (diagnostics only; the
        result is not a calibrated quantity there).  With that flag the trend
        mode extends the straight line, while the interp mode holds the
        **nearest-era edge value constant** -- :func:`numpy.interp`'s clamp,
        deliberately never a linear extension of the last LTSTAB segment,
        whose slope is a two-epoch measurement with no secular meaning.

        NaN epochs are tolerated in both modes and return NaN offsets.
        """
        t = np.atleast_1d(np.asarray(jyear_tdb, dtype=np.float64))
        if self.sse_extrap == "clamp":
            t = np.clip(t, *self.sse_valid_jyear)
        if self.sse_extrap in ("linear", "clamp"):
            allow_extrapolation = True
        if not allow_extrapolation:
            lo, hi = self.sse_valid_jyear
            finite = np.isfinite(t)
            bad = finite & ((t < lo) | (t > hi))
            if bad.any():
                s_lo, s_hi = self.sse_support_jyear
                raise ValueError(
                    f"frozen-model SSE trend evaluated at epoch(s) "
                    f"{np.min(t[bad]):.3f}..{np.max(t[bad]):.3f} outside its validity "
                    f"range {lo:.3f}..{hi:.3f} (fitted support {s_lo:.3f}..{s_hi:.3f} "
                    f"+/- {s_lo - lo:g} yr).  This model is FGS1r-only; "
                    "an FGS3-era reduction needs the FGS3 frozen model — "
                    "the secular rho_A sign differs (spec/03 §4.1).  Pass "
                    "allow_extrapolation=True only for diagnostics."
                )
        if self.sse_mode == "trend":
            if self.sse_era_index is not None:
                raise ValueError("sse_mode='trend' requires a single OFAD era")
            return self.sse_const_deg + (t - self.sse_t0_jyear)[:, None] * self.sse_rate_deg_yr
        if self.sse_mode == "gp":

            out = np.full((t.size, 2), np.nan)
            fin = np.isfinite(t)
            for j in (0, 1):
                out[fin, j] = self._gp_post(j, t[fin])[0] * 1e-3
            return out
        if self.sse_mode == "smooth":
            t0, coef = self._sse_poly
            if self.sse_extrap == "linear":
                # beyond the window extend the polynomial's edge tangent, never
                # the quadratic itself
                lo, hi = self.sse_valid_jyear
                out = np.stack([np.polyval(c, np.clip(t, lo, hi) - t0) for c in coef], axis=1)
                for edge in (lo, hi):
                    sel = (t < lo) if edge == lo else (t > hi)
                    if sel.any():
                        slope = np.array([np.polyval(np.polyder(c), edge - t0) for c in coef])
                        out[sel] += (t[sel] - edge)[:, None] * slope
                return out
            return np.stack([np.polyval(c, t - t0) for c in coef], axis=1)

        ep = np.asarray(self.sse_epoch_jyear, dtype=np.float64)
        off = np.asarray(self.sse_offsets_deg, dtype=np.float64)
        out = np.full((t.size, 2), np.nan)
        finite = np.isfinite(t)
        if self.sse_era_index is None:
            for j in range(2):
                out[finite, j] = np.interp(t[finite], ep, off[:, j])
            return out
        era_ep = np.asarray(self.sse_era_index, dtype=np.int64)
        era_q = self._sse_era_index(t)
        for k in np.unique(era_q[finite]):
            sel_q = finite & (era_q == k)
            sel_e = era_ep == k
            if not sel_e.any():
                raise ValueError(
                    f"frozen-model SSE table has no LTSTAB epoch in OFAD era {k}, "
                    f"which epoch(s) {np.min(t[sel_q]):.3f}..{np.max(t[sel_q]):.3f} "
                    "fall in — the model cannot supply delta-rho_A/delta-kappa_A there."
                )
            for j in range(2):
                out[sel_q, j] = np.interp(t[sel_q], ep[sel_e], off[sel_e, j])
        return out


def frozen_field_terms(ds: FitDataset, model: FrozenModel, rows: np.ndarray) -> np.ndarray:
    """Fixed field-model displacement [(m, 2) arcsec] at the selected rows.

    OFAD polynomial + SSE-offset Jacobian term, both evaluated at the measured
    positions -- the part of ``xi = plate + OFAD + J@dss`` that the frozen
    model supplies (module docstring).

    A multi-era (FGS3) model's rows may straddle an OFAD calibration
    breakpoint -- a 1993-1996 series spans, i.e. McA02
    coefficient sets 1-3 (spec/03 §5) -- so the coefficient block is selected
    per row via :meth:`FrozenModel.coeffs_at`.  Single-era (FGS1r) models take
    the original single matrix-multiply path."""
    t = refframe.jyear_tdb(Time(ds.time_mjd_utc[rows], format="mjd", scale="utc"))
    dss = model.ss_at(t)  # (m, 2) deg
    jac = ss_jacobian(ds, rows)  # (m, 2, 2) arcsec/deg
    x, y = ds.x[rows], ds.y[rows]
    if model.ofad_era_bounds_jyear is None:  # legacy fast path
        out = ofad_basis(x, y, model.rnorm) @ model.coeffs.T
    else:
        era = model._ofad_era_index(np.atleast_1d(np.asarray(t, dtype=np.float64)))
        out = np.empty((x.size, 2))
        for k in np.unique(era):
            sel = era == k
            out[sel] = ofad_basis(x[sel], y[sel], model.rnorm) @ model.coeffs[k].T
    return out + np.einsum("mij,mj->mi", jac, dss)


# --- per-star reference nuisance offsets (spec/06 §4) ---------------------------


@dataclass
class StarOffsets:
    """Per-reference-star sky-offset nuisance parameters (spec/06 §4).

    The M35 star-level term (sigma_star ~1.3 mas/axis) is a persistent,
    star-anchored offset of each reference from its Gaia-propagated position
    (catalog-beyond-formal binarity/photocenter bias and/or star-dependent
    FGS centroid bias).  It is priced, not cut: each fitted reference star s
    carries a *sky-frame* correction Delta_s = (dalpha*, ddelta) [mas]
    (true position = Gaia + Delta_s) with a zero-mean Gaussian prior of width
    ``prior_mas``, solved jointly with the plates.  Sky-frame is the physical
    choice for a catalog/photocenter error (the offset rotates with roll in
    the ideal frame -- under several roll families it is *identifiable*
    against the plates, unlike a detector-frame constant), and it makes x and
    y couple through the per-row sky->ideal rotation, so the joint 2m-row
    system replaces the decoupled per-axis plate solve.

    ``cov`` is the full posterior covariance of [plates_x | plates_y |
    offsets] in arcsec^2 -- already scaled (rows whitened by the iterated
    per-axis white sigma ``sigma_w``, prior rows by ``prior_mas``), so
    leverage terms use it directly with *no* sigma_fit^2 factor (unlike the
    unscaled ``InstrumentFit.gram_inv`` convention).
    """

    stars: np.ndarray  # ds.star index per nuisance group
    source_id: np.ndarray  # Gaia source ids, aligned with ``stars``
    delta_mas: np.ndarray  # (n_grp, 2) fitted sky corrections (dalpha*, ddelta)
    sigma_mas: np.ndarray  # (n_grp, 2) posterior 1-sigma [mas]
    prior_mas: float
    sigma_w: np.ndarray  # (2,) per-axis white residual sigma [arcsec]
    cov: np.ndarray  # (P, P) posterior covariance [arcsec^2]
    npl: int  # per-axis plate(+drift) column count
    #: nuisance-group index per dataset row (-1 = row carries no nuisance
    #: parameter: targets, witnesses, stars/epochs absent from the fit).
    #: One group per star by default; per (star, epoch bin) when the solve
    #: was run with epoch groups (see :func:`_fit_plates_with_offsets`).
    group_row: np.ndarray | None = None
    epoch_jyear: np.ndarray | None = None  # (n_grp,) mean fitted epoch per group
    #: per-star sky PM corrections (dmu_alpha*, dmu_delta) [mas/yr] about
    #: ``t_ref_jyear``, or None when only constant offsets were solved.
    #: Measured necessity (spec/06 §4): the per-star pulls are
    #: time-structured -- Gaia PM bias from unresolved binarity drifts a
    #: RUWE-1.5 reference by ~2 mas/yr across the 2002-2006 arc -- and a
    #: linear in-arc drift is exactly what leaks into parallax/PM, so a
    #: constant offset alone absorbs the wrong component.  (Measured to be
    #: insufficient where the worst pulls are *curved* -- binary
    #: orbital motion -- which is what the epoch groups are for.)
    pm_mas_yr: np.ndarray | None = None  # (n_grp, 2)
    pm_sigma_mas_yr: np.ndarray | None = None  # (n_grp, 2)
    pm_prior_mas_yr: float | None = None
    t_ref_jyear: float | None = None
    #: Wrong-lock group index per dataset row (-1 = clean), or None when
    #: no lock offsets were solved (see :mod:`picklefgs.lockstate`).  Each
    #: lock group carries a constant *ideal-frame* measurement displacement
    #: delta_g (sign convention: measured - true, matching the crossing survey)
    #: appended after the sky-offset block in ``cov``; consumers use
    #: ``getattr(so, "lock_row", None)`` -- older cached pickles may lack the
    #: attribute.
    lock_row: np.ndarray | None = None
    lock_delta_mas: np.ndarray | None = None  # (n_lock, 2)
    lock_sigma_mas: np.ndarray | None = None  # (n_lock, 2)
    lock_prior_mas: float | None = None
    #: Lateral-color regression block (spec/05 (e)), or None when no color
    #: term was solved.  ``color_row`` is the per-dataset-row regressor c'
    #: (star color minus the fit pivot [mag]; NaN/0 = row carries no color
    #: term); the fitted pair (Lx, Ly) [mas/mag] is the *ideal-frame
    #: displacement of the measured position per magnitude of color*,
    #: appended after the lock block in ``cov`` (last two parameters).  Sign
    #: matches the lock convention (measured = true + L c': design entries
    #: are -c').  ``color_prior`` is (mean_mas[2], sigma_mas[2]) -- broad
    #: for the color measurement itself, the frozen-calibration posterior when
    #: a science reduction carries the term as a priced correction.
    color_row: np.ndarray | None = None
    color_coef_mas: np.ndarray | None = None  # (2,) [mas/mag]
    color_sigma_mas: np.ndarray | None = None  # (2,)
    color_cov_mas2: np.ndarray | None = None  # (2, 2) [mas^2/mag^2]
    color_prior: tuple | None = None
    #: (2,) the whitening sigmas ``cov`` and the solution were computed with
    #: (the last iteration's input; ``sigma_w`` is that iteration's update) --
    #: the exact weights for linear-response propagation (sse_design).
    sigma_w_cov: np.ndarray | None = None


def _sky_offset_jacobian(ds: FitDataset, rows: np.ndarray, ra_v1, dec_v1, roll_v3) -> np.ndarray:
    """d(xi, eta)/d(dalpha*, ddelta) of the selected rows [arcsec/arcsec].

    Local linearization of the anchoring chain sky -> ideal frame at each
    row's measured position under its exposure's commanded attitude: a
    per-star tangent-plane sky offset Delta moves the star's anchored xi/eta
    by J @ Delta.  Pure rotation up to O(field angle^2); evaluated by finite
    differences of :func:`picklefgs.dva.sky_to_xy` (1 arcsec step) so the
    exact frame conventions (parity, roll sense) are inherited, not re-derived.
    Returns (m, 2, 2) with m = ``rows.sum()``.
    """
    idx = np.flatnonzero(rows)
    out = np.empty((idx.size, 2, 2))
    eps = 1.0 / 3600.0  # 1 arcsec, in degrees
    for k, i in enumerate(idx):
        att = (float(ra_v1[i]), float(dec_v1[i]), float(roll_v3[i]))
        fgs = int(ds.fgs[i])
        ra, dec = dva.xy_to_sky(float(ds.x[i]), float(ds.y[i]), *att, fgs)
        cosd = np.cos(np.radians(dec))
        x0, y0 = dva.sky_to_xy(ra, dec, *att, fgs)
        xa, ya = dva.sky_to_xy(ra + eps / cosd, dec, *att, fgs)
        xd, yd = dva.sky_to_xy(ra, dec + eps, *att, fgs)
        out[k, 0] = (xa - x0, xd - x0)
        out[k, 1] = (ya - y0, yd - y0)
    return out


def _fit_plates_with_offsets(
    ds: FitDataset,
    mask: np.ndarray,
    drift: int,
    jac: np.ndarray,
    prior_mas: float,
    pm_prior_mas_yr: float | None = None,
    epoch_years: float | None = None,
    subgroup: np.ndarray | None = None,
    rnorm: float | None = None,
    n_iter: int = 8,
    lock_rows: np.ndarray | None = None,
    lock_prior_mas: float = 300.0,
    color_rows: np.ndarray | None = None,
    color_prior: tuple | None = None,
    sigma_w_fixed: np.ndarray | None = None,
) -> tuple[InstrumentFit, StarOffsets]:
    """Joint plates(+drift) + per-star sky-offset solve (StarOffsets docstring).

    Whitened penalized LSQ: data rows divided by the per-axis white sigma
    (iterated to convergence: sigma_w^2 = SSR_axis / (n - sum of whitened
    leverage), the ridge-effective dof), one prior pseudo-row of weight
    1/``prior_mas`` per offset parameter.  A star truly at Gaia + Delta has
    its anchored xi *smaller* by J @ Delta, so the offset design columns are
    -J.  With ``pm_prior_mas_yr`` each star also carries a sky PM correction
    (columns -J * (t - t_ref) [yr], t_ref = mean fitted epoch): Gaia PM bias
    from unresolved binarity is a *linear drift* over a multi-year science
    arc -- the component that leaks into parallax -- and is measured to
    dominate the worst references (~2 mas/yr at RUWE 1.5).

    ``epoch_years``: bin the nuisance offsets per (star, epoch) instead of
    per star -- one independent sky offset per star per ``epoch_years``-wide
    time bin, each with the same prior.  This is the spec/06 §4 star-level
    covariance block realized as columns: a star then anchors the frame only
    *within* an epoch, and contributes no long-term (parallax-bearing) frame
    information beyond the prior.  Measured motivation: the worst
    reference pulls are curved in time (binary orbital motion, -2 -> -9.5
    mas across 2003-2007), which neither a constant offset nor a linear PM
    correction absorbs.  Mutually exclusive with ``pm_prior_mas_yr``.

    ``subgroup``: arbitrary integer label per dataset row; nuisance groups
    are then (star, subgroup) pairs (generalizes ``epoch_years``, which is
    just a time-binned subgroup; mutually exclusive with it).  E.g. roll
    families: each reference visits ~one detector spot per roll family, so
    per-(star, family) offsets absorb a *static detector field error*
    sampled at the reference positions -- the M35 odd-parity suspect.
    ``lock_rows``: wrong-lock group label per dataset row (-1 = clean;
    see :mod:`picklefgs.lockstate`).  Each group adds a constant ideal-frame
    measurement-displacement parameter pair delta_g [2] with design entries
    -1 on its rows (model = plates - J Delta_star - delta_lock: a wrong lock
    displaces the *measured* position, so the anchored place sits -delta off
    the plate prediction; fitted delta_g = measured - true, the crossing sign).
    ``lock_prior_mas`` is a broad conditioning prior (the physical slab prior
    enters through the mixture posterior in lockstate, not this GLS); it also
    resolves the plate<->common-delta degeneracy when *every* star of one
    (orbit, family) is captured -- the honest multimodal case, arbitrated by
    the flip-count prior in lockstate, not here.

    ``color_rows``: lateral-color regressor per dataset row (star color
    minus a pivot [mag]; NaN treated as 0 = no color term on that row).  Adds
    one global ideal-frame displacement pair (Lx, Ly) [mas/mag] with design
    entries -c' on its rows (measured = true + L c', the lock sign; see
    :class:`StarOffsets`).  A detector-frame color displacement rotates with
    roll on the sky while the per-star sky offsets do not, so the pair is
    identifiable against the offset block given >= 2 roll families
    (spec/05 (e)); pivot at the fit-mean color decorrelates it from the
    plate translations.  ``color_prior``: (mean_mas[2], sigma_mas[2]) --
    pass broad sigmas (e.g. 1e3) to *measure* the term, or the frozen
    calibration posterior to carry it as a priced correction in a science
    reduction (the returned covariance then propagates the calibration
    uncertainty into everything downstream).  Default when ``color_rows``
    is given: zero-mean, 1e3 mas/mag conditioning.

    Returns (InstrumentFit, StarOffsets); the InstrumentFit carries
    plates/drift/sigma_fit and offset-corrected residuals but no ``gram_inv``
    (its unscaled-leverage convention does not apply -- error propagation
    goes through ``StarOffsets.cov``, see :func:`_error_components`).
    """
    from .fitdata import RNORM, _design, _orbit_t0, _unpack_core

    if rnorm is None:
        rnorm = RNORM
    prior_as = prior_mas * MAS
    t0 = _orbit_t0(ds, mask) if drift else None
    a = _design(ds, mask, False, rnorm, drift=drift, t0=t0)
    m = int(mask.sum())
    npl = a.shape[1]
    w = 3 + drift
    if sum(x is not None for x in (pm_prior_mas_yr, epoch_years, subgroup)) > 1:
        raise ValueError("pm_prior_mas_yr / epoch_years / subgroup are mutually exclusive")
    jy_all = refframe.jyear_tdb(Time(ds.time_mjd_utc, format="mjd", scale="utc"))
    key_all = ds.star.astype(np.int64)
    if epoch_years is not None:
        subgroup = np.floor((jy_all - jy_all[mask].min()) / epoch_years).astype(np.int64)
    if subgroup is not None:
        sg = np.asarray(subgroup, dtype=np.int64) - int(subgroup.min())
        key_all = key_all * (int(sg.max()) + 2) + sg
    fitted_keys = np.unique(key_all[mask])
    pos = np.searchsorted(fitted_keys, key_all)
    hit = (pos < fitted_keys.size) & (
        fitted_keys[np.minimum(pos, fitted_keys.size - 1)] == key_all
    )
    group_row = np.where(hit, pos, -1)
    gid = group_row[mask]
    ns = fitted_keys.size
    nsp = 2 if pm_prior_mas_yr is None else 4  # nuisance params per group
    jy = jy_all[mask]
    t_ref = float(np.mean(jy))
    lg = None
    n_lock = 0
    if lock_rows is not None:
        lg = np.asarray(lock_rows, dtype=np.int64)[mask]
        n_lock = int(lg.max()) + 1 if (lg >= 0).any() else 0
    cr = None
    n_color = 0
    if color_rows is not None:
        cr = np.nan_to_num(np.asarray(color_rows, dtype=float))
        if cr.ndim == 1:
            cr = cr[:, None]
        cr = cr[mask]
        n_color = 2 * cr.shape[1]  # one (Lx, Ly) pair per regressor column
        if color_prior is None:
            color_prior = (np.zeros(n_color), np.full(n_color, 1e3))
    n_par = 2 * npl + nsp * ns + 2 * n_lock + n_color
    aj = np.zeros((2 * m, n_par))
    aj[:m, :npl] = a
    aj[m:, npl : 2 * npl] = a
    rr = np.arange(m)
    b0 = 2 * npl
    aj[rr, b0 + nsp * gid] = -jac[:, 0, 0]
    aj[rr, b0 + nsp * gid + 1] = -jac[:, 0, 1]
    aj[m + rr, b0 + nsp * gid] = -jac[:, 1, 0]
    aj[m + rr, b0 + nsp * gid + 1] = -jac[:, 1, 1]
    if nsp == 4:
        dt = jy - t_ref  # yr
        aj[rr, b0 + nsp * gid + 2] = -jac[:, 0, 0] * dt
        aj[rr, b0 + nsp * gid + 3] = -jac[:, 0, 1] * dt
        aj[m + rr, b0 + nsp * gid + 2] = -jac[:, 1, 0] * dt
        aj[m + rr, b0 + nsp * gid + 3] = -jac[:, 1, 1] * dt
    l0 = b0 + nsp * ns
    if n_lock:
        has_l = lg >= 0
        aj[rr[has_l], l0 + 2 * lg[has_l]] = -1.0
        aj[m + rr[has_l], l0 + 2 * lg[has_l] + 1] = -1.0
    c0 = l0 + 2 * n_lock
    if n_color:
        for j in range(cr.shape[1]):
            aj[rr, c0 + 2 * j] = -cr[:, j]
            aj[m + rr, c0 + 2 * j + 1] = -cr[:, j]
    rhs = np.concatenate([ds.xi[mask], ds.eta[mask]])

    # white-sigma init from the offset-free decoupled solve (overestimates
    # sigma_w by the absorbed star term; the effective-dof iteration corrects)
    sw = np.empty(2)
    for ax, v in enumerate((ds.xi[mask], ds.eta[mask])):
        sol0, _, rank0, _ = np.linalg.lstsq(a, v, rcond=None)
        if rank0 < npl:
            raise ValueError(f"plate solve rank-deficient: rank {rank0} < {npl} params")
        sw[ax] = np.sqrt(np.sum((v - a @ sol0) ** 2) / max(m - npl, 1))

    pw = [1.0 / prior_as] * 2 + ([1.0 / (pm_prior_mas_yr * MAS)] * 2 if nsp == 4 else [])
    n_prior = nsp * ns + 2 * n_lock + n_color
    prior_block = np.zeros((n_prior, n_par))
    pw = np.tile(pw, ns).reshape(ns, nsp)
    # accepted non-single stars carry their own, wider offset prior
    wide = np.array([ds.wide_prior_mas[mask][gid == g][0] for g in range(ns)])
    has_w = np.isfinite(wide)
    pw[has_w, :2] = 1.0 / (np.maximum(wide[has_w], prior_mas) * MAS)[:, None]
    prior_block[np.arange(nsp * ns), b0 + np.arange(nsp * ns)] = pw.ravel()
    if n_lock:
        prior_block[nsp * ns + np.arange(2 * n_lock), l0 + np.arange(2 * n_lock)] = (
            1.0 / (lock_prior_mas * MAS)
        )
    prior_rhs = np.zeros(n_prior)
    if n_color:
        cp_mean, cp_sig = (np.broadcast_to(np.asarray(v, float), n_color) * MAS
                           for v in color_prior)
        prior_block[nsp * ns + 2 * n_lock + np.arange(n_color),
                    c0 + np.arange(n_color)] = 1.0 / cp_sig
        prior_rhs[-n_color:] = cp_mean / cp_sig
    if sigma_w_fixed is not None:
        # fixed weights (linear-response checks, tests/test_sse_propagation.py)
        sw = np.asarray(sigma_w_fixed, float).copy()
        n_iter = 1
    for _ in range(n_iter):
        sw_used = sw.copy()  # the weights sol/cov are computed with
        wt = np.repeat(1.0 / sw, m)
        u, sv, vt = np.linalg.svd(
            np.vstack([aj * wt[:, None], prior_block]), full_matrices=False
        )
        if sv[-1] <= sv[0] * 1e-12:
            raise ValueError("joint plate+offset solve rank-deficient")
        sol = vt.T @ ((u.T @ np.concatenate([rhs * wt, prior_rhs])) / sv)
        cov = (vt.T / sv**2) @ vt
        res = rhs - aj @ sol
        sw_new = np.empty(2)
        for ax in range(2):
            sl = slice(ax * m, (ax + 1) * m)
            h = np.einsum("ij,jk,ik->i", aj[sl], cov, aj[sl]) / sw[ax] ** 2
            sw_new[ax] = np.sqrt(np.sum(res[sl] ** 2) / max(m - float(h.sum()), 1.0))
        # as many exposures as unknowns fit exactly: that is not a noise of zero
        sw_new = np.maximum(sw_new, MIN_NOISE_ARCSEC)
        done = bool(np.all(np.abs(sw_new - sw) < 1e-3 * sw))
        if sigma_w_fixed is None:
            sw = sw_new
        if done:
            break

    px, dx = _unpack_core(sol[:npl], ds.n_orbits, w)
    py, dy = _unpack_core(sol[npl : 2 * npl], ds.n_orbits, w)
    fit = InstrumentFit(
        plates=np.stack([px, py], axis=1),
        coeffs=None,
        rnorm=rnorm,
        fitted=mask.copy(),
        res_x=np.full(len(ds), np.nan),
        res_y=np.full(len(ds), np.nan),
        drift=np.stack([dx, dy], axis=1) if drift else None,
        drift_t0=t0,
        gram_inv=None,
        sigma_fit=sw.copy(),
    )
    fit.res_x[mask] = res[:m]
    fit.res_y[mask] = res[m:]
    gstar = np.empty(ns, dtype=np.int64)
    gsrc = np.empty(ns, dtype=np.int64)
    gepoch = np.empty(ns)
    star_m, src_m = ds.star[mask], ds.source_id[mask]
    for g in range(ns):
        sel = gid == g
        gstar[g] = star_m[sel][0]
        gsrc[g] = src_m[sel][0]
        gepoch[g] = jy[sel].mean()
    nuis = sol[b0:l0].reshape(ns, nsp)
    nuis_sig = np.sqrt(np.diagonal(cov)[b0:l0].reshape(ns, nsp))
    offsets = StarOffsets(
        stars=gstar,
        source_id=gsrc,
        delta_mas=nuis[:, :2] / MAS,
        sigma_mas=nuis_sig[:, :2] / MAS,
        prior_mas=float(prior_mas),
        sigma_w=sw.copy(),
        sigma_w_cov=sw_used,
        cov=cov,
        npl=npl,
        group_row=group_row,
        epoch_jyear=gepoch,
        pm_mas_yr=nuis[:, 2:] / MAS if nsp == 4 else None,
        pm_sigma_mas_yr=nuis_sig[:, 2:] / MAS if nsp == 4 else None,
        pm_prior_mas_yr=None if pm_prior_mas_yr is None else float(pm_prior_mas_yr),
        t_ref_jyear=t_ref,
        lock_row=None if lock_rows is None else np.asarray(lock_rows, dtype=np.int64).copy(),
        lock_delta_mas=sol[l0:c0].reshape(n_lock, 2) / MAS if n_lock else None,
        lock_sigma_mas=(
            np.sqrt(np.diagonal(cov)[l0:c0].reshape(n_lock, 2)) / MAS if n_lock else None
        ),
        lock_prior_mas=float(lock_prior_mas) if n_lock else None,
        color_row=(
            None if color_rows is None
            else np.nan_to_num(np.asarray(color_rows, dtype=float)).copy()
        ),
        color_coef_mas=sol[c0:] / MAS if n_color else None,
        color_sigma_mas=np.sqrt(np.diagonal(cov)[c0:]) / MAS if n_color else None,
        color_cov_mas2=cov[c0:, c0:] / MAS**2 if n_color else None,
        color_prior=(
            (np.asarray(color_prior[0], float).copy(),
             np.asarray(color_prior[1], float).copy())
            if n_color else None
        ),
    )
    return fit, offsets


# --- field census + combined dataset ------------------------------------------


#: The 5-magnitude neutral-density attenuator, used when the target is too
#: bright for F583W (V <~ 8-9) — the filter whose swap against F583W the
#: cross-filter wedge corrects (spec/05 (f), DHB §5.2.6).  Present under this
#: name in *both* product eras (archive census: 486 pre-2000 exposures carry
#: F5ND), not PUPIL.
ATTENUATOR_FILTER = "F5ND"

#: The 2/3 pupil stop in filter-wheel slot 5.  **Not** an attenuator and not
#: an alias of F5ND (DHB §1.4 p.7, §5.2.6 p.111): it changes the field-dependent
#: distortion and has no OFAD calibration, so it "is not supported in Position
#: mode".  It appears in both eras (archive census: 3234 pre-2000, 2122
#: post-2000 exposures) — including whole POSITION-mode visits of a 1992 FGS3
#: series (proposal 2939) — so it must be *recognized and set aside*,
#: never folded into the F583W reference plate or the F5ND wedge network.
PUPIL_FILTER = "PUPIL"


def exposure_target_name(header) -> str:
    """Target identity of one exposure across both header schemas.

    2000-era products carry ``TARGNAME`` (the proposal's target name).  The
    1992/1993-era 17-channel products have no ``TARGNAME`` (nor ``RA_TARG`` /
    ``PROPOSID``) — only ``TARGETID``, formatted ``"<proposal>_<n>"``
    (e.g. ``"2939_11"``; spec/01 §5).  Returns the ``TARGNAME`` when present,
    else the ``TARGETID``, else ``"?"``.
    """
    for key in ("TARGNAME", "TARGETID"):
        v = header.get(key)
        if v is not None and str(v).strip():
            return str(v).strip()
    return "?"


@dataclass(frozen=True)
class FieldExposure:
    """One exposure of a science field: median + role metadata."""

    median: ExposureMedian
    targname: str  # TARGNAME, or TARGETID for pre-2000 headers
    filter: str  # CAST_FLT (F583W / F5ND / PUPIL)
    role: str  # "ref" | "wedge" | "target" | "pupil"


def census_field(
    raw_dir: str | Path,
    target_names: set[str],
    min_samples: int = MIN_FINELOCK,
    mode: str = "POSITION",
) -> list[FieldExposure]:
    """Read every observation under a MAST tree and classify it.

    ``target_names`` are target identities of the science target (F5ND, no
    Gaia anchor), matched against :func:`exposure_target_name` — ``TARGNAME``
    for 2000-era products, ``TARGETID`` (``"<proposal>_<n>"``) for the
    1992/1993-era FGS3 products, which have no ``TARGNAME`` at all.  Roles:

    * ``"target"`` — identity in ``target_names``;
    * ``"wedge"``  — non-target through the F5ND attenuator: a cross-filter
      wedge witness (spec/05 (f));
    * ``"pupil"``  — any non-target through the PUPIL stop, which has no OFAD
      and is unsupported in Position mode (:data:`PUPIL_FILTER`).  Set aside
      as its own role so it can neither join the reference plate nor be
      mistaken for an attenuated witness; :func:`reduce_field` ignores it;
    * ``"ref"``    — everything else (F583W): plate references.

    Non-``mode`` exposures and those with too few FineLock samples are skipped.
    """
    raw_dir = Path(raw_dir)
    out = []
    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        obs = io.read_observation(sub)
        ast = obs.astrometer
        if ast.mode != mode:
            continue
        med = finelock_median(ast, min_samples)
        if med is None:
            continue
        targname = exposure_target_name(ast.header)
        filt = ast.filter.strip()
        if targname in target_names:
            role = "target"
        elif filt == ATTENUATOR_FILTER:
            role = "wedge"
        elif filt == PUPIL_FILTER:
            role = "pupil"
        else:
            role = "ref"
        out.append(FieldExposure(median=med, targname=targname, filter=filt, role=role))
    return out


def _dataset_from_medians(
    exposures: list[FieldExposure], apply_dva: bool
) -> FitDataset:
    """FitDataset for unanchored (target) exposures: xi/eta NaN, use False.

    Mirrors :func:`picklefgs.fitdata.build_fit_dataset`'s measurement path
    (DVA correction included); ``source_id`` is a negative key per distinct
    TARGNAME so each science target gets one star index distinct from any
    Gaia star.
    """
    n = len(exposures)
    names = sorted({e.targname for e in exposures})
    src_of = {nm: -(k + 1) for k, nm in enumerate(names)}
    rootname, target_id, orbit_id = [], [], []
    src = np.empty(n, dtype=np.int64)
    fgs = np.empty(n, dtype=np.int16)
    t_mjd = np.empty(n)
    x = np.empty(n)
    y = np.empty(n)
    sx = np.empty(n)
    sy = np.empty(n)
    nfl = np.empty(n, dtype=np.int32)
    hst_pos = np.empty((n, 3))
    hst_vel = np.empty((n, 3))
    for i, e in enumerate(exposures):
        m = e.median
        rootname.append(m.rootname)
        target_id.append(e.targname)
        orbit_id.append(m.rootname[:6].lower())
        src[i] = src_of[e.targname]
        fgs[i] = m.fgs
        t_mjd[i] = m.time.utc.mjd
        xm, ym = m.x_arcsec, m.y_arcsec
        if apply_dva:
            obs = refframe.observer_state(m.time, m.hst_pos_km, m.hst_vel_km_s)
            q = dva.attitude_quaternion(m.ra_v1_deg, m.dec_v1_deg, m.roll_v3_deg, m.fgs)
            xm, ym = dva.deaberrate_xy(
                xm, ym, obs.vel_km_s, q, fgs=m.fgs, astfgs=m.fgs, v1_mode=True
            )
        x[i], y[i] = xm, ym
        se = 1.4826 / np.sqrt(m.n_finelock)
        sx[i] = se * m.mad_x_arcsec
        sy[i] = se * m.mad_y_arcsec
        nfl[i] = m.n_finelock
        hst_pos[i] = m.hst_pos_km
        hst_vel[i] = m.hst_vel_km_s
    return FitDataset(
        rootname=np.asarray(rootname),
        target_id=np.asarray(target_id),
        orbit_id=np.asarray(orbit_id),
        orbit=np.unique(np.asarray(orbit_id), return_inverse=True)[1].astype(np.int32),
        source_id=src,
        star=np.unique(src, return_inverse=True)[1].astype(np.int32),
        fgs=fgs,
        time_mjd_utc=t_mjd,
        x=x,
        y=y,
        sigma_x=sx,
        sigma_y=sy,
        n_finelock=nfl,
        xi=np.full(n, np.nan),
        eta=np.full(n, np.nan),
        gmag=np.full(n, np.nan),
        ruwe=np.full(n, np.nan),
        phase=orbital_phase(t_mjd, hst_pos, hst_vel),
        use=np.zeros(n, dtype=bool),
        dva_corrected=apply_dva,
    )


@dataclass
class ScienceField:
    """One reduced science field (module docstring).

    ``ds`` holds all exposures row-aligned with ``role``/``filter`` and the
    per-exposure commanded attitude; reference rows carry Gaia natural places
    in xi/eta, wedge-witness rows likewise, target rows NaN.  ``fit`` is the
    refs-only plate(+drift) solve with the frozen field terms subtracted.
    """

    ds: FitDataset
    role: np.ndarray  # str per row
    filter: np.ndarray  # str per row
    ra_v1: np.ndarray
    dec_v1: np.ndarray
    roll_v3: np.ndarray
    fit: InstrumentFit
    model: FrozenModel
    offset_xy: tuple[float, float]  # two-pass alignment offset [arcsec]
    n_clip: int  # reference exposures dropped by the scatter gate + robust clip
    #: per-star reference nuisance offsets (spec/06 §4), or None when the
    #: plates were solved without them; presence switches the downstream
    #: error propagation to the joint plate+offset covariance.
    star_offsets: StarOffsets | None = None
    #: Lateral-color pivot [mag] when the reduction carried a color term
    #: (the fitted-reference mean color unless overridden); the fitted
    #: (Lx, Ly) live in ``star_offsets.color_coef_mas``.
    color_pivot: float | None = None
    #: joint plate solve (:func:`picklefgs.jointplates.solve_joint_plates`), or
    #: None.  When present it replaces the per-orbit plates for the target:
    #: :func:`target_normal_points` returns its positions and covariance.
    joint: object | None = None
    #: orbits left out by ``reduce_field(drop_thin_orbits=True)``
    thin_orbits: tuple = ()
    #: Gaia (BP-RP, G) per dataset row [mag]; NaN for the target until the caller sets them
    photometry: np.ndarray | None = None


def _photometry(ds: FitDataset, gaia: dict) -> np.ndarray:
    blank = np.full(len(gaia["source_id"]), np.nan)
    v = np.stack([np.asarray(gaia.get(k, blank), float) for k in ("bp_rp", "phot_g_mean_mag")], 1)
    row = {int(s): i for i, s in enumerate(gaia["source_id"])}
    return np.array([v[row[int(s)]] if int(s) in row else (np.nan, np.nan) for s in ds.source_id])


def identity_of(identities: dict | None, exposure: FieldExposure) -> int | None:
    """Gaia source of a reference exposure.  A name reused for another star has one entry per
    programme, ``"NAME@f9ym"`` (first four characters of the rootname), which wins."""
    known = identities or {}
    return known.get(f"{exposure.targname}@{exposure.median.rootname[:4].lower()}", known.get(exposure.targname))


def _split_visits(ds: FitDataset) -> FitDataset:
    """Give the parts of a visit that spans two HST orbits their own orbit id (suffix b, c)."""
    ids = ds.orbit_id.astype("<U8")
    for o in np.unique(ds.orbit_id):
        i = np.flatnonzero(ds.orbit_id == o)
        i = i[np.argsort(ds.time_mjd_utc[i], kind="stable")]
        part = np.concatenate([[0], np.cumsum(np.diff(ds.time_mjd_utc[i]) * 1440.0 > ORBIT_GAP_MIN)])
        for k in range(1, part[-1] + 1):
            ids[i[part == k]] = f"{o}{chr(97 + k)}"
    if (ids == ds.orbit_id).all():
        return ds
    return dataclasses.replace(ds, orbit_id=ids, orbit=np.unique(ids, return_inverse=True)[1].astype(ds.orbit.dtype))


def _thin_orbits(ds: FitDataset, drift: int) -> list[str]:
    """Orbits whose used rows cannot determine an affine plate plus its drift, or that hold a
    single reference star however often it was observed."""
    out = []
    for o in np.unique(ds.orbit_id):
        i = np.flatnonzero(ds.use & (ds.orbit_id == o))
        t = (ds.time_mjd_utc[i] - ds.time_mjd_utc[i].mean()) * 144.0 if i.size else np.empty(0)
        a = np.column_stack([np.ones(i.size), ds.x[i] / 100.0, ds.y[i] / 100.0, *(t**k for k in range(1, drift + 1))])
        stars = np.unique(ds.source_id[i]).size
        if stars < 2 or i.size < a.shape[1] or np.linalg.matrix_rank(a) < a.shape[1]:
            out.append(str(o))
    return out


def reduce_field(
    exposures: list[FieldExposure],
    gaia: dict[str, np.ndarray],
    model: FrozenModel,
    drift: int = 1,
    apply_dva: bool = True,
    clip_nsigma: float | None = 5.0,
    max_match_arcsec: float = 5.0,
    ruwe_max: float | None = None,
    sigma_gate_arcsec: float = 1e-3,
    star_offset_prior_mas: float | None = None,
    star_pm_prior_mas_yr: float | None = None,
    star_epoch_years: float | None = None,
    star_roll_family_deg: float | None = None,
    color: str | None = None,
    color_pivot: float | None = None,
    color_prior: tuple | None = None,
    keep_pairs: bool = False,
    drop_thin_orbits: bool = False,
    identities: dict | None = None,
) -> ScienceField:
    """Solve the science-field plates from the Gaia references (module docstring).

    Two-pass crossmatch of the reference (and wedge-witness) exposures, frozen
    OFAD/SSE terms subtracted from the Gaia targets, per-orbit plate + drift
    solve on the F583W references only.  ``drift`` defaults to 1 (linear):
    science orbits carry ~10-13 reference rows for 3+drift per-axis plate
    parameters, so quadratic drift is a per-field choice to be justified by
    held-out checks, not a default.

    ``identities``: {TARGNAME: Gaia source_id} of stars already identified
    (:func:`picklefgs.crossmatch.crossmatch_exposure`).

    ``drop_thin_orbits``: leave out orbits whose usable references cannot fix a plate
    (two stars, say) instead of refusing the whole field; they are listed in
    ``ScienceField.thin_orbits``.

    ``sigma_gate_arcsec``: reference exposures whose FineLock-scatter
    standard error exceeds this are dropped before the fit (typical medians
    carry ~0.1 mas; failed acquisitions ~20 mas -- measured on FF Aql, where
    one such exposure per orbit dragged four 10-row plates by ~1").
    ``clip_nsigma``: iterative robust per-exposure rejection under the
    science model (:func:`picklefgs.fitdata.clip_outliers` with ofad off);
    None disables.  Set loose (5 sigma) -- with ~10 rows per plate a tight
    clip can eat real structure.

    ``max_match_arcsec``: reference/wedge exposures whose commanded-target
    coordinates sit further than this from the matched Gaia source are
    dropped -- a reference star *absent from the catalog* is otherwise
    silently anchored to its nearest neighbor tens of arcsec away, and both
    identifications agree on that same wrong star so the ``use`` agreement
    mask cannot catch it (measured: an incomplete zeta Gem field catalog
    left 30-50" anchoring errors on two of five references, poisoning the
    plates at the arcsec level).

    ``ruwe_max``: drop *reference* stars whose Gaia RUWE exceeds this or is
    NaN, except stars that DR4 solves as astrometric binaries: these are kept
    on their systemic motion with a wider offset prior
    (:func:`picklefgs.crossmatch.wide_priors`).  Accelerating and environment
    solutions are dropped, and so is any star in a close pair
    (:func:`picklefgs.crossmatch.close_pairs`) unless ``keep_pairs``: the joint solve
    (:mod:`picklefgs.jointplates`) uses those with a loose position.  Unresolved binaries pass hand-selected reference lists
    (measured: a RUWE-14.2 and a RUWE-2.2 star among zeta Gem's five refs,
    with per-star residual offsets up to ~3.5 mas from their corrupted
    catalog-to-epoch propagation).  None keeps everything -- for very sparse
    fields where dropping a reference costs more than its bias; the M35
    convention is 1.4.  Wedge-witness rows are never dropped by RUWE (they
    do not enter the plates; judge them via :func:`wedge_witness` output).

    ``star_offset_prior_mas``: solve per-star sky-frame nuisance offsets for
    every fitted reference star, with a zero-mean Gaussian prior of this
    width (:class:`StarOffsets`; the measured M35 star-level term is
    ~1.3 mas/axis, spec/06 §4).  This prices the persistent per-star
    reference bias instead of cutting suspect stars: the plates stop
    absorbing per-star pulls, and the full plate+offset posterior covariance
    (including the reference-frame uncertainty common to all orbits) is
    carried into the target normal points and the astrometric fit.  Motivation:
    tightening the RUWE cut "improves" the plate rms but can move the parallax
    by more than the white model can price.  The robust clip still runs on the offset-free model (loose, 5
    sigma -- per-star pulls of a few mas are well inside it).  None (default)
    reproduces the plain decoupled plate solve.

    ``star_pm_prior_mas_yr`` (with ``star_offset_prior_mas``): also solve a
    per-star sky PM correction with this prior width.  Measured necessity:
    the per-star pulls *drift* -- Gaia PM bias from unresolved
    binarity reaches ~2 mas/yr at RUWE 1.5, far beyond formal PM errors --
    and an in-arc linear drift is the component degenerate with parallax/PM;
    constant offsets alone leave the RUWE-recipe parallax spread in place.

    ``star_epoch_years`` (with ``star_offset_prior_mas``, excludes the PM
    option): independent per-(star, epoch-bin) offsets of this bin width --
    the spec/06 §4 star-level covariance block.  Each reference then anchors
    the long-term frame only through the prior (binary orbital curvature,
    which defeats both constant and linear corrections, is absorbed
    per-epoch), and the stated target errors carry the full reference-frame
    marginalization.

    ``star_roll_family_deg`` (with ``star_offset_prior_mas``; excludes the
    PM/epoch options): independent offsets per (star, roll family), family =
    round(roll_v3 / this bin width).  A sky-fixed reference visits ~one
    detector spot per roll family, so this absorbs a *static
    detector-position-anchored* field error sampled at the reference
    constellation -- the M35 odd-parity suspect (spec/06 §4).  It needs >= 3 roll families with
    enough references, and the parallax then depends on the prior width
    along the pi<->wedge degeneracy.  Roll values are binned
    without 0/360 wrap handling (no observed family straddles the wrap).

    ``color`` (requires ``star_offset_prior_mas``): solve/carry the
    lateral-color term (spec/05 (e)) -- a global ideal-frame displacement
    pair (Lx, Ly) [mas/mag] regressed on this Gaia catalog column (e.g.
    "bp_rp") of each *fitted reference* row's matched star, pivoted at
    ``color_pivot`` (default: the fitted-reference mean, decorrelating the
    term from the plate translations).  Wedge-witness and target rows carry
    no regressor -- the target-side correction is a constant ideal-frame
    displacement on all-F5ND target rows, 100% degenerate with the wedge
    parameter of :func:`fit_target_astrometry`, so it is applied there as a
    wedge-prior shift, not here.  ``color_prior`` (mean_mas[2],
    sigma_mas[2]): broad (default) to *measure* the term on a calibration
    field; the frozen posterior to carry it as a priced correction in a
    science reduction -- either way the joint posterior covariance
    propagates the term into every downstream product.  References whose
    catalog color is NaN get a zero regressor (no correction; their sky
    offset absorbs the residual).
    """
    refs = [e for e in exposures if e.role == "ref"]
    wedge = [e for e in exposures if e.role == "wedge"]
    targ = [e for e in exposures if e.role == "target"]
    if not refs:
        raise ValueError("no reference exposures in field")

    def _match_ok(r: MatchRecord) -> bool:
        return r.matched_sep is None or r.matched_sep <= max_match_arcsec

    pass1 = [crossmatch_exposure(e.median, gaia, source_id=identity_of(identities, e)) for e in refs]
    keep1 = [r for r in pass1 if _match_ok(r)]
    if not keep1:
        raise ValueError("no reference exposure matches the catalog within "
                         f"{max_match_arcsec} arcsec")
    off = alignment_offset(keep1)
    # the pointing error differs by several arcsec from visit to visit and between the two
    # sides of the 2009 realignment; one value per orbit keeps a star from being taken for
    # its neighbour
    by_orbit = {}
    for r in keep1:
        by_orbit.setdefault(r.median.rootname[:6].lower(), []).append(r)
    offs = {o: alignment_offset(v) if len(v) >= 3 else off for o, v in by_orbit.items()}
    recs, dropped = {}, []
    for role_name, exps_r in (("ref", refs), ("wedge", wedge)):
        if not exps_r:
            continue
        matched = [(e, crossmatch_exposure(e.median, gaia, offs.get(e.median.rootname[:6].lower(), off),
                                           identity_of(identities, e))) for e in exps_r]
        bad = sorted({e.targname for e, r in matched if not _match_ok(r)})
        if bad:
            dropped += bad
        kept = [(e, r) for e, r in matched if _match_ok(r)]
        if kept:
            recs[role_name] = kept
    if dropped:
        import warnings

        warnings.warn(
            f"dropping exposures of {dropped}: no Gaia source within "
            f"{max_match_arcsec}\" of the commanded target (star not in catalog?)",
            stacklevel=2,
        )
    if ruwe_max is not None and "ref" in recs:
        g_ruwe = gaia.get("ruwe")
        g_orig = gaia.get("astrometry_origin")
        g_wide = gaia.get("wide_prior_mas")
        if g_orig is None and np.any(np.asarray(gaia.get("ref_epoch", [0.0]), float) > 2016.5):
            import warnings

            warnings.warn("DR4-epoch catalog without astrometry_origin: the single-star "
                          "reference rule cannot run (refetch with the DR4 extra columns)",
                          stacklevel=2)
        if g_ruwe is not None:
            paired = np.zeros(len(g_ruwe), bool) if keep_pairs else close_pairs(gaia)

            def _ruwe_ok(r: MatchRecord) -> bool:
                idx = r.matched_index if r.matched_index is not None else r.nn_index
                if paired[idx]:
                    return False  # either component may be locked (crossmatch.close_pairs)
                if g_wide is not None and np.isfinite(g_wide[idx]):
                    return True  # accepted non-single star (crossmatch.wide_priors)
                if g_orig is not None and str(g_orig[idx]).strip() != "all_source_astrometry":
                    return False
                # a missing RUWE is never a usable reference
                return bool(float(g_ruwe[idx]) <= ruwe_max)

            cut = sorted({e.targname for e, r in recs["ref"] if not _ruwe_ok(r)})
            if cut:
                import warnings

                warnings.warn(
                    f"dropping references {cut}: Gaia RUWE > {ruwe_max}, an "
                    "accelerating/environment solution, or a close pair", stacklevel=2
                )
                recs["ref"] = [(e, r) for e, r in recs["ref"] if _ruwe_ok(r)]

    refs = [e for e, _ in recs.get("ref", [])]
    wedge = [e for e, _ in recs.get("wedge", [])]
    recs = {k: [r for _, r in v] for k, v in recs.items()}
    if not refs:
        raise ValueError("no reference exposures survive the match guard")

    parts, roles, filts, atts = [], [], [], []
    for role in ("ref", "wedge"):
        if role in recs:
            parts.append(build_fit_dataset(recs[role], gaia, apply_dva=apply_dva))
            exps = refs if role == "ref" else wedge
            roles += [role] * len(exps)
            filts += [e.filter for e in exps]
            atts += [(e.median.ra_v1_deg, e.median.dec_v1_deg, e.median.roll_v3_deg) for e in exps]
    if targ:
        parts.append(_dataset_from_medians(targ, apply_dva))
        roles += ["target"] * len(targ)
        filts += [e.filter for e in targ]
        atts += [(e.median.ra_v1_deg, e.median.dec_v1_deg, e.median.roll_v3_deg) for e in targ]

    ds = _split_visits(concat_datasets(parts))
    role = np.asarray(roles)
    filt = np.asarray(filts)
    att = np.asarray(atts)

    # frozen field model: xi' = xi_gaia - OFAD - J@dss on the *fitted* (ref)
    # rows only.  Wedge-witness rows keep their pristine Gaia natural places
    # (wedge_witness compares them against propagate_rows, which adds the
    # frozen terms back); target rows are NaN.
    anchored = role == "ref"
    terms = frozen_field_terms(ds, model, anchored)
    ds.xi[anchored] -= terms[:, 0]
    ds.eta[anchored] -= terms[:, 1]

    # plate solve on F583W references only; wedge/target rows never enter.
    # Scatter gate first: a failed-FineLock median (scatter SE ~20 mas vs the
    # ~0.1 mas norm) drags a 10-row plate by ~1 arcsec (docstring).
    ds.use = anchored & ds.use  # keep build_fit_dataset's agreement mask
    n0 = int(ds.use.sum())
    ds.use &= (ds.sigma_x < sigma_gate_arcsec) & (ds.sigma_y < sigma_gate_arcsec)
    if clip_nsigma is not None:
        from .fitdata import clip_outliers

        ds.use = clip_outliers(ds, nsigma=clip_nsigma, ofad=False, mask=ds.use, drift=drift).copy()
    n_clip = n0 - int(ds.use.sum())
    thin = _thin_orbits(ds, drift) if drop_thin_orbits else []
    if thin:
        rows = np.flatnonzero(~np.isin(ds.orbit_id, thin))
        if not rows.size:
            raise ValueError("no orbit has enough reference stars for a plate")
        ds, role, filt, att = subset_dataset(ds, rows), role[rows], filt[rows], att[rows]
    color_rows = None
    if color is not None:
        if thin:
            raise ValueError("the color term cannot be combined with dropped orbits")
        if star_offset_prior_mas is None:
            raise ValueError("color term requires star_offset_prior_mas (joint solve)")
        cvals = np.asarray(gaia[color], float)
        per_row = []
        # regressor on fitted reference rows only (docstring); witness/target
        # rows are handled at the fit level (wedge-prior shift).
        for role_name in ("ref", "wedge"):
            for r in recs.get(role_name, []):
                if role_name == "ref":
                    i = r.matched_index if r.matched_index is not None else r.nn_index
                    per_row.append(float(cvals[i]))
                else:
                    per_row.append(np.nan)
        per_row += [np.nan] * int((role == "target").sum())
        c_full = np.asarray(per_row)
        good = ds.use & np.isfinite(c_full)
        if color_pivot is None:
            if not good.any():
                raise ValueError(f"no fitted reference carries a finite {color!r}")
            color_pivot = float(np.mean(c_full[good]))
        color_rows = np.where(np.isfinite(c_full), c_full - color_pivot, 0.0)

    if star_offset_prior_mas is None:
        fit = fit_instrument(ds, ofad=False, mask=ds.use, drift=drift)
        offsets = None
    else:
        jac = _sky_offset_jacobian(ds, ds.use, att[:, 0], att[:, 1], att[:, 2])
        subgroup = None
        if star_roll_family_deg is not None:
            subgroup = np.round(att[:, 2] / star_roll_family_deg).astype(np.int64)
        fit, offsets = _fit_plates_with_offsets(
            ds, ds.use, drift, jac, star_offset_prior_mas,
            pm_prior_mas_yr=star_pm_prior_mas_yr,
            epoch_years=star_epoch_years,
            subgroup=subgroup,
            color_rows=color_rows,
            color_prior=color_prior,
        )

    return ScienceField(
        ds=ds,
        role=role,
        filter=filt,
        ra_v1=att[:, 0],
        dec_v1=att[:, 1],
        roll_v3=att[:, 2],
        fit=fit,
        model=model,
        offset_xy=off,
        thin_orbits=tuple(thin),
        photometry=_photometry(ds, gaia),
        n_clip=n_clip,
        star_offsets=offsets,
        color_pivot=color_pivot if color is not None else None,
    )


def propagate_rows(field: ScienceField, rows: np.ndarray):
    """Model natural place + 1-sigma errors of unanchored rows [arcsec, ideal frame].

    xi_hat = plate(x, y, t) + OFAD + J@dss at the measured positions; errors
    from :func:`picklefgs.fitdata.predict_errors` (white floor of the science
    fit + FineLock scatter + plate leverage, spec/06 R2).  Returns
    (xi_hat, eta_hat, sig_xi, sig_eta), each shape (m,).
    """
    ds = field.ds
    xi_p, eta_p = predict(field.fit, ds, rows)
    terms = frozen_field_terms(ds, field.model, rows)
    if field.star_offsets is None:
        sx, sy = predict_errors(field.fit, ds, rows)
    else:
        white2, lev2 = _error_components(field, rows)
        s = np.sqrt(white2 + lev2)
        sx, sy = s[:, 0], s[:, 1]
    return xi_p + terms[:, 0], eta_p + terms[:, 1], sx, sy


def _offset_design_rows(field: ScienceField, rows: np.ndarray):
    """Joint plate+offset design rows (rows_x, rows_y) of the selected rows.

    Each (m, P) in the :class:`StarOffsets` parameter space [plates_x |
    plates_y | offsets].  Offset columns are -J_sky for rows of stars that
    carry an offset parameter and zero otherwise (targets / wedge witnesses
    are not anchored by the offsets -- their leverage then reads the
    offset-marginalized plate covariance, which is exactly the reference-frame
    uncertainty to be priced)."""
    from .fitdata import _design

    ds, fit, so = field.ds, field.fit, field.star_offsets
    drift = fit.drift.shape[2] if fit.drift is not None else 0
    a = _design(ds, rows, False, fit.rnorm, drift=drift, t0=fit.drift_t0)
    m = a.shape[0]
    npl = so.npl
    rx = np.zeros((m, so.cov.shape[0]))
    ry = np.zeros_like(rx)
    rx[:, :npl] = a
    ry[:, npl : 2 * npl] = a
    gid = so.group_row[rows]
    has = gid >= 0
    if has.any():
        nsp = 2 if so.pm_mas_yr is None else 4
        sel = np.zeros(len(ds), dtype=bool)
        sel[np.flatnonzero(rows)[has]] = True
        jac = _sky_offset_jacobian(ds, sel, field.ra_v1, field.dec_v1, field.roll_v3)
        b0 = 2 * npl
        hr = np.flatnonzero(has)
        cols = b0 + nsp * gid[has]
        rx[hr, cols] = -jac[:, 0, 0]
        rx[hr, cols + 1] = -jac[:, 0, 1]
        ry[hr, cols] = -jac[:, 1, 0]
        ry[hr, cols + 1] = -jac[:, 1, 1]
        if nsp == 4:
            jy = refframe.jyear_tdb(
                Time(ds.time_mjd_utc[sel], format="mjd", scale="utc")
            )
            dt = jy - so.t_ref_jyear
            rx[hr, cols + 2] = -jac[:, 0, 0] * dt
            rx[hr, cols + 3] = -jac[:, 0, 1] * dt
            ry[hr, cols + 2] = -jac[:, 1, 0] * dt
            ry[hr, cols + 3] = -jac[:, 1, 1] * dt
    # Lock-offset columns (getattr: older cached StarOffsets pickles may
    # lack the attribute).  Lock groups occupy the trailing 2*n_lock columns.
    lock_row = getattr(so, "lock_row", None)
    if lock_row is not None:
        lgid = lock_row[rows]
        hasl = lgid >= 0
        if hasl.any():
            nsp = 2 if so.pm_mas_yr is None else 4
            ns = so.stars.size
            l0 = 2 * npl + nsp * ns
            hl = np.flatnonzero(hasl)
            rx[hl, l0 + 2 * lgid[hasl]] = -1.0
            ry[hl, l0 + 2 * lgid[hasl] + 1] = -1.0
    # Lateral-color columns (trailing 2k block when present; getattr for
    # old cached pickles).  Rows with a zero regressor contribute nothing.
    color_row = getattr(so, "color_row", None)
    if color_row is not None:
        c = color_row[rows]
        if c.ndim == 1:
            c = c[:, None]
        k = c.shape[1]
        for j in range(k):
            rx[:, -2 * k + 2 * j] = -c[:, j]
            ry[:, -2 * k + 2 * j + 1] = -c[:, j]
    return rx, ry


def _error_components(field: ScienceField, rows: np.ndarray):
    """Split the spec/06 R2 error of the selected rows into white vs plate parts.

    Returns (white2, lev2), each (m, 2) [arcsec^2]: ``white2`` = per-exposure
    independent variance (science-fit sigma_sys floor + FineLock scatter),
    ``lev2`` = the plate-parameter covariance propagated to the row, which
    is *shared* by all exposures of one orbit and must not be averaged down
    when exposures are combined into a per-orbit normal point.  With
    :class:`StarOffsets` present the leverage uses the scaled joint
    plate+offset posterior covariance (so the per-star reference-frame
    uncertainty is included); otherwise sigma_fit^2 * gram_inv leverage.
    """
    from .fitdata import _fit_design_rows, sigma_sys  # module-internal reuse

    ds = field.ds
    fit = field.fit
    ssys = sigma_sys(fit, ds)
    white2 = np.empty((int(rows.sum()), 2))
    lev2 = np.empty_like(white2)
    scatter = (ds.sigma_x[rows], ds.sigma_y[rows])
    if field.star_offsets is not None:
        so = field.star_offsets
        dr = _offset_design_rows(field, rows)
        for axis in range(2):
            white2[:, axis] = ssys[axis] ** 2 + scatter[axis] ** 2
            lev2[:, axis] = np.einsum("ij,jk,ik->i", dr[axis], so.cov, dr[axis])
        return white2, lev2
    dr = _fit_design_rows(fit, ds, rows)
    for axis in range(2):
        h = np.einsum("ij,jk,ik->i", dr[axis], fit.gram_inv[axis], dr[axis])
        white2[:, axis] = ssys[axis] ** 2 + scatter[axis] ** 2
        lev2[:, axis] = fit.sigma_fit[axis] ** 2 * h
    return white2, lev2


def sse_design(field: ScienceField, rows: np.ndarray, white2: np.ndarray):
    """Linear response of the target normal points to per-orbit SSE errors.

    A calibration error ``s_o = (d rho_A, d kappa_A)`` [deg] in orbit o moves
    every row of that orbit by ``J_i s_o`` (frozen_field_terms).  Reference
    rows enter the plate solve anchored at ``xi_gaia - terms``, so their
    data move by ``-J_r s_o`` and the joint plate+offset solution by
    ``cov A_r^T W (-J_r s_o)`` (GLS, rows whitened by ``sigma_w``; exact for
    the converged solve with fixed masks, verified against a re-solve in
    tests/test_sse_propagation.py at fixed sigma_w -- first-order propagation
    holds the noise model fixed; the production solve re-iterates sigma_w,
    a second-order-in-the-error-model effect that is not part of a calibration
    covariance).  A 1 mdeg SSE error moves rows by ~50 mas, ~99% of which the
    per-orbit plates absorb; D is the small non-absorbed remainder.  Target
    natural places move by the plate
    response at the target plus ``+J_t s_o`` directly.  The normal points
    are inverse-white-variance means, so the response is averaged with the
    same weights.

    Returns ``(D, orbits, t_orbit)``: D (2 m_np, 2 n_orb) [arcsec / deg] in
    xi.ravel() order x s = (o0 rho, o0 kappa, o1 rho, ...); ``orbits`` the
    ds.orbit indices of the columns, ``t_orbit`` their mean TDB jyear.
    Requires :class:`StarOffsets` (the production configuration).
    """
    from .fitdata import ss_jacobian

    ds, so = field.ds, field.star_offsets
    if so is None:
        raise ValueError("sse_design needs the joint plate+offset solve (StarOffsets)")
    ref = ds.use & (field.role == "ref")
    orbs = np.unique(ds.orbit[ref | rows])
    col = {o: k for k, o in enumerate(orbs)}
    n_col = 2 * orbs.size
    # reference side: whitened data perturbation per column -> parameter shift
    rx, ry = _offset_design_rows(field, ref)
    jr = ss_jacobian(ds, ref)  # (m_r, 2, 2) arcsec/deg
    o_r = np.array([col[o] for o in ds.orbit[ref]])
    sw_c = getattr(so, "sigma_w_cov", None)
    sw2 = (so.sigma_w if sw_c is None else sw_c) ** 2
    g = np.zeros((so.cov.shape[0], n_col))
    for a in (0, 1):
        c = 2 * o_r + a
        # sum_rows rx[r]^T * (-J_r[r, 0, a]) / sw_x^2  (+ y) into column c
        np.add.at(g.T, c, -(rx * (jr[:, 0, a] / sw2[0])[:, None]
                            + ry * (jr[:, 1, a] / sw2[1])[:, None]))
    dp = so.cov @ g  # (P, n_col)
    # target side
    idx = np.flatnonzero(rows)
    tx, ty = _offset_design_rows(field, rows)
    jt = ss_jacobian(ds, rows)
    o_t = ds.orbit[idx]
    np_orbits = np.unique(o_t)
    d = np.zeros((2 * np_orbits.size, n_col))
    for k, o in enumerate(np_orbits):
        sel = o_t == o
        w = 1.0 / white2[sel]
        wx, wy = w[:, 0] / w[:, 0].sum(), w[:, 1] / w[:, 1].sum()
        d[2 * k] = (tx[sel] * wx[:, None]).sum(0) @ dp
        d[2 * k + 1] = (ty[sel] * wy[:, None]).sum(0) @ dp
        for a in (0, 1):
            d[2 * k, 2 * col[o] + a] += (jt[sel, 0, a] * wx).sum()
            d[2 * k + 1, 2 * col[o] + a] += (jt[sel, 1, a] * wy).sum()
    t_orb = np.array([
        float(np.mean(refframe.jyear_tdb(Time(ds.time_mjd_utc[ds.orbit == o], format="mjd",
                                               scale="utc")))) for o in orbs])
    return d, orbs, t_orb


def sse_np_cov(field: ScienceField, rows: np.ndarray, white2: np.ndarray) -> np.ndarray:
    """(2 m_np, 2 m_np) [arcsec^2] normal-point covariance from the SSE
    calibration uncertainty: D Sigma D^T with Sigma the GP posterior
    covariance of the SSE offsets at the orbit epochs (FrozenModel.ss_cov;
    rho and kappa independent, each fully correlated in time through the GP).
    The plates absorb the rotation-like part through D automatically."""
    d, orbs, t_orb = sse_design(field, rows, white2)
    cs = field.model.ss_cov(t_orb)  # (2, n, n) deg^2
    n = orbs.size
    sig = np.zeros((2 * n, 2 * n))
    sig[0::2, 0::2] = cs[0]
    sig[1::2, 1::2] = cs[1]
    return d @ sig @ d.T


@dataclass
class NormalPoints:
    """Per-orbit normal points of one target (module docstring).

    One row per orbit: inverse-white-variance-weighted mean of the orbit's
    propagated exposures; ``sig`` [arcsec] carries the white part averaged
    down by the exposure count plus the plate-leverage part *once* (the plate
    is one shared parameter set per orbit -- treating the exposures as
    independent would overstate the information and miscalibrate chi^2).
    """

    time_mjd_utc: np.ndarray
    xi: np.ndarray  # (m, 2) ideal-frame natural place [arcsec]
    sig: np.ndarray  # (m, 2) 1-sigma [arcsec]
    ra_v1: np.ndarray
    dec_v1: np.ndarray
    roll_v3: np.ndarray
    fgs: np.ndarray
    is_f5nd: np.ndarray
    orbit_id: np.ndarray
    n_exp: np.ndarray
    #: full (2m, 2m) covariance [arcsec^2] in ``xi.ravel()`` order (x0, y0,
    #: x1, y1, ...), or None.  Present when the field carries
    #: :class:`StarOffsets`: normal points of different orbits are then
    #: *correlated* through the shared reference-star offsets (and x with y
    #: through the sky->ideal rotation) -- the reference-frame error does not
    #: average down across orbits and must enter the astrometric fit as a
    #: dense GLS covariance, not per-point sigmas.  ``sig`` = sqrt(diagonal).
    cov: np.ndarray | None = None
    #: (2m, P) weight-averaged joint [plates_x | plates_y | offsets] design
    #: rows in ``xi.ravel()`` order -- the B with ``cov = B @ StarOffsets.cov
    #: @ B.T + diag(white)`` -- or None without :class:`StarOffsets`.
    #: Consumed by the Octofitter export's covariance factorization (spec/09).
    design: np.ndarray | None = None
    #: (2m, 2m) SSE calibration part of ``cov`` [arcsec^2] when the model
    #: propagates it (FrozenModel.sse_propagate), else None.
    #: ``cov = B Sigma B^T + diag(white) + cov_sse``.
    cov_sse: np.ndarray | None = None


def target_normal_points(field: ScienceField, rows: np.ndarray | None = None) -> NormalPoints:
    """Collapse target exposures to per-orbit normal points (class docstring)."""
    ds = field.ds
    if rows is None:
        rows = field.role == "target"
    if getattr(field, "joint", None) is not None:
        if not np.array_equal(rows, field.role == "target"):
            raise ValueError("a joint plate solve provides normal points for the target rows only")
        return _joint_normal_points(field)
    idx = np.flatnonzero(rows)
    xi_h, eta_h, _, _ = propagate_rows(field, rows)
    white2, lev2 = _error_components(field, rows)
    obs = np.stack([xi_h, eta_h], axis=1)
    so = field.star_offsets
    if so is not None:
        drx, dry = _offset_design_rows(field, rows)
    brows, wvar = [], []  # per-normal-point averaged joint rows / white parts
    out = {k: [] for k in ("t", "xi", "sig", "rav", "decv", "roll", "fgs", "f5", "oid", "n")}
    for o in np.unique(ds.orbit[rows]):
        s = ds.orbit[idx] == o
        f5 = field.filter[idx][s] == "F5ND"
        if not (f5.all() or (~f5).all()):
            raise ValueError("mixed-filter target exposures within one orbit")
        w = 1.0 / white2[s]  # (n, 2) inverse white variance
        mean = (obs[s] * w).sum(axis=0) / w.sum(axis=0)
        # white part averages down; the leverage part is a common (fully
        # correlated) plate offset within the orbit, so the weighted mean
        # keeps its full (weight-averaged) variance
        if so is not None:
            # exact per-point leverage from the weight-averaged design row;
            # cross-point covariance assembled after the loop
            brows.append((drx[s] * (w[:, :1] / w[:, 0].sum())).sum(axis=0))
            brows.append((dry[s] * (w[:, 1:] / w[:, 1].sum())).sum(axis=0))
            wvar.extend(1.0 / w.sum(axis=0))
            var = np.zeros(2)  # placeholder; sig set from the covariance below
        else:
            var = 1.0 / w.sum(axis=0) + (lev2[s] * (w / w.sum(axis=0))).sum(axis=0)
        out["t"].append(ds.time_mjd_utc[idx][s].mean())
        out["xi"].append(mean)
        out["sig"].append(np.sqrt(var))
        out["rav"].append(field.ra_v1[idx][s][0])
        out["decv"].append(field.dec_v1[idx][s][0])
        out["roll"].append(field.roll_v3[idx][s][0])
        out["fgs"].append(ds.fgs[idx][s][0])
        out["f5"].append(bool(f5[0]))
        out["oid"].append(ds.orbit_id[idx][s][0])
        out["n"].append(int(s.sum()))
    cov_np = design_b = cov_sse = None
    if so is not None:
        design_b = np.vstack(brows)  # (2 m_np, P) in xi.ravel() order
        cov_np = design_b @ so.cov @ design_b.T
        cov_np[np.diag_indices_from(cov_np)] += np.asarray(wvar)
        if getattr(field.model, "sse_propagate", False):
            # SSE calibration uncertainty (sse_np_cov): a priced
            # calibration term inside the normal-point covariance, so the
            # astrometric fit, the gates and the export all see it
            cov_sse = sse_np_cov(field, rows, white2)
            cov_np = cov_np + cov_sse
        out["sig"] = list(np.sqrt(np.diagonal(cov_np)).reshape(-1, 2))
    elif getattr(field.model, "sse_propagate", False):
        raise ValueError("sse_propagate needs the joint plate+offset solve (StarOffsets)")
    return NormalPoints(
        time_mjd_utc=np.asarray(out["t"]),
        xi=np.asarray(out["xi"]),
        sig=np.asarray(out["sig"]),
        ra_v1=np.asarray(out["rav"]),
        dec_v1=np.asarray(out["decv"]),
        roll_v3=np.asarray(out["roll"]),
        fgs=np.asarray(out["fgs"], dtype=int),
        is_f5nd=np.asarray(out["f5"], dtype=bool),
        orbit_id=np.asarray(out["oid"]),
        n_exp=np.asarray(out["n"], dtype=int),
        cov=cov_np,
        design=design_b,
        cov_sse=cov_sse,
    )


def _joint_normal_points(field: ScienceField) -> NormalPoints:
    """Normal points of a field solved by :mod:`picklefgs.jointplates`.

    ``design`` stays None: its layout is that of the per-orbit plate solve.  The
    export reads the star-offset factorization from ``field.joint`` instead."""
    ds, jp = field.ds, field.joint
    first, t, n, f5 = [], [], [], []
    for o in jp.orbit_index:
        i = np.flatnonzero((ds.orbit == o) & (field.role == "target"))
        nd = field.filter[i] == ATTENUATOR_FILTER
        if nd.any() != nd.all():
            raise ValueError("mixed-filter target exposures within one orbit")
        first.append(i[0])
        t.append(ds.time_mjd_utc[i].mean())
        n.append(i.size)
        f5.append(bool(nd[0]))
    k = np.asarray(first)
    return NormalPoints(
        time_mjd_utc=np.asarray(t), xi=jp.xi, sig=np.sqrt(np.diagonal(jp.cov)).reshape(-1, 2),
        ra_v1=field.ra_v1[k], dec_v1=field.dec_v1[k], roll_v3=field.roll_v3[k],
        fgs=ds.fgs[k].astype(int), is_f5nd=np.asarray(f5), orbit_id=ds.orbit_id[k],
        n_exp=np.asarray(n, dtype=int), cov=jp.cov, cov_sse=jp.cov_sse)


def wedge_witness(field: ScienceField):
    """F5ND wedge from Gaia-anchored F5ND witness exposures (module docstring).

    Returns (wedge_mas[2], sigma_mas[2], per_exposure_mas[m, 2]): the mean
    ideal-frame offset (model prediction - Gaia natural place) over the wedge
    rows and its uncertainty.  sigma includes the standard error of the mean
    *and* the witness stars' star-level term (spec/06 §4) divided by the
    number of distinct witness stars -- with one witness star the wedge
    carries that star's full persistent-offset uncertainty.
    """
    rows = field.role == "wedge"
    if not rows.any():
        raise ValueError("field has no wedge-witness exposures")
    ds = field.ds
    xi_h, eta_h, _, _ = propagate_rows(field, rows)
    d = np.stack([xi_h - ds.xi[rows], eta_h - ds.eta[rows]], axis=1) / MAS  # mas
    w = d.mean(axis=0)
    se = d.std(axis=0, ddof=1) / np.sqrt(d.shape[0])
    # star-level term: mean over the frozen model's calibration proposals, one
    # persistent offset per witness star
    star_term = float(np.nanmean(field.model.sigma_star_arcsec)) / MAS
    n_stars = np.unique(ds.source_id[rows]).size
    sig = np.sqrt(se**2 + star_term**2 / n_stars)
    return w, sig, d


# --- 5-parameter astrometric fit ----------------------------------------------


@dataclass
class AstroFit:
    """Gauss-Newton astrometric solution for one science target.

    ``params`` = [ra_deg, dec_deg (at ``epoch_jyear``, TDB), parallax_mas,
    pmra_mas_yr (mu_alpha*), pmdec_mas_yr] (+ [wedge_x_mas, wedge_y_mas] when
    the wedge is fitted); ``cov`` on the scaled-parameter grid (mas of arc
    for the position entries, mas / mas/yr otherwise), priors included.
    ``res_mas`` = per-*normal-point* (xi, eta) residuals and ``n_exposures``
    the normal-point count (:func:`target_normal_points`); ``chi2red`` over
    2m - p dof.
    """

    params: np.ndarray
    cov: np.ndarray
    epoch_jyear: float
    wedge_fitted: bool
    res_mas: np.ndarray
    chi2red: float
    n_exposures: int
    param_names: tuple


def fit_target_astrometry(
    field: ScienceField,
    wedge: str = "fit",
    wedge_prior: tuple[np.ndarray, np.ndarray] | None = None,
    wedge_model=None,
    latcol_model=None,
    target_color: float | None = None,
    pm_prior: tuple[np.ndarray, np.ndarray] | None = None,
    epoch_jyear: float | None = None,
    rv_kms: float = 0.0,
    n_iter: int = 10,
    lock_assign: np.ndarray | None = None,
    lock_axes: list[tuple[int, ...]] | None = None,
    extra_np_cov: np.ndarray | None = None,
    ideal_drift: bool = False,
) -> AstroFit:
    """Fit position/PM/parallax (+ F5ND wedge) to the target (module docstring).

    Operates on per-orbit normal points (:func:`target_normal_points` --
    the plate error is common to an orbit's exposures, so exposures are not
    independent measurements).  When the field carries per-star reference
    nuisance offsets (:class:`StarOffsets`) the normal points come with a
    dense covariance (orbits correlated through the shared reference frame)
    and the fit is GLS-whitened by its Cholesky factor; chi2red is then the
    generalized chi-square.  The model is evaluated in the ideal FGS frame
    per orbit: ``sky_to_xy(natural_place(params at the Gaia epoch, t), attitude)
    [+ wedge]`` -- the exact forward chain used to anchor the references, so
    the recovered parallax is absolute (Gaia-frame).  The position parameters
    live at ``epoch_jyear`` (default: mean of the data epochs; parameterizing
    at the DR4 epoch 2017.5 would make position and PM ~99.9% correlated over
    a 2003-2005 arc) and are converted to the Gaia epoch inside the forward
    model by rigorous 3-D propagation.

    ``wedge``: "fit" (two free ideal-frame parameters on F5ND normal points),
    "none" (no wedge term), "prior" (fitted with the Gaussian
    ``wedge_prior`` = (mean_mas[2], sigma_mas[2]), e.g. from
    :func:`wedge_witness`), or "model" (the frozen cross-filter calibration:
    ``wedge_model`` is a :class:`picklefgs.crossfilter.WedgeModel` -- any
    object with ``.at(x_arcsec, y_arcsec) -> (mean_mas[2], sigma_mas[2])`` --
    evaluated at the target's mean detector position and applied as the
    Gaussian prior; spec/05 (f)).  ``pm_prior``: optional Gaussian prior
    (mean[2], sigma[2]) [mas/yr] for short-arc fields.  Priors enter as
    pseudo-observations and are included in the returned covariance.

    ``latcol_model`` + ``target_color`` (spec/05 (e)): apply the frozen
    lateral-color term on the target side.  A constant ideal-frame color
    displacement of the all-F5ND target rows is 100% degenerate with the
    wedge parameter, so the correction rides the wedge prior: mean shifted
    by ``latcol_model.at(target_color, f5nd=True)``, its calibration sigma
    (including the unmeasured F5ND-differential slope bound) added in
    quadrature.  Requires wedge "model"/"prior" (under "fit" the term is
    absorbed by the free wedge and the input would be silently ignored;
    under "none" there is no parameter to carry it) -- and the field should
    have been reduced with the matching reference-side correction
    (``reduce_field(color=..., color_pivot=latcol_model.pivot_mag,
    color_prior=latcol_model.color_prior())``) so both sides share the
    pivot.  ``target_color`` is the target's Gaia BP-RP.

    ``rv_kms``: the target's radial velocity at ``epoch_jyear``, carried
    (fixed, not fitted) through the 3-D propagation on both legs of the
    forward model -- the perspective-acceleration term, d(mu)/dt =
    2 mu v_r / b.  Measured to be tiny for realistic targets: <~ 0.01
    mas/yr^2 for typical targets (carry it when *comparing PM epochs*,
    spec/04 §4);
    only Kapteyn-like stars (mu ~ 8.6"/yr, RV ~ +245 km/s: ~1.1 mas/yr^2)
    move within an arc.

    ``lock_assign``: optional wrong-lock crossing assignment of the normal
    points (lock-state mixture; consumed by
    :mod:`picklefgs.lockstate`): int array aligned with
    :func:`target_normal_points` order, -1 = clean, k >= 0 = member of
    crossing cluster k.  Each cluster adds free constant ideal-frame offset
    parameters delta_k [mas] on its members -- the displaced FineLock
    crossing is exposure-constant and re-acquired to ~1.5 mas across years
    (measured, products/lock_priors.json), so one shared offset
    per cluster is the physical model and members keep their parallax/PM
    leverage through it.  ``lock_axes`` restricts which axes are displaced
    per cluster (e.g. ``[(0,)]`` = x only: the y datum stays clean-modeled;
    default both axes).  The offsets are flat-prior linear parameters here;
    the empirical crossing slab prior enters through the mixture posterior in
    :mod:`picklefgs.lockstate`, not this GLS.

    ``ideal_drift``: fit an ideal-frame linear drift of the target's normal
    points -- two free parameters [mas/yr], the displacement growing as
    ``(jyear_tdb - epoch_jyear)`` on each ideal axis (an ideal-frame per-axis
    constant + drift term: a per-field
    target-vs-reference differential drift, of order 0.5 mas/yr).  Identified only by a roll flip between epoch
    families -- on a single-roll-family field these columns are degenerate
    with PM and must stay off.  Unlike the sky frame (where const + linear
    IS position + PM), an ideal-frame drift is NOT absorbed by the 5-param
    model; fitting it removes the dpi = -0.42 mas per mas/yr
    aliasing instead of inheriting it.

    ``extra_np_cov``: optional (2m, 2m) addition [arcsec^2] to the
    normal-point covariance, in ``xi.ravel()`` order (x0, y0, x1, y1, ...) --
    priced target-side systematic terms the reduction cannot see, e.g.
    per-roll-family displacement blocks on two-phase-group geometries
    (roll family <-> parallax phase 1:1: a family-coherent sub-slab
    displacement aliases into parallax, so its scale must ride the stated
    covariance; measured on the Pleiades shared field).  When the field carries no
    :class:`StarOffsets` dense covariance the per-point sigmas are promoted
    to a diagonal and the fit switches to the GLS path.
    """
    ds = field.ds
    rows = field.role == "target"
    if not rows.any():
        raise ValueError("field has no target rows")
    names = np.unique(ds.target_id[rows])
    if names.size > 1:
        raise ValueError(f"multiple targets in field: {names}; fit one at a time")

    np_ = target_normal_points(field, rows)
    m = np_.time_mjd_utc.size
    t = Time(np_.time_mjd_utc, format="mjd", scale="utc")
    jy = refframe.jyear_tdb(t)
    if epoch_jyear is None:
        epoch_jyear = float(np.mean(jy))
    is_f5 = np_.is_f5nd
    if wedge == "model":
        if wedge_model is None:
            raise ValueError("wedge='model' needs wedge_model")
        wedge_prior = wedge_model.at(
            float(np.mean(ds.x[rows])), float(np.mean(ds.y[rows]))
        )
        wedge = "prior"
    fit_wedge = wedge in ("fit", "prior")
    if wedge == "prior" and wedge_prior is None:
        raise ValueError("wedge='prior' needs wedge_prior")
    if latcol_model is not None:
        if wedge != "prior":
            raise ValueError(
                "latcol_model rides the wedge prior: use wedge='model'/'prior'"
            )
        if target_color is None or not np.isfinite(target_color):
            raise ValueError("latcol_model needs a finite target_color (Gaia BP-RP)")
        lc_mu, lc_sig = latcol_model.at(float(target_color), f5nd=True)
        wedge_prior = (
            np.asarray(wedge_prior[0], float) + lc_mu,
            np.hypot(np.asarray(wedge_prior[1], float), lc_sig),
        )

    # wrong-lock crossing clusters (docstring): shared constant offsets
    n_base = 7 if fit_wedge else 5
    lock_cols: list[tuple[int, int, int]] = []  # (cluster, axis, param index)
    lock_members: list[np.ndarray] = []
    if lock_assign is not None:
        lock_assign = np.asarray(lock_assign, dtype=int)
        if lock_assign.size != m:
            raise ValueError(f"lock_assign has {lock_assign.size} entries for {m} normal points")
        n_clusters = int(lock_assign.max()) + 1 if (lock_assign >= 0).any() else 0
        if lock_axes is None:
            lock_axes = [(0, 1)] * n_clusters
        if len(lock_axes) != n_clusters:
            raise ValueError("lock_axes length != number of clusters in lock_assign")
        j = n_base
        for c in range(n_clusters):
            mem = lock_assign == c
            if not mem.any():
                raise ValueError(f"lock cluster {c} has no members")
            lock_members.append(mem)
            for a in lock_axes[c]:
                lock_cols.append((c, int(a), j))
                j += 1
    n_lock = len(lock_cols)

    # ideal-frame linear drift (docstring): time-linear about epoch_jyear,
    # so the drift parameters are decorrelated from the position/const terms
    n_drift = 2 if ideal_drift else 0
    j_drift = n_base + n_lock
    tdr = np.asarray(jy, float) - epoch_jyear  # yr

    def model_xy(p):
        """Ideal-frame model positions (m, 2) [arcsec] for parameter vector p.

        p = [ra_deg, dec_deg (at epoch_jyear), parallax_mas, pmra_mas_yr,
        pmdec_mas_yr(, wedge_x_mas, wedge_y_mas)].  The catalog entry is
        expressed at the Gaia epoch by inverse 3-D propagation, then run
        through the reference anchoring chain.  Earth-center observer: the
        ~7000 km HST offset moves natural places < 0.02 mas even at 300 mas
        parallax (the references were anchored *with* the HST offset; the
        approximation lives only on the target side).
        """
        back = refframe.propagate_astrometry(
            p[0], p[1], p[2], p[3], p[4], rv_kms,
            epoch_from=epoch_jyear, epoch_to=refframe.GAIA_EPOCH,
        )
        cat = {
            "ra": np.atleast_1d(back["ra_deg"]),
            "dec": np.atleast_1d(back["dec_deg"]),
            "parallax": np.atleast_1d(back["parallax_mas"]),
            "pmra": np.atleast_1d(back["pmra_mas_yr"]),
            "pmdec": np.atleast_1d(back["pmdec_mas_yr"]),
            "radial_velocity": np.atleast_1d(back["rv_km_s"]),
        }
        out = np.empty((m, 2))
        for i in range(m):
            ra_n, dec_n = natural_place(cat, t[i])
            x, y = dva.sky_to_xy(
                ra_n, dec_n, float(np_.ra_v1[i]), float(np_.dec_v1[i]),
                float(np_.roll_v3[i]), int(np_.fgs[i]),
            )
            out[i] = x[0], y[0]
        if fit_wedge:
            out[is_f5, 0] += p[5] * MAS
            out[is_f5, 1] += p[6] * MAS
        for c, a, j in lock_cols:
            out[lock_members[c], a] += p[j] * MAS
        if ideal_drift:
            out[:, 0] += p[j_drift] * MAS * tdr
            out[:, 1] += p[j_drift + 1] * MAS * tdr
        return out

    # initial guess: mean observed direction mapped to sky
    ra_i, dec_i = dva.xy_to_sky(
        float(np.mean(np_.xi[:, 0])), float(np.mean(np_.xi[:, 1])),
        float(np_.ra_v1[0]), float(np_.dec_v1[0]), float(np_.roll_v3[0]), int(np_.fgs[0]),
    )
    p = np.zeros(n_base + n_lock + n_drift)
    p[0], p[1], p[2] = float(ra_i), float(dec_i), 1.0

    obs = np_.xi
    sig = np_.sig
    cov_np = np_.cov
    if extra_np_cov is not None:
        e = np.asarray(extra_np_cov, dtype=float)
        if e.shape != (2 * m, 2 * m):
            raise ValueError(f"extra_np_cov shape {e.shape} != {(2 * m, 2 * m)}")
        cov_np = (np.diag((sig**2).ravel()) if cov_np is None else cov_np) + e
    if cov_np is not None:
        # dense normal-point covariance (StarOffsets reference-frame terms
        # correlate the orbits): GLS whitening by the Cholesky factor, in the
        # same xi.ravel() ordering the covariance was assembled in
        chol = np.linalg.cholesky(cov_np)

        def _whiten(v):  # (m, 2) residual-like -> (2m,) whitened
            return solve_triangular(chol, v.ravel(), lower=True)

    else:

        def _whiten(v):
            return (v / sig).ravel()

    cosd = np.cos(np.radians(p[1]))
    # scaled parameters: one scaled unit = 1 mas of arc in position, 1 mas
    # parallax, 1 mas/yr PM, 1 mas wedge -- the Jacobian, update, and
    # covariance all live on this scale (finite differences of one unit)
    steps = np.array(
        [MAS / 3600.0 / cosd, MAS / 3600.0, 1.0, 1.0, 1.0]
        + ([1.0, 1.0] if fit_wedge else [])
        + [1.0] * n_lock
        + [1.0] * n_drift
    )

    prior_rows = []
    if pm_prior is not None:
        mu, s = pm_prior
        prior_rows.append(("pm", np.asarray(mu, float), np.asarray(s, float)))
    if wedge == "prior":
        mu, s = wedge_prior
        prior_rows.append(("wedge", np.asarray(mu, float), np.asarray(s, float)))

    n_par = p.size
    for _ in range(n_iter):
        f0 = model_xy(p)
        r = _whiten(obs - f0)
        jac = np.empty((2 * m, n_par))
        for k in range(n_par):
            dp = np.zeros(n_par)
            dp[k] = steps[k]
            jac[:, k] = _whiten(model_xy(p + dp) - f0)  # per scaled unit
        rows_j, rows_r = [jac], [r]
        # prior pseudo-rows (pm and wedge parameters have scaled step 1, so
        # natural and scaled units coincide)
        for kind, mu, s in prior_rows:
            pr = np.zeros((2, n_par))
            if kind == "pm":
                pr[0, 3], pr[1, 4] = 1.0 / s[0], 1.0 / s[1]
                rr = (mu - p[3:5]) / s
            else:
                pr[0, 5], pr[1, 6] = 1.0 / s[0], 1.0 / s[1]
                rr = (mu - p[5:7]) / s
            rows_j.append(pr)
            rows_r.append(rr)
        J = np.vstack(rows_j)
        R = np.concatenate(rows_r)
        du, *_ = np.linalg.lstsq(J, R, rcond=None)
        p = p + du * steps
        if np.max(np.abs(du)) < 1e-6:  # sub-nano-arcsec step: converged
            break

    f0 = model_xy(p)
    res = (obs - f0) / MAS
    r = _whiten(obs - f0)
    # the priors (cross-filter wedge, ...) are data as well: two numbers each
    dof = 2 * m + 2 * len(prior_rows) - n_par
    pull = sum(float(np.sum(((mu - (p[3:5] if kind == "pm" else p[5:7])) / s) ** 2)) for kind, mu, s in prior_rows)
    chi2red = float((np.sum(r**2) + pull) / dof) if dof > 0 else np.nan
    # covariance on the scaled-parameter grid (mas / mas/yr), priors included
    _, sv, vt = np.linalg.svd(J, full_matrices=True)
    sv = np.concatenate([sv, np.zeros(n_par - sv.size)])
    # directions the data do not measure (two epochs, say) get a huge error, not none
    var = np.where(sv > 1e-8 * sv.max(), 1.0 / np.maximum(sv, 1e-300) ** 2, UNMEASURED_MAS**2)
    cov = (vt.T * var) @ vt

    names_t = (
        ("ra_deg", "dec_deg", "parallax_mas", "pmra_mas_yr", "pmdec_mas_yr")
        + (("wedge_x_mas", "wedge_y_mas") if fit_wedge else ())
        + tuple(f"lock{c}_d{'xy'[a]}_mas" for c, a, _ in lock_cols)
        + (("drift_x_mas_yr", "drift_y_mas_yr") if ideal_drift else ())
    )
    return AstroFit(
        params=p,
        cov=cov,
        epoch_jyear=epoch_jyear,
        wedge_fitted=fit_wedge,
        res_mas=res,
        chi2red=chi2red,
        n_exposures=m,
        param_names=names_t,
    )
