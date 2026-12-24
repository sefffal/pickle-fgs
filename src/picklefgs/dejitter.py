"""Guide-star telemetry -- flag decode, tracking masks, and
per-exposure guider jitter series (spec/05 (a)).

While the astrometer FGS measures a target, the two guiding FGSs track their
guide stars in FineLock at 40 Hz; their measured positions witness the
spacecraft pointing state (translation from the dominant guide star, roll
from the roll star, DHB p.113).  This module extracts those series aligned to
the astrometer's FineLock window, the raw material for the dejitter and
physical drift models.

Flag-word bit decode (empirical; spec/01 §4)
--------------------------------------------
The 32-bit FLAGS words were decoded by matching the time-ordered word
sequence of astrometer acquisitions against the DHB Table 2.3 state ladder
(slew -> spiral search -> CoarseTrack -> CT+DataValid -> WalkDown ->
FineLock+DataValid), measured on proposal 8469 (FGS1r, Dec 2000) and the
1993-era products (FGS3 astrometer):

======  ============  =====================================================
bit     mask          meaning (DHB p.19 flag)
======  ============  =====================================================
29      0x20000000    SP  star presence
28      0x10000000    DV  DataValid (CoarseTrack or FineLock succeeded)
27      0x08000000    (unidentified; transiently set during the CT+DV phase)
25      0x02000000    SR  spiral search
24      0x01000000    CT  CoarseTrack
23      0x00800000    FL  FineLock (with DV=0: WalkDown)
22      0x00400000    SSM IFOV slew under SSM/486 control
19      0x00080000    PCS spacecraft guided by >=1 FGS (products after
                      ~Nov 2000 only, DHB p.18 -- *not* an FGS-unit bit)
======  ============  =====================================================

The observation that "bit 19 differs between FGS1R and
FGS3" resolves as follows: the FGS1r words come from 2000-era products (PCS flag present), the
FGS3 words from 1993-era products (PCS flag absent).  A guider tracking its
guide star therefore shows FL|DV|SP (+PCS in post-2000 products) -- exactly
the DHB p.19 description -- and :func:`tracking_mask` tests those three bits,
era-independently.  The whole-word astrometer match in
:data:`picklefgs.io.FINELOCK_DV_WORDS` stays as-is (oracle-validated).

DGESTAR (which guiding FGS holds the *dominant* guide star, DHB p.21) lives
in the ``_cvt.dmh`` support files, which the MAST products lack;
the dominant/roll distinction is left to regression
diagnostics for now.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry, io
from .crossmatch import MIN_FINELOCK

__all__ = [
    "FLAG_SP",
    "FLAG_DV",
    "FLAG_SR",
    "FLAG_CT",
    "FLAG_FL",
    "FLAG_SSM",
    "FLAG_PCS",
    "TRACKING_BITS",
    "GuiderMedian",
    "GuiderOffsets",
    "SampleSeries",
    "tracking_mask",
    "exposure_guider_medians",
    "exposure_sample_series",
    "guider_table",
    "align_guider_offsets",
    "detrend_per_orbit",
    "detrend_linear",
    "lag1_autocorr",
    "sample_dejitter_fit",
    "sample_dejitter_medians",
]

FLAG_SP = 1 << 29
FLAG_DV = 1 << 28
FLAG_SR = 1 << 25
FLAG_CT = 1 << 24
FLAG_FL = 1 << 23
FLAG_SSM = 1 << 22
FLAG_PCS = 1 << 19

#: A star is tracked in FineLock when FL, DV and SP are all set (module
#: docstring); PCS is deliberately excluded (absent from pre-Nov-2000
#: products, and dropping it during a gyro-recentering event is itself
#: interesting -- but the guider is still tracking).
TRACKING_BITS = FLAG_FL | FLAG_DV | FLAG_SP


def tracking_mask(f: io.FgsFile) -> np.ndarray:
    """True at 40 Hz samples where ``f`` tracks a star in FineLock.

    Bit-level test FL & DV & SP (module docstring) -- valid for guider files
    of either product era, unlike the astrometer's oracle-validated
    whole-word match (:meth:`picklefgs.io.FgsFile.finelock_dv_mask`).
    Raw fill/end sentinels in the FLAGS channel are excluded.
    """
    w = f.flags_40hz()
    ok = (w != io.FILL_SENTINEL) & (w != io.END_OF_DATA_SENTINEL) & (w >= 0)
    return ok & ((w & TRACKING_BITS) == TRACKING_BITS)


@dataclass(frozen=True)
class GuiderMedian:
    """One guider's FineLock median over the astrometer's tracking window."""

    fgs: int
    x_arcsec: float  # median object-space position (spec/02, distorted frame)
    y_arcsec: float
    mad_x_arcsec: float  # raw median absolute deviation of the samples
    mad_y_arcsec: float
    n: int  # samples in the median


def _time_aligned(g: io.FgsFile, ast: io.FgsFile) -> bool:
    """Same 40 Hz sample grid (the delivered products cut all three FGS files
    to identical intervals, EN calfgsA item 4; verified on 8469 + 1993 era)."""
    return g.n_samples == ast.n_samples and (
        abs(g.time_sec[0] - ast.time_sec[0]) < 1e-3
    )


def exposure_guider_medians(
    obs: io.FgsObservation, min_samples: int = MIN_FINELOCK
) -> dict[int, GuiderMedian]:
    """Guider medians over the astrometer's FineLock+DataValid window.

    For each guiding FGS of ``obs``, the median measured guide-star position
    over the samples where the astrometer tracks in FineLock *and* the guider
    tracks (:func:`tracking_mask`) *and* the guider telemetry is sentinel-free
    -- i.e. the same window as the astrometer position median of
    :func:`picklefgs.crossmatch.finelock_median`, so the two are directly
    comparable per exposure.  Guiders with fewer than ``min_samples`` usable
    samples (or a mismatched sample grid) are omitted from the result.
    """
    ast = obs.astrometer
    window = ast.finelock_dv_mask()
    out: dict[int, GuiderMedian] = {}
    if int(window.sum()) < min_samples:
        return out
    for g in obs.guiders:
        if not _time_aligned(g, ast):
            continue
        m = window & tracking_mask(g) & g.valid_mask()
        if int(m.sum()) < min_samples:
            continue
        x, y = geometry.ss_to_xy(g.ssenca[m], g.ssencb[m], g.fgs_no)
        ok = np.isfinite(x) & np.isfinite(y)
        if int(ok.sum()) < min_samples:
            continue
        x, y = x[ok], y[ok]
        xm, ym = float(np.median(x)), float(np.median(y))
        out[g.fgs_no] = GuiderMedian(
            fgs=g.fgs_no,
            x_arcsec=xm,
            y_arcsec=ym,
            mad_x_arcsec=float(np.median(np.abs(x - xm))),
            mad_y_arcsec=float(np.median(np.abs(y - ym))),
            n=int(ok.sum()),
        )
    return out


@dataclass(frozen=True)
class SampleSeries:
    """Joint 40 Hz FineLock sample series of one exposure (spec/05 (a)).

    Rows are the astrometer's FineLock+DataValid samples with finite
    object-space positions, time-ordered.  ``gx``/``gy[:, j]`` hold guider
    ``units[j]``'s position at the same 40 Hz samples, NaN where that guider
    is not tracking (or its telemetry is invalid).  All positions are
    object-space arcsec (spec/02), each unit in its own pickle region of the
    common V1-referenced frame -- so like-named axes are nominally parallel
    across units.
    """

    rootname: str
    t_sec: np.ndarray  # seconds since the first window sample
    ast_x: np.ndarray
    ast_y: np.ndarray
    units: tuple[int, ...]
    gx: np.ndarray  # (n, n_units)
    gy: np.ndarray

    def __len__(self) -> int:
        return self.t_sec.size

    def complete_rows(self) -> np.ndarray:
        """Rows where every guider unit tracks (all columns finite)."""
        return np.all(np.isfinite(self.gx), axis=1) & np.all(
            np.isfinite(self.gy), axis=1
        )


def exposure_sample_series(
    obs: io.FgsObservation, min_samples: int = MIN_FINELOCK
) -> SampleSeries | None:
    """Per-sample (40 Hz) astrometer + guider positions over the astrometer's
    FineLock+DataValid window.

    The sample-level counterpart of :func:`exposure_guider_medians`: rows are
    the astrometer's usable window samples; each aligned guider contributes a
    column pair, NaN outside its own tracking/valid samples.  Guiders with
    fewer than ``min_samples`` usable in-window samples (or a mismatched
    sample grid) are omitted; ``None`` if the astrometer window itself is
    unusable.
    """
    ast = obs.astrometer
    window = ast.finelock_dv_mask()
    if int(window.sum()) < min_samples:
        return None
    ax, ay = geometry.ss_to_xy(ast.ssenca[window], ast.ssencb[window], ast.fgs_no)
    ok = np.isfinite(ax) & np.isfinite(ay)
    if int(ok.sum()) < min_samples:
        return None
    idx = np.flatnonzero(window)[ok]
    t = ast.time_sec[idx]
    cols: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for g in obs.guiders:
        if not _time_aligned(g, ast):
            continue
        m = (tracking_mask(g) & g.valid_mask())[idx]
        gx = np.full(idx.size, np.nan)
        gy = np.full(idx.size, np.nan)
        if m.any():
            x, y = geometry.ss_to_xy(g.ssenca[idx[m]], g.ssencb[idx[m]], g.fgs_no)
            gx[m], gy[m] = x, y
        good = np.isfinite(gx) & np.isfinite(gy)
        if int(good.sum()) >= min_samples:
            cols[g.fgs_no] = (np.where(good, gx, np.nan), np.where(good, gy, np.nan))
    units = tuple(sorted(cols))
    gx = (
        np.column_stack([cols[u][0] for u in units])
        if units
        else np.empty((idx.size, 0))
    )
    gy = (
        np.column_stack([cols[u][1] for u in units])
        if units
        else np.empty((idx.size, 0))
    )
    return SampleSeries(
        rootname=obs.rootname,
        t_sec=t - t[0],
        ast_x=ax[ok],
        ast_y=ay[ok],
        units=units,
        gx=gx,
        gy=gy,
    )


def guider_table(
    raw_dir: str | Path, min_samples: int = MIN_FINELOCK
) -> dict[str, dict[int, GuiderMedian]]:
    """Per-exposure guider medians for every observation under ``raw_dir``.

    ``raw_dir`` holds one folder per rootname (MAST layout, as in
    :func:`picklefgs.crossmatch.crossmatch_directory`).  Returns
    rootname -> {guider FGS unit -> :class:`GuiderMedian`}; observations
    whose astrometer window is unusable map to an empty dict.
    """
    raw_dir = Path(raw_dir)
    out: dict[str, dict[int, GuiderMedian]] = {}
    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        obs = io.read_observation(sub)
        out[obs.rootname] = exposure_guider_medians(obs, min_samples)
    return out


@dataclass
class GuiderOffsets:
    """Guider medians aligned to a fit dataset's exposure rows.

    ``x/y/mad_x/mad_y[i, j]`` are guider ``units[j]``'s median position (and
    sample MAD) for exposure row ``i`` [arcsec], NaN where that guider has no
    usable median; ``n`` the sample counts (0 where missing).
    """

    units: tuple[int, ...]
    x: np.ndarray
    y: np.ndarray
    mad_x: np.ndarray
    mad_y: np.ndarray
    n: np.ndarray


def align_guider_offsets(
    rootnames: np.ndarray, table: dict[str, dict[int, GuiderMedian]]
) -> GuiderOffsets:
    """Arrange a :func:`guider_table` into arrays aligned with ``rootnames``
    (e.g. ``FitDataset.rootname``), one column per guider unit seen."""
    units = tuple(sorted({u for meds in table.values() for u in meds}))
    n_rows, n_u = len(rootnames), len(units)
    x = np.full((n_rows, n_u), np.nan)
    y = np.full((n_rows, n_u), np.nan)
    mx = np.full((n_rows, n_u), np.nan)
    my = np.full((n_rows, n_u), np.nan)
    cnt = np.zeros((n_rows, n_u), dtype=np.int32)
    for i, root in enumerate(rootnames):
        for j, u in enumerate(units):
            med = table.get(str(root), {}).get(u)
            if med is not None:
                x[i, j], y[i, j] = med.x_arcsec, med.y_arcsec
                mx[i, j], my[i, j] = med.mad_x_arcsec, med.mad_y_arcsec
                cnt[i, j] = med.n
    return GuiderOffsets(units=units, x=x, y=y, mad_x=mx, mad_y=my, n=cnt)


def detrend_per_orbit(
    values: np.ndarray,
    t_mjd: np.ndarray,
    orbit: np.ndarray,
    mask: np.ndarray,
    order: int = 2,
) -> np.ndarray:
    """Remove a per-orbit polynomial in time from ``values``.

    Fits and subtracts a degree-``order`` polynomial of exposure time within
    each orbit over the masked, finite rows -- the component of a guider
    series that per-orbit plate+drift terms of the same order would absorb
    anyway (spec/03 §5); what survives is the "white" jitter a dejitter model
    must explain.  ``order=0`` is a per-orbit demean.  Returns an array like
    ``values`` with NaN outside ``mask``/finite rows; orbits with fewer than
    ``order + 2`` usable rows are demeaned only.
    """
    out = np.full(values.shape, np.nan)
    rows_ok = mask & np.isfinite(values)
    for o in np.unique(orbit[rows_ok]):
        rows = rows_ok & (orbit == o)
        t = t_mjd[rows]
        v = values[rows]
        k = order if v.size >= order + 2 else 0
        # centered, day->minute scaled time keeps the Vandermonde well-conditioned
        tc = (t - t.mean()) * (24.0 * 60.0) / 20.0
        coef, *_ = np.linalg.lstsq(np.vander(tc, k + 1), v, rcond=None)
        out[rows] = v - np.vander(tc, k + 1) @ coef
    return out


def lag1_autocorr(
    res: np.ndarray, t_mjd: np.ndarray, orbit: np.ndarray, mask: np.ndarray,
    min_pairs: int = 5,
) -> float:
    """Mean per-orbit lag-1 autocorrelation of time-ordered residuals.

    Pearson correlation of consecutive (in time) masked residuals within each
    orbit, averaged over orbits with at least ``min_pairs`` pairs -- the
    intra-orbit drift statistic.  NaN if
    no orbit qualifies.
    """
    rs = []
    rows_ok = mask & np.isfinite(res)
    for o in np.unique(orbit[rows_ok]):
        rows = rows_ok & (orbit == o)
        r = res[rows][np.argsort(t_mjd[rows], kind="stable")]
        if r.size < min_pairs + 1:
            continue
        a, b = r[:-1], r[1:]
        sa, sb = a.std(), b.std()
        if sa > 0 and sb > 0:
            rs.append(float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))
    return float(np.mean(rs)) if rs else float("nan")


def detrend_linear(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``v`` minus its least-squares line in ``t`` over the finite rows.

    NaN rows stay NaN; fewer than 3 finite rows are demeaned only.  The
    within-exposure analogue of :func:`detrend_per_orbit`: a per-exposure
    line is exactly the information the exposure median (plus the per-orbit
    drift terms) already carries, so what survives is the sub-exposure-
    granularity structure spec/05 (a) sample-level dejitter is after.
    """
    v = np.asarray(v, dtype=float)
    out = np.full(v.shape, np.nan)
    m = np.isfinite(v) & np.isfinite(t)
    n = int(m.sum())
    if n == 0:
        return out
    if n < 3:
        out[m] = v[m] - v[m].mean()
        return out
    tc = t[m] - t[m].mean()
    a = np.column_stack([np.ones(n), tc])
    coef, *_ = np.linalg.lstsq(a, v[m], rcond=None)
    out[m] = v[m] - a @ coef
    return out


def _detrended_design(series: SampleSeries):
    """Complete-guider rows of ``series`` with per-exposure linear detrend.

    Returns ``(rows, p, a)``: the complete-rows mask, the detrended guider
    predictor matrix (columns ``[gx_u, gy_u]`` per unit, ascending unit) and
    the detrended astrometer axes (n, 2), all over the complete rows only --
    the shared design of :func:`sample_dejitter_fit` and
    :func:`sample_dejitter_medians`.
    """
    rows = series.complete_rows()
    t = series.t_sec[rows]
    cols = []
    for j in range(len(series.units)):
        cols.append(detrend_linear(t, series.gx[rows, j]))
        cols.append(detrend_linear(t, series.gy[rows, j]))
    p = np.column_stack(cols) if cols else np.empty((t.size, 0))
    a = np.column_stack(
        [detrend_linear(t, series.ast_x[rows]), detrend_linear(t, series.ast_y[rows])]
    )
    return rows, p, a


def sample_dejitter_fit(
    series_list: list[SampleSeries], min_samples: int = MIN_FINELOCK
):
    """Pooled per-axis OLS of the astrometer's sub-exposure sample motion on
    the guiders' (spec/05 (a), sample-level dejitter).

    Within each exposure the astrometer axes and all guider columns are
    linearly detrended in time over the rows where every guider tracks
    (:func:`_detrended_design`) -- exposure-level offsets and linear drift
    are removed, so the coefficients measure strictly sub-exposure-median
    coherence.  The normal equations are pooled over exposures and solved per
    astrometer axis.

    All series must expose the same guider ``units``; series with fewer than
    ``min_samples`` complete rows are skipped (counted in ``stats``).
    Returns ``(beta, stats)``: ``beta[axis]`` over predictor columns
    ``[gx_u1, gy_u1, gx_u2, gy_u2, ...]`` (dimensionless), and a stats dict
    with pooled counts, per-axis astrometer detrended sample rms [arcsec],
    per-column predictor rms, and per-axis fraction of pooled sample
    variance explained.
    """
    used = [s for s in series_list if int(s.complete_rows().sum()) >= min_samples]
    if not used:
        raise ValueError("no series with enough complete rows")
    units = used[0].units
    if any(s.units != units for s in used):
        raise ValueError("series expose different guider units")
    k = 2 * len(units)
    ptp = np.zeros((k, k))
    pta = np.zeros((k, 2))
    ata = np.zeros(2)
    n = 0
    for s in used:
        _, p, a = _detrended_design(s)
        ptp += p.T @ p
        pta += p.T @ a
        ata += np.sum(a**2, axis=0)
        n += p.shape[0]
    beta, *_ = np.linalg.lstsq(ptp, pta, rcond=None)
    beta = beta.T  # (2, k): per astrometer axis
    ssr = ata - np.einsum("ak,ka->a", beta, pta)
    stats = {
        "n_samples": n,
        "n_exposures": len(used),
        "n_skipped": len(series_list) - len(used),
        "ast_rms": np.sqrt(ata / n),
        "pred_rms": np.sqrt(np.diag(ptp) / n),
        "var_explained": 1.0 - ssr / ata,
    }
    return beta, stats


def sample_dejitter_medians(
    series: SampleSeries, beta: np.ndarray, min_samples: int = MIN_FINELOCK
) -> tuple[float, float, int] | None:
    """Exposure medians of the astrometer samples after subtracting the
    sample-level guider prediction ``beta`` (:func:`sample_dejitter_fit`).

    Evaluated over the complete-guider rows: the raw astrometer samples keep
    their exposure-level position (the predictors are detrended, so the
    correction is mean-free by construction); the median can only change
    through the removal of guider-witnessed sub-exposure jitter.  ``None``
    if fewer than ``min_samples`` complete rows.  Returns
    ``(x_median, y_median, n_rows)`` [arcsec].
    """
    rows, p, _ = _detrended_design(series)
    if int(rows.sum()) < min_samples:
        return None
    cx = series.ast_x[rows] - p @ beta[0]
    cy = series.ast_y[rows] - p @ beta[1]
    return float(np.median(cx)), float(np.median(cy)), int(rows.sum())
