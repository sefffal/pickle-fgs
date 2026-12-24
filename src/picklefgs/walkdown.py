"""K1/WalkDown S-curve centroid-shift correction (spec/05 (d)).

The FineLock servo locks where its Fine Error Signal reads null, but
PMT-pair sensitivity mismatch makes that achieved null differ from the true
interferometric fringe null.  calfgsA estimates the offset from the
telemetry itself (output_table.f:1784-1830):

    frac      = (PMT_A - PMT_B) / (PMT_A + PMT_B)      per axis
    shift     = (frac_finelock - frac_walkdown) * K1   [arcsec]

where ``frac_walkdown`` is the far-from-null plateau value (the pure
PMT-imbalance a.k.a. DIFF/SUM -- off the fringe the interference term
vanishes) and K1 is the inverse S-curve slope [arcsec per unit fractional
signal].  calfgsA takes K1 from static per-FGS lookup tables with known
hazards (spec/05 (d): FGS1r's own table never read, FGS1 table
non-monotonic, FGS2 table empty); pickle-fgs instead fits the slope from
each exposure's *own* WalkDown approach in object space, keeping the table
values only as a plausibility gate/cross-check (:data:`K1_PLAUSIBLE`).

Sign convention: we fit the *signed* slope s = dFES/dx [1/arcsec] near the
null and report ``shift = (frac_fl - frac_wd) / s`` = the local-linear
estimate of (achieved lock position - true fringe null) along that axis, so
``corrected position = measured median - shift``.  (calfgsA's table K1 is a
positive magnitude and the apply-side sign lives in calfgsB, which we do
not have; our convention is self-consistent and the acceptance test checks
the sign empirically against fit residuals.)

Background: PMT counts are dark-subtracted before any fraction is formed
(calfgsA instead inflates K1 by the equivalent factor, get_k1s.f:99-107 --
algebraically the same to first order).  The slew phase cannot supply the
dark measurement here: on proposal 8469 the star is already inside the IFOV
during the slew samples (measured PMT means 100x dark).  We use calfgsA's
per-FGS defaults (output_table.f:1763-1776); for the bright OFAD stars the
background term is a <2 % effect on the fractions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry, io
from .crossmatch import MIN_FINELOCK
from .dejitter import FLAG_DV, FLAG_FL

__all__ = [
    "BACKGROUND_DEFAULTS",
    "K1_PLAUSIBLE",
    "SLOPE_WINDOW",
    "slope_window",
    "WalkdownShift",
    "WalkdownTable",
    "walkdown_mask",
    "exposure_walkdown_shift",
    "walkdown_table",
    "align_walkdown",
    "fill_slopes",
]

#: Per-FGS default dark counts per 25 ms sample (PMTXA, PMTXB, PMTYA, PMTYB),
#: calfgsA output_table.f:1763-1776 (FGS1 values; 4.0 for the others).
BACKGROUND_DEFAULTS: dict[int, tuple[float, float, float, float]] = {
    1: (3.6233, 1.5657, 3.6579, 5.8926),
    2: (4.0, 4.0, 4.0, 4.0),
    3: (4.0, 4.0, 4.0, 4.0),
}

#: Plausible |K1| = |1/slope| range [arcsec/frac]. The delivered calfgsA
#: tables span 0.019-0.044 (k1s_fgs1.post_sm, k1s_fgs1r.post_sm2,
#: k1s_fgs3.*); gate fitted slopes to 2.5x around that.
K1_PLAUSIBLE = (0.008, 0.12)

#: Fit the S-curve slope over samples with |axis offset from lock| in this
#: window [arcsec], **per FGS unit**: outside the servo-dither cluster at the
#: lock point, inside the quasi-linear region before the S-curve lobe peaks.
#: The window is a property of the unit's S-curve, which differs between units
#: (FGS3's are the degraded ones, spec/05 (a)) — a window that reaches past
#: the lobe peak biases the fitted slope low, i.e. |K1| high, and inflates
#: every WalkDown shift derived from it.
#:
#: Measured by refitting whole archives at a ladder of
#: outer edges and watching where median |K1| = |1/slope| leaves its plateau
#: (inner edge fixed at 3 mas; per-exposure fits, plausibility-gated):
#:
#: | outer [mas] | 10 | 12 | 14 | 16 | 20 | 24 | 28 | 32 |
#: |---|---|---|---|---|---|---|---|---|
#: | FGS1r x, 8469 (n=208) | 49.9 | 51.0 | 48.6 | 47.9 | 48.2 | 53.7 | 61.6 | 69.9 |
#: | FGS3 y, Proxima (n=117) | 27.8 | 28.6 | 28.7 | 28.4 | 29.0 | 30.7 | 32.9 | 36.5 |
#: | FGS3 x, Proxima (n=19)  | 35.1 | 34.0 | 33.7 | 33.5 | 37.6 | 40.3 | 44.5 | 47.7 |
#:
#: (median |K1| in mas/frac).  FGS1r's plateau runs to 20 mas and breaks at
#: 24; FGS3's y axis behaves the same, but its **x axis leaves the plateau one
#: step earlier** (+10 % at 20 mas vs +2 % on y) — so FGS3 gets 16 mas, the
#: widest edge at which both its axes are still on the plateau.  Yield is
#: unaffected (117/117 and 19/19 exposures fit either way); the cost is a
#: slightly noisier slope (median relative error 0.077/0.073 at 16 mas vs
#: 0.074/0.060 at 20).  FGS3 |K1| ~28-34 mas/frac sits inside the delivered
#: calfgsA k1s table range (:data:`K1_PLAUSIBLE`).
#:
#: FGS2 has never been the astrometer in any data we hold: it carries the
#: FGS1r window as an unmeasured placeholder.
SLOPE_WINDOW: dict[int, tuple[float, float]] = {
    1: (0.003, 0.020),  # measured, proposal 8469
    2: (0.003, 0.020),  # placeholder = FGS1r; no FGS2 astrometer data exists
    3: (0.003, 0.016),  # measured, 1992-1997 FGS3 Proxima series
}


def slope_window(fgs: int) -> tuple[float, float]:
    """S-curve slope-fit window [arcsec] for FGS unit ``fgs`` (:data:`SLOPE_WINDOW`)."""
    try:
        return SLOPE_WINDOW[int(fgs)]
    except KeyError:
        raise ValueError(f"no slope window for FGS{fgs}; units are 1, 2, 3") from None

#: A WalkDown sample is "far from null" on an axis beyond this offset
#: [arcsec] -- well off the fringe (S-curve support is ~ +-30 mas), so the
#: fraction reads the pure PMT imbalance.
FAR_FROM_NULL = 0.100

#: Effective-sample decimation for the FineLock frac mean uncertainty: the
#: 40 Hz FES samples are servo-correlated (lag-1 autocorr +0.5..0.7,
#: spec/05 (a) sample-level section); treating each 150 ms flag period as
#: one independent draw is the simple honest choice.
_N_EFF_DECIMATION = 6


@dataclass(frozen=True)
class WalkdownShift:
    """Per-exposure K1/WalkDown acquisition diagnostics and centroid shift.

    Fractions are dimensionless background-subtracted (A-B)/(A+B); slopes
    are signed dFES/daxis [1/arcsec]; shifts are arcsec in the distorted
    object-space frame (same frame as the exposure medians).  ``shift_*``
    is (achieved lock - fringe null): subtract it from the measured median
    to correct.  NaN where the ingredient could not be measured.
    """

    rootname: str
    frac_fl_x: float
    frac_fl_y: float
    frac_wd_x: float
    frac_wd_y: float
    dfrac_x: float  # frac_fl - frac_wd
    dfrac_y: float
    dfrac_err_x: float  # photon/jitter noise on dfrac
    dfrac_err_y: float
    slope_x: float  # own-WalkDown fitted S-curve slope, NaN if gated out
    slope_y: float
    slope_err_x: float
    slope_err_y: float
    shift_x: float  # dfrac / slope
    shift_y: float
    shift_err_x: float
    shift_err_y: float
    sum_x: float  # mean background-subtracted A+B during FineLock (counts)
    sum_y: float
    n_fl: int
    n_wd: int
    n_far_x: int
    n_far_y: int
    n_slope_x: int
    n_slope_y: int


def walkdown_mask(f: io.FgsFile) -> np.ndarray:
    """True at 40 Hz samples in the WalkDown phase: FL set, DV clear
    (spec/01 §4 -- FineLock mode before DataValid latches)."""
    w = f.flags_40hz()
    ok = (w != io.FILL_SENTINEL) & (w != io.END_OF_DATA_SENTINEL) & (w >= 0)
    return ok & ((w & FLAG_FL) != 0) & ((w & FLAG_DV) == 0)


def _frac(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, (a - b) / s, np.nan)


def _fit_slope(
    d: np.ndarray, fes: np.ndarray, window: tuple[float, float]
) -> tuple[float, float, int]:
    """Least-squares line ``fes = c0 + s*d`` over ``window`` [arcsec]; returns
    (slope, slope_err, n) with NaNs when unfittable or outside
    :data:`K1_PLAUSIBLE`.  The intercept absorbs the plateau/DIFF offset so
    the slope is not biased by it."""
    m = (
        np.isfinite(d)
        & np.isfinite(fes)
        & (np.abs(d) >= window[0])
        & (np.abs(d) <= window[1])
    )
    n = int(m.sum())
    # need points on both sides of nothing in particular, just leverage:
    # require a spread larger than half the window
    if n < 8 or np.ptp(d[m]) < window[1] - window[0]:
        return float("nan"), float("nan"), n
    a = np.column_stack([np.ones(n), d[m]])
    coef, *_ = np.linalg.lstsq(a, fes[m], rcond=None)
    resid = fes[m] - a @ coef
    dof = max(n - 2, 1)
    dc = d[m] - d[m].mean()
    denom = float(np.sum(dc**2))
    err = float(np.sqrt(np.sum(resid**2) / dof / denom)) if denom > 0 else float("nan")
    s = float(coef[1])
    if s == 0 or not (K1_PLAUSIBLE[0] <= abs(1.0 / s) <= K1_PLAUSIBLE[1]):
        return float("nan"), float("nan"), n
    return s, err, n


def exposure_walkdown_shift(
    ast: io.FgsFile,
    min_samples: int = MIN_FINELOCK,
    slope_samples: dict[str, list] | None = None,
) -> WalkdownShift | None:
    """Compute the K1/WalkDown centroid shift for one astrometer file.

    Uses the same FineLock+DataValid window as
    :func:`picklefgs.crossmatch.finelock_median` for the FineLock fractions,
    the FL&~DV WalkDown phase for the plateau fractions, and the whole
    pre-FineLock approach (WalkDown start to FineLock start -- servo
    overshoot samples carry the near-null S-curve crossings) for the slope
    fit, all in object space via :func:`picklefgs.geometry.ss_to_xy`.
    Returns ``None`` when the exposure has no usable FineLock window or no
    WalkDown phase at all.

    If ``slope_samples`` is given (dict with keys ``"x"``/``"y"``), the
    slope-window (offset, FES) sample pairs of this exposure are appended to
    it -- the raw material for the pooled cross-exposure slope fit of
    :func:`walkdown_table`.
    """
    fl = ast.finelock_dv_mask() & ast.valid_mask()
    wd = walkdown_mask(ast) & ast.valid_mask()
    if int(fl.sum()) < min_samples or int(wd.sum()) < 8:
        return None
    bg = BACKGROUND_DEFAULTS[ast.fgs_no]
    xa, xb, ya, yb = (p.astype(np.float64) - b for p, b in zip(ast.pmt, bg))
    fes_x = _frac(xa, xb)
    fes_y = _frac(ya, yb)

    # Default (PMDB) star-selector constants deliberately, even for 1990s FGS3:
    # everything below uses *intra-exposure differences* from the achieved lock,
    # where the era's parameter set cancels to a relative ~1e-3 (< 10 uas on a
    # mas-scale WalkDown shift).  Absolute positions go through
    # crossmatch.finelock_median, which is epoch-aware.
    x, y = geometry.ss_to_xy(ast.ssenca, ast.ssencb, ast.fgs_no)
    okxy = np.isfinite(x) & np.isfinite(y)
    x0 = float(np.median(x[fl & okxy]))
    y0 = float(np.median(y[fl & okxy]))
    dx, dy = x - x0, y - y0

    # FineLock fractions (the achieved-null values)
    n_fl = int(fl.sum())
    n_eff = max(n_fl // _N_EFF_DECIMATION, 1)
    frac_fl_x = float(np.mean(fes_x[fl]))
    frac_fl_y = float(np.mean(fes_y[fl]))
    err_fl_x = float(np.std(fes_x[fl]) / np.sqrt(n_eff))
    err_fl_y = float(np.std(fes_y[fl]) / np.sqrt(n_eff))

    # WalkDown plateau fractions, per axis off its own fringe
    far_x = wd & okxy & (np.abs(dx) > FAR_FROM_NULL)
    far_y = wd & okxy & (np.abs(dy) > FAR_FROM_NULL)
    n_far_x, n_far_y = int(far_x.sum()), int(far_y.sum())
    frac_wd_x = float(np.mean(fes_x[far_x])) if n_far_x >= 4 else float("nan")
    frac_wd_y = float(np.mean(fes_y[far_y])) if n_far_y >= 4 else float("nan")
    err_wd_x = (
        float(np.std(fes_x[far_x]) / np.sqrt(n_far_x)) if n_far_x >= 4 else float("nan")
    )
    err_wd_y = (
        float(np.std(fes_y[far_y]) / np.sqrt(n_far_y)) if n_far_y >= 4 else float("nan")
    )

    dfrac_x = frac_fl_x - frac_wd_x
    dfrac_y = frac_fl_y - frac_wd_y
    dfrac_err_x = float(np.hypot(err_fl_x, err_wd_x))
    dfrac_err_y = float(np.hypot(err_fl_y, err_wd_y))

    # S-curve slope from the pre-FineLock approach (WalkDown span up to the
    # first FineLock-tracking sample; includes interleaved non-WD-flagged
    # samples, which carry the near-null crossings of the servo settling)
    approach = np.zeros(ast.n_samples, dtype=bool)
    i_wd0 = int(np.flatnonzero(wd)[0])
    fl_after = np.flatnonzero(fl & (np.arange(ast.n_samples) > i_wd0))
    i_fl0 = int(fl_after[0]) if fl_after.size else ast.n_samples
    approach[i_wd0:i_fl0] = True
    approach &= ast.valid_mask() & okxy
    win = slope_window(ast.fgs_no)
    slope_x, slope_err_x, n_slope_x = _fit_slope(dx[approach], fes_x[approach], win)
    slope_y, slope_err_y, n_slope_y = _fit_slope(dy[approach], fes_y[approach], win)
    if slope_samples is not None:
        for key, d, fes in (("x", dx, fes_x), ("y", dy, fes_y)):
            m = (
                approach
                & np.isfinite(fes)
                & (np.abs(d) >= win[0])
                & (np.abs(d) <= win[1])
            )
            if int(m.sum()) >= 2:
                slope_samples[key].append((d[m].copy(), fes[m].copy()))

    def _shift(dfrac, dfrac_err, s, s_err):
        if not (np.isfinite(dfrac) and np.isfinite(s)) or s == 0:
            return float("nan"), float("nan")
        sh = dfrac / s
        rel = (s_err / s) if np.isfinite(s_err) and s != 0 else 0.0
        return float(sh), float(np.hypot(dfrac_err / s, sh * rel))

    shift_x, shift_err_x = _shift(dfrac_x, dfrac_err_x, slope_x, slope_err_x)
    shift_y, shift_err_y = _shift(dfrac_y, dfrac_err_y, slope_y, slope_err_y)

    return WalkdownShift(
        rootname=ast.rootname,
        frac_fl_x=frac_fl_x,
        frac_fl_y=frac_fl_y,
        frac_wd_x=frac_wd_x,
        frac_wd_y=frac_wd_y,
        dfrac_x=dfrac_x,
        dfrac_y=dfrac_y,
        dfrac_err_x=dfrac_err_x,
        dfrac_err_y=dfrac_err_y,
        slope_x=slope_x,
        slope_y=slope_y,
        slope_err_x=slope_err_x,
        slope_err_y=slope_err_y,
        shift_x=shift_x,
        shift_y=shift_y,
        shift_err_x=shift_err_x,
        shift_err_y=shift_err_y,
        sum_x=float(np.mean((xa + xb)[fl])),
        sum_y=float(np.mean((ya + yb)[fl])),
        n_fl=n_fl,
        n_wd=int(wd.sum()),
        n_far_x=n_far_x,
        n_far_y=n_far_y,
        n_slope_x=n_slope_x,
        n_slope_y=n_slope_y,
    )


@dataclass
class WalkdownTable:
    """All per-exposure shifts of a proposal plus the pooled S-curve slopes.

    ``pooled_slope[axis]`` (0=x, 1=y) is the cross-exposure fit of the
    slope-window samples with a per-exposure intercept (each exposure's
    offset/FES pairs are demeaned before pooling), so exposures whose own
    WalkDown is too fast to fit alone (a handful of near-null samples,
    typical for y on 8469) still contribute leverage.
    """

    shifts: dict[str, WalkdownShift]
    pooled_slope: np.ndarray  # (2,) signed [1/arcsec]
    pooled_slope_err: np.ndarray
    pooled_n: np.ndarray  # (2,) int: samples in each pooled fit


def _pooled_slope(chunks: list[tuple[np.ndarray, np.ndarray]]):
    """Pooled per-exposure-intercept line fit over (offset, FES) chunks."""
    if not chunks:
        return float("nan"), float("nan"), 0
    dd = ff = 0.0
    parts = []
    for d, f in chunks:
        dc, fc = d - d.mean(), f - f.mean()
        dd += float(np.sum(dc**2))
        ff += float(np.sum(dc * fc))
        parts.append((dc, fc))
    n = int(sum(d.size for d, _ in chunks))
    if dd <= 0 or n < 8:
        return float("nan"), float("nan"), n
    s = ff / dd
    ssr = sum(float(np.sum((fc - s * dc) ** 2)) for dc, fc in parts)
    dof = max(n - len(chunks) - 1, 1)
    return float(s), float(np.sqrt(ssr / dof / dd)), n


def walkdown_table(
    raw_dir: str | Path, min_samples: int = MIN_FINELOCK
) -> WalkdownTable:
    """Per-exposure :class:`WalkdownShift` for every observation under
    ``raw_dir`` (MAST layout, one folder per rootname) plus pooled slopes;
    observations without a usable result are omitted."""
    raw_dir = Path(raw_dir)
    out: dict[str, WalkdownShift] = {}
    acc: dict[str, list] = {"x": [], "y": []}
    for sub in sorted(
        p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    ):
        obs = io.read_observation(sub)
        ws = exposure_walkdown_shift(obs.astrometer, min_samples, slope_samples=acc)
        if ws is not None:
            out[ws.rootname] = ws
    sx, ex, nx = _pooled_slope(acc["x"])
    sy, ey, ny = _pooled_slope(acc["y"])
    return WalkdownTable(
        shifts=out,
        pooled_slope=np.array([sx, sy]),
        pooled_slope_err=np.array([ex, ey]),
        pooled_n=np.array([nx, ny]),
    )


def fill_slopes(wt: WalkdownTable) -> dict[str, tuple[float, float]]:
    """Per-exposure shifts with slope fallback: each exposure's own fitted
    slope where available, else the pooled slope -- the dfrac ingredient is
    always the exposure's own.  Maps rootname -> (shift_x, shift_y)
    [arcsec]; NaN where neither slope nor dfrac exists."""
    shifts: dict[str, tuple[float, float]] = {}
    for root, w in wt.shifts.items():
        out = []
        for dfrac, own, pooled in (
            (w.dfrac_x, w.slope_x, wt.pooled_slope[0]),
            (w.dfrac_y, w.slope_y, wt.pooled_slope[1]),
        ):
            s = own if np.isfinite(own) else pooled
            out.append(
                float(dfrac / s)
                if np.isfinite(dfrac) and np.isfinite(s) and s != 0
                else float("nan")
            )
        shifts[root] = (out[0], out[1])
    return shifts


def align_walkdown(
    rootnames: np.ndarray, wt: WalkdownTable
) -> dict[str, np.ndarray]:
    """Arrange a :func:`walkdown_table` into arrays aligned with
    ``rootnames`` (e.g. ``FitDataset.rootname``): dict of float arrays for
    every scalar field of :class:`WalkdownShift` plus ``shift_filled_x/y``
    (:func:`fill_slopes`), NaN where missing."""
    fields = [f for f in WalkdownShift.__dataclass_fields__ if f != "rootname"]
    filled = fill_slopes(wt)
    out = {f: np.full(len(rootnames), np.nan) for f in fields}
    out["shift_filled_x"] = np.full(len(rootnames), np.nan)
    out["shift_filled_y"] = np.full(len(rootnames), np.nan)
    for i, root in enumerate(rootnames):
        w = wt.shifts.get(str(root))
        if w is not None:
            for f in fields:
                out[f][i] = float(getattr(w, f))
            out["shift_filled_x"][i], out["shift_filled_y"][i] = filled[str(root)]
    return out
