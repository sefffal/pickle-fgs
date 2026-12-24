"""Per-exposure acquisition diagnostics (spec/05 (a)/(d)).

The white x excess of the 8469 solve is a *per-acquisition* offset
(constant within an exposure -- half-median split, spec/05 (a)), and these
mechanisms are nulls: pointing jitter, 40 Hz
aliasing, the WalkDown/S-curve achieved-null shift.
This module extracts everything else the telemetry records about *how each
acquisition went*, as candidate regressors against the fit residuals:

* the acquisition ladder itself (DHB Table 2.3): sample counts spent in
  IFOV slew, spiral search, CoarseTrack (pre/post DataValid) and WalkDown,
  and the wall-clock time from the first valid sample to FineLock;
* FineLock-window sample-quality statistics: linearly-detrended sample rms,
  the largest excursion, the fraction of "wild" samples (loss-of-lock
  events that survive the FL+DV flags -- one 8469 exposure reaches 667 mas
  detrended sample rms, spec/05 (a)), and the first-half/second-half median
  split per axis.

The K1/WalkDown fraction diagnostics (DIFF/SUM, S-curve slope, photometric
sum) live in :mod:`picklefgs.walkdown`; align both tables to the same
``FitDataset.rootname`` order for a joint regression.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry, io
from .crossmatch import MIN_FINELOCK
from .dejitter import FLAG_CT, FLAG_DV, FLAG_FL, FLAG_SR, FLAG_SSM, detrend_linear

__all__ = [
    "WILD_THRESHOLD",
    "AcqDiagnostics",
    "exposure_acq_diagnostics",
    "acq_table",
    "align_acq",
]

#: A detrended FineLock sample beyond this offset [arcsec] on either axis is
#: "wild": ~10x the 2.7 mas detrended sample rms (spec/05 (a)), far outside
#: servo dither, the signature of a brief lock excursion the flags kept.
WILD_THRESHOLD = 0.025


@dataclass(frozen=True)
class AcqDiagnostics:
    """One exposure's acquisition-ladder and FineLock-quality diagnostics.

    Ladder counts are 40 Hz samples *before the first FineLock+DataValid
    sample* (this exposure's own acquisition); phases are bit-tested so
    overlapping words (e.g. CT during SSM handoff) count in each matching
    phase.  Window statistics are over the same FineLock+DataValid samples
    as :func:`picklefgs.crossmatch.finelock_median`, positions linearly
    detrended in time per axis (the exposure median + drift terms already
    carry a per-exposure line).  Arcsec throughout; NaN where unmeasurable.
    """

    rootname: str
    # acquisition ladder (sample counts before FineLock)
    n_ssm: int
    n_sr: int
    n_ct: int  # CoarseTrack, DataValid not yet latched
    n_ctdv: int  # CoarseTrack with DataValid
    n_wd: int  # WalkDown: FL & ~DV
    t_acquire_sec: float  # first valid sample -> first FL+DV sample
    # FineLock window quality
    n_fl: int
    rms_x: float  # detrended sample rms
    rms_y: float
    max_dev_x: float  # largest |detrended sample|
    max_dev_y: float
    wild_frac: float  # fraction of window samples wild on either axis
    half_diff_x: float  # first-half median - second-half median
    half_diff_y: float


def exposure_acq_diagnostics(
    ast: io.FgsFile, min_samples: int = MIN_FINELOCK
) -> AcqDiagnostics | None:
    """Acquisition diagnostics for one astrometer file, or ``None`` if the
    exposure has no usable FineLock window."""
    fl = ast.finelock_dv_mask() & ast.valid_mask()
    if int(fl.sum()) < min_samples:
        return None

    w = ast.flags_40hz()
    valid_w = (w != io.FILL_SENTINEL) & (w != io.END_OF_DATA_SENTINEL) & (w >= 0)
    i_fl0 = int(np.flatnonzero(fl)[0])
    pre = valid_w & (np.arange(ast.n_samples) < i_fl0)
    wp = np.where(pre, w, 0)
    n_ssm = int(((wp & FLAG_SSM) != 0).sum())
    n_sr = int(((wp & FLAG_SR) != 0).sum())
    ct = (wp & FLAG_CT) != 0
    dv = (wp & FLAG_DV) != 0
    n_ct = int((ct & ~dv).sum())
    n_ctdv = int((ct & dv).sum())
    n_wd = int((((wp & FLAG_FL) != 0) & ~dv).sum())
    i_v0 = int(np.flatnonzero(valid_w)[0])
    t_acquire = float(ast.time_sec[i_fl0] - ast.time_sec[i_v0])

    x, y = geometry.ss_to_xy(ast.ssenca, ast.ssencb, ast.fgs_no)
    win = fl & np.isfinite(x) & np.isfinite(y)
    n_fl = int(win.sum())
    if n_fl < min_samples:
        return None
    t = ast.time_sec[win]
    dx = detrend_linear(t, x[win])
    dy = detrend_linear(t, y[win])
    wild = (np.abs(dx) > WILD_THRESHOLD) | (np.abs(dy) > WILD_THRESHOLD)
    half = t < 0.5 * (t[0] + t[-1])
    xw, yw = x[win], y[win]

    def _half_diff(v):
        if not half.any() or half.all():
            return float("nan")
        return float(np.median(v[half]) - np.median(v[~half]))

    return AcqDiagnostics(
        rootname=ast.rootname,
        n_ssm=n_ssm,
        n_sr=n_sr,
        n_ct=n_ct,
        n_ctdv=n_ctdv,
        n_wd=n_wd,
        t_acquire_sec=t_acquire,
        n_fl=n_fl,
        rms_x=float(np.sqrt(np.mean(dx**2))),
        rms_y=float(np.sqrt(np.mean(dy**2))),
        max_dev_x=float(np.max(np.abs(dx))),
        max_dev_y=float(np.max(np.abs(dy))),
        wild_frac=float(np.mean(wild)),
        half_diff_x=_half_diff(xw),
        half_diff_y=_half_diff(yw),
    )


def acq_table(
    raw_dir: str | Path, min_samples: int = MIN_FINELOCK
) -> dict[str, AcqDiagnostics]:
    """Per-exposure diagnostics for every observation under ``raw_dir``
    (MAST layout, one folder per rootname); unusable observations omitted."""
    raw_dir = Path(raw_dir)
    out: dict[str, AcqDiagnostics] = {}
    for sub in sorted(
        p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    ):
        obs = io.read_observation(sub)
        d = exposure_acq_diagnostics(obs.astrometer, min_samples)
        if d is not None:
            out[d.rootname] = d
    return out


def align_acq(
    rootnames: np.ndarray, table: dict[str, AcqDiagnostics]
) -> dict[str, np.ndarray]:
    """Arrange an :func:`acq_table` into float arrays aligned with
    ``rootnames`` (e.g. ``FitDataset.rootname``), NaN where missing."""
    fields = [f for f in AcqDiagnostics.__dataclass_fields__ if f != "rootname"]
    out = {f: np.full(len(rootnames), np.nan) for f in fields}
    for i, root in enumerate(rootnames):
        d = table.get(str(root))
        if d is not None:
            for f in fields:
                out[f][i] = float(getattr(d, f))
    return out
