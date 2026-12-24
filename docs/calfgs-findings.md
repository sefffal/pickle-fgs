# calfgs findings ledger

A running, evidence-backed record of bugs, approximations, and questionable practices found
in the original calfgs pipeline chain (calfgsA → calfgsB → gaussfit). Secondary research
output: a documented account of *why* published FGS reductions and their uncertainties may
have been suboptimal. Every entry needs: evidence (file:line or document), estimated
astrometric impact, and status (confirmed in code / inferred / suspected).

**Provenance.** The original calfgsA Fortran/C source cited by `filename:line` throughout
this ledger was provided by STScI (Ed Nelan) for reference and is **not redistributed** with
this repository. The citations are given as `filename:line` so that findings remain traceable
against that source for anyone who has access to it. FGS Data Handbook (DHB) and Instrument
Handbook (IHB) citations refer to the public STScI documents
(https://www.stsci.edu/hst/instrumentation/fgs); journal citations resolve on ADS.

Impact scale: 🔴 plausibly affects published science · 🟡 measurable but likely small · ⚪ formal defect, negligible impact

## Confirmed in the calfgsA source

| # | Finding | Evidence | Est. impact | Status |
|---|---|---|---|---|
| 1 | **Reported X,Y uncertainties are within-FineLock sample scatter only** — no OFAD residual, calibration, breathing, or any systematic term; gaussfit downstream inherits these as weights | `xy_position_null.f:382-402`, `ref/header.tmp:14-15` | 🔴 Directly explains "implausibly small" published uncertainties; systematic floor ~0.2–2 mas absent from weights | Confirmed (calfgsA); inheritance by gaussfit inferred |
| 2 | **"CORRECTED" uncertainty columns are verbatim copies of raw scatter** — velab correction applied to positions but uncertainties passed through; column labels (`X_X_CORRECTED`, "de-veofad") misleading, OFAD never applied in calfgsA | `output_table.f:465-480, 1015-1028`; `c_correct.c:13-16` | 🟡 Mislabeled provenance; risk of double-counting corrections downstream | Confirmed |
| 3 | **Scatter normalization inconsistency** — std dev uses /(n−1) but covariance/correlation use /n | `xy_position_null.f:390-402` | ⚪ ~1/n bias in reported covariance | Confirmed |
| 4 | **TT/TDB conversion is dead code** — `tdb = transform_time(date)` immediately overwritten by `tdb = date + 2400000.5`; DE405 queried at UTC-based JD | `velab.c:39-40` | ⚪ sub-µas in DVA | Confirmed |
| 5 | **Leap seconds stubbed** — TAI = UTC in the time chain (moot given #4, but the intent was also wrong) | `transform_time.c:29-48` | ⚪ | Confirmed |
| 6 | **Encoder LSB error tables exist for FGS3 only**; FGS1/FGS2 uncorrected | `ss_to_xy_for.f:101-137` | 🟡 ~1 mas raw effect uncorrected for FGS1r-era science | Confirmed |
| 7 | **K1 reference-file hazards** — empty `k1s_fgs2.post_sm` (0 bytes); `k1s_fgs1r.post_sm2` never wired in (and would break the fixed-format read if it were); non-monotonic rows in `k1s_fgs1.post_sm` violate the descending-order interpolation assumption; knot positions lose their 2nd decimal to the fixed-format read | `read_k1s.f:56-83`, `get_k1s.f:72-97`, `ref/k1s_*` | 🟡 Affects K1 centroid-shift correction fidelity per unit/era | Confirmed |
| 8 | **Hardcoded TRANSFER-mode shift** `x_shift=0.0, y_shift=+0.001` (1 mas magic number) | `output_table.f:1827-1830` | 🟡 TRANSFER mode only | Confirmed |
| 9 | **Silent failure modes** — data-read errors don't abort (`exit()` commented out); bad pixel indices return zero-filled arrays | `read_data.c`; `get_fits_data.f` | 🟡 Garbage-in risk, hard to audit retrospectively | Confirmed |
| 10 | **PMDB constants suspicious** — FGS1 and FGS3 magnifications identical to 10 significant figures at different precision (57.399025811 vs 57.39902581), suggesting copy/placeholder | `ss_to_xy_for.f:90-96` | 🟡 Unknown; constants refit in pickle-fgs anyway | Suspected |
| 12 | **DE405 queried 12 hours late — `split_time` adds 0.5 d to the JD** — the JD fraction gets +0.5 with no compensating −0.5 on the integer part, so `dpleph` receives JD+0.5 and the Earth velocity used for the DVA correction is 12 h stale (on top of #4/#5, which are ~1 µas). Measured with the compiled original chain + genuine DE405 on the two checked-in real exposure headers (`scripts/make_velab_reference.py`): corrected-position error up to **0.55 mas** (alignment-point mode) / **0.74 mas** (V1 mode), median 0.18–0.64 mas; the **field-differential part (0.35–0.52 mas max)** is *not* absorbed by per-orbit plate terms. Exceeds the DHB's claimed ±0.3 mas DVA accuracy (DHB p.112). Affects every calfgsA reduction that applied DVA — i.e. post-Sept-2001 science data; 1993-066→2000 data got **no** DVA at all absent `grand.slew` (`get_pcs_alignment_pt.f:73-89`), and pre-1993-066 used V1 mode | `transform_time.c:12-27` (`split_time`), `velab.c:38-44`; verified `dpleph` sums its two time args (validated vs erfa `epv00` at exact epochs) | 🔴 0.3–0.7 mas systematic on DVA-corrected positions, field-dependent, era-dependent; candidate contributor to unexplained residuals/Δπ in published reductions | Confirmed (measured) |
| 13 | **DVA applied once per exposure (median position, single timestamp); intra-exposure variation ignored** — HST's geocentric velocity direction rotates ~3.75°/min, so the correction drifts during an exposure. Measured (dva.py, f6at0101m header, alignment-pt mode): rotating the HST velocity by 60 s of orbital motion changes the correction by up to **0.29 mas (median 0.14 mas)** across the pickle | `output_table.f:963-1011` (one `c_correct` call per exposure on the median) | 🟡 ~0.1–0.3 mas/min of exposure duration; partially aliases into check-star drift models; also means the single timestamp choice (obs start vs mid) matters at the same level | Confirmed (measured) |
| 14 | **DVA cutover rule leaves Jan–Aug-2001 data uncorrected while the signal is present** — calfgsA applies DVA only when header alignment points exist (post-Sept-2001; earlier needs the undelivered `grand.slew`), but the flight-software compensation change that makes the correction necessary happened *before* 2001-08-16: on proposal 8897's Aug-2001 epoch the predicted DVA differential is measurably present in the no-DVA residuals (slope −0.71 ± 0.16 on the model-orthogonal shift, ~2 mas rms surviving plate/OFAD absorption of the 16.5 mas raw field differential; `tests/test_8897.py`) (spec/04 §6) | `get_pcs_alignment_pt.f:73-89`, `output_table.f:953`; measured spec/04 §6.1 | 🟡 ~1–2 mas plate-unabsorbed field-differential error on any calfgsA-reduced Jan–Aug-2001 astrometry;  | Confirmed (measured) |
| 11 | **Star-selector constants silently truncated to single precision** — the DATA statements carry no `d0` suffixes, so under standard Fortran semantics the 10-digit PMDB constants (θ_dev, offsets, M) are stored as REAL*4 (~7 significant digits) before widening into the DOUBLE PRECISION variables. Measured on a full-pickle encoder grid (gfortran, as-written vs `-fdefault-real-8`): max shift **35.6 µas** in object space (`scripts/make_ss_to_xy_reference.py`) | `ss_to_xy_for.f:90-96` (no `d0`); same pattern in DATA blocks elsewhere in fsrc | ⚪ ~tens of µas, mostly scale-like and absorbed by calibration fits; matters for bit-for-bit regression vs `.tab` outputs and for interpreting quoted constants past 7 digits | Confirmed (measured) |

## Methodological (calfgsB/gaussfit era — from documents and instrument literature)

| # | Finding | Evidence | Est. impact | Status |
|---|---|---|---|---|
| F1 | **OFAD self-calibration on M35 with unknown star positions** — positions and distortion were solved together, so low-order distortion can be absorbed into the star catalog | McArthur 2002 (spec/03) | 🔴 motivates the Gaia-anchored refit | Inferred |
| F3 | **Cross-filter (F5ND↔F583W) correction never published** — ~7 mas raw effect; bright targets sit on the attenuator while references do not | IHB error budget (spec/05 (f)) | 🔴 for bright-star results | Addressed here by an independent calibration |
| F5 | **Discrete FineLock wrong-lock offsets** — exposure-constant offsets of tens of mas on faint references and occasionally on the target, repeating to ~1.5 mas for the same star and roll. The tracking is internally quiet, so nothing in the exposure flags it | `scripts/validate_field.py` gates; `products/lock_priors.json` | 🔴 tens of mas per affected plate | Confirmed (measured) |
| F6 | **A wrong lock can capture every exposure of a star at one roll** — a group-median test then cannot see it, because the median itself is displaced | `family_spread_mas` in `scripts/validate_field.py` | 🔴 on affected fields | Confirmed (measured) |
| F8 | **Coherent visit-level excursions can look like wrong locks** — one epoch of the ell Car field shows offsets along a single oblique direction across several stars, a drift or attitude excursion rather than separate wrong locks | visit residuals | 🟡 field-specific | Confirmed (measured) |
| F10 | **IHB gives two default spiral-search radii**, 15″ (Appendix A) and 10″ (Ch. 6) | IHB pp. 148 and 71 | ⚪ none identified | Confirmed (documentary) |
| F11 | **PMT deadtime is applied to magnitudes but not positions** — it could in principle shift the null for bright targets, but the exact model bounds the effect at ≤ 0.04 mas | `compute_magnitude.f:143-166`, `star_magnitude.f:28`; `src/picklefgs/deadtime.py` | ⚪ ≤ 0.04 mas at G ≈ 3.5 | Confirmed omission, harmless |
| F12 | **Lateral color corrected from the target's B−V only** — reference-star colors never entered, and the coefficient carried no uncertainty | DHB §5.2.5; spec/05 (e) | 🟡 ≲ 1 mas per mag of color difference | Confirmed (documentary) |

## Why the original chain could miss wrong locks

**The error model cannot see them.** The reported uncertainty is the scatter within one FineLock
exposure (finding 1). A wrong-locked exposure is internally quiet, so it arrives downstream with a
small error bar and no flag.

**The astrometric model can absorb them.** The original program-level fits left reference-star
positions and proper motions free. A constant offset on one reference is then exactly degenerate
with that star's position. An offset present at only one roll is worse: roll follows season, so
season follows parallax phase, and the offset leaks into proper motion and parallax. Fixing the
references to an external catalog removes that freedom, and the same offsets become obvious
outliers.

**The mechanism is in the literature.** Taff (1992, PASP 104, 452) describes a false null created by
optical aberration, with a typical mispointing of 50–100 mas, and reports false fine locks in an
on-orbit test. McArthur et al. (2010, ApJ 715, 1203) dropped a faint reference star for possible
false locks. The Data Handbook (§5.2.3) warns that poor DIFF and SUM values on faint targets risk
the same. The Instrument Handbook's Position-mode error budget (Table 5.1) has no term for it, and
its acquisition description has no check that the captured crossing is the central one.

The lock-state mixture (`picklefgs.lockstate`) prices this failure mode with the measured offset
distribution instead of relying on rejection alone.

## Template for new entries

> | # | one-line finding | file:line / doc p.N | impact + why | Confirmed/Inferred/Suspected |
