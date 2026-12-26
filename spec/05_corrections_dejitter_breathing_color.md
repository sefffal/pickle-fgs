# 05 — Exposure- and Visit-Level Corrections: Dejitter, Drift, Breathing, K1, Color, Cross-Filter

Primary sources: FGS Data Handbook v4 §5.2.5–5.2.6, §5.3 (**DHB**) and Ch.4; IHB v28 Table 5.1
(pp.89-90, **IHB**); calfgsA source
(cited **file:line**; provided by STScI, not redistributed here).

Ordering note: in the historical pipeline, (a)–(c) below live in calfgsB/gaussfit, (d) in
calfgsA. None of these corrections propagate uncertainty into the reported errors (`spec/06`).
Where a needed calibration input is missing, design around it — do not block on it.

## (a) Position-mode dejittering (guide-star based)

Two FGSs guide (FineLock on guide stars) while the third measures astrometry targets
sequentially. The PCS uses the **dominant guide star** to null translation and the **roll star**
to control focal-plane rotation (DHB §5.3.1 p.113). The pipeline (calfgsB stage) maps every
observation of a visit into the frame defined by the guide-star centroids of the *first*
observation: dominant-guide-star motion → translation of the astrometer frame; roll-star motion
→ rotation (DHB p.113, pointing to Ch.4 "Preparing the Output Products of CALFGSB for
Gaussfit"). calfgsA already reduces all three FGSs identically over identical
time intervals precisely to enable this.

Magnitudes: adjustments typically ~1 mas, occasionally 5 mas for one or two observations of a
visit, most often when orbital day/night terminator crossings excite HST vibrational modes;
residual ≈ ±0.3 mas in quiet times, ~1 mas during such events (DHB p.113). IHB Table 5.1: jitter
2–4 mas quiet / 10–150 mas extreme incidents → <0.1 mas after correction; large excursions can
break lock — disqualify outliers (IHB p.90).

**pickle-fgs:** implement in the visit model as a per-exposure rigid transform derived from the
guide-star telemetry (translation from dominant, rotation from roll star), estimated jointly with
the astrometric solution so its uncertainty (guide-star centroid noise × lever arm) propagates.
Prefer the *median* guide-star position per exposure over the mean (more robust), or a full
per-sample treatment.

**Measured groundwork (proposal 8469, `picklefgs.dejitter` + locked in
`tests/test_dejitter.py`):**

- Guider FineLock medians over the astrometer windows exist for both guiders (FGS2+FGS3) in
  9 of 12 orbits; in `f6at02/08/10` one guider is parked (spec/01 §4) → single-FL-guider,
  gyro-roll mode. Notably those orbits show **no larger blind-drift amplitude** (2.00 vs
  1.92 mas rms) — the DHB's dual-vs-single drift penalty is not visible at 8469's ~2 mas
  drift level.
- Per-exposure guider medians wander **4.2–18.3 mas rms per orbit** (smooth, absorbed by a
  per-orbit quadratic to ~0.8–1.4 mas). Regressing astrometer plate+OFAD residuals on the
  per-orbit-demeaned guider offsets (4 predictors) recovers only a fraction of the intra-orbit
  drift (x 3.46→3.29, y 2.26→2.04 mas) — **worse than the blind per-orbit quadratic**
  (2.86/1.72 mas): the astrometer's drift is mostly *not* the common pointing motion the
  guiders witness; consistent with per-FGS internal thermal drift dominating (and with the
  historical pipeline correcting drift from *check stars in the astrometer itself*, not from
  guiders).
- The **white** (quadratic-detrended) guider jitter is ~0.8–1.4 mas per axis. Between the two
  guiders it is strongly correlated in y (+0.55) but uncorrelated in x (+0.004) — there *is*
  a real common-mode pointing jitter component, but it lives in the guider-y direction.
  Regressing the drift=2 astrometer residuals on the detrended guider offsets explains only
  ~6% of variance on either axis (x 2.86→2.77, y 1.72→1.67 mas), and the drift-residual lag-1
  autocorrelation is already ~0 before dejitter (−0.005 x / −0.154 y; the +0.20 statistic
  belongs to the *pre-drift* residuals, reproduced at +0.204/+0.248).
- **Implication for the x-excess investigation:** the astrometer's white x excess
  (~3.5–3.9 mas within-star) is *not* explained by guide-star-witnessed pointing jitter at
  exposure-median granularity — the guiders show no common-mode white x. Next candidates:
  sample-level (40 Hz) jitter aliasing, S-curve x-axis noise / FineLock servo noise in FGS1r
  itself, K1/WalkDown effects (d). The parked-guider orbits offer a test bed: the parked
  FGS's FES (S-curve signal) still witnesses star motion within ±~40 mas of its frozen null,
  independent of servo behaviour.
- DGESTAR (dominant vs roll guider) lives in the `_cvt.dmh` support files, absent from the
  MAST products; the regressions above treat both guiders
  symmetrically, which absorbs the distinction into fitted coefficients.
- **Census update:** single-FL-guider is the M35 *norm*, not the exception —
  every orbit of 8897, 10010 and 10386 (16 LTSTAB orbits, ~560 exposures) guides with FGS2
  in FineLock and FGS3 parked at `0x30480000`. The parked-guider FES witness idea therefore
  has an order of magnitude more data than the three 8469 orbits it was conceived on, and the
  intra-orbit drift terms are *essential* on these proposals (no-drift y CV 12–14 mas vs ~3).

**Measured, sample level (proposal 8469;
`dejitter.exposure_sample_series`/`sample_dejitter_fit`, locked in
`test_8469_sample_level_dejitter`):**

- **40 Hz coherence is real and big** — the opposite of the exposure-median picture. On the
  238 dual-guider fitted exposures, per-exposure linearly-detrended guider samples explain
  53–59 % of the astrometer's detrended sample variance (pooled OLS). The signature is
  **cross-axis / roll-like**: median per-exposure correlations ax↔gy2 +0.41, ax↔gx3 −0.34,
  ay↔gx2 −0.57, ay↔gy3 −0.63, guider-guider gx2↔gy3 +0.65 / gy2↔gx3 −0.48, while *like*
  axes across units are ~0 (±0.10) — consistent with rigid roll jitter about V1 dominating
  the 40 Hz common motion (each unit is displaced perpendicular to its radius vector), not
  translation. Pooled (variance-weighted) statistics on unfiltered exposures are dominated
  by a few wild events (one exposure reaches 667 mas detrended sample rms) — use robust
  per-exposure statistics.
- **Astrometer per-sample noise is axis-symmetric**: detrended sample rms x 2.74 / y 2.78 mas
  median (FGS1r), with servo-bandwidth autocorrelation (lag-1 x +0.52, y +0.72; ~0.05 at
  1 s). No gross 40 Hz x-noise excess → the FineLock servo/encoder chain is not obviously
  x-degraded at sample granularity.
- **Sample-level dejitter of the medians is a null (ledger)**: subtracting the fitted 40 Hz
  guider prediction moves the x medians by 1.10 mas rms, but CV on the drift=2 solve goes
  x 4.01→4.11 (worse: β≈0.68 leaks guider sample noise into the median), y 2.44→2.42.
  The coherent motion averages out of a ~1-minute median; what remains in the median is not
  guider-witnessed.
- **Half-median split — the decisive fork**: splitting each astrometer window in half,
  median-vs-median differences are 1.60 (x) / 0.95 (y) mas rms (z ≈ 3.8–4.0 vs the
  white-sampling expectation, so there *is* real within-exposure low-frequency power).
  A within-exposure stationary process would contribute ≈ rms(d)/2 = **0.80 (x) / 0.48 (y)
  mas** to the exposure median — far below the validated white floor σ_sys = 3.28/1.98 mas.
  **The white x excess is therefore constant within an exposure**: it is set per
  *acquisition* (WalkDown/S-curve null shift → correction (d); or acquisition-state /
  inter-exposure effects), not accumulated during tracking. Investigation priorities accordingly:
  check-star drift (b) + K1/WalkDown (d) + per-exposure acquisition diagnostics; not finer
  time-domain dejitter.

**Measured, acquisition diagnostics (proposal 8469;
`picklefgs.acqdiag` + `finelock_median(clip_sigma=...)`, locked in
`tests/test_acqdiag.py::test_8469_acq_diagnostics_verdict`):**

- Per-exposure diagnostics extracted for all 420 exposures: acquisition-ladder phase
  durations (IFOV slew, spiral search, CoarseTrack pre/post DataValid, WalkDown), wall-clock
  time to FineLock (median 36.8 s), and FineLock-window quality statistics (linearly-detrended
  sample rms — median 2.74/2.78 mas, tying to the part 2(a) measurement — max excursion,
  wild-sample fraction beyond 25 mas, per-axis half-median splits).
- **Verdict — comprehensive null**: regressed against the drift=2 residuals (319 fitted
  exposures), no diagnostic predicts the residual on either axis: largest single-regressor
  |t| = 2.2 (x) / 2.3 (y) across 28 tests (chance level); joint 14-regressor fits give
  R² = 0.057/0.061, F(14,304) = 1.31/1.42 — inside the noise distribution. Adding the
  WalkDown diagnostics (DIFF/SUM, S-curve slope, photometric sum) and G changes nothing
  (19-regressor joint R² 0.064/0.070, F ≈ 1.0–1.1). **Nothing the telemetry records about
  how the acquisition went predicts the per-acquisition white x offset.** Combined with
  parts 1, 2(a) and 3(i), the telemetry-level explanation space at 8469 conditions is
  exhausted; what remains is invisible to this telemetry (per-acquisition servo/encoder
  state) or needs an independent witness (parked-guider FES) or more data (other proposals).
- Only surviving signal: weak (~2σ) heteroscedasticity — exposures in the top tercile of
  within-window sample rms_x carry ~20% more x residual scatter (2.55 → 3.08 mas). A
  candidate per-exposure *weighting* input, not a mechanism.
- **Quality clip verdict — null**: an iterative 5σ MAD sample clip inside `finelock_median`
  touches 146/319 fitted exposures (the wild tail is real) but moves the medians only
  0.19 (x) / 0.04 (y) mas rms, max 1.5 mas, and the held-out CV does not improve
  (x 3.938 → 3.959, y unchanged). The median is already robust to the loss-of-lock
  excursions the FL+DV flags let through; `clip_sigma` stays available (default off) for
  mean-based/TRANSFER use.

## (b) Drift correction (check-star based)

Targets observed multiple times per visit drift across the FGS by ~2–7 mas with two guiding FGSs
and up to ~70 mas with single-FGS + gyro roll control (DHB §5.3.2 p.113; IHB Table 5.1 says
5–20 / 12–60 mas — quote the range, the documents disagree in detail). Because observations are
sequential, drift corrupts angular separations increasingly with time between measurements —
typically 4×, up to 25×, the overall 2.7 mas astrometry error budget (DHB p.113).

The remedy is an observing strategy + model: **check stars** re-visited during the sequence; the
pipeline fits the apparent motion of the check stars and applies the model to all observations.
Three models: **Linear**, **Quadratic**, **Quadratic + rotation** (translational only for the
first two; the third needs more than one check star and is unreliable with few check-star
visits). The historical pipeline computes all three with χ²/dof for observer selection; the best
choice is often only clear after comparing plate-overlay residuals across visits (DHB p.113).
Requirements: at minimum two check stars observed three times each (DHB p.113). With adequate
check-star data, drift-corrected plates overlay at ~2 mas rms vs up to 15 mas rms uncorrected
(DHB p.113); IHB Table 5.1: residual <0.2 mas.

(Note: a cadence figure of "check stars every ≤7 minutes" is sometimes cited but was **not
found** in DHB Ch.4/5 — do not cite it without a source.)

## (c) Breathing / intra-orbit thermal (research area)

Day/night thermal cycling in low Earth
orbit causes telescope "breathing" ≈ a focus/scale change; the dominant guide star consequently
shifts within its guider; the PCS removes that shift, which the astrometer FGS then witnesses as
a position shift. Because FGS observations are sequential, **each exposure experiences its own
shift**; the FGS exposure sequence deliberately re-measures several stars to sample and remove
the effect. Size: up to ~20 mas, usually ~5 mas.

Handbook coverage is thin: no dedicated model; the gaussfit examples in DHB Ch.4 include a
"breathing" scale-change constraint at the epoch level, and terminator thermal-jitter effects
appear in §5.2.2/§5.3.1. There is no public functional form or coefficients.

**pickle-fgs:** treat as a first-class research area. Candidate model: smooth per-visit
scale/translation terms (low-order in time or orbital phase), identifiable from repeated-star
sequences, fit jointly with drift (b) — the two are entangled since both are slow intra-visit
motions; the check-star/repeat-star design is the shared data source. Gaia-fixed reference
positions remove the catalog degeneracy the historical pipeline faced. Prior GP and Fourier
time-regressors scored as nulls on M35 (limited by the data) — prefer the simplest identifiable
form and test on held-out repeats.

**Measured (all four M35 proposals; `fitdata.orbital_phase`/`breathing=k` terms,
locked in `tests/test_multiproposal.py::test_breathing_phase_locked_drift_null` +
synthetic recovery in `test_fitdata.py::test_breathing_terms_recovered`):**

- Machinery: per-exposure HST orbital day/night phase (signed angle of the position vector
  from the orbit-plane-projected Sun direction, about r×v; 0 = orbital noon) computed from
  each exposure's header state vector; carried as `FitDataset.phase` (an R6 export regressor).
  Sanity: phase advances at 3.7–3.8 deg/min within orbits (= 360°/95.7 min); synthetic
  grouped-harmonic truth recovered exactly through both solve paths.
- Identifiability is good: 8469's 12 orbits repeat the *same* ~130° phase window (a direct
  shared-curve-vs-per-orbit test at fixed window); the 6-epoch proposals' orbits start at
  windows spread over most of the circle.
- **Verdict — null, per-orbit drift stays (ledger).** A shared phase-locked harmonic curve
  (k = 1–3, grouped per proposal or per orientation) cannot replace the free per-orbit drift
  polynomial anywhere: on the single-guider proposals it fails catastrophically on y
  (CV 9.9–12.2 mas vs 2.5–3.5 with drift terms — the ~10 mas/orbit y drift is not a
  repeatable function of phase across epochs); on 8469 the shared curve carries only
  0.99/0.48 mas rms (vs the 2.78/1.71 mas per-orbit drift displacement) and CV is unchanged
  when added on top of drift=2 (3.96/2.42 vs 3.94/2.39). Adding breathing to drift=1 on
  10386 *worsens* y CV (2.81 → 3.26). Intra-orbit astrometer drift is **orbit-specific
  thermal history** (consistent with the drift being per-FGS internal, not common pointing), not
  phase-locked breathing at the 1–2 mas level of these data.
- **Drift-order question resolved:** in the *joint* four-proposal
  model (shared OFAD + per-epoch SSE) quadratic per-orbit drift beats linear on every
  proposal and both axes (CV 3.18/2.54 vs 3.22/2.63;
  `test_joint_drift_order_resolved`) — the per-proposal "drift=1 wins on y" preference on
  the 6-epoch proposals was drift terms compensating per-proposal field-model error, not a
  physical drift-order difference. `drift=2` is the standard; no per-dataset choice remains.

## (d) K1 S-curve centroid-shift correction (calfgsA, "walkdown drift")

Purpose: the FineLock centroid is defined by the Fine Error Signal null; PMT-pair sensitivity
mismatch makes the achieved null differ between the WalkDown determination of DIFF/SUM and the
subsequent FineLock tracking. calfgsA corrects the position using the S-curve slope:

```
x_fl_frac = (PMTXA_fl − PMTXB_fl) / (PMTXA_fl + PMTXB_fl)      output_table.f:1784-1787
x_wd_frac = (PMTXA_wd − PMTXB_wd) / (PMTXA_wd + PMTXB_wd)      output_table.f:1806-1809
x_shift   = (x_fl_frac − x_wd_frac) × K1x                       output_table.f:1811   (same for y)
```

K1x/K1y ("REF axis S-curve inverse slope", arcsec per unit fractional signal) are interpolated
**linearly in X only** from a small per-FGS lookup table, descending-X ordered, with flat
extrapolation beyond the ends (`get_k1s.f:70-97`); the table's Y column is read but unused. K1 is
then inflated for background: K1 ×= 1 + (A_dark+B_dark)/(A+B−A_dark−B_dark) per axis
(`get_k1s.f:99-107`), with dark counts from the on-orbit background measurement or, if absent,
hardcoded defaults (4.0 for FGS2/3; FGS1: 3.6233/1.5657/3.6579/5.8926 for XA/XB/YA/YB —
`output_table.f:1763-1776`).

Reference files (`calfgsa-original/ref/`), selected by `read_k1s.f`: epoch split PRE_SM/POST_SM
at 1994.033 (SM1) applies **only to FGS 3**; FGS 1 always gets `k1s_fgs1.post_sm`, FGS 2
`k1s_fgs2.post_sm` (`read_k1s.f:56-86`; the source hardcodes absolute reference paths).
Format: 4 whitespace
columns X(″), Y(″), K1x, K1y. Known hazards, verified against the delivered files:
- Fixed-format read `(1x,f6.1,4x,f5.1,14x,f6.4,5x,f6.4)` (`get_k1s.f:72`): on the 2-decimal
  FGS 3 post-SM table it truncates X/Y to one decimal (e.g. 400.51 → 400.5) — K1 values parse
  correctly; the position knots lose ~0.01″. Harmless in effect, but a faithful reimplementation
  must not inherit the fragility.
- `k1s_fgs2.post_sm` is **empty (0 bytes)**: num_k1s = 0, the interpolation loop never runs, and
  K1 stays at the caller's −1.0 sentinel → a nonsense negative shift for any FGS2-astrometer
  data. Missing calibration content; design around it.
- `k1s_fgs1r.post_sm2` exists (ascending-X order, literal TAB characters in the K1 columns) but
  is **never opened** by `read_k1s.f` — the FGS1r post-SM2 era uses the FGS1 table. Both the tabs
  and the ordering would break `get_k1s.f` if naively wired in.
- `k1s_fgs1.post_sm` is not strictly monotonic in X (rows 405.4, 448.5, 279.5 …) — the
  descending-order interpolation assumption is violated at the top of the table.
- TRANSFER mode bypasses the machinery entirely with hardcoded `x_shift = 0.0`,
  `y_shift = +0.001` arcsec (`output_table.f:1827-1830`) — an undocumented magic number.

**pickle-fgs:** compute the correction from first principles at the sample level — the
calfgsA-style FES chain (background subtraction, DIFF correction, S-curve slope); derive slopes
from each observation's own WalkDown rather than a static 1990s lookup where the data allow, and
keep the K1 tables as a cross-check. Propagate the correction's uncertainty (it inherits PMT
photon noise from both intervals).

**Measured (proposal 8469; `picklefgs.walkdown`, locked in
`tests/test_walkdown.py::test_8469_walkdown_shift_verdict`):**

- Implementation notes: slopes are fitted in *object space* (offset from the FineLock median
  via `ss_to_xy`, no encoder-count/arcsec conversion traps); `shift = (frac_fl − frac_wd)/s`
  with the *signed* slope s = dFES/daxis, so corrected = measured − shift. Background comes
  from calfgsA's per-FGS defaults — the slew phase cannot supply it (the star is already in
  the IFOV: slew PMT means are ~100× dark on 8469). Every one of the 420 exposures has a
  usable WalkDown (~114 samples ≈ 2.9 s).
- **The S-curve is real and well measured**: pooled (per-exposure-intercept) slopes
  x **−17.60 ± 0.15** /arcsec (25 132 samples), y **−26.2 ± 0.8** (913 samples; the y
  approach is fast — 3–5 near-null samples per exposure, so y always uses the pooled
  fallback while x is own-fittable in 402/420). |K1| = |1/s| = **57/38 mas** per unit
  fractional signal, vs the calfgsA tables' 20–44 (ours are 40 Hz-jitter-smeared, hence
  shallower). Synthetic end-to-end test recovers injected achieved-null offsets to 0.02 mas.
- **The correction is sub-mas and its verdict is a null (ledger)**: predicted shifts
  x median +0.51, rms **0.79 mas**; y −0.40, rms **0.45 mas** — an order of magnitude below
  the σ_sys = 3.28/1.98 mas per-acquisition floor they were hypothesized to explain.
  Regressing drift=2 residuals on the shift gives coefficient **+0.09 ± 0.20** (x) where
  ~+0.8 is expected if achieved-null offsets propagate into medians (in-sample parameter
  absorption accounts for the shortfall from 1); the slope-free dfrac form gives
  −0.006 ± 0.013 arcsec vs the physical −0.057. Applying the correction with either sign
  worsens CV (x 3.938 → 3.992/4.099 mas). **The per-acquisition white x offset is not the
  K1/WalkDown S-curve-null effect.** Per-exposure dfrac_x does carry real variance beyond
  its ~0.0065 measurement noise (rms 0.0124 → a genuine ~0.6 mas acquisition-to-acquisition
  null wander), but even that does not appear coherently in the medians.

## (e) Lateral color (research area)

Refractive elements (five-element corrector group, polarizing beam splitter, filter, Koester
prisms) impose a color-dependent wavefront tilt → position displacement (and S-curve stretch,
a Transfer-mode concern) (DHB §5.2.5 p.110). Uncorrected, it masquerades as HST-roll-dependent
motion of a target relative to reference stars of different color. Estimated ~1 mas when the
color difference exceeds ~1 magnitude; **"the size and sign of this effect … are not well
understood"** (DHB p.110). IHB Table 5.1: ~1 mas per δ(B−V)=1, yearly calibration at FOV center,
residual 0.1 mas. Historically applied at the gaussfit/program level using the target's B−V.
**No public coefficients or functional form exist.**

**pickle-fgs:** solve for lateral-color terms (linear in color, possibly ×roll geometry) against
Gaia BP−RP across the reference field. Caveats: BP−RP is an imperfect proxy for the FGS F583W
bandpass response, an M35 lateral-color regressor is limited by the narrow cluster color spread,
and position dependence should be modeled. Science fields with red/blue mixes (and bright targets
vs faint references) are where this matters; treat as a fit-and-validate research task, not a
lookup.

**What the standard recipe applies** (`scripts/measure_star_terms.py`, `products/fgs1r_star_terms.json`,
`picklefgs.latcol.StarTerms`): a colour and a brightness term, removed from every star of a field, target and
references alike:

    measured = true + a (BP−RP − 0.9) + b 10^(0.4 (min(G, 15) − 14))      per axis, ideal frame

They are measured on the reference stars of all science fields: each field is solved with the four coefficients
free, and the information of the fields is added. Errors come from resampling whole fields.

| 15,790 reference exposures | a_x [mas/mag] | b_x [mas at G 14] | a_y | b_y |
|---|---|---|---|---|
| before January 2009 | +0.86 ± 0.18 | −0.34 ± 0.07 | +0.22 ± 0.12 | −0.19 ± 0.07 |
| after | +0.77 ± 0.27 | −0.50 ± 0.12 | +0.17 ± 0.14 | +0.07 ± 0.11 |
| **all (adopted)** | **+0.84 ± 0.17** | **−0.37 ± 0.06** | **+0.20 ± 0.09** | **−0.13 ± 0.06** |

- *Independent check* (numbers from when the terms were introduced). Parallax responds to a shift of the target in x almost one to one (−1.0 mas/mas), because HST's roll
  follows the season. No target entered the measurement, yet the parallaxes of the clean single stars move closer to Gaia
  DR4: scatter of z 1.06 → 0.88, and the mean z of the F5ND and F583W targets goes from −0.41 and +0.28 to −0.02 and 0.00.
- *The colour term does not depend on field position*: slopes with x, y, x² and y² are all zero within 1.3 σ.
- *Form of the brightness term* (likewise). The background counts of the two tubes of an axis differ, which shifts the balance point
  in inverse proportion to the star's counts. The reference exposures want this growth to stop near G 15: ln L gains 48.0
  with the limit there, 46.0 at 14.5, 43.3 at G 14, 44.0 without a limit, and 43.2 for a term linear in G. Why it stops is not known.
- *F5ND targets* enter with their magnitude behind the filter, G + 5.2. The stars that calibrate the cross-filter wedge
  have G 8–9.6, so behind the filter they are as faint as G 13–15 and carry a brightness shift of −0.2 to −0.6 mas in x that
  a G 4 target does not have. It is removed from the wedge samples before the wedge model is fitted.
- The uncertainties are shared by all epochs of a target and are part of its covariance.

**The dedicated calibration field** (`scripts/build_lateral_color.py`, frozen in `products/fgs1r_latcol.npz`): on the
purpose-built LATCOL field (12 stars, BP−RP 0.21–2.24, two rolls ~170° apart per epoch, six epochs
2001.0–2006.0) the joint solve gives **Lx = +1.05 ± 0.67, Ly = +0.01 ± 0.42 mas/mag** at pivot BP−RP = 0.856, with σ set by a
colour-permutation null. The slope is not significant on its own. It is applied to the target
only, on F5ND fields, as a shift of the cross-filter prior with its full uncertainty
(`fit_target_astrometry(latcol_model=...)`); there it is 100 % degenerate with the wedge.
After the January 2009 mirror adjustment only two orbits exist (11872, 2009.97, rolls 340° and 175°). They give
Lx = −0.1 ± 0.5 mas/mag: consistent with no term, and 1.4σ from the earlier value. Later F5ND epochs therefore share
an extra error of 1.05 mas/mag × (colour − pivot) per axis.

## (f) Cross-filter (F583W ↔ F5ND) correction

Position mode uses only F583W (wide) and F5ND — a neutral-density **attenuator of ~5 magnitudes**
used when the target is too bright for F583W (V ≲ 8–9).
Switching filters shifts the measured position; uncorrected, this is another roll-dependent
pseudo-motion between a bright science target (F5ND) and its faint reference stars (F583W)
(DHB §5.2.6 pp.110-111). PUPIL is unsupported in Position mode (changes the field-dependent
distortion; no OFAD exists for it).

> **PUPIL in the archive.** "Unsupported" did not mean "unused":
> the MAST census counts 3234 pre-2000 and 2122 post-2000 exposures with PUPIL, and whole
> POSITION-mode visits of a 1992 FGS3 series (proposal 2939) are PUPIL throughout. PUPIL is the 2/3 pupil stop (DHB §1.4 p.7, §5.2.5 p.112) —
> **not** a second name for the F5ND attenuator, in either era. `science.census_field`
> therefore classifies PUPIL exposures into their own `"pupil"` role: they can neither
> join the F583W reference plate (whose OFAD does not apply to them) nor be mistaken for
> attenuated wedge witnesses. Using them at all would require a PUPIL distortion solution
> we do not have.

The only calibration on record: a three-orbit test, one V = 8.08 star at **three pickle
locations**, 12 F583W/F5ND pairs (24 observations). Shifts were **field-dependent and up to
7 mas in x and y**, with ~1 mas formal errors. Applying these corrections anywhere but the three
measured positions is "risky"; nearly all bright-target science therefore used F5ND at pickle
center, where the uncertainty is ~1 mas (DHB pp.110-111). IHB Table 5.1: ~7 mas → <0.2 mas at
center. **No field-dependent model or coefficient set is public.** Cross-filter handling was
historically an unresolved open problem.

**pickle-fgs:** measure the wedge from archival alternation sequences and carry it as an explicit,
propagated nuisance. On real fields a *free* wedge is 86–99 % correlated with the target's
parallax, because HST roll is tied to season and so to the parallax factor. An independent
calibration is therefore required.

**Calibration data** (from the full MAST census, `scripts/census_fgs_mast.py`): the handbook's
three-orbit test is proposal 6148 (FGS3, 1995). For FGS1r, proposal 10012 visit 02 and the
UPGREN69, LATCOL-REF10, HD 233877, HD 31975 and SAO 185689 visits of 2000.9–2006.0 alternate F583W
and F5ND on one star.

**Estimator** (`crossfilter.measure_wedge_blocks`): per star and contiguous block,
pos(t) = drift polynomial(t) + w·[F5ND], fitted to de-aberrated FineLock medians. No plate,
catalog or prior enters, so the result does not depend on Gaia.

**Frozen model** (`scripts/build_crossfilter_wedge.py` → `products/fgs1r_crossfilter_wedge.npz`;
24 samples, 7 stars, 4 fields):

    wx(x) =  8.035 − 2.25e-3 x  mas   (scatter floor 0.67)
    wy(x) = −0.551 − 3.01e-3 x  mas   (scatter floor 0.33),   x in arcsec

At the usual bright-target spot (−2″, 727″): wx = 8.04 ± 0.69, wy = −0.54 ± 0.35 mas. Terms in y,
time, roll and colour are all below 1.1σ; y is only covered over 613–751″. Repeated visits at fixed
detector positions show no time variation (wx slope −0.02 ± 0.10 mas/yr).

**After the January 2009 mirror adjustment** six star-orbits have both filters: UPGREN69 (2009.26), HD 233877
(2010.03; both 11872) and two Hyades stars (2013.9, 13608), at x = −3…124″, y = 701–754″. Measured minus frozen model:
−0.30 ± 0.36 mas in x (χ² 2.6 / 6) and −0.68 ± 0.33 in y (5.3 / 6). The model is kept; later F5ND epochs
share an extra error of 0.4 / 0.7 mas (`jointplates.with_late_f5nd_error`). x is the axis that matters: at two opposite rolls a
wedge error in x moves the parallax one to one, one in y by less than a tenth.

**Use:** `fit_target_astrometry(wedge="model")` applies the prediction at the target's detector
position as a Gaussian prior. Bright validation stars show extra field-to-field scatter in their
free wedges, so the validation applies the recalibrated prior of `validation/error_rules.md`,
rule (iii).

