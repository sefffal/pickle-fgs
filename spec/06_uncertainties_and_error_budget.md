# 06 — Uncertainties and the Error Budget

**Purpose.** Document (a) why the uncertainties reported by the original `calfgs` pipeline are
suspect, with exact code citations, and (b) the uncertainty model pickle-fgs must implement
instead. This is not a side issue: honest uncertainty propagation is one of the primary
scientific contributions of this pipeline.

---

## 1. The smoking gun: what calfgsA actually reports as "uncertainty"

The community has long suspected that published FGS astrometric uncertainties are "oddly
good" and the derived orbital uncertainties implausibly small. With the calfgsA source in
hand (`calfgsa-original/`), the mechanism is now traced end to end.

### 1.1 The reported σ is pure within-FineLock sample scatter

The per-observation X,Y uncertainty is computed in
`calfgsa-original/fsrc/xy_position_null.f`. After converting each 40 Hz star-selector
encoder sample to (X, Y) via `SS_to_XY_for`, the code accumulates residuals about the mean
and reports the **sample standard deviation of the 25 ms samples within a single
FineLock/DataValid interval** — nothing else:

```fortran
c xy_position_null.f:382-384
      X_diff2 = X_diff2 + (X - X_ave(ifgs))**2
      Y_diff2 = Y_diff2 + (Y - Y_ave(ifgs))**2
      XY_diff = XY_diff + (X - X_ave(ifgs)) * (Y - Y_ave(ifgs))

c xy_position_null.f:390-391   <-- the reported uncertainties
      X_X_ave(ifgs) = dsqrt (X_diff2 / (npts-1))
      Y_Y_ave(ifgs) = dsqrt (Y_diff2 / (npts-1))

c xy_position_null.f:401-402   <-- covariance/correlation
      X_Y_COV(ifgs)  = XY_diff / npts
      X_Y_COR(ifgs)  = XY_diff / x_stdevp / y_stdevp / npts
```

The pipeline's own output legend confirms this is the intended meaning
(`calfgsa-original/ref/header.tmp:14-15`):

```
X_X   standard deviation of X0 finelock/datavalid data
Y_Y   standard deviation of Y0 finelock/datavalid data
```

Robust analogues (`X_MAD`, `Y_MAD`, from `get_median.f`) are also reported, but they are the
same quantity: internal scatter of one exposure.

Note also the internal inconsistency: the reported standard deviations use the *sample*
normalization `/(npts-1)` (lines 390-391) while the covariance and correlation use the
*population* normalization `/npts` (lines 401-402). Harmless at npts ≈ 10³–10⁴, but
symptomatic of the error model receiving little attention.

### 1.2 The "corrected" uncertainty columns are verbatim copies of the raw scatter

After the differential-velocity-aberration call (`c_correct`), `output_table.f` writes the
velab-corrected *positions* but simply copies the **uncorrected raw scatter** into the
"corrected" uncertainty columns:

```fortran
c output_table.f:1015-1018  (columns defined at output_table.f:477-480 as
c  X_CORRECTED / Y_CORRECTED / X_X_CORRECTED / Y_Y_CORRECTED)
      r8_value(45)  = x_medc(1)      ! velab-corrected median X
      r8_value(46)  = y_medc(1)      ! velab-corrected median Y
      r8_value(47)  = x_x_ave(1)     ! "X_X_CORRECTED" == raw within-exposure scatter
      r8_value(48)  = y_y_ave(1)     ! "Y_Y_CORRECTED" == raw within-exposure scatter
```

No term is ever added for:

- OFAD residuals (≈1–1.5 mas center, 3–4 mas at pickle edges — DHB p.109);
- star-selector calibration (ρ_A/κ_A) uncertainty and its secular drift;
- breathing / intra-orbit thermal shifts (up to ~20 mas, typically ~5 mas);
- drift/dejitter model residuals (~2 mas rms with correction — DHB p.113);
- cross-filter (F5ND↔F583W) and lateral-color calibration uncertainty;
- DVA correction uncertainty (±0.3 mas — DHB p.112);
- encoder LSB table residuals (~0.1–0.3 mas — IHB p.89, DHB p.104).

### 1.3 Downstream inheritance: gaussfit weights

The program-level astrometric fits (parallax,
proper motion, orbits) in gaussfit weight each corrected position by the
**standard deviation of the individual measurement**. The FineLock
scatter — photon noise plus high-frequency
jitter over ~1 minute — thus became the measurement weight for multi-year orbital fits.

**Consequence.** The within-exposure scatter is typically well below 1 mas (it measures the
40 Hz repeatability, cf. IHB p.89: centroid repeatability 0.7 mas for V < 14.5), while the
honest per-observation error floor is ~1–2 mas of systematics. Chi-squared-based parameter
uncertainties inherit the underestimate, and correlated systematics (shared calibration,
shared breathing model) are treated as independent white noise, shrinking orbital-parameter
errors further. This is a sufficient mechanism for the community's observation that stated
orbital uncertainties are implausibly small. (Published UT-Austin work partially mitigated
this at the "program level" — e.g., noise floors and residual-based rescaling — but the
treatment is not reproducible from public material.)

---

## 2. What honest errors look like: the documented budget

### 2.1 IHB Table 5.1 (FGS1r Position mode, IHB pp.88-90)

| Correction | Pre-calibration extent | Residual after calibration (mas) | Notes |
|---|---|---|---|
| **Exposure level** | | | |
| Background/dark counts | – | – | handled via integration time (NEA) |
| Star-selector encoder fine (7 LSB) bits | ~1 mas | 0.1 | applied in SSA,B → X,Y conversion |
| Centroiding | magnitude-dependent | ~1 (V<15), ~2 (V>15) | median filter |
| Relative PMT sensitivity | ~4 mas (V>15) | 0.1 | PMT mismatch adjustment |
| Differential velocity aberration | ±30 mas | 0.1 | geometry + ephemeris |
| OFAD (relative distortion) | ~500 mas | ~0.3 | STScI calibration in F583W |
| Lateral color | ~1 mas per δ(B−V)=1 | 0.1 | yearly, FOV center only |
| Cross filter (F583W↔F5ND) | ~7 mas | <0.2 (center) | FOV center only |
| **Visit level** | | | |
| HST jitter | 2–4 mas quiet; 10–150 extreme | <0.1 (quiescence) | from guide-star motion |
| Drift | 5–20 mas (2 GS FineLock); 12–60 (1 GS + gyro) | <0.2 | check-star models |
| **Epoch level** | | | |
| OFAD + plate-scale temporal evolution | ~100 mas/yr | 0.2 | LTSTAB monitoring |

### 2.2 DHB Chapter 5 cross-checks (Nelan & Makidon 2002, v4.0)

- Encoder LSB truncation/calibration: ±0.3 mas (p.104).
- Positional repeatability: ~1 mas for V < 14.5, ~2 mas at V = 16 (p.105).
- OFAD: post-calibration residuals slightly over 1 mas per axis (≈1.5 mas per measurement)
  in the pickle center; 3–4 mas toward edges/azimuthal extremes (p.109).
- Lateral color: ~1 mas (p.110). Cross-filter: up to ~7 mas, formal calibration error ~1 mas,
  measured at FOV center only (p.111).
- DVA: corrections up to 30 mas, residual ±0.3 mas (p.112).
- Jitter: corrections typically ~1 mas (occasionally 5 mas); residual ±0.3 mas in quiet
  times (p.113). Drift: 2–7 mas per orbit (two-FGS guiding), up to 70 mas (one FGS);
  corrected residuals ~2 mas rms vs up to 15 mas uncorrected (pp.113-114).

### 2.3 Bottom line (IHB §7.3.3, p.140)

> "FGS3 achieved ~1.2 mas (rms) precision per HST orbit, while FGS1r has demonstrated
> ~0.8 mas rms precision per HST orbit … parallax measurements accurate to 0.3 mas in as
> little as 12 HST orbits … Below ~0.2 mas irreducible systematic errors dominate."

**Any pipeline output whose per-observation σ is far below ~0.8–1.2 mas per orbit without an
explicit, validated accounting of the systematic terms above should be treated as
underestimated.** This is precisely the calfgsA situation.

---

## 3. Requirements for the pickle-fgs uncertainty model

R1. **Propagate from the photon level.** Start from PMT count statistics and 40 Hz sample
    scatter, but treat that as *one term* of the budget, not the budget.

R2. **Carry calibration-parameter uncertainty.** The Gaia-anchored instrument solution
    (star-selector geometry ρ/κ, OFAD polynomial coefficients, per-epoch offsets) must
    produce a parameter covariance, and every science measurement must propagate it —
    inducing the correct *correlations between observations sharing a calibration epoch*.
    Marginalize (not just point-estimate) wherever tractable.

R3. **Model terms as stochastic components, not corrections-without-errors.** Drift/breathing
    and dejitter models contribute their fit covariance to the target position. A correction
    with no uncertainty attached is forbidden by construction in the API.

R4. **Explicit error floor policy.** Where a systematic is not (yet) modeled (e.g., an
    unmodeled lateral-color term), include a documented, validated floor term rather than
    silence. A magnitude-dependent noise floor (1.5–5 mas) is a reasonable precedent
    (see `07_prior_art.md`).

R5. **Empirical validation is part of the definition of done.**
    - χ² / coverage tests on held-out Gaia stars in the calibration fields (is z = residual/σ
      unit-normal?);
    - repeat-visit scatter vs reported σ for science targets;
    - split-half tests within exposures and within visits;
    - reported-vs-realized parallax error on validation targets against Gaia
      and literature values.

R6. **Export full covariance + nuisance metadata for Octofitter.jl.** Production orbit
    modeling is **out of scope** for pickle-fgs; the deliverable is calibrated epoch
    astrometry that Octofitter can ingest, including:
    - per-measurement 2×2 covariance **and** the cross-measurement covariance induced by
      shared calibration/nuisance parameters (or, equivalently, the design matrices /
      basis-function values needed to marginalize them in the fit);
    - nuisance/instrument metadata per measurement: FGS unit, filter/attenuator (F5ND vs
      F583W), calibration epoch and coefficient-set provenance, guide-star configuration,
      breathing/drift regressor values, roll angle, B−V (or Gaia color) used;
    - explicit units, epochs, and frame (Gaia DR4).
    Octofitter can marginalize over hundreds of nuisance variables; pickle-fgs's job is to
    expose them honestly, not to hide them inside pre-corrected numbers.

---

## 4. Implementation status

The error model is implemented in `picklefgs.fitdata` (calibration solve) and
`picklefgs.science` (sparse science fields), with acceptance tests in
`tests/test_fitdata.py`, `tests/test_multiproposal.py`, and `tests/test_science.py`.

### 4.1 Calibration-field error model

The per-exposure prediction error is **σ² = σ_sys² + σ_scatter² + σ_fit²·h**, where σ_sys is a
dof-corrected white systematic floor (R4), σ_scatter is the within-FineLock scatter, and h is
the design leverage that propagates the calibration-parameter covariance (R2). On the
single-epoch calibration proposal 8469 the floor is **3.28/1.98 mas** (x/y) against a 0.09 mas
scatter standard error — i.e. the calfgsA-style scatter-only error is ~30× optimistic — and
leave-one-star-out reduced χ² is **1.05/1.07** (R5). Without the leverage term it is 1.44/1.45:
propagating parameter covariance is a *necessary* term, not a refinement.

On multi-epoch data a white per-proposal model **under-covers** (held-out χ²red up to ~1.8),
driven by a star-level systematic (between-star CV rms 2.7–3.5 mas vs ~0.9 noise-predicted)
that anticorrelates in x between roll-flipped and unflipped epochs. The joint four-proposal
solve with a shared OFAD + per-epoch δρ_A/δκ_A (spec/03 §4.1) brings held-out χ²red to
**1.13/1.24**; the ss_params joint path carries covariance via the joint Gram inverse
(a documented per-axis dof-split approximation in `fitdata.InstrumentFit`). Per-dataset σ_sys
floors (`fitdata.sigma_sys_grouped`, effective parameter count p_g = Σ leverage h_i over the
group) then fix each dataset's calibration and unmask a uniform under-coverage on the
multi-epoch proposals.

That unmasked stratum is a **star-level correlated term**: σ_star from held-out star means is
**1.1–2.0 mas per axis**, correlated *within a star across exposures* (star-mean χ² ≫
per-exposure χ²). Gaia formal errors are excluded as the source (expected propagated per-axis σ
is only 0.25–0.38 mas), and flip-corrected star means correlate strongly across proposals
(x r = +0.6…+0.8, y r = +0.9), i.e. a persistent, star-anchored offset — consistent with
catalog error beyond formal (unresolved-binary photocentre/PM bias passing RUWE < 1.4) and/or
an FGS star-dependent centroid bias, geometrically degenerate with an odd-parity
detector-fixed field residual (the two orientations differ by ~180°). The honest treatment is a
**star-level covariance block in the export / a GLS variance component in the solve**, not a
larger white floor; because it does not average down across epochs, it matters most in the
few-reference-star science case.

### 4.2 Sparse science-field propagation

For a science field (~5 Gaia references, frozen M35 field model, per-orbit plates + drift from
references only) the per-exposure target error follows the same form with the science fit's own
white floor. Two structural additions matter: (i) *per-orbit normal points*
(`science.target_normal_points`) — the plate-leverage term is common to all exposures of an
orbit, so exposures are collapsed to one normal point per orbit (whitened normal-point
residuals against synthetic truth have variance ≈ 1); (ii) *astrometric-fit parameterization at
the mean data epoch* — parameterizing position at the Gaia epoch (2017.5) against a 2003–2005 arc
makes position and PM 99.9% correlated and collapses the covariance numerically.

Guards proven necessary on real fields: **catalog completeness** (a reference missing from the
field catalog is silently anchored to a neighbor tens of arcsec away), **reference RUWE**
(a RUWE-14 binary among five refs left ±3.5 mas star-level residuals), and a **FineLock-scatter
gate** (a failed-acquisition median with 20 mas scatter SE drags a 10-row plate by ~1 arcsec).
The reference stars' star-level correlated term (§4.1) propagates into the plates as a
quasi-static per-star pull; with 4–5 references it contributes a ~0.6 mas correlated floor to
every epoch position that a purely white model does not see.

### 4.3 Per-star reference nuisance offsets and the export configuration

Each fitted reference can carry a sky-frame correction Δ (true = Gaia + Δ) with a zero-mean
Gaussian prior (width ≈ the measured σ_star), solved jointly with the plates
(`science.StarOffsets`, `reduce_field(star_offset_prior_mas=…)`). The full plate+offset
posterior covariance propagates into the target normal points as a dense covariance (orbits
correlated through the shared reference frame) and the astrometric fit goes GLS via Cholesky
whitening. Synthetic calibration recovers injected catalog offsets with whitened errors ≈ 1.

Once the cross-filter wedge is pinned by its independent calibration (spec/05 (f)), the honest
export configuration is **constant per-star sky offsets + frozen wedge**: the target parallax is
prior-insensitive (constant sky offsets cannot mimic parallax) and the white floors drop honestly.
A per-field χ²red check is mandatory before trusting the dense covariance on a new field.
Per-(star, roll-family) offsets are a useful free-wedge *diagnostic* for localizing a static
error but are refuted for production (they over-correct once the wedge is frozen).

### 4.4 Detector-frame drift

Some fields show a slow linear drift of the target relative to its references in the detector
frame. A sky-frame constant plus linear term is position plus proper motion, but a detector-frame
one is not absorbed by the astrometric fit: unmodelled, it costs about −0.42 mas of parallax per
mas/yr. It is identifiable only with at least two roll families. `picklefgs.driftprobe` measures
it, and the export can carry it as two free nuisances (`fit_drift=True`, spec/09). Its cause is
unknown.

### 4.5 Star-selector calibration uncertainty

The star-selector offsets between calibration epochs come from a Gaussian process
(`picklefgs.sse_gp`). Its posterior covariance is propagated through the plates into every target
normal point (`science.sse_np_cov`).

After the January 2009 mirror adjustment the offsets have their own model (spec/03 §4.1): a quadratic plus independent
scatter from orbit to orbit. On fields of six reference stars it contributes ~1.6 mas to one epoch's position in 2009.6–2015 and 2.9 mas
in 2018.7, against 0.5 mas in 2004.5 (`docs/calibration.md`). Nothing correlates across the adjustment, and visits on its two
sides are separate roll families: neither the linear plate terms nor the detector-frame star offsets carry over.

### 4.6 Reference stars that are not single

Stars that Gaia DR4 solves as astrometric binaries stay in the frame with a wider offset prior
(4 mas); accelerating and environment solutions are dropped, except where too few stars would be left. Stars with
another catalogue source within 1″, and probable unresolved pairs, stay with a loose position (§5). `docs/calibration.md`
has the evidence.

## 5. The standard recipe: all orbits of a field in one solve

`picklefgs.standard.reduce_target`, built on `picklefgs.jointplates.solve_standard`.

**Why.** Solving every orbit on its own gives it a free affine plate and a drift: 4 numbers per axis, often from about 7
reference exposures. A mis-locked reference can then disappear into the plate, leave normal residuals, and displace the target
instead. Orbits that looked like wrong locks of the target were often this.

**Exposures.** The position is the median of the samples taken after the sensor settled (`crossmatch.settled`). The fine-lock flag can
be set while it still slides onto the star, by up to an arcsecond; 1 % of all exposures were off by more than 1 mas for this
reason and still looked quiet. An exposure that is on the star for less than a third of its time does not count. A visit that
spans two HST orbits is split.

**Model.** Everything is linear and Gaussian, given the noise widths, which are fitted by marginal likelihood with a prior from all
fields (§5.2).

1. Target exposures enter with one free position per orbit: they constrain the drift, not the target's place.
2. Rotation is free in every orbit. Scale and shear share one value per roll family, with a fitted scatter from orbit to orbit, and a prior
   from the M35 calibration orbits (`products/fgs1r_plate_shape.json`), which follows their slow drift.
3. Each star has an offset per roll family, fixed on the detector (residual field distortion), one per season and one per orbit.
   The target gets all three as well. A season is the visits at one roll angle within a few weeks.
4. The scale and shear also have a part common to a season (§5.1).
5. Color and brightness terms are removed from every star (spec/05 (e)).
6. A reference star is off its Gaia place by 0.74 mas per axis (§5.2). References whose position is not trusted (probable pairs, Gaia binaries) keep a loose position. They still measure how the plate
   changes from orbit to orbit.
7. A target that demonstrably scatters within its seasons beyond all this gets the difference added to its errors (`TGTJIT`, §5.3).
   That is so for 9 of the 114, with 0.8–1.8 mas. The cause is unknown.

**Wrong locks.** FGS1r sometimes stops on the fringe next to the right one. Of 128 such exposures along one axis, 121 were
displaced by +70 ± 7 mas in y and none by −70: the sensor approaches from one side. The search tries every subset of up to three
exposures per orbit, whole stars, and stars displaced throughout a roll family, always leaving two different stars, in this order:

- first at a-priori noise widths. Fitted first, the widths would absorb a few wrong locks as "scatter" of 13–17 mas, at which 70 mas is
  unremarkable;
- then with fitted widths, and with a preference for the neighbouring fringe, which settles the case of two exposures against two.

An orbit whose references alone reject the common scale and shear (ln Bayes factor > 5) is left out. Two safeguards: it is never
judged against a scatter smaller than that of the M35 calibration orbits, because a few orbits can agree by chance; and the search
for wrong locks is repeated without the influence of the rejected orbits, because a single bad exposure can take its orbit with it. If
wrong locks explain such an orbit nearly as well as a plate of its own, it is judged again. None of this uses the target's position.

**What does not carry over between orbits.** Visits on the two sides of the January 2009 realignment are separate roll families.

**Warnings.** A reference without a fringe check (`UNVETREF`) and star widths above 10 mas (`SUSPECT`) are written to the file's header.

**Not corrected, known.** (a) The zero point of the fringe lock wanders for faint stars, and the photometers show it: the position moves
by about −20 mas in x and −28 mas in y per unit of (A−B)/(A+B) at lock. In tests, removing this lowered the scatter of G 14.5–15.5
reference stars from 1.5 to 1.0 mas in x and from 1.7 to 1.0 mas in y. It is in the stated errors as scatter. (b) Scattered light of a very bright target can make a reference look like a pair; it is then
loose without need, which costs at most a few per cent. (c) The pair test averages the two axes, so a pair along one axis can escape it.
(d) A reference is assumed to move as Gaia says; one that does not is found by its drift in `scripts/field_report.py`. (e) The errors of
bright stars are 10–15 % too large (§5.4). (f) Exposures of faint reference stars scatter more than those of bright ones (12 % per
magnitude, ln L +365), but all references of a field share one width.

## References

- `calfgsa-original/fsrc/xy_position_null.f` (lines 382-402), `fsrc/output_table.f`
  (lines 465-480, 1015-1028), `ref/header.tmp` (lines 12-15).
- FGS Instrument Handbook v28.0 (2021): Table 5.1 (pp.88-90), §5.1.1 (p.89), §7.3.3 (p.140).
- FGS Data Handbook v4.0 (2002): Ch.5, pp.103-114.

### 5.1 What the orbits of one season share

**The effect.** Visits at one roll angle within a few weeks share part of their error, and it changes from one season to the next. A
solve that knows only errors per roll family and per orbit assigns it to the orbits, where it averages down. With one or two orbits
per season that is nearly harmless, because the per-orbit width grows to cover it; with six, the difference between two seasons looks
1.5 times more certain than it is (synthetic fields: χ² per degree of freedom 0.6, 1.4 and 2.3 for 2, 4 and 6 orbits per season). A
planet or binary shows in just that difference.

**How it was found.** The epochs of υ And (three to six orbits per season) disagree with the orbit that Gaia DR4 and the radial
velocities give: χ² 98 for 18 degrees of freedom between seasons, but only 45 for 80 within them. Its reference stars do the same.

**The model.** Two terms per season, both fixed on the detector: an offset of every star, the target included (`season`), and a change of
the field's scale and shear (`season_shape`). A field that never returns to a roll angle gets the same errors as without them.

**The widths.** Only a field that revisits its roll angles can measure them, so they need a prior from all fields (§5.2): a star shifts by
0.6–0.8 mas in the median. The reference stars of υ And shift by 1.0 mas, and the shape of its plate by 0.5 mas per 100″, four times the usual.
When the terms were introduced, their ln evidence was +144, most of it from υ And.

**What it changed.** The error of a season's mean relative to others grows by 8 % in the
median star and by up to 55 % (RR Pic, υ And, DT Cyg). Parallax errors are the same in the median; they grow by 40 % for XO-2, whose
parallax is the difference between two groups of orbits, and by 20 % for PG 0122 and CR Boo. No epoch moves by more than 0.5 σ.

**Not known: the cause.** Guiding on one star instead of two (33 of the 54 orbits of υ And) does let the field turn during an orbit
(ln L +5.3 for a rotation rate in those orbits, 0 in the others), but this moves the target by 0.1–0.5 mas only.

### 5.2 How large the errors are: one answer from all fields

A field measures most of its noise widths poorly. Fitted alone they scatter widely, and a width that comes out too large or too small goes
straight into the errors of the target. `scripts/noise_widths.py` therefore describes each width by a log-normal distribution over
all fields, fitted to their reference stars together (128 parts of fields; no target enters). The reduction uses these as priors,
separately for fields observed before and after January 2009 (`products/fgs1r_noise_widths.json`):

| Width | Before 2009 | After |
|---|---|---|
| exposure noise x / y [mas] | 1.19 / 1.34 (×/ 1.3) | 1.40 / 1.26 (×/ 1.3) |
| star, per orbit x / y [mas] | 1.00 (×/ 1.3) / 0.64 (×/ 1.5) | 1.10 / 0.75 (×/ 1.3) |
| star, per season [mas] | 0.63 (×/ 1.6) | 0.77 (×/ 1.4) |
| star, per roll family (residual distortion) [mas] | 1.11 (×/ 1.5) | 1.08 (×/ 1.4) |
| scale, shears, per orbit [mas per 100″] | 0.16, 0.23, 0.31 | 0.90, 0.56, 1.01 |
| scale and shears, per season [mas per 100″] | 0.13 (×/ 3.1) | 0.09 (×/ 2.5) |
| curved drift [mas per (10 min)²] | 0.52 (×/ 1.4) | 0.56 (×/ 1.5) |

**Offset of a reference star from its Gaia place: 0.74 ± 0.06 mas** per axis, one width for all fields. Until December 2026 it was set to 2 mas, which
all fields together reject with a ln evidence of −158. The 2 mas came from held-out stars of the M35 calibration (§4.1), when the model
had no other place for residual distortion. Since each star has an offset per roll family as well, it was counted twice.

### 5.3 Scatter of the target alone

`TGTJIT` once brought every series down to its degrees of freedom and gave 0.6 mas to the series too short to tell. That made errors too large: half of all
series exceed their degrees of freedom by chance, and those that fall below kept their errors. As a whole the 62 targets without a companion need nothing
(within seasons χ² is 0.92 ± 0.06 per degree of freedom without it), and neither do reference stars solved as targets. It is now added only
if chance would produce the scatter with a probability below 5 %. Nine of 88 series pass, all with less than 2 %; the next has 8 %.

### 5.4 Are the errors right?

Every reference star solved as if it were the target, 531 solutions (`scripts/held_out_stars.py`; parallaxes: 425 of them fitted like a target).
Before: the recipe until December 2026 with the same test.

| | Before | Now |
|---|---|---|
| Position: factor by which the errors should grow | 0.82 | 0.97 |
| Parallax: spread of (FGS − Gaia) / error | 1.10 | 1.01 ± 0.03 |
| Between seasons, χ² per degree of freedom | 1.06 | 0.98 |
| Within seasons | 1.12 | 1.05 |

**Bright stars do a little better than stated.** Their errors are 10–15 % too large. The five-parameter fits of the 61 single targets have a χ² of
0.77 ± 0.04 per degree of freedom: 0.72–0.76 for those seen brighter than G 14 and 0.91 ± 0.11 for the fainter ones. The 34 reference stars
brighter than G 11 agree (0.84 ± 0.07); all others are at 1.0. The parallaxes of the same targets scatter about Gaia by 0.83 of their errors.
Not the reason: the place in the field of view, the number of exposures per orbit, or a scatter from orbit to orbit that depends
on brightness; the reference stars exclude each of these as an explanation. Nothing is corrected for it.

