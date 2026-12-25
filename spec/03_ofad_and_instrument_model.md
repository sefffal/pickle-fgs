# 03 — OFAD and the Time-Varying Instrument Model

Primary sources: McArthur, Benedict, Jefferys & Nelan, "The Optical Field Angle Distortion
Calibration of HST Fine Guidance Sensors 1R and 3," 2002 HST Calibration Workshop, pp. 373–382
(cited below as **McA02 p.N**, on ADS); FGS Data Handbook v4 §5.2.4/§5.2.8 (**DHB**); FGS
Instrument Handbook v28 Ch. 5 (**IHB**); calfgsA source (cited **file:line**, provided by STScI,
not redistributed here).

## 1. What the OFAD is

The Optical Field Angle Distortion is the dominant systematic in FGS Position-mode astrometry
(McA02 p.373). It comprises distortion from the OTA + FGS optical train **and errors in the 14
most significant bits of the 21-bit Star Selector encoder values** (DHB p.109 — the 7 LSBs are
handled separately by the fine-bit calibration, see `spec/02`). The design distortion's largest
component (several arcsec) mimics a plate-scale change; non-linear low-frequency distortion is
~0.5 arcsec across the FOV (McA02 p.374). The correction depends only on position in detector
space — not magnitude, color, or exposure time (DHB p.109). Post-calibration residuals: ~1 mas
per axis in the central pickle (≈1.5 mas per measurement), growing to 3–4 mas at the pickle
edges and azimuthal extremes (DHB p.109). IHB Table 5.1: ~500 mas pre-calibration → ~0.3 mas
calibration error (p.89).

## 2. The distortion polynomial (McA02 Eq. 1)

Pre-launch functional form from Perkin-Elmer ray tracing (Dente & Abramowicz-Reed 1984,
ST-SE-3336), adequate "to the level of one millisecond of arc" (McA02 p.374). A 2-D fifth-order
polynomial, 16 terms per axis (constant + 2 linear + 3 quadratic + 4 cubic + 6 quintic; **no
4th-order terms**):

```
x′ = a00 + a10·x + a01·y + a20·x² + a02·y² + a11·xy
     + a30·x(x²+y²) + a21·x(x²−y²) + a12·y(y²−x²) + a03·y(y²+x²)
     + a50·x(x²+y²)² + a41·y(y²+x²)² + a32·x(x⁴−y⁴) + a23·y(y⁴−x⁴)
     + a14·x(x²−y²)² + a05·y(y²−x²)²

y′ = b00 + b10·x + b01·y + b20·x² + b02·y² + b11·xy
     + b30·x(x²+y²) + b21·x(x²−y²) + b12·y(y²−x²) + b03·y(y²+x²)
     + b50·x(x²+y²)² + b41·y(y²+x²)² + b32·x(x⁴−y⁴) + b23·y(y⁴−x⁴)
     + b14·x(x²−y²)² + b05·y(y²−x²)²
```

(x, y) = observed position in the FGS FOV; (x′, y′) = corrected position (McA02 p.374, Eq. 1).
**Verified against the printed page** (McA02 printed p.374): the transcription above matches
term-for-term, and both axes use the identical
16-function basis. Note the stray open-parentheses in the printed b12/b32 terms are typos in the
paper itself (not OCR artifacts); the symmetric reading used here is the only parseable one.

**The numerical a_ij/b_ij values are published nowhere in our document set.** McA02 gives only
residuals (Table 2, §5 below) and defers to Jefferys et al. (1994). They live in STScI/UT-Austin
reference files we do not have. This does not block pickle-fgs: we refit the same functional
form against Gaia DR4 (§7). Obtaining the original coefficient sets (via calfgsB)
remains valuable for cross-validation only.

### 2.1 The 13-term basis

Eq. 1 can be implemented dropping the constant and
two linear terms per axis (a00, a10, a01 / b00, b10, b01), since those are absorbed by the
per-orbit affine plate solution — leaving 3 quadratic + 4 cubic + 6 quintic = **13 terms per
axis** (all mutually linearly independent). This
reconciliation (16 = 13 + 3 plate-absorbed) is exact; pickle-fgs adopts the same split and
documents which affine content lives in the plates vs. the distortion model.
pickle-fgs implements this basis in `picklefgs.fitdata.ofad_basis` (normalization x/1000″).
Caution (measured, tests/test_fitdata.py): the 13-term basis is strongly collinear on the pickle
annulus (condition ~10⁵), so individual a_ij/b_ij are poorly determined under noise even when
the distortion *function* is tight — compare functions on the field, never coefficient values
(e.g. across epochs or against any recovered historical sets).

## 3. The four-frequency Fourier x-residual correction

After the polynomial fit, a systematic signature remains in the **x residuals as a function of
position angle within the FGS FOV**, different between FGS 3 and FGS 1, not representable by the
5th-order polynomial. McA02 removed it with a **four-frequency Fourier series** (in FOV position
angle): RMS ~1 mas over the full FOV, but peak-to-peak up to **7 mas in FGS 3** and ~**2.5 mas in
FGS 1** near FOV center. Origin unknown; possibly the FGS response to the spherically aberrated
HST beam (McA02 p.377, Fig. 2). The correction is cos(kθ), sin(kθ), k=1..4, θ =
atan2(y_n, x_n). Keep it as an optional, testable model component.

**Measured on proposal 8469 (`fitdata.fit_instrument(fourier=True)`; x-axis only,
per this section — fitting it on y degrades y CV):** the single-orientation dataset spans only
~79° of FOV position angle (50°–129°), where the 8-column basis is nearly degenerate with
plates+OFAD (design condition 1.3e5 → 2.3e6). Binned x residuals vs PA show no significant
structure (χ²/bin ≈ 0.9 fit / 1.4 CV); the joint fit buys a small x CV gain (3.98 → 3.84 mas
on the drift-clipped mask) with coefficients up to ~28 *arcsec* mutually cancelling to a
sub-4-mas rms function — extra smooth-field freedom, not an identified PA signature. Default
off; becomes a real, decidable experiment only with multi-orientation data (spring+fall
LTSTAB-style, cf. §4.2). The x-vs-y residual asymmetry on 8469 is instead *within-star,
per-exposure* noise (x 3.9 vs y 2.7 mas within-star; between-star x is exactly noise-predicted)
with no magnitude/radius/field dependence — a time-domain / FineLock-x process, partly
absorbed by the per-orbit drift terms below.

**Second data point (proposal 8897, tests/test_8897.py):** even with the fall/spring
180° flip in hand (8897 epochs 1–3 at roll ≈ 269°, epoch 4 at 90.8°) the term is still not
identifiable on one proposal: x CV 3.67 → 8.57 mas with coefficients up to ~1900″ — two distinct
orientations × 4 orbits cannot separate the 8-column basis from per-orbit plates + shared OFAD.
However, 8897's star-level CV residuals *anticorrelate in x (−0.44)* between the flipped epoch
and the others — direct evidence of an odd-parity unmodeled field term of ~2–3 mas (a Fourier-type
SSE misalignment is a candidate form). Decidable in the joint multi-proposal fit where ~1000
exposures share one OFAD across orientations.

**Verdict (joint four-proposal fit — the decidable configuration):** still not
identifiable, and harmful: naive-joint CV x 5.78 → 6.16 mas with coefficients up to ~91″
mutually cancelling, even with 28 orbits at three+ orientations sharing one OFAD. What the
x structure actually wanted was the per-epoch SSE-geometry drift (§4.1), which fixes the
flip anticorrelation without any PA term. **The term is retired** (`fourier=False` everywhere);
McA02's x Fourier signature either does not exist on FGS 1r at our sensitivity or is not
separable from SSE drift — revisit only if TRANSFER-mode or sub-mas work demands it.

**Per-plate drift (measured win):** McA02's solve included per-plate drift
parameters (§5); pickle-fgs implements per-orbit polynomial time terms
(`fitdata.fit_instrument(drift=1|2)`, reference time = orbit mean). On 8469 the plate+OFAD
residuals have mean lag-1 intra-orbit autocorrelation +0.20 (both axes) and per-orbit slopes
up to 0.3 mas/min (≈ ±5 mas over a 38-min orbit); drift terms improve leave-one-star-out CV
on both axes — mean per-axis 3.62 → 3.45 (linear) → 3.39 mas (quadratic), and with 4σ
clipping run under the drift model, 3.26 mas (13/332 clipped). Unlike the per-orbit SSE
offsets (§4.1), drift generalizes within a single epoch.

Drift-order and physical-form determinations (spec/05 (b)/(c), spec/07):
the free per-orbit polynomial is the right form — an orbital-phase-locked breathing curve
shared across orbits is a measured null (the intra-orbit motion is orbit-specific, not
day/night-phase-locked), and in the joint four-proposal model **drift=2 beats drift=1 on
every proposal and both axes** (CV 3.18/2.54 vs 3.22/2.63). The earlier per-proposal
"drift=1 wins on y" preference was drift compensating field-model error, resolved by the
shared OFAD + per-epoch SSE terms. Standard recipe: `drift=2`.

## 4. Star-selector (SSE) parameters: ρ_A, ρ_B, κ_A, κ_B, M

The GaussFit calibration solved simultaneously for star positions, per-orbit pointing/roll
quaternions, telescope magnification M, the OFAD coefficients, and the star-selector optics
parameters: **ρ_A, ρ_B** (effective lever-arm lengths of star selectors A and B) and **κ_A, κ_B**
(their offset angles). Because ρ_A, ρ_B, κ_A, κ_B are linearly related, **κ_B is constrained ≡ 0**
(McA02 pp.374-375). The θ_A, θ_B → (x, y) transform that consumes these constants is specified in
`spec/02_star_selector_geometry.md` (from `calfgsa-original/fsrc/ss_to_xy_for.f`, the only place
it is written down).

### 4.1 Temporal evolution

FGS 3 showed secular scale-like change from early in the mission, attributed to water desorption
of graphite-epoxy components (McA02 p.376; DHB §5.2.8 p.112). Initially modeled as time-varying
ρ_A alone; **since 1995 as time-varying ρ_A and κ_A** (McA02 p.376). Mid-1995 onward, additional
higher-order change appeared, "fairly well modeled by alterations in the third order terms in
Eq. (1)" (McA02 p.376). Residual after ρ_A/κ_A correction: ~2 mas rms per axis full-FOV, ~1 mas
central (DHB p.112). IHB Table 5.1: temporal evolution ⟨100⟩ mas/yr → 0.2 mas after correction
(p.90). Non-scalar distortion drifted ~10 mas between calibrations spaced 12–18 months (McA02
p.377).

Approximate values read off McA02 Figs. 3–6 (error bars smaller than symbols):
- FGS 3: ρ_A ≈ 6.903–6.909, κ_A ≈ −0.60 … −0.68
- FGS 1r: ρ_A ≈ 6.812–6.815, κ_A ≈ 0.827–0.839

**Units/definition (spec/08 Q7):** ρ_A and κ_A are exactly the
`theta_A_dev` and `theta_A_offset` constants of the star-selector transform (`spec/02` §2,
`geometry.StarSelectorParams.theta_a_dev_deg`/`theta_a_offset_deg`), **in degrees**, i.e. the
arm-A deviation half-angle and its shaft-encoder zero-point *before* the ÷M magnification.
Evidence: the PMDB values sit numerically inside/adjacent to the McA02 figure ranges — FGS 3
active-set 6.902244 vs Fig. range 6.903–6.909 and post-1993 κ_A −0.670104 vs −0.60…−0.68;
FGS 1r 6.816476/0.845195 vs 6.812–6.815/0.827–0.839. The earlier "~3% vs 7.1′" confusion
dissolves: 6.8–6.9 is *degrees*, and the object-space arm radius is ρ_A·3600/M ≈ 427″ (FGS 1r)
– 433″ (FGS 3) ≈ 7.1–7.2′, matching both the DHB nominal 7.1′ and the commonly quoted fitted
ρ ≈ 426″ (which is that *derived* object-space quantity, not McA02's plotted parameter). No tabulated
ρ_A/κ_A time series exist in our document set.

**Sensitivity scale (measured, `geometry.ss_params_jacobian`):** |∂(x,y)/∂ρ_A| ≤ ~63″/deg and
|∂(x,y)/∂κ_A| ≤ ~15″/deg over the FGS 1r annulus, so the McA02 FGS 3 secular range Δρ_A ~ 0.006
deg corresponds to ~0.4″ of object-space motion — consistent with the IHB ⟨100⟩ mas/yr claim.

**Per-orbit vs per-epoch (measured, tests/test_fitdata.py):** fitting δρ_A/δκ_A *per
orbit* on the single-epoch (5-day, 12-orbit) Winter-2000 proposal 8469 improves the in-sample fit
(x 3.54 → 3.19 mas) but not leave-one-star-out CV (mean per-axis 3.62 → 3.64 mas): within one
epoch the arm geometry is stable and the extra 2 params/orbit fit noise. Consistent with McA02
interpolating ρ_A/κ_A at LTSTAB (inter-epoch) cadence and with per-*epoch* offsets being the
effective handle. Keep the terms off within single-epoch solves; they become live when multiple
epochs / LTSTAB-style data enter.
**On genuine multi-epoch data (proposal 8897, 4 LTSTAB epochs Aug 2001–Apr 2002):**
per-epoch δρ_A/δκ_A still lose on CV (3.67/3.67 → 4.02/4.74 mas) — ~30 exposures/epoch cannot
support 2 extra params/epoch against a shared OFAD fit to only 4 orbits. But the geometry *did*
move: dropping the flipped Apr-2002 epoch changes the shared OFAD function by 1.73/1.47 mas rms
(other epochs ≤ 0.44), and the recovered δκ_A shows a +0.002° epoch-4 step. The terms need the
joint multi-proposal solve (OFAD pinned by ~1000 exposures) to become estimable — exactly the
multi-proposal configuration.

**FGS1r joint model.** `scripts/build_fgs1r_model.py` fits nineteen M35 proposals in two eras,
before and after the January 2009 mirror adjustment (§5): ten of Aug 2000 – Dec 2008 and nine of
Aug 2009 – Aug 2017. Each era has one shared OFAD, per-epoch
star-selector offsets δρ_A/δκ_A and per-orbit plates with drift. A distortion calibration (8469, 11870,
12098, 12383: many pointings within days) counts as one epoch; held-out stars prefer that in both eras. Reference positions are Gaia DR4,
for single stars with RUWE ≤ 1.4 and binary-orbit solutions (`docs/calibration.md`). A static shared OFAD without the
per-epoch offsets fails: star-selector geometry drift, not extra distortion freedom, is what
the calibration epochs demand. The offsets evolve secularly, the same desorption-style behaviour
McA02 measured on FGS3 (with the opposite sign in ρ_A).

The frozen model (`products/fgs1r_model.npz`, loaded by `picklefgs.science.FrozenModel`) holds, per era,
the OFAD coefficients, the per-epoch offset table, the hyperparameters of the Gaussian-process
interpolation used at science epochs (`picklefgs.sse_gp`), and the per-proposal error terms. Before 2009
the offsets drift smoothly (correlation times 0.3 yr in ρ_A, ~2 yr in κ_A). Afterwards the fitted correlation time is
zero: κ_A rises by ~9 mdeg from 2009 to 2017 along a quadratic, and single orbits scatter about it by
0.24 (ρ_A) and 0.79 mdeg (κ_A) beyond their measurement errors (0.07, 0.61). That scatter enters the covariance of every
science orbit; nothing correlates across the adjustment.
Its held-out performance is in `docs/calibration.md`. The polynomial is trustworthy only over
the M35 detector footprint; check the footprint before applying it to a new field.

### 4.2 LTSTAB

Long-Term STABility tests: one-orbit M35 visits begun late fall 1992, in two seasonal
orientations (spring; fall = 180° flip), several per orientation per year (McA02 p.376).
Sensitive to scale and low-order distortion change; the trigger for new OFAD calibrations.
McA02 Table 1 (pp.375-376) lists **124 orbits** (LTSTAB + OFAD combined; the text says "seventy
LTSTABs" performed across FGS 1r + FGS 3), each tagged with a **coefficient set 1–4**:

- Set 1: FGS 3, from the Spring 1993 OFAD
- Set 2: FGS 3, from the Spring 1994 delta-OFAD
- Set 3: FGS 3, from the Fall 1995 delta-OFAD (still in use through 2002)
- Set 4: FGS 1r, from the Winter 2000 OFAD

Boundary-era LTSTABs were reduced with both adjacent coefficient sets to decide which gave the
better ρ_A/κ_A fit (McA02 p.377). **For science reductions, ρ_A/κ_A are interpolated between the
two nearest LTSTABs in time** (McA02 p.379). Fall-orientation LTSTAB residuals are consistently
higher than spring in FGS 3 — an unexplained seasonal dichotomy (McA02 pp.376-377).

## 5. Calibration history and residuals

| OFAD | Date | FGS | Orbits | Coeff. set | Notes |
|---|---|---|---|---|---|
| Spring 1993 | 1993-01-10 (JD 2448997.8) | 3 | 19 | 1 | Initial on-orbit calibration |
| Spring 1994 delta | 1994-04-27 (JD 2449469.6) | 3 | 5 | 2 | Post-SM1 secondary-mirror "zero coma" move; ~10 mas OFAD effects beyond scale (McA02 p.376) |
| Fall 1995 delta | JD 2450052.7 | 3 | 11 | 3 | Triggered by LTSTAB drift; upgraded y-axis coverage; **catalog redetermined from all three OFADs "to minimize the OFAD distortion that could have been absorbed by the catalog positions"** (McA02 p.377) |
| Spring 1997 delta | JD 2450560.5 | 3 | 5 | (3) | Post-SM2; coefficients not better than Fall 1995, orbits re-used as LTSTABs. FGS 3 stable across SM2: 0.965 mas rms with scale+offset removed (McA02 p.377) |
| Winter 2000 | 2000-12 (JD 2451899.1) | 1r | 14 | 4 | FGS 1r (installed Feb 1997, SM2) replacing FGS 3 as prime astrometer |
| Second epoch | 2008-12 | 1r | 18 | – | Proposal 11870, before the mirror adjustment; fits the Winter-2000 era |
| Post-adjustment | 2010-03, 2010-12 | 1r | 6 + 6 | – | Proposals 12098, 12383 |

The last two rows postdate McA02.

**FGS 1r mirror adjustments.** The articulating mirror (AMA) was adjusted on 1998-10-12 (IHB App. B.4,
p.165) and on **2009-01-22** (IHB §2.5, p.36; App. B.5, p.166). Proposal 11964 observed NGC 5617 for four orbits
ending 02:39 UTC that day and four starting 22:48; the adjustment proposal 11963 exposed at 14:40. The distortion
changed by ~3 mas rms after an affine fit, the scale by ~4 mas/100″, and the depth of the fringes by factors 0.6–1.2
depending on the star. No Position-mode science orbit falls inside the gap.

Winter-2000 solve architecture (McA02 p.377): simultaneous solution of OFAD polynomials, SSE
parameters, proper motions, per-plate drift and rotation parameters, and catalog positions —
**>12,000 equations of condition over all 124 plates**. Only OFAD plates constrain the
polynomials and full SSE set; LTSTAB+OFAD plates together constrain time-varying ρ_A/κ_A, PMs,
and the catalog. McNamara & Sekiguchi (1986) proper motions entered as observations-with-error
("quasi-Bayesian"), not constants.

Per-epoch plate residuals (McA02 Table 2, p.379, mas):

| OFAD | FGS | X rms | Y rms | RSS | N residuals | Orbits |
|---|---|---|---|---|---|---|
| Spring 1993 | 3 | 1.90 | 2.48 | 2.77 | 490 | 19 |
| Spring 1994 | 3 | 1.96 | 2.47 | 2.71 | 90 | 5 |
| Fall 1995 | 3 | 2.09 | 2.49 | 2.78 | 312 | 11 |
| Spring 1997 | 3 | 1.85 | 2.62 | 2.78 | 101 | 5 |
| Winter 2000 | 1r | 1.87 | 1.95 | 2.32 | 420 | 14 |

FGS 1r is ~20% better than FGS 3 (McA02 p.373). Conclusion: OFAD reducible to ~2 mas, but the
instrument keeps changing, requiring LTSTAB monitoring + periodic recalibration (McA02 p.380).

## 6. calfgsA contains no OFAD

The delivered calfgsA applies **no OFAD polynomial**:
- `calfgsa-original/csrc/c_correct.c:13-16`: "remove first arg to do with ofad: it is a
  done/not_done flag; we assume it is NOT done. We de-aberrate the un-ofad'ed raw coords."
- `csrc/prototypes.p` references an `ofad.c` and `csrc/correctdefs.h:37` declares `int doofad;`,
  but no `ofad.c` exists in the tree or any Makefile.
- `fsrc/output_table.f` labels columns 45/46 "de-veofad, object space", but they are produced
  solely by the velocity-aberration call — the label is misleading.

OFAD application lives in **calfgsB** (McArthur's C code; not in hand),
which reads time-tagged coefficient reference files. calfgsA's only geometric modeling is the SSE
spherical transform + FGS 3 encoder-LSB table (`spec/02`).

## 7. Why self-calibration is suspect, and the pickle-fgs design intent

The M35 ground catalog was good to only 23 mas, so star positions were estimated
**simultaneously** with the distortion (McA02 p.374); DHB p.109 is explicit that the calibration
"must simultaneously and self-consistently generate a 2 mas star catalog while deriving the
distortion correction." Self-calibration of this kind leaves the solution degenerate against any
distortion component that can be absorbed into the catalog + per-plate pointing/roll/drift
parameters — a risk the team itself acknowledged when it *redetermined the catalog* in 1995 "to
minimize the OFAD distortion that could have been absorbed by the catalog positions" (McA02
p.377). Roll diversity breaks some, not all, of these degeneracies; the quoted 2 mas residuals
measure internal consistency, not absolute distortion error. The unexplained x-vs-position-angle
Fourier signature and the spring/fall LTSTAB dichotomy are both symptoms consistent with
partially absorbed systematics.

**pickle-fgs design intent:** replace self-calibration with an externally anchored solve.
- Fix reference-star positions to Gaia DR4, rigorously propagated to each observation epoch
  (proper motion + **per-star parallactic displacement** + covariances — see `spec/04`; the
  parallactic term is a critical, easily-missed component). Gaia uncertainties,
  propagated over ~20–30 yr baselines, remain ≪ FGS per-observation precision.
- Fit, per calibration epoch: the 13-term Eq. 1 basis per axis (+ optional 4-frequency Fourier
  term), time-varying ρ_A/κ_A (per-epoch offsets δρ_A, δκ_A are the single
  biggest accuracy win: 9.28 → 7.52 mas M35 CV RMS), and per-orbit plate parameters — with
  full covariance propagation into the science products instead of scatter-only errors
  (`spec/06`).
- Validation targets: M35 cross-validated residuals at or below ~6.4 mas
  initially, approaching the DHB error budget (~1–2 mas central) as the model matures; χ²
  consistency on held-out Gaia stars; stability of recovered a_ij/b_ij across epochs against
  the ~10 mas/12–18-month drift scale of §5.
