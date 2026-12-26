# 09 — Octofitter epoch-astrometry export

The serialized product of one reduced FGS science target: per-orbit normal
points in the sky tangent plane with a factorized covariance, the cross-filter
wedge as an explicit nuisance prior, the reference-frame offset nuisances in
re-instantiable form, and the calibration provenance chain. Consumed by an
Octofitter.jl likelihood, `FGSEpochAstromObs` (the reference algebra is
`picklefgs.export.refit_from_product`, which the Julia loader reproduces).

Code: `src/picklefgs/export.py` (build/write/read/refit).
Driver: `scripts/reduce_field.py <star>` (raw MAST tree → FITS product).
Tests: `tests/test_export.py`.

## 1. Error-model configuration (spec/06 §4)

The exported reduction is `picklefgs.standard.reduce_target` (`RECIPE = 'standard'`): the plates of
all orbits of a field are solved together (`jointplates.solve_standard`), with the frozen
cross-filter wedge model as prior. Constant per-star sky offsets (0.74 mas prior, `OFFPRIOR`; wider for stars
Gaia cannot place well) carry the reference-frame uncertainty, and the star-selector calibration
covariance is propagated (§4). Settings changed for one star are listed, with the reason, in
`fields/decisions/<star>.json`.

The dependence of measured positions on a star's color and brightness (spec/05) is removed from the
target and the references before the solve; `STRMFIL`/`STRMSHA` name the coefficients.

Part of every epoch's error is common to all orbits of its season (spec/06 §5.1). It is in `COV_MARG` and `COV_COND`; `SEASSIG` is
its fitted width per star [mas]. `NOISFIL`/`NOISSHA` name the prior on this and all other noise widths (spec/06 §5.2). The errors in `SIG_X_MAS` and `SIG_Y_MAS` alone do
not show it: ten orbits of one season do not measure a position √10 times better than one.

## 2. Frames, epochs, observables

- **Epoch** = one HST orbit's normal point (`science.target_normal_points`).
  Times: `TIME_MJD_UTC` (native) and `JYEAR_TDB` (what the model consumes;
  conversion via `refframe.jyear_tdb` — leap seconds handled, spec/04).
- **Observable** `(DX_MAS, DY_MAS)` = tangent-plane offset (Δα\*, Δδ), ICRS
  mas, of the measured normal point from the **reference solution**'s natural
  place at the epoch. Both sides are evaluated through the pipeline's own
  chain (`crossmatch.natural_place` → `dva.sky_to_xy` under the orbit's
  commanded attitude), then mapped ideal→sky by the per-epoch 2×2 matrix
  `M` (`M11..M22` columns; computed by finite differences, never assumed).
  Natural place = ICRS epoch propagation + per-star parallactic displacement,
  Earth-center observer, **no aberration** — differential aberration between
  target and reference solution over mas separations is < 1e-4 mas and
  cancels in the offset.
- **Reference solution** (`REFSOL` HDU): a 5-parameter + RV solution at
  `EPOCH_JYEAR` (Gaia DR4: 2017.5). Conventionally the target's DR4 row.
  Any solution within ~arcsec of truth is equivalent (linearization exact to
  ≪ 0.01 mas at mas-scale offsets); it is a *coordinate origin*, not a prior.
- **Reference track** (v4; `RA_REF_DEG`, `DEC_REF_DEG`, `PLX_REF_MAS`,
  `ROEMER_YR`): the reference solution propagated to each epoch. These are the
  **barycentric** direction — `refframe.propagate_astrometry` at the
  Roemer-retarded time, i.e. `crossmatch.natural_place_parts`' `prop` — taken
  *before* the parallactic displacement. `ROEMER_YR` is the observer→SSB light
  time (≤ 499 s) the propagation epoch was shifted by, the ERFA `pmpx`
  convention; a consumer evaluating its own path must use the same shifted
  epoch.

  **The two halves must not be confused.** `DX/DY` are differenced against the
  *full* natural place, parallax included. A consumer that models the parallax
  itself (through `PLXFAC`) differences against the barycentric half, and the
  two reassemble that origin exactly; differencing against the full natural
  place instead double-counts the parallax ellipse.

  `PLX_REF_MAS` is not needed to evaluate the model; it is there so the round
  trip is checkable from the product alone.

### Consumer-side forward model

Per epoch i, the model offset is (all mas; τ_i = JYEAR_TDB_i − EPOCH_JYEAR):

```
model_i = [Δα*0 + Δμ_α* τ_i + Δπ · PLXFAC_X_i + orbit_x(t_i)]   (+ [M_i @ w]_x  if IS_F5ND_i)
          [Δδ0  + Δμ_δ  τ_i + Δπ · PLXFAC_Y_i + orbit_y(t_i)]   (+ [M_i @ w]_y  if IS_F5ND_i)
```

where (Δα\*0, Δδ0, Δπ, Δμ) are the target's parameters *minus* the reference
solution's, `orbit(t)` is the photocenter orbit (the science), and
`PLXFAC` are the exported parallax-factor columns — computed by differencing
the full chain under π+1 mas, so they embed the pipeline's exact ephemeris
conventions. A rigorous consumer (Octofitter `AbsoluteVisual`) instead
differences its own propagated barycentric astrometry against REFSOL
propagated the same way; the linear form above (implemented in
`refit_from_product`) closes against the in-repo rigorous Gauss-Newton fit to
within 0.1 mas (tested), so either path is
valid at FGS precision.

**Perspective acceleration, and the limit of the linear form.** REFSOL carries
`RV_KMS`, so the reference track's own curvature is exact; what the linear form
above cannot represent is how that curvature *changes* with the consumer's Δ
parameters, because it is frozen at REFSOL's rv, π and μ. The error is
of order ½ (dμ/dt) τ². It is negligible for most FGS targets, but not for a nearby star with a
large proper motion and radial velocity observed decades from the REFSOL epoch.

This is why v4 exports the reference track, and why it is a **hard requirement**
rather than an option: a consumer reads its own rigorously propagated path,
differences against `RA_REF_DEG`/`DEC_REF_DEG`, and models all three
derivatives instead of freezing them. Octofitter's `FGSEpochAstromObs` accepts
FVERS 4 only. The linear form survives in `refit_from_product` (and its port
`Octofitter.fgs_gls_fit`), which is a *file-only validation fit* against
`PLXCHK` — it has no sampled parameters to be wrong about, so its Δ quantities
are small by construction.

## 3. The wedge nuisance (never pre-subtracted)

The F5ND↔F583W cross-filter wedge `w` (2 params, mas) is **constant in the
ideal/detector frame**; its sky signature per epoch is `M_i @ w`, which
varies with roll — this roll-pattern-vs-parallax-factor overlap is the
corr(π, wedge) ≈ 0.99 degeneracy (spec/05 (f)). The product carries the
frozen-model Gaussian prior evaluated at the target's detector position
(`WPRI_X/Y`, `WSIG_X/Y` in the `WEDGE` header) plus the full frozen model (coefficients, covariance, floors,
24-sample provenance table) for audit. Consumers MUST fit `w` with this
prior; the posterior wedge belongs in every corner plot this product
generates.

## 4. Reference-frame nuisances: factorized covariance

With per-star offsets in the reduction, normal points of different orbits are
correlated through the shared reference frame. The product carries the exact
factorization (all mas², `dxy.ravel()` = (x0, y0, x1, y1, …) ordering):

```
COV_MARG (2m×2m)  =  COV_COND (2m×2m)  +  OFFSET_DESIGN (2m×k) @ OFFSET_COV (k×k) @ OFFSET_DESIGN.T
```

- `COV_COND`: covariance *conditional* on the offset values (white +
  offset-conditional plate leverage; Schur complement — identity asserted at
  build time and locked by tests).
- `OFFSET_DESIGN` = B_eff: sensitivity of the exported offsets to the k
  reference-star sky corrections *through the joint plate re-solve*
  (targets carry no direct offset columns; the plates do the transmitting).
- `OFFSET_POST` + `OFFSET_COV`: the offsets' posterior N(Δ̂, Σ_Δ) from the
  reference solve. Ordering: (star0 Δα\*, star0 Δδ, star1 Δα\*, …), star ids
  in `OFFSET_POST.SOURCE_ID`. The exported `DX/DY` are already at Δ = Δ̂.

**Consumer contract — two equivalent modes** (must give the identical science
posterior; linear-Gaussian, locked to 1e-6 mas by `tests/test_export.py`):

1. `marginalize=true` (default): use `COV_MARG`, one Cholesky at load time.
2. `marginalize=false`: instantiate q = Δ − Δ̂ as k extra parameters, model
   `model_i += (OFFSET_DESIGN @ q)_i`, noise `COV_COND`, prior q ~ N(0,
   OFFSET_COV). Buys: offset posteriors in the corner plot (does the orbit
   fit drag any reference star's correction?), at ~24 extra HMC dims.

Caveat stated here and in the file: Σ_Δ already folds the 2.0 mas prior with
the reference data — post-hoc *re-scanning* of the offset prior width
requires regenerating the product, not rescaling Σ_Δ. (π is measured
prior-insensitive at the 0.05 mas level over 1.0–3.0 mas, so this is a
documentation point, not a risk.)

When the reduction ran without offsets (`HASOFFS = F`): `COV_MARG` only
(block-diagonal), no offset HDUs, k = 0.

### SSE calibration covariance (header keys, no format bump)

With the FGS1r model in `sse_mode="gp"` and propagation on (the
production default), the GP posterior covariance of the star-selector
offsets (δρ_A, δκ_A) at the orbit epochs is pushed through the reduction
(`science.sse_np_cov`: references at −J, plate response through the joint
plate+offset posterior, target at +J, normal-point weights; exact linear
response, `tests/test_sse_propagation.py`) and added to the normal-point
covariance *before* the export.  It therefore rides **both** `COV_MARG` and
`COV_COND` (it is independent of the reference offsets, so the factorization
identity above is unchanged), correlates epochs across orbits, and is
scaled by the rule-(ii) inflation together with the rest of the measurement
covariance.  Primary-header keys: `SSEMODE` (trend/interp/smooth/gp),
`SSEPROP` (T when propagated), `SSESIGX`/`SSESIGY` (rms over epochs of the
SSE share of σ per sky axis [mas], inflation included).  Consumers need no
change.

## 5. HDU layout (`FORMAT = 'PICKLEFGS-EPOCHASTROM'`, `FVERS = 1`)

| HDU | Type | Content |
|---|---|---|
| 0 | Primary | format/version, target, NEPOCH, HASOFFS, validation gate (PLXCHK, PLXCHKS, CHI2R5P, CHI2OK), recipe (RUWEMAX, OFFPRIOR, DRIFT, RVKMS; REJORBS = comma-joined wrong-locked target orbits dropped by a field-specific gate, absent when none), provenance (PIPESHA; MODELFIL/SHA, WEDGEFIL/SHA, GAIAFIL/SHA = SHA-256; RAWDIR; DATE-OBS) |
| `EPOCHS` | BinTable, m rows | TIME_MJD_UTC, JYEAR_TDB, DX/DY_MAS, SIG_X/Y_MAS (= √diag COV_MARG), PLXFAC_X/Y, M11..M22 (ideal→sky), IS_F5ND, ROLL_V3_DEG, RA/DEC_V1_DEG, FGS, ORBIT_ID, N_EXP, XI/ETA_ARCSEC (native ideal frame), DET_X/Y_ARCSEC; **v4:** RA_REF_DEG, DEC_REF_DEG, PLX_REF_MAS, ROEMER_YR (§2, reference track — barycentric, *not* the natural place) |
| `REFSOL` | BinTable, 1 row | SOURCE_ID, RA/DEC_DEG, PARALLAX_MAS, PMRA/PMDEC_MASYR, RV_KMS, EPOCH_JYEAR |
| `COV_MARG` | Image (2m,2m) | marginal covariance [mas²] |
| `COV_COND` | Image (2m,2m) | conditional covariance (offsets fields only) |
| `OFFSET_DESIGN` | Image (2m,k) | B_eff [mas/mas] |
| `OFFSET_COV` | Image (k,k) | Σ_Δ [mas²] |
| `OFFSET_POST` | BinTable, k/2 rows | SOURCE_ID, DRA_MAS, DDEC_MAS; header PRIORMAS |
| `WEDGE` | BinTable + header | header: prior (WPRI/WSIG), eval position, model terms/coefs/cov/floors; table: per-sample calibration provenance |
| `REFSTARS` | BinTable | fitted reference stars: SOURCE_ID, RA, DEC, PARALLAX, PMRA, PMDEC, PHOT_G_MEAN_MAG, BP_RP, RUWE |

Provenance policy: embed in full everything acting downstream of the normal
points (wedge model + samples, offsets, reference stars, REFSOL, recipe);
hash + name for upstream calibrations (frozen instrument model, star terms, raw trees) —
the product identifies its inputs unambiguously without pretending to be
self-reproducible.

## 6. Validation gate (§7 of the export contract)

Every product embeds its own 5-param + wedge-prior GLS validation fit
(`PLXCHK ± PLXCHKS`, `CHI2R5P`) and the boolean `CHI2OK` (0.5 < χ²red < 2.0).
A product that fails the gate ships **flagged, not silently**.

`PLXOK` is false for a series too short to measure a parallax; `PLXCHK` then repeats the
reference value with an error of 1000 mas. The epochs are still usable.

**No inflation in the standard recipe** (`RECIPE = 'standard'`, `INFLCHI2 = 1`). The per-epoch errors
include the target's own scatter within a season where it shows (`TGTJIT`, otherwise 0; `TGTJFROM` says why, and is `'fixed'`
when it was set by hand; spec/06 §5.3).
A large `CHI2R5P` means the star does more than parallax and proper motion, such as follow an orbit,
or that something is wrong; the errors are not enlarged for it either way.

**Files from the earlier per-orbit plate solve** do inflate: the shipped measurement
covariances (`COV_MARG`/`COV_COND`, `OFFSET_POST` covariance) carry the
factor `max(1, CHI2R5P)` so downstream fits inherit
σ → σ·√max(1, χ²red); the applied √-factor ships as header `INFLCHI2`
(absent on products written before the contract = uninflated), `CHI2R5P`
stays the pre-inflation diagnostic, and `PLXCHKS` is the inflated σ. Calibration priors (wedge, `LOCKPRI`) are not scaled.

Companion notes for joint fits:
- The FGS epochs are **absolute in the Gaia DR4 frame** (anchored through the reference stars): no
  frame-tie nuisance is needed against anything Gaia, and they are statistically independent of
  the target's own DR4 row.
- Do not use the target's Gaia 5-parameter row as a constraint alongside this product when its
  RUWE is high: an orbiting photocentre contaminates that row.

## 7. Octofitter-side integration

- **`FGSEpochAstromObs`** lives on the Octofitter FGS-integration branch
  (`src/likelihoods/fgs-pickle.jl`): FITS loader for this
  format, `marginalize` kwarg at construction (cf.
  `MarginalizedStarAbsoluteRVObs`), wedge nuisances as observation
  variables `wedge_x`/`wedge_y` with the file's Gaussian prior (explicit
  mode adds whitened `offsets_u`), dense-covariance Gaussian ln_like via a
  load-time Cholesky, planet photocentres through Octofitter's standard
  perturbation machinery (forward model = §2's linear form; PM/position
  parameters must be defined at the REFSOL epoch — enforced). FITSIO reads
  numpy-written 2D images transposed; the loader corrects this
  (essential for the non-square `OFFSET_DESIGN`).
- **`fgs_gls_fit`** ports `refit_from_product` verbatim and runs as a
  load-time self-check against the embedded `PLXCHK`.

## 8. Format history (v2, v3, v4)

§5 documents the FVERS = 1 layout; later versions add optional blocks
(readers accept all earlier versions; authoritative details in the
`picklefgs.export` module docstring):

- **FVERS = 2:** lock-state block. `EPOCHS` gains
  `LOCK_CLU`/`LOCK_PFLIP`; the `LOCKSTATE` BinTable ships one free
  ideal-frame crossing offset per (cluster, axis) under the broad `LOCKPRI`
  conditioning prior; reference-side lock groups ride `OFFSET_POST` as
  `KIND='lock'` pairs (ideal-frame (dx, dy), not sky).
- **FVERS = 3:** ideal-frame drift block (the per-field drift of
  spec/06 §4.4). Primary
  header `HASDRIFT`; the `DRIFT` BinTable ships one free linear rate per
  axis — sky signature `M_i[:, axis] · rate · (JYEAR_TDB_i − DRFEPOCH)` on
  EVERY epoch, broad `DRFPRI` conditioning prior (10 mas/yr), producer's
  fitted rate/σ as diagnostics (the consumer refits; an unmodelled drift
  aliases into π at −0.42 mas per mas/yr). Only for fields with ≥ 2 roll
  families (else degenerate with PM). v3 products also carry the
  target-side lateral color folded into the shipped wedge prior.
- **FVERS = 4:** the reference track. `EPOCHS` gains
  `RA_REF_DEG`, `DEC_REF_DEG`, `PLX_REF_MAS`, `ROEMER_YR` (§2) — the
  barycentric half of the origin `DX/DY` were differenced against, so a
  consumer can difference its own rigorously propagated path against the exact
  track the pipeline used instead of Taylor-expanding about REFSOL. Purely additive: the columns are a
  function of REFSOL and the epoch times alone, so regenerating a product at v4
  leaves `DX/DY`, `PLXFAC`, `M`, and every covariance **bit-identical**.

  **v4 is the only format Octofitter reads.** There was no shipped consumer at
  the time of the bump, so no compatibility path was kept: a dual-path forward
  model would have meant carrying the frozen-curvature approximation, and the
  guards needed to make it safe, indefinitely. `write_product` raises rather
  than emitting a downgraded file, and `read_product` still accepts v1–v3
  because it is the pipeline's own archive reader — several regression tests
  read products built before this bump.

### Keys of the released files

Additive, no format bump. A reader may ignore them; a user should not ignore the first three.

| Key | Meaning |
|---|---|
| `GRADE` | A, B or C from the check of this star (`fields/README.md`) |
| `SUMMARY` | What the file can be used for, in one or two sentences |
| `COMPANIO` | Present if a companion moves the star measurably: include it in the fit |
| `PLXOK` | False if the series is too short to measure a parallax |
| `LOSTLOCK`, `REJORBS` | Exposures and orbits of the target left out by the program |
| `DROPEXP` | Exposures or orbits left out by hand, for the reason in `fields/decisions/<star>.json` |
| `PLANOFF` | Target exposures not used because they were planned too far from the star |
| `THINORB` | Orbits that rest on two reference stars |
| `REFSRC` | Where the reference solution comes from, when it is not Gaia DR4 |

### v3 addendum — the OFAD-era flag, null wedge, epoch of PLXCHK

Three additive changes; **no format bump** — readers that ignore them are
unaffected, and every earlier product stays valid.

1. **`OFAD_ERA` column + `HASERA`/`NOFADERA`/`ERABNDS` primary keys.**  A
   frozen model with per-era OFAD blocks (`FrozenModel.ofad_era_bounds_jyear`;
   FGS1r and FGS3) reduces different parts of a long arc against *different*
   distortion solves whose held-out accuracies differ (docs/calibration.md).  Which era an epoch was reduced under is a property of
   the measurement, so `EPOCHS` carries it as an integer label and the primary
   header carries the bin edges.  A **label, not a nuisance**: nothing is
   pre-subtracted and no parameter is implied — a consumer can subset the
   series by era without re-running the pipeline.  Single-era models
   and earlier products simply omit the column; treat it as optional.
2. **Null wedge block (`wedge_model=None`).**  A field with no F5ND exposures
   at all (the whole FGS3 POS heritage is F583W-only, and no FGS3 cross-filter
   calibration exists) ships `WEDGE` with prior (0, 0) ±
   (`export.NULL_WEDGE_SIGMA_MAS`, …), zero coefficients, `NSAMPLES = 0`, and
   the embedded validation fit runs `wedge="none"`.  Because `IS_F5ND` is
   False on every epoch the wedge design columns vanish identically, so the
   nuisance is inert and the science posterior is unchanged by its presence;
   the block exists only so the format stays uniform for consumers.  Building
   a no-wedge product from a field that *does* carry F5ND epochs is refused.
3. **`PLXCHK` is now quoted at the REFSOL epoch** (with `PLXFTPI` @ `PLXFTEP`
   = the value and epoch the pipeline actually solved at).  The exported
   parameterization lives at the REFSOL epoch (§2; the Julia loader enforces
   it) so that is the epoch `refit_from_product` returns, while
   `fit_target_astrometry` solves at the well-conditioned data mean.  For most
   targets the difference is a < 0.02 mas formality; for a nearby high-|v_r|
   star it is not: its parallax changes measurably between the
   two epochs, and comparing them at face value would be a bias of that size.

**Generalized use of the `LOCKSTATE` block.** The mechanism (one free constant ideal-frame (dx, dy)
shared by a named set of epochs, refitted by the consumer) can carry any shared ideal-frame
offset, not only wrong-lock crossings. `LOCK_PFLIP` is NaN when the assignment is deterministic.
