# Spec 02 — Star-Selector Geometry: Encoder Angles → FGS (x, y)

**This transformation appears in no public handbook.** The DHB/IHB name the parameters
(ρ_A, κ_A "corrections", DHB §5.2.8) but never write the equation; McArthur et al. 2002
defines the parameters; the only complete, executable statement is calfgsA's
`ss_to_xy_for.f`. This spec documents it exactly, plus an equivalent planar form, and
reconciles the two.

Sources: `calfgsa-original/fsrc/ss_to_xy_for.f` (all line numbers below refer to it unless
noted), `xy_to_ss_for.f`, McArthur et al. 2002 (pp. 374–376, on ADS), FGS DHB v4.

---

## 1. Physical picture

Each FGS contains two **star selector** assemblies, A and B — rotating optical groups that
each deviate the beam by a fixed cone angle. Rotating SSA (shaft angle θ_A) and SSB (θ_B)
composes the two fixed deviations into a net pointing offset that positions the 5″×5″ IFOV
anywhere in the pickle. The shaft angles are read by **21-bit encoders** sampled at 40 Hz
(SSENCA/SSENCB). In object (sky) space each arm has effective length
ρ ≈ θ_dev/M ≈ 6.85°·3600/57.4 ≈ **426″ ≈ 7.1′** (the IHB Fig. 1.3 "arm length ≈ 7.1′"),
where M ≈ 57 is the telescope's angular magnification.

McArthur et al. 2002 (p. 374) defines the fit parameters: **ρ_A, ρ_B (star-selector arm
lengths), κ_A, κ_B (offset angles)**, with **κ_B ≡ 0** by convention: "Because of the
linear relationship between ρ_A, ρ_B, κ_A and κ_B, the value of κ_B [is constrained]" —
a rotational degeneracy also absorbed by per-orbit plate rotations.

## 2. The exact calfgsA transform (`ss_to_xy_for.f`)

Inputs: integer encoder readings `SS_A`, `SS_B`; FGS index `ifgs` ∈ {1,2,3}.
Output: (x, y) in **arcsec, object space, distorted** (pre-OFAD), origin at pickle center,
x along the long axis.

### Step 0 — sentinels (lines 143–148)
If either encoder reads 99999998/99999999 (fill/end), return x = y = 99999999.0.

### Step 1 — encoder counts → degrees (lines 158–178)

```
LSB = 1.296e6 / 2097151 arcsec            # line 172: 1,296,000″ (=360°) / (2^21 − 1)
                                          # = 0.61798…″ of shaft angle per count
angle_A = (SS_A·LSB + ssA_corr)/3600 + θ_A_offset(ifgs)   [degrees]   (lines 174-175)
angle_B = (SS_B·LSB + ssB_corr)/3600 + θ_B_offset(ifgs)   [degrees]   (lines 177-178)
```

then converted to radians. `ssA_corr`/`ssB_corr` are the FGS3-only LSB corrections (§3);
zero for FGS1/FGS2 (lines 150–163).

> ⚠️ **2^21 − 1 vs 2^21.** calfgsA divides the full circle by 2,097,151 (line 172), whereas
> a naive 21-bit reading uses ω = 2π/2^21 = 2π/2,097,152. A 21-bit encoder naively suggests
> 2^21 counts/rev. The
> ~0.5 ppm scale difference (≈0.2 mas across a 426″ arm) is absorbed when ρ is fit against
> Gaia, but pickle-fgs must pick one convention, document it, and use it consistently —
> especially if comparing fitted ρ/κ values against calfgsA's PMDB constants or McArthur's
> plots.

### Step 2 — spherical composition of the two arms (lines 166–198)

With A = θ_A_dev, B = θ_B_dev (the fixed deviation cone angles, in radians):

```
cos R' = cos A · cos B − sin A · sin B · cos(angle_B − angle_A)        (line 180)
R'     = acos(...)                        # net deviation before magnification
cos v  = (cos B − cos A · cos R') / (sin A · sin R')                   (line 182)
v      = acos(cos v), clamped: v=0 if arg≥+1, v=π if arg≤−1           (lines 184-190)
φ      = angle_A + v                                                   (line 192)
R      = R' / M(ifgs)                     # apply magnification        (line 196)
x      = sin(R) · cos(φ) · 3600·180/π     [arcsec]                     (line 197)
y      = sin(R) · sin(φ) · 3600·180/π     [arcsec]                     (line 198)
```

This is the spherical law of cosines applied to the triangle formed by the two arm
deviations; v is the interior angle at arm A, so φ is the position angle of the composed
deflection measured from arm A's azimuth.

### Step 3 — constants (three historical sets in the file; only one active)

Active set — "spacecraft characteristics file (PMDB) as of March 2000, includes the FGS1r
and FGS2r mini-OFAD results (04/1997, 04/2000)" (comment lines 84–86, data lines 90–96):

| Constant | FGS1(r) | FGS2(r) | FGS3 |
|---|---|---|---|
| θ_A_dev [deg] | 6.816475654 | 6.868205333 | 6.902244037 |
| θ_B_dev [deg] | 6.804827062 | 6.772780000 | 6.898154924 |
| θ_A_offset [deg] | 0.845195201 | 0.38637247 | −0.58140887 |
| θ_B_offset [deg] | 0.0 | 0.0 | 0.0 |
| M (magnification) | 57.399025811 | 57.2363899 | 57.39902581 |

Commented-out older sets, kept for provenance (quote them if reducing pre-1997 data):

- **Pre-launch** (lines 60–66): θ_A_dev = 6.8851742 / 6.7595273 / 6.8525727;
  θ_B_dev = 6.86249 / 6.77278 / 6.85744; θ_A_offset = −0.049323366 / 0.56866557 /
  −0.6275796; M = 57.2197188 / 57.2363899 / 57.043404.
- **Post early-1993 OFAD** (lines 74–80): only FGS3 changed: θ_A_dev = 6.868708354,
  θ_B_dev = 6.866711038, θ_A_offset = −0.670103683; FGS1/2 and all M unchanged from
  pre-launch.

**Era boundaries adopted by pickle-fgs (** `geometry.PARAM_SET_ERAS`,
`geometry.param_set_for_epoch`; the transform entry points take `epoch_jyear`, and
`crossmatch.finelock_median` passes the exposure's own epoch by default):

| observation epoch | set |
|---|---|
| < 1993.026 | `PRE_LAUNCH` |
| 1993.026 – 1997.0 | `POST_1993_OFAD` |
| ≥ 1997.0 | `PMDB_MARCH_2000` |

1993.026 is the Spring-1993 OFAD (1993-01-10 = JD 2448997.8, spec/03 §5), the calibration
the second set is named for. **1997.0 is a judgement call, not a sourced date:** the PMDB
comment justifies the set by the FGS1r/FGS2r mini-OFADs (04/1997, 04/2000), but its *FGS3*
constants also differ from the 1993 set, and nothing we hold says when that changed (the
Fall-1995 and Spring-1997 delta-OFADs are the candidates); 1997.0 follows the "pre-1997
data" wording above. This is an open question (spec/08). Size of the choice: on a real 1992 FGS3
exposure the PMDB set vs `PRE_LAUNCH` moves the measured object-space position by
**+7.6 mas in x and −441 mas in y** — mostly a scale/offset that a per-orbit plate absorbs,
but the field-dependent remainder is not absorbed, and it enters the SSE/OFAD refit.
Omitting `epoch_jyear` keeps the March-2000 set, so all FGS1r-era behavior is unchanged
bit for bit.

> ⚠️ **As-built precision:** the DATA statements carry no `d0`
> suffixes, so standard Fortran truncates these constants to REAL*4 (~7 significant
> digits) before widening — the as-built calfgsA does *not* run with the 10-digit
> values above. Measured effect: up to **35.6 µas** in object space across the pickle
> (`docs/calfgs-findings.md` #11). pickle-fgs uses the full-precision values; the
> reference grid is generated with literals promoted to double
> (`scripts/make_ss_to_xy_reference.py`). Exact-match regression against historical
> `.tab` files must instead emulate the truncation.

Suspicious details to keep in mind: FGS1 and FGS3 magnifications in the active set are the
*same number* at different precision (57.399025811 vs 57.39902581) — possibly a
copy/placeholder; and FGS2's θ_B_dev/M never changed from pre-launch. Treat the PMDB set
as an *initial guess* for Gaia refitting, not truth. Note also θ_B_offset ≡ 0 in every
set — the κ_B ≡ 0 convention.

## 3. FGS3 encoder LSB error tables (lines 101–137, applied 158–163)

For FGS3 only, a periodic encoder error is corrected via two hardcoded 128-entry tables
(`fgs3_SSA_ERR`, `fgs3_SSB_ERR`, units **arcsec of shaft angle**, range ≈ −0.63″…+0.47″):

```
low_bits = ibits(SS, 0, 7)          # value of the 7 least-significant bits, 0..127
ss_corr  = table(low_bits + 1)      # added to SS·LSB before /3600
```

i.e. an empirical error pattern repeating every 128 encoder counts (≈79″ of shaft angle).
Divided by M ≈ 57.4, the peak amplitude corresponds to **~8–11 mas in object space** — a
significant correction. FGS1/FGS2 have no such tables in calfgsA (lines 158–163 gate on
`ifgs .eq. 3`). Whether FGS1r needs one is an open question for the Gaia calibration
(residuals vs `SS mod 128` is the diagnostic).

## 4. The inverse transform (`xy_to_ss_for.f`)

Provided for completeness but **known-degraded**: it hardcodes a = b = 6.7758°, M = 57.3
(`xy_to_ss_for.f:26-31`) rather than the per-FGS constants, and carries the author's
comment "ah, never mind, I'll fix this mess! e.nelan 04/29/01" (line 12). Algorithm:
r,φ from (x,y); v = acos((cos b − cos a·cos r)/(sin a·sin r)); θ_A = φ − v;
Δ = acos(cos a·cos b/ (sin a·sin b) − cos r/(sin a·sin b)); θ_B = Δ + θ_A; back to counts
via the same LSB (lines 36–53). pickle-fgs should implement its own inverse numerically
(Newton or exact spherical solve) rather than porting this.

## 5. The planar form and reconciliation

An equivalent planar form (`encoder_to_xy`):

```python
OMEGA = 2*np.pi / 2**21
theta_a = OMEGA*enc_a + kappa_a          # kappa in radians
theta_b = OMEGA*enc_b + kappa_b          # kappa_b fixed = 0 (McArthur convention)
x = rho_a*np.cos(theta_a) + rho_b*np.cos(theta_b)     # rho in arcsec, ≈426″
y = rho_a*np.sin(theta_a) + rho_b*np.sin(theta_b)
```

This is the **first-order planar limit** of calfgsA's spherical form: composing two small
deviations on the unit sphere ≈ vector sum of two planar arms with

- ρ_i ≈ (θ_i_dev / M) expressed in arcsec (e.g. FGS1r: 6.816475654°·3600/57.399 ≈ 427.5″),
- κ encoding both the encoder zero point and θ_offset.

Differences between the exact spherical and the planar forms are smooth, low-order
functions of field position of size O(R'³) — precisely the kind of term the 5th-order OFAD
polynomial absorbs. **Either parameterization is valid so long as ρ, κ and the distortion
polynomial are fit jointly and consistently against the same convention.** The two fitted
(ρ, κ) sets are *not* directly comparable across conventions (different LSB divisor,
planar-vs-spherical, offset bookkeeping); comparisons against McArthur's Fig. 3–6 curves
(FGS3 ρ_A ≈ 6.90x, FGS1 ρ_A ≈ 6.81x — in the θ_dev-like parameterization) must convert
first.

Recommendation for pickle-fgs: implement the **exact spherical form** (it costs nothing,
avoids convention drift vs calfgsA, and lets calfgsA `.tab` outputs be reproduced
bit-for-bit as a regression test), with (θ_A_dev, θ_B_dev, θ_offsets, M) → (ρ_A, ρ_B,
κ_A, κ_B≡0, M) refit against Gaia per epoch.

## 6. Time variation: desorption, LTSTABs, and per-epoch (ρ_A, κ_A)

McArthur et al. 2002, p. 376:

> "The LTSTAB series immediately showed that the scale measured by the FGS was changing
> with time. … The amount of scale change is too large to be due to true magnification
> changes in the HST optical telescope assembly. These changes could be due to **water
> desorption in the graphite-epoxy components within the FGS**. Initially the scale-like
> change was modeled by allowing a variation in the star-selector-A effective lever arm
> (ρ_A). **Since 1995, the change has been modeled by allowing a change in both ρ_A and
> κ_A.**"

Operational facts (McArthur pp. 374–376, Table 1):

- **LTSTAB** = one-orbit long-term stability tests of the M35 field, started fall 1992,
  several per year in two orientations (spring, and fall = 180° flip); 124 orbits
  tabulated across FGS3 and FGS1R, grouped into **coefficient sets 1–4** tied to the
  OFAD/delta-OFAD epochs (1993 Jan 19-orbit OFAD; 1994 Apr 27 5-orbit delta-OFAD after
  SM1's zero-coma secondary move, which produced ~10 mas distortion changes; fall-1995
  11-orbit delta-OFAD; spring-1997; FGS1R winter-2000 14-orbit OFAD).
- For science reductions, **ρ_A/κ_A are interpolated between the two nearest LTSTABs**
  (DHB §5.2.8 describes the same "RhoA and KA corrections").
- Mid-1995 onward, additional slow **third-order** distortion changes appeared (radial
  scale-like), plus a persistent fall-vs-spring residual asymmetry in FGS3 — i.e. even
  the original team needed time-dependent polynomial terms, not just (ρ_A, κ_A).

Consequence for pickle-fgs: the instrument model must carry **per-epoch (ρ_A, κ_A)**
(per-epoch star-selector offsets are the single most impactful correction, 9.28→7.52 mas)
and allow slow time variation of low-order OFAD
terms; with Gaia DR4 there is no need for the self-calibration that solved star positions
simultaneously (M35 ground positions were only good to 23 mas in 1993, McArthur p. 374 —
Gaia is ~4 orders of magnitude better).

## 7. Numeric sanity anchors (for unit tests)

- LSB = 1296000/2097151 = 0.6179812517…″ shaft angle per count.
- Sensitivity: |∂x/∂SS_A| ≤ ρ_A·ω ≈ 427.5″ · (2π/2^21) ≈ **1.28 mas/count** — consistent
  with DHB p.18 "position (to 0.6 mas)" as a typical (sin-weighted) value.
- FGS1r nominal ρ_A = θ_A_dev·3600/M = 6.816475654·3600/57.399025811 = **427.53″**;
  ρ_B = 426.80″. FGS3: ρ_A = 432.91″, ρ_B = 432.65″ (mid-90s-era M values differ slightly).
- Encoder full circle: 2^21 counts ↔ 1,296,000″; raw encoder readings observed in DHB
  Ch 3 example (p. 28): SSA ≈ 335827, SSB ≈ 707821 counts.
- Sentinels: SS = 99999998/99999999 → x = y = 99999999.0 (`ss_to_xy_for.f:143-148`).
