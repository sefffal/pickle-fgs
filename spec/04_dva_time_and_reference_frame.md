# 04 — Differential Velocity Aberration, Time Systems, and the Reference Frame

Primary sources: FGS Data Handbook v4 §5.2.7 (**DHB**, pp.111-112) and §2.4/Ch.3; IHB v28
Table 5.1; calfgsA source (`csrc/velab.c`, `c_correct.c`, `transform_time.c`,
`julian.c`, `jplsrc.f`, `dstate.f`; `fsrc/get_pcs_alignment_pt.f`, `read_pcs_alignment_pt.f`,
`output_table.f`; cited **file:line**, provided by STScI, not redistributed here).

## 1. Differential velocity aberration (DVA)

Aberration displaces apparent positions by an angle depending on the component of observer
velocity along the line of sight. HST's pointing control system (PCS) continuously repoints to
hold the light from one chosen sky position fixed at a chosen **alignment point** in the focal
plane — but this compensation is exact only *at* that point; across an FGS FOV the residual,
field-dependent part (the *differential* velocity aberration) must be corrected in software
(DHB p.111). Magnitude: up to ~30 mas depending on geometry; corrected dominant-guide-star
positions repeat at sub-mas level, so the correction is good to ~±0.3 mas (DHB p.112; IHB
Table 5.1: ±30 mas → 0.1 mas). Error contributors: FGS-to-FGS relative alignment (hence target
V2,V3), guide-star coordinates, alignment-point location, HST orbital ephemeris, Earth
heliocentric ephemeris (DHB pp.111-112).

## 2. calfgsA's implementation (the reference algorithm)

Entry: `c_correct_()` in `csrc/c_correct.c:32` — a pure C/Fortran glue routine (the OFAD done/not-done flag was removed, "we
de-aberrate the un-ofad'ed raw coords", c_correct.c:13-16). Called from `output_table.f` (~line
990) on the per-exposure median (x, y) only. Inputs: median X,Y; HST state vector position
(PX/PY/PZ_POS) and velocity (PX/PY/PZ_VEL, km/s) from the GEIS header; RA/Dec of V1 and V3 roll;
fgs and astrometer-fgs IDs; alignment point (Xvelab, Yvelab); a use-V1 flag; observation time
(yr, day, hr, min, sec → JD via `convert_time`, `julian.c`).

`velocity_aberrate()` (`velab.c:7-71`):
1. `make_quaternion(obs)` builds the HST attitude quaternion from RA_V1, DEC_V1, ROLL_V3
   (`doquat.c`).
2. Earth velocity from JPL DE405: `dstate_(jd1, jd2, &xva,&yva,&zva, ...)` (`dstate.f` wrapping
   `jplsrc.f`, Chebyshev interpolation of `JPLEPH.405`), AU/day → km/s.
3. Total observer velocity = HST geocentric velocity (header state vector) + Earth ephemeris
   velocity (`velab.c:46-48`). **Resolved:** `dstate` calls
   `dpleph(t, 3, 12, …)` — target 3 (Earth), center 12 (solar-system barycenter) — and the
   compiled chain's output matches erfa `epv00`'s *barycentric* ICRS Earth state to ~5 km /
   1e-9 AU/day (epv00's own fidelity vs DE405), so the Earth term is **barycentric, J2000
   equatorial**, as required; calfgsA thereby also treats the header HST state vector as
   J2000/ICRS-equatorial-oriented (consistent with our assumption, spec/08).
4. `aberration()` → `diffaber()` → `fullaber()`.

`aberration()` (`velab.c:76-196`): when the measuring FGS is not the astrometer (guide-star
processing) and the V1 flag is unset, coordinates are permuted/sign-flipped into the astrometer
frame before de-aberration and inverted afterward, per FGS pair — e.g. fgs1↔fgs3: (X,Y)→(−X,−Y);
fgs2 with astfgs3: (X,Y)→(−Y,+X), etc. (`velab.c:89-124`, inverse at 166-195; conventions updated
2000-01-18 by Nelan for FGS2r-as-astrometer). Positions are converted to unit vectors
(`PA = [0, X/asec_per_rad, Y/asec_per_rad, √(1−…)]`, `velab.c:127-130`).

`diffaber()` (`velab.c:203-259`) implements the *differential* part:
1. `build_axis()` (`velab.c:348-367`): the compensation axis is the boresight (0,0,1) if the
   velabV1 flag is set, else the alignment point (Xvelab, Yvelab).
2. Aberrate the axis with `fullaber`; form the small differential rotation quaternion (the PCS
   correction) from axis × aberrated-axis (`velab.c:225-231`).
3. De-aberrate the star position with `fullaber(loc, vel, quat, …)`.
4. Apply the differential quaternion rotation — i.e. the output is the star direction as it
   would appear with aberration removed *relative to the PCS-stabilized alignment point*.

`fullaber()` (`velab.c:267-344`) is fully relativistic: β = |v|/c (c = 299792.458 km/s), γ =
1/√(1−β²), Lorentz tensor L = I + (γ−1) v̂v̂ᵀ, and new direction = L(r + v/c) / [γ(1 + r·v/c)] —
the exact special-relativistic aberration formula.

**The uncertainty is not touched**: only the median position is corrected; the reported σ passes
through unchanged (`output_table.f:1015-1018`; see `spec/06`).

### 2.1 Alignment point provenance

calfgsA takes the alignment point from the header keywords FGSOFFV2/FGSOFFV3 for data from 2001 on; earlier data
require the mission "grand slew" SMS library (`fsrc/get_pcs_alignment_pt.f`, `read_pcs_alignment_pt.f:39` →
`grand.slew`). **That file is not available**: for pre-2001 data calfgsA prints "ERROR: diff velab align pt not in
grand slew" (`output_table.f:953`) and skips the correction.

**What the telemetry says.** A wrong point makes the whole field drift as HST's velocity changes, by ~27 mas along y in
an orbit for the V1 axis, 12′ away. So repeated stars measure the point, to about 115″ per orbit. In 1247 FGS1r orbits of 2000–2018:

- The header's point is right to 12 ± 5″ and 35 ± 4″ (x, y) on average, worth 0.4 and 1.3 mas over an orbit. χ² per degree
  of freedom is 1.6, against 3.2 for the V1 axis. (The small rest may be real drift that follows the orbital phase.)
- **It holds in 2000 as well**, before calfgsA uses it: χ² 0.8 against 4.2 (39 orbits). This includes the main distortion
  calibration (8469, December 2000), whose offsets reach ±400″.
- **One programme was held on the V1 axis**, whatever its headers say: 11964 (NGC 5617, rootnames `fb9p`), except visits 04 and
  08. The fitted point lies 0.02 ± 0.09 of the way from the axis to the header's. calfgsA has the same exception hardwired
  (`get_pcs_alignment_pt.f:52-62`). No other pointing shows it.

**Damaged keywords.** In 526 exposures from February to August 2003 one or both values were cut off after 20
characters, in the middle of the exponent: `-7.500000000003411E+` (not a number) or `9.800000000004729E+0` (reads as 9.8, means
98). The full value is known from other visits of the same star in all fields but one (ell Car, −56″), and what is missing is E+01 each time
(`dva.header_offset_arcsec`).

**The 1990s.** FGS3 products do not have the keywords. The V1 axis is used, and the drift terms of the plate absorb the difference.

### 2.2 pickle-fgs implementation and verification

`crossmatch.deaberrated_xy` corrects every exposure relative to its alignment point, with the velocity at the middle of the
exposure. The header's state vector is that of its start, 75 s earlier in the median, and is moved along a Kepler orbit
(`refframe.move_state_vector`). Repeated stars prefer this to the header's own velocity (ln L +42 in 1085 orbits). They would like it
47 ± 12 s later still (ln L +7), for no known reason; that is not applied.

`src/picklefgs/dva.py` is an exact vectorized port of the whole chain (attitude quaternion per
`doquat.c`/`trans.c`, permutations, `diffaber`/`fullaber`), plus the exact inverse direction
(`aberrate_xy`). Verified against the compiled original (real `velab.c` + DE405 binary it ships with) to **2e-6 µas** over 600 cases built from the two checked-in real exposure headers —
all modes and all six FGS-pair permutations (`scripts/make_velab_reference.py`,
`tests/test_dva.py`). An independent reconstruction through `refframe.deaberrate` + a Rodrigues
rotation agrees to ≤ 1.1 nas, tying `refframe`'s aberration conventions to calfgsA's.
Convention note (locked by test): the FGS pickle frame's z-axis is exactly the V1 boresight for
all three units — object-space (x, y) are direction cosines about V1, scaled by calfgsA's
`asec_to_rad` = 206264.8062 (truncated; keep for oracle-exact work).

## 3. Time systems — three defects in calfgsA

`transform_time.c:29-48` intends UTC → TT → TDB:
- TT = UTC + 32.184 s/86400 (`transform_time.c:41`). **The UTC→TAI leap-second step is stubbed
  out** (`AT = UTC`, the `UTC_to_AT()` call commented at lines 37-40), so the computed "TT" is
  wrong by ΔAT = TAI−UTC (≈ 29–37 s over the FGS science era).
- TDB = TT + (0.001658 sin g + 0.000014 sin 2g)/86400, g = mean anomaly (`transform_time.c:43-44`)
  — the standard ~1.7 ms periodic term.

**Defect 2:** in `velab.c:39-40` the result is immediately discarded —

```c
tdb = transform_time(date);
tdb = date + 2400000.5;      /* overwrites tdb with the UTC-based JD */
```

so the DE405 ephemeris is actually queried at UTC-scale JD, making even the stubbed TT/TDB chain
moot. Measured effect: ~1 µas on corrected positions — negligible, but formally
wrong twice over.

**Defect 3 (the big one — findings ledger #12):** `split_time()`
(`transform_time.c:12-27`) splits the JD for `dpleph` by *adding 0.5 to the day fraction without
subtracting it from the integer part*, so DE405 is queried at **JD + 0.5 — twelve hours late**
(verified: `dpleph` sums its two time arguments; the compiled chain matches erfa at exactly that
shifted epoch). Measured with the compiled original on real exposure headers: corrected-position
error up to **0.55 mas (alignment-point mode) / 0.74 mas (V1 mode)**, and the field-differential
part (max 0.35–0.52 mas) is not absorbable by plate terms — larger than the DHB's claimed
±0.3 mas DVA accuracy. Applies to every calfgsA reduction that applied DVA (post-Sept-2001
science data; 1993-066→2000 data received *no* DVA absent `grand.slew`, §2.1).

**pickle-fgs requirement:** use a proper time library (astropy.time) for UTC→TDB throughout.
For exact-match regression against historical `.tab` outputs, `dva.legacy_ephemeris_jd()` and
`dva.legacy_observer_velocity()` reproduce the defective legacy epoch deliberately.

Raw observation times come from GEIS header strings (YYYYDDDHHMMSS; `fsrc/get_time.f`,
`compute_seconds.f`) — treat as UTC. Note the header time values are seconds-based, not MJD;
PX_POS/PX_VEL header units are treated per `spec/08`.

## 4. Gaia epoch propagation

Reference-star positions must be propagated Gaia DR4 (epoch 2017.5) → observation epoch
(1990s–2000s, i.e. **backward** 15–25 yr). This uses the rigorous 3-D
formalism of Butkevich & Lindegren (2014) — position, PM, parallax, radial velocity, with full
covariance propagation.

**Covariance-basis note:** a naive propagation whose covariance
Jacobians mix α and α\* bases inflates the propagated RA uncertainty by 1/cos δ on the
pm-driven term (2.9× at dec 70°, ~1.095× at M35). The
pickle-fgs port (`src/picklefgs/refframe.py`) uses the Gaia-native (α\*, δ, ϖ, μα\*, μδ) basis
throughout and is Monte-Carlo-validated. Note also that the bare B&L standard model omits the
Römer wavefront-timing term (u·b_obs)/c that erfa `pmpx` applies (~1.6 µas per 100 mas/yr of
proper motion); `refframe.apparent_place` includes it.

## 5. Per-star parallactic displacement — a critical, easily-missed term

**Requirement.** Propagated Gaia astrometry gives the *barycentric* direction to each star.
The observation is made from HST ≈ Earth, displaced up to ~1 AU from the barycenter, so each
star's *apparent* direction is shifted by its parallactic displacement:

Δ(ξ, η) = −ϖ · (b_obs · p̂, b_obs · q̂)

where ϖ is the star's parallax, b_obs the barycenter→observer vector in AU, and (p̂, q̂) the
tangent-plane basis. Magnitude ≤ ϖ·|B⊥| (B⊥ = component of b_obs perpendicular to the line of
sight). HST's geocentric offset (~7000 km ≈ 5×10⁻⁵ AU) is negligible; the Earth term is not.

**Why it matters.** For a pure cluster the shift is nearly uniform and is absorbed by per-orbit
plate parameters. But the M35 calibration field contains **field stars whose parallaxes differ
from the cluster mean** — each carries an unmodeled offset ≈ Δϖ·|B⊥| that plate terms cannot
absorb. Estimate: M35 at ϖ ≈ 1.15 mas → ~0.6 mas absolute shift at the
late-December OFAD epochs, but a foreground ϖ = 5 mas star is displaced ~4 mas *differentially*.
A calibration field with field stars of varied parallax therefore carries an unmodeled,
parallax-dependent offset that can masquerade as an OFAD residual if the term is omitted.

**pickle-fgs requirement:** apply per-star parallactic displacement from day one, computed with
the observer's barycentric position from a modern ephemeris (astropy `get_body_barycentric` /
erfa), for every reference and science star. Never place a star at its barycentric position in
the forward model.

## 6. The reference-frame chain (normative for pickle-fgs)

For each exposure, the predicted detector-frame position of a catalog star is built as:

1. Gaia DR4 ICRS astrometry at catalog epoch, with covariance.
2. Rigorous 3-D propagation to observation epoch (§4) — barycentric direction.
3. **Per-star parallactic displacement** to the apparent direction from HST/Earth (§5).
4. Aberration handling: Gaia positions are aberration-free; FGS measurements are aberrated.
   Either de-aberrate the FGS measurement (calfgsA's approach, §2) or forward-aberrate the
   catalog direction — one or the other, never both. The differential-vs-full distinction (§2,
   PCS alignment point) must be respected in either direction.
5. Gnomonic (tangent-plane) projection about the field center; note the tangent-plane basis
   convention p̂ = East, q̂ = North.
6. Instrument model: SSE transform + OFAD + plates (`spec/02`, `spec/03`).

Every stage must propagate covariance; stages 2–4 are functions of time and observer state, so
their derivatives enter the uncertainty budget of `spec/06`.

### 6.1 Commanded attitude ↔ aberration (measured)

FineLock medians mapped to the sky through the header's commanded attitude
(`PRAV1`/`PDECV1`/`PROLV3`, per obset) via the ideal pickle quaternion land in the **natural
(aberration-free) J2000/ICRS frame**, not the aberrated one: HST's ground system commands
mean-place attitudes and the PCS holds the velocity-aberrated guide stars at
aberration-compensated FGS positions, so full stellar aberration is removed by the control loop
up to the differential term of §1. Determined empirically on proposal 8469 (420 exposures,
2000 Dec 20–25): against natural places the measured−predicted residual is a *stable* FGS-frame
offset (−9.66, +7.19)″ + ≲1 % linear terms, rms 0.4″ after the linear fit; against aberrated
apparent places the offsets are ~3–13″ and epoch-inconsistent. Consequences
(`picklefgs.crossmatch`, tests/test_crossmatch.py):

- Stage 4 above, when the commanded attitude is the sky link: compare to **un-aberrated** catalog
  directions (stages 2–3 only); do **not** forward-aberrate.
- The stable ~12″ offset is the true FGS1r-to-V1 alignment vs. the ideal `trans.c` pickle
  quaternion (+ pre-OFAD distortion); it is absorbed by the plate/alignment parameters.
- Residual after removing one global offset: median 1.34″, max 3.88″ over the pickle — the
  scale of what the OFAD + per-epoch terms must absorb.
- **The differential term is present in every era measured.** Proposal 8469 (Dec 2000) once seemed to be compensated already,
  because a correction relative to the V1 axis made y worse unless drift was fitted. Relative to the alignment point it improves x
  (3.4 → 2.2 mas without drift terms) and leaves y as it was. The 1990s FGS3 LTSTAB series carries the full signal in every proposal
  (presence slope −0.79 … −1.21).
- **It is present before calfgsA's Sept-2001 rule applies it (measured, proposal 8897):** on all four 8897 LTSTAB epochs (2001-08-16 through
  2002-04-20) the predicted DVA shift *is present* in the no-DVA fit residuals — regressing them
  on the model-orthogonal component of the shift (2.15 mas rms in x after plates+OFAD+drift
  absorb the 16.5 mas raw differential) gives slope −0.82 ± 0.08 overall and −0.71 ± 0.16 on
  the pre-Sept-2001 Aug-2001 epoch (−1 = fully present); `apply_dva=True` improves the x fit
  2.52 → 1.85 mas and x CV 4.28 → 3.67 mas (tests/test_8897.py). calfgsA's rule would leave
  Jan–Aug-2001 data uncorrected with the signal present (defect ledger #14). Normative: **DVA on for every
  era**.
- **Confirmed on 10010 and 10386 (tests/test_multiproposal.py):** the same
  presence regression gives slope −0.82 ± 0.07 (10010, 2003–2004) and −0.85 ± 0.06 (10386,
  2004–2005), every epoch individually negative (−0.53 … −1.08). The per-dataset DVA
  determination is a standing census step; all post-2001 M35 proposals measured so far want
  `apply_dva=True`.
