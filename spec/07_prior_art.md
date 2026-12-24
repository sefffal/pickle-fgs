# 07 — Prior Art

Published prior art on FGS Position-mode astrometry, and the methodological lessons that shape
pickle-fgs's design. Measured pickle-fgs results live in the topic specs (`03`–`06`) and in
`docs/calfgs-findings.md`; this document collects the external context and the design
principles those results build on.

---

## 1. The published OFAD calibration (McArthur et al. 2002)

McArthur, Benedict, Jefferys & Nelan (2002, HST Calibration Workshop, pp. 373–382) is the
authoritative published description of the Optical Field Angle Distortion (OFAD) calibration
(see `03_ofad_and_instrument_model.md` for the polynomial form and parameters):

- The calibration **self-calibrates on M35** — star positions and the distortion polynomial are
  solved simultaneously, because the ground catalog was good only to ~23 mas (McA02 p.374). This
  leaves the solution degenerate against any distortion component that can be absorbed into the
  catalog + per-plate parameters; the team redetermined the catalog in 1995 "to minimize the
  OFAD distortion that could have been absorbed by the catalog positions" (McA02 p.377).
- Per-epoch plate residuals are ~1.9–2.5 mas per axis (McA02 Table 2); the internal-consistency
  M35 RSS reaches ~2.32 mas over 30+ rolls. **FGS1r is ~20% better than FGS3** (McA02 p.373).
- Star-selector ρ_A/κ_A drift (attributed to graphite-epoxy water desorption) is tracked by
  one-orbit **LTSTAB** monitoring and periodic re-calibration; for science reductions ρ_A/κ_A are
  interpolated between the two nearest LTSTABs (McA02 pp.376–379).

The numerical OFAD coefficient sets are not public. pickle-fgs refits the same functional form
against an external Gaia DR4 anchor rather than self-calibrating (see below and `spec/03` §7).

## 2. Published FGS parallaxes (Benedict-era) and the uncertainty concern

The HST FGS astrometry program (Benedict, McArthur, and collaborators) published precision
absolute parallaxes for ~100 targets (Cepheids, cataclysmic variables, nearby dwarfs, and
planet-host stars). Two features of that body of work directly motivate this project:

- **Relative-to-absolute correction.** Published FGS parallaxes are *relative* measurements plus
  a hand-derived correction to absolute, obtained from spectrophotometric reference-star
  parallaxes. Re-reducing the same raw data against a Gaia DR4 anchor removes that correction
  step. The README compares the two against Gaia star by star.
- **Implausibly small uncertainties.** The community has long regarded the published FGS (and
  derived orbital) uncertainties as too good. The mechanism is traced end-to-end in
  `06_uncertainties_and_error_budget.md`: the original pipeline reports only within-exposure
  sample scatter as the measurement error, with no systematic budget, and those weights
  propagate into the program-level fits.

Relevant published comparison references (all on ADS): Benedict et al. (incl. the 2007 Cepheid
and 2017 review compilations); McArthur et al. 2010. Instrument documentation: the FGS Data Handbook (DHB, Nelan & Makidon) and Instrument
Handbook (IHB), STScI.

## 3. The cross-filter blocker for bright targets

For a bright science target observed through the F5ND attenuator against faint F583W reference
stars, the F5ND↔F583W **cross-filter wedge** (a roll-dependent, field-dependent position offset
of up to ~7 mas; DHB pp.110–111) relates the target to its reference frame and is on the critical
path for absolute astrometry of bright targets. No field-dependent model or
coefficient set was ever published, and it has historically been the declared blocker for
bright-target absolute astrometry. pickle-fgs measures the wedge from purpose-built
F583W/F5ND differential pairs and carries it as an explicit, propagated nuisance
(see `05_corrections_dejitter_breathing_color.md` (f), `08_open_questions.md` Q1, and `spec/09`).

## 4. Design lessons carried into pickle-fgs

Earlier reduction efforts (and the published calibration above) establish the principles the
pipeline is built on:

1. **Gaia DR4 changes the game.** With propagated Gaia errors ≪ FGS per-observation precision,
   an external anchor makes self-calibration unnecessary — and removes its absorbed-distortion
   degeneracy. Self-cal-era assumptions do not transfer.
2. **Per-epoch star-selector (ρ_A, κ_A) offsets are the single most impactful correction**,
   capturing the graphite-epoxy desorption drift (equivalent to LTSTAB interpolation). This is
   the dominant overlooked systematic (`spec/03` §4).
3. **Use the full distortion basis.** The full degree-5 polynomial captures FGS1r optical
   asymmetries that a reduced Perkin-Elmer basis omits (`spec/03` §2).
4. **Per-star parallactic displacement is mandatory** — even on a "cluster" calibration field,
   which contains field stars whose parallaxes differ from the cluster mean, each carrying an
   offset ≈ Δϖ·|B⊥| that per-plate terms cannot absorb. Omitting it is an easy, damaging mistake
   (`spec/04` §5).
5. **Beware corrections that only improve the training field.** A flexible post-correction
   (e.g. a Gaussian process on M35 residuals) can look excellent on training data while adding
   nothing on held-out science targets. Validation is on held-out data, not residual RMS
   (`spec/06` R5).
6. **Separate static instrument geometry from per-epoch attitude**; after OFAD + SS offsets,
   the remaining residuals are field-specific (roll geometry, number of references, cross-filter,
   detector position), not universal.

## 5. Data-format subtleties

Two raw FITS channel layouts appear and must both be handled (`spec/01`): M35 OFAD `_a1f`
files are **7-channel** (SSENCA/SSENCB at channels 4–5, FLAGS at 6); older science `_a3f` files
are **17-channel** (FESAVGX/Y at 6–7, SSAVGA/B at 8–9, FLAGS at row 16). The FineLock flag word
differs by bit 19 between units and eras (`0x30880000` FGS1r vs `0x30800000` FGS3) — decode bits,
do not match magic constants. Fill/sentinel telemetry values are `99999998`/`99999999`.
