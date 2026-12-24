# Spec 00 — Pipeline overview

The reduction chain from raw FGS telemetry to Octofitter-ready epoch astrometry, and where each spec doc fits.

## The instrument in one paragraph

Each of HST's three Fine Guidance Sensors is a white-light shearing interferometer fed by two servo-controlled **star selector** assemblies (A and B) that steer a 5″×5″ instantaneous field of view anywhere in a quarter-annulus ("pickle") field 10′–14′ off-axis. Four photomultiplier tubes record 40 Hz counts; the star selector encoder angles (21-bit) record where the IFOV points. In POS mode, FineLock servoing nulls the interferometric error signal on a target and the encoder angles *are* the measurement. Two FGSs guide; the third ("astrometer") measures. Relative positions of stars visited sequentially within an orbit, repeated over epochs, yield parallax/PM/orbit astrometry at the ~1 mas-per-orbit level (FGS1r: ~0.8 mas).

## Reduction chain and spec map

| Stage | What happens | Spec |
|---|---|---|
| 1. Ingest | Read MAST `*_a?f.fits` (GEIS-heritage) telemetry: PMT counts, encoder angles, flags, headers (pointing, state vector, filter, mode). Identify FineLock/DataValid intervals. | `01_data_formats.md` |
| 2. Geometry | Encoder counts → object-space (x, y) via the two-arm spherical transform (ρ_A, ρ_B, κ_A, κ_B, M). | `02_star_selector_geometry.md` |
| 3. Reference frame | Gaia DR4 cross-match; apparent places per exposure (epoch propagation, per-star parallactic displacement, aberration/DVA, time systems). | `04_dva_time_and_reference_frame.md` |
| 4. Instrument model | OFAD polynomial + time-varying (ρ_A, κ_A) + plate parameters, fit against Gaia apparent positions (replacing the historical M35 self-calibration). | `03_ofad_and_instrument_model.md` |
| 5. Exposure corrections | Dejitter (guide stars), drift (check stars), breathing, K1 centroid shift, cross-filter, lateral color. | `05_corrections_dejitter_breathing_color.md` |
| 6. Uncertainties | Covariance propagation photon→product; validation by held-out χ²; why the original errors were too small. | `06_uncertainties_and_error_budget.md` |
| 7. Export | Epoch astrometry + full covariance + nuisance metadata for Octofitter.jl. Orbit modeling is downstream, out of scope. | `09_octofitter_export.md` |

Prior art: `07_prior_art.md`. Open problems: `08_open_questions.md`.

## Primary sources

- **FGS Data Handbook** v4.0 (Nelan & Makidon): data products, calibration steps, error sources, gaussfit examples. Available from STScI (https://www.stsci.edu/hst/instrumentation/fgs).
- **FGS Instrument Handbook** v28.0: instrument physics, calibration program, quantitative error budget. STScI, as above.
- **McArthur et al. 2002** (HST Calibration Workshop): OFAD form (Eq. 1), ρ/κ parameterization, LTSTAB. Resolves on ADS.
- **calfgsA Fortran/C source** (Ed Nelan, STScI): the authoritative record of stage-1 processing, including equations absent from all public documents. Provided for reference and not redistributed here; cited as `filename:line` throughout the spec.

## Historical pipeline vs pickle-fgs

The original chain was **calfgsA** (telemetry → distorted (x,y) `.tab` files) → **calfgsB** (McArthur's C: DVA, OFAD, dejitter, breathing) → **gaussfit** (program-level combination and science fits). pickle-fgs re-implements stages A+B as one coherent, covariance-carrying pipeline and replaces the gaussfit role with a clean data product for Octofitter.jl. The historical self-calibrated OFAD (star positions unknown, solved simultaneously — which can absorb distortions into the catalog) is replaced by an external Gaia DR4 anchor.

**About the numbers in these documents.** Diagnostic values quoted in the specs and in code comments
were measured during development, some on earlier calibrations. Current performance is in
`docs/calibration.md` and `validation/`.
