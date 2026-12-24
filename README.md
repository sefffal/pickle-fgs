# pickle-fgs

An open-source pipeline that turns raw observations from the **Hubble Space Telescope's Fine
Guidance Sensors (FGS)** into calibrated star positions with realistic uncertainties. It is named for
the pickle shape of the FGS field of view.

It reads raw telemetry, calibrates the instrument against **Gaia DR4**, and writes one position per
HST orbit with a full covariance matrix, ready for orbit fitting in
[Octofitter.jl](https://github.com/sefffal/Octofitter.jl).

## Why reduce FGS data again?

- FGS measured absolute positions for about 100 targets from the 1990s to the 2010s. Those epochs
  extend Gaia's time baseline by up to two decades.
- FGS works well on bright stars, where Gaia is limited by systematic errors.
- The original pipeline, `calfgs`, is not public. The uncertainties it reports cover only the
  scatter within a single exposure, not calibration errors (`docs/calfgs-findings.md`).

## How it compares with Gaia DR4

![Parallaxes from this pipeline and from the literature compared with Gaia DR4](docs/figures/parallax_validation.png)

Across the 17 stars that pass the selection rules, reduced from the same raw data as the
published FGS parallaxes:

| | This pipeline | Published FGS |
|---|---|---|
| Spread of z (1 means the stated errors are right) | **0.98** | 3.34 |
| Mean z (0 means no overall offset) | -0.37 | **+0.11** |
| RMS difference from Gaia DR4 | 1.37 mas | **0.75 mas** |

Here z is the difference from Gaia divided by the combined uncertainty.

- **This pipeline's errors are realistic; the published ones are too small** by about a factor of
  three.
- **The published parallaxes are closer to Gaia**, by about a factor of two. This pipeline's
  individual parallaxes are less precise.
- One of the five consistency criteria set in advance is missed: the mean z is outside ±0.25. The
  rules and results are in `validation/error_rules.md`.

<details>
<summary>Every star, including those left out and why</summary>

| Star | This pipeline (mas) | Published FGS (mas) | Gaia DR4 (mas) | z, this pipeline | z, published |
|---|---|---|---|---|---|
| AM CVn | 5.37 ± 4.84 | 1.65 ± 0.30 | 3.294 ± 0.013 | +0.43 | -5.47 |
| beta Dor | 3.28 ± 1.69 | 3.14 ± 0.16 | 2.962 ± 0.038 | +0.19 | +1.08 |
| CR Boo | 3.24 ± 1.15 | 2.97 ± 0.34 | 2.847 ± 0.022 | +0.34 | +0.36 |
| ell Car | 2.79 ± 1.04 | 2.01 ± 0.20 | 1.976 ± 0.035 | +0.78 | +0.17 |
| EX Hya | 17.34 ± 1.42 | 15.50 ± 0.29 | 17.545 ± 0.010 | -0.14 | -7.05 |
| GP Com | 11.32 ± 3.91 | 13.34 ± 0.33 | 13.725 ± 0.030 | -0.62 | -1.16 |
| HD 132475 | 9.10 ± 0.52 | 10.18 ± 0.21 | 10.631 ± 0.011 | -2.92 | -2.14 |
| HD 140283 | 15.77 ± 2.53 | 17.15 ± 0.14 | 16.222 ± 0.011 | -0.18 | +6.61 |
| P3030 | 5.71 ± 0.75 | 7.41 ± 0.18 | 7.361 ± 0.011 | -2.21 | +0.27 |
| RT Aur | 1.15 ± 1.35 | 2.40 ± 0.19 | 2.044 ± 0.024 | -0.66 | +1.86 |
| RU Peg | 3.44 ± 0.55 | 3.55 ± 0.26 | 3.666 ± 0.010 | -0.41 | -0.45 |
| T Vul | 0.54 ± 1.81 | 1.90 ± 0.23 | 1.598 ± 0.019 | -0.58 | +1.31 |
| V1223 Sgr | 5.24 ± 3.16 | 1.96 ± 0.18 | 1.713 ± 0.012 | +1.11 | +1.37 |
| V803 Cen | 3.30 ± 0.66 | 2.88 ± 0.24 | 3.483 ± 0.018 | -0.28 | -2.51 |
| WZ Sge | 22.14 ± 1.79 | 22.97 ± 0.15 | 22.109 ± 0.020 | +0.02 | +5.69 |
| X Sgr | 2.40 ± 0.63 | 3.00 ± 0.18 | 2.774 ± 0.038 | -0.60 | +1.23 |
| Y Sgr | 1.04 ± 1.58 | 2.13 ± 0.29 | 1.920 ± 0.022 | -0.56 | +0.72 |

Reduced but left out of the statistics:

| Star | This pipeline (mas) | Published FGS (mas) | Gaia DR4 (mas) | z, this pipeline | z, published | Why |
|---|---|---|---|---|---|---|
| FF Aql | 2.76 ± 1.92 | 2.81 ± 0.18 | 1.866 ± 0.046 | +0.47 | +5.08 | Gaia DR4 RUWE 1.84 > 1.4 |
| HD 84937 | 11.56 ± 0.41 | 12.24 ± 0.20 | 13.457 ± 0.014 | -4.67 | -6.07 | published FGS reduction of the same data is offset the same way |
| HP Lib | 4.97 ± 0.96 | 5.07 ± 0.33 | 3.499 ± 0.012 | +1.53 | +4.76 | published FGS reduction of the same data is offset the same way; photocentre drift of the accretion disk |
| P3063 | 9.57 ± 2.16 | 7.43 ± 0.16 | 7.433 ± 0.012 | +0.99 | -0.02 | not a single-star solution in Gaia DR4 |
| YZ Cnc | 5.95 ± 1.23 | 3.34 ± 0.45 | 4.245 ± 0.019 | +1.39 | -2.01 | Gaia DR4 RUWE 1.78 > 1.4 |
| W Sgr | 4.67 ± 12.76 | 2.28 ± 0.20 | 2.629 ± 0.065 | +0.16 | -1.66 | no usable result: error larger than the parallax |
| zeta Gem | 1.14 ± 63.55 | 2.78 ± 0.18 | 2.660 ± 0.052 | -0.02 | +0.64 | no usable result: error larger than the parallax |

No comparison possible:

- **P3179**: no single-star parallax in Gaia DR4

</details>

Stars that host known planets are not included in this release.

## Install

Requires Python 3.11 or later.

```bash
git clone https://github.com/sefffal/pickle-fgs.git
cd pickle-fgs
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Install from a clone, as above: the scripts read calibration files from `products/`. Tests that
need raw telemetry are skipped when it is not there.

## Worked example: RU Peg

This fetches the raw files for one star from the public
[MAST archive](https://mast.stsci.edu/) and reduces them.

```bash
python scripts/fetch_validation_fields.py ru_peg
python scripts/export_epoch_astrometry.py ru_peg my_ru_peg.fits
```

It should report a parallax of 3.441 ± 0.551 mas; Gaia DR4 gives 3.666 ± 0.010 mas. The same file is
in `products/ru_peg_fgs1r_epoch_astrometry.fits`, and `spec/09_octofitter_export.md` describes its
format.

## What is in `products/`

- Calibration models for FGS1r and FGS3 (`docs/calibration.md`).
- Gaia DR4 catalogs for the calibration and validation fields.
- Epoch astrometry for the 17 comparison stars.

**Before fitting with the epoch-astrometry files:** their errors include the calibration, reference
frame and χ² terms, but not the extra terms used in the comparison above. For stars seen at only two
rolls they can be much too small. V1223 Sgr is the clearest case: its file gives 5.29 ± 1.17 mas,
against 1.71 mas from Gaia. Check `validation/summary.json` first.

## Repository layout

| Path | Contents |
|---|---|
| `src/picklefgs/` | The Python package |
| `scripts/` | Command-line tools (`scripts/README.md`) |
| `spec/` | Data formats, instrument model, corrections, error budget, export format |
| `docs/` | Calibration performance and findings about the original pipeline |
| `products/` | Calibration models, Gaia catalogs, epoch astrometry |
| `validation/` | Comparison with Gaia DR4 |
| `tests/` | Test suite |

## The original pipeline

<!-- ============================================================ -->
<!-- TODO (William): calfgsA legacy blurb goes here before release -->
<!-- ============================================================ -->
_[Placeholder: the legacy of the calfgsA pipeline]_

This package builds on parts of calfgsA, released here with permission. The calfgsA source itself is
not distributed.

## Citing and credits

- This pipeline: see `LICENSE`. A citable release will be linked here.
- Distortion calibration method: McArthur, Benedict, Jefferys & Nelan 2002, HST Calibration Workshop.
- Published FGS parallaxes: sources are listed per star in `validation/fgs_published_parallaxes.json`.
- FGS Data Handbook (Nelan & Makidon) and FGS Instrument Handbook, STScI:
  https://www.stsci.edu/hst/instrumentation/fgs

Ed Nelan (STScI) generously provided the original calfgsA source and expertise.

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data
Processing and Analysis Consortium, and observations made with the NASA/ESA Hubble Space Telescope,
obtained from the Mikulski Archive for Space Telescopes.

## License

MIT. See `LICENSE`.
