# pickle-fgs

An open-source pipeline that turns raw observations from the **Hubble Space Telescope's Fine
Guidance Sensors (FGS)** into calibrated star positions with realistic uncertainties. It is named for
the pickle shape of the FGS field of view.

It reads raw telemetry, calibrates the instrument against **Gaia DR4**, and writes one position per
HST orbit with a full covariance matrix, ready for orbit fitting in
[Octofitter.jl](https://github.com/sefffal/Octofitter.jl).

**AI Disclosure**
This project was substantially completed by Claude Fable 5.0 & Opus 5.5/5.6 with prompting from William Thompson. The results have been reviewed, but not the underlying code. As such, no journal publication is currently planned, though a DOI will be created in future for the data released.

**The paper** ([PDF](paper/main.pdf)) explains the instrument, the method and the results in figures.

**If you only want the data:** every star FGS1r measured this way is already reduced. The files are
attached to the [releases](https://github.com/sefffal/pickle-fgs/releases) of this repository; see
[The data release](#the-data-release).

## Why reduce FGS data again?

- FGS measured absolute positions for more than 100 targets from the 1990s to the 2010s. Those epochs
  extend Gaia's time baseline by up to two decades.
- FGS works well on bright stars, where Gaia is limited by systematic errors.
- The original pipeline, `calfgs`, is not public. The uncertainties it reports cover only the
  scatter within a single exposure, not calibration errors (`docs/calfgs-findings.md`).

## How it compares with Gaia DR4

![Parallaxes from this pipeline and from the literature compared with Gaia DR4](docs/figures/parallax_validation.png)

FGS and Gaia measure the parallax of a single star independently, so it tests both the positions and
their errors. 61 stars can be tested this way; 48 of them have a published FGS parallax, mostly from
the same raw data.

| | This pipeline, all 61 | This pipeline, the 48 | Published FGS, the 48 |
|---|---|---|---|
| Spread of z (1 means the stated errors are right) | **0.83** | **0.79** | 3.46 |
| Mean z (0 means no overall offset) | +0.10 | +0.04 | +0.43 |
| RMS difference from Gaia DR4 (mas) | 1.07 | **0.89** | **0.89** |
| Median difference (mas) | 0.63 | 0.54 | **0.37** |

Here z is the difference from Gaia divided by the combined uncertainty.

- **This pipeline's errors are realistic.** For bright stars, which most of these are, they are 10–15 % too large; for 425 reference stars
  solved in the same way the spread is 1.01 ± 0.03 (`spec/06` §5.4). **The published ones are too
  small** by a factor of three to four. No error here was enlarged to get there, and no star was left out
  for its result.
- **The published parallaxes are somewhat closer to Gaia** in the median (26 of 48 stars are), but some are far off, so the
  RMS difference is the same.
- All five consistency criteria are met (`scripts/compare_with_gaia.py`). The criteria never changed, but this was not a
  blind test: the comparison was repeated during development, and two rules for which stars count were added later,
  and the last change to the error model was looked for because of it (`spec/06` §5.3).
- Seven more stars could be compared, but a companion moves them (eps Eri, gamma Cep, HD 93129A, HIP 54639,
  ups And, W Sgr, zeta Cyg). With them the spread is 0.86 and the mean +0.04.

Every star is listed in [`validation/README_table.md`](validation/README_table.md), including those
that cannot be tested and why: mostly binaries and planet hosts, whose motion is what the data are for.

## The data release

One file per star, for 114 stars, planet hosts and binaries included. Each star was checked by
itself: whether it is the right star, whether its reference stars are where Gaia puts them, and whether
the result rests on any single one of them (`fields/README.md`).

| Grade | Stars | Meaning |
|---|---|---|
| A | 41 | Nothing wrong was found; use the errors as they are |
| B | 38 | Usable, with the caveats listed |
| C | 35 | Limited: few epochs, few reference stars, or a position that rests on one of them |

**Read the summary and caveats of your star before you fit it.** They are in `index.json`, and the
grade and summary are also in the header of the file. `index.csv` is the same list as a table.

- A star can be looked up under any of its names or its Gaia DR3 or DR4 number (`names` in `index.json`).
- The errors include scatter, calibration and the reference frame. Use the full covariance matrix,
  because epochs share much of their error, most of all those of one season. What the errors cannot include, such as the light of a
  close companion pulling the position, is in the caveats.
- The positions are absolute, in the frame of Gaia DR4, and independent of Gaia's own measurement of the star.

### Fitting a file with Octofitter

```julia
using Octofitter, Distributions

A = Body(name="A", variables=@variables begin
    mass = 1.0
end)
fgs = FGSEpochAstromObs("ru_peg_fgs1r.fits"; host=A)
ref = fgs.refsol   # the solution the offsets in the file are relative to; not a prior

sys = System(name="ru_peg", bodies=[A], observations=[fgs], variables=@variables begin
    plx ~ Uniform(0.01, 100)
    pmra ~ Normal(ref.pmra, 20)
    pmdec ~ Normal(ref.pmdec, 20)
    dra ~ Normal(0, 200)    # mas
    ddec ~ Normal(0, 200)
    ra = $(ref.ra) + dra / 3.6e6 / cosd($(ref.dec))
    dec = $(ref.dec) + ddec / 3.6e6
    rv = $(ref.rv_kms * 1e3)
    ref_epoch = $(fgs.ref_epoch_mjd)
end)
chain = octofit(Octofitter.LogDensityModel(sys))
```

Add companions, radial velocities or Gaia as for any other data. `FGSEpochAstromObs` is on the branch
`feat/fgs-epoch-astrometry-v9` of Octofitter until it is merged. The format is described in
`spec/09_octofitter_export.md`; the files are plain FITS tables.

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

## Reduce a star yourself

This fetches the raw files for one star from the public [MAST archive](https://mast.stsci.edu/) and
reduces them.

```bash
python scripts/fields.py fetch ru_peg
python scripts/reduce_field.py ru_peg
```

It should report a parallax of 4.10 ± 1.28 mas; Gaia DR4 gives 3.666 ± 0.010 mas. The result is
written to `products/epoch_astrometry/ru_peg_fgs1r.fits`, and a copy is in this repository.

`python scripts/fields.py show` lists every star. `python scripts/field_report.py ru_peg` prints what is
needed to judge a reduction.

## Repository layout

| Path | Contents |
|---|---|
| `src/picklefgs/` | The Python package |
| `scripts/` | Command-line tools (`scripts/README.md`) |
| `fields/` | Every star: coordinates, reference stars, and what was found when it was checked |
| `spec/` | Data formats, instrument model, corrections, error budget, export format |
| `docs/` | Calibration performance and findings about the original pipeline |
| `paper/` | A paper that explains the instrument, the method and the results in figures ([PDF](paper/main.pdf)) |
| `products/` | Calibration models and Gaia DR4 catalogs of the fields |
| `validation/` | Comparison with Gaia DR4 |
| `tests/` | Test suite |

## The original pipeline

### Credit and Acknowledgement (HST CalFGS)

This software implements and adapts algorithms originally developed by University of Texas (William Jefferys & Barbara McArthur), Lowell Observatory (Larry Wasserman & Otto Franz), and Space Telescope Science Institute to support the HST mission and its science with the FGS. The FGS science pipeline integrated these algorithms in two parts, CalFGSA by Ed Nelan at STScI and CalFGSB by Barbara McArthur at Univ of Texas Austin. CalFGSA served as the front end to process raw telemetry data (processing exposure level fits files retrieved from MAST) for both FGS TRANS mode and POS mode, resulting in products ready for detailed analysis by TRANS mode specific code, and for higher level processing by CalFGSB for POS mode science data. Source code of CalFGSB was ported and integrated into an operational tool by Ed Nelan and Anand Sivaramakrishnan (STScI), executed by IRAF scripts.

With IRAF no longer supported, Ed Nelan integrated the CalFGSA and CalFGSB into a single package (CalFGS-2026) to streamline and simplify use of the FGS science calibration pipeline and provided key support to the authors of this code.

The original calibrations were made a time when available astrometric and multiwavelength photometric data were either inaccurate or unavailable. This made it necessary for the Astrometry Science Team to employ self-consistent calibration techniques (e.g. deriving an astrometric catalog while simultaneously deriving the OFAD distrortion coefficients with out lateral color corrections). Today, with the availability of Gaia astrometry and PanSTAARS u,g,r,i,z photometry it is the intention of STScI to make use of these data to improve the quality of the FGS calibrations in a future release of the CalFGS package.

### In this package

This package builds on parts of calfgsA, released here with permission. The calfgsA source itself is
not distributed.

## Citing and credits

- This pipeline: see `LICENSE`. A citable release will be linked here.
- Distortion calibration method: McArthur, Benedict, Jefferys & Nelan 2002, HST Calibration Workshop.
- Published FGS parallaxes: the source of each is the `bibcode` in `fields/targets.json`.
- FGS Data Handbook (Nelan & Makidon) and FGS Instrument Handbook, STScI:
  https://www.stsci.edu/hst/instrumentation/fgs

Ed Nelan (STScI) generously provided the original calfgsA source and expertise.

This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data
Processing and Analysis Consortium, and observations made with the NASA/ESA Hubble Space Telescope,
obtained from the Mikulski Archive for Space Telescopes.

## License

MIT. See `LICENSE`.
