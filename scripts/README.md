# scripts/

To reduce a star you need only the first two.

## Reduce a star

| Script | Purpose |
|---|---|
| **`fields.py`** | List the fields and targets; fetch raw data and Gaia catalogs (`fields.py fetch ru_peg`) |
| **`reduce_field.py`** | Reduce a target and write its epoch-astrometry file (`reduce_field.py ru_peg`, or `--all`) |
| `field_report.py` | Everything needed to judge one reduced field (`fields/README.md`) |
| `pair_orbit.py` | Which star of a close pair FGS was on, from the fringe scans (`pair_orbit.py wd1639_153 --skip f9pe030am:y`) |
| `compare_with_gaia.py` | Statistics, table and figure against Gaia DR4 |
| `make_release.py` | The release files: products, index and checksums |

`fetch_gaia_field.py` and `fetch_mast_fgs.py` fetch a catalog or raw files outside the registry.

## Rebuild the calibration

In this order; each step reads the ones before it. The raw files are listed in `data/README.md`.

| Script | Writes |
|---|---|
| `build_fgs1r_model.py` | The instrument model, from the M35 calibration programs |
| `plate_shape.py` | Scale and shear of the field, from the same orbits |
| `vet_references.py` | Which reference stars are unresolved pairs, from their fringes |
| `measure_star_terms.py` | How measured positions depend on a star's color and brightness |
| `noise_widths.py` | How large each kind of error is from field to field; reads its own last result for a first guess |
| `build_crossfilter_wedge.py` | The offset between the F5ND and F583W filters |
| `reduce_field.py --all`, then `vet_references.py` and `reduce_field.py --all` again | The second vetting leaves out the exposures found mis-locked |

## Check the calibration

| Script | Purpose |
|---|---|
| `held_out_stars.py` | Are the stated errors right? Every reference star solved as if it were the target |
| `build_lateral_color.py` | The color term on its dedicated calibration field |
| `reduce_cross_filter.py`, `analyze_f5nd_census.py` | The individual cross-filter measurements and their stars |
| `build_fgs3_model.py` | Instrument model of FGS3 (1993–2000) |

## Test data

| Script | Purpose |
|---|---|
| `census_fgs_mast.py` | List every HST/FGS observation in MAST |
| `make_gaia_mini_sample.py`, `make_mini_samples.py` | Small samples in `tests/data/` |
| `make_ss_to_xy_reference.py`, `make_velab_reference.py` | Reference values from calfgsA (needs its source) |
