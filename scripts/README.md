# scripts/

To reduce a star you need only the first two.

## Reduce a star

| Script | Purpose |
|---|---|
| **`fetch_validation_fields.py`** | Fetch the raw files for a star in `validation/fields.json` |
| **`export_epoch_astrometry.py`** | Reduce it and write the epoch-astrometry file |
| `fetch_gaia_field.py` | Fetch a Gaia DR4 catalog for a new field |
| `fetch_mast_fgs.py` | Fetch raw files by observation prefix |

## Compare with Gaia DR4

Run in this order; each step reads the one before.

| Script | Purpose |
|---|---|
| `validate_field.py --all` | Reduce every validation star |
| `measure_crossfilter_offset.py` | Cross-filter offsets of the bright stars |
| `measure_error_terms.py` | Per-star error terms |
| `evaluate_validation.py` | Apply `validation/error_rules.md`; write the statistics, table and figure |

## Rebuild the calibration

| Script | Purpose |
|---|---|
| `build_fgs1r_model.py`, `build_fgs3_model.py` | Instrument models |
| `plate_shape.py` | Scale and shear of the field, from the same orbits; run after `build_fgs1r_model.py` |
| `held_out_stars.py` | Test of the stated errors: every reference star solved as if it were the target |
| `build_crossfilter_wedge.py` | Cross-filter model |
| `analyze_f5nd_census.py` | Bright-star table needed by the next script |
| `build_lateral_color.py` | Lateral-color term |
| `reduce_cross_filter.py` | Print the individual cross-filter measurements |

## Test data

| Script | Purpose |
|---|---|
| `census_fgs_mast.py` | List every HST/FGS observation in MAST |
| `make_gaia_mini_sample.py`, `make_mini_samples.py` | Small samples in `tests/data/` |
| `make_ss_to_xy_reference.py`, `make_velab_reference.py` | Reference values from calfgsA (needs its source) |
