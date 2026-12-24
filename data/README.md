# data/

Raw telemetry goes here. It is not distributed with this repository: everything is public at the
[MAST archive](https://mast.stsci.edu/).

| Directory | What | How to fetch |
|---|---|---|
| `raw/<field>/` | Validation stars | `python scripts/fetch_validation_fields.py [field ...]` |
| `ofad_calibration/raw/proposal_<id>/` | FGS1r calibration: proposals 8469, 8897, 10010, 10386, 10756, 11018, 11842 | `scripts/fetch_mast_fgs.py` |
| `fgs3_ltstab/raw/` | FGS3 calibration: the proposals listed in `scripts/build_fgs3_model.py` | `scripts/fetch_mast_fgs.py` |
| `cross_filter/raw/` | Cross-filter and lateral-color calibration visits | `scripts/fetch_mast_fgs.py` |

You only need the first row to reduce the validation stars. The others are for rebuilding the
calibration models. Gaia DR4 catalogs are already in `products/`.
