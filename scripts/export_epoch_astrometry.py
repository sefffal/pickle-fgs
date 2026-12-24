#!/usr/bin/env python
"""One-command epoch-astrometry export (spec/09_octofitter_export.md).

    python scripts/export_epoch_astrometry.py ru_peg [out.fits]

Reduces one star of validation/fields.json from its raw MAST files with the
production configuration (scripts/validate_field.py), builds the epoch-astrometry
product and writes the FITS file, with the names and SHA-256 hashes of every
calibration input.  Fetch the raw files first:

    python scripts/fetch_validation_fields.py ru_peg

To reduce another star, add it to validation/fields.json and fetch its Gaia DR4
field catalog with scripts/fetch_gaia_field.py.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.time import Time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import validate_field as vf  # noqa: E402
from picklefgs import export as ex  # noqa: E402
from picklefgs import fgs1r_select  # noqa: E402
from picklefgs.crossfilter import WedgeModel  # noqa: E402
from picklefgs.crossmatch import catalog_epoch  # noqa: E402
from picklefgs.latcol import LatColModel  # noqa: E402


def export(entry: dict, cfg: dict, out: Path) -> ex.EpochAstrometry:
    red = vf.reduce_entry(entry, cfg)
    field, gaia, i, rv = red["field"], red["gaia"], red["gaia_index"], red["rv"]
    if not np.isfinite(gaia["parallax"][i]):
        raise SystemExit(f"{entry['name']}: Gaia DR4 has no single-star solution to export against")
    wm = WedgeModel.load(vf.WEDGE) if red["has_f5nd"] else None
    lc = LatColModel.load(vf.LATCOL) if red["has_f5nd"] and np.isfinite(red["bp_rp"]) else None
    color = red["bp_rp"] if lc is not None else None
    print(f"reduce: {len(red['filt'])} exposures, {int(field.ds.use.sum())} reference exposures "
          f"used, plate rms {field.fit.rms_mas[0]:.2f}/{field.fit.rms_mas[1]:.2f} mas")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, dropped, field = vf.fit_with_target_zclip(
            field, "model" if wm is not None else "none", wm, rv_kms=rv,
            latcol_model=lc, target_color=color)

    model_file = fgs1r_select.path()
    config = dict(
        ruwe_max=2.5, star_offset_prior_mas=2.0, drift=red["drift"],
        model_file=model_file.name, model_sha256=ex._sha256(model_file),
        sse_mode=red["model"].sse_mode,
        gaia_file=vf.gaia_path(entry).name, gaia_sha256=ex._sha256(vf.gaia_path(entry)),
        raw_dir=str(vf.raw_dir(entry).relative_to(REPO)),
        created_utc=Time.now().utc.isot)
    if red["bad"]:
        config["dropped_refs"] = f"wrong-lock: {len(red['bad'])} ref exposures"
    if dropped:
        config["target_orbits_rejected"] = ",".join(o for o, _ in dropped)
    if wm is not None:
        config.update(wedge_file=vf.WEDGE.name, wedge_sha256=ex._sha256(vf.WEDGE))
    else:
        config["wedge_file"] = "none (no F5ND epochs in this series)"
    if lc is not None:
        config.update(latcol_file=vf.LATCOL.name, latcol_sha256=ex._sha256(vf.LATCOL))
    ref = dict(source_id=entry["gaia_source_id"], rv_kms=rv, epoch_jyear=catalog_epoch(gaia),
               **{k: float(gaia[k][i]) for k in ("ra", "dec", "parallax", "pmra", "pmdec")})
    prod = ex.build_epoch_astrometry(field, wm, ref, rv_kms=rv, gaia=gaia, config=config,
                                     latcol_model=lc, target_color=color)
    ex.write_product(prod, out)
    return prod


def main() -> int:
    cfg = vf.load_config()
    by_slug = {vf.result_slug(e): e for e in cfg["entries"]}
    if len(sys.argv) < 2 or sys.argv[1] not in by_slug:
        print("usage: export_epoch_astrometry.py <star> [out.fits]\nstars: " + ", ".join(sorted(by_slug)))
        return 2
    slug = sys.argv[1]
    entry = by_slug[slug]
    raw = vf.raw_dir(entry)
    if not raw.is_dir():
        print(f"no raw data at {raw.relative_to(REPO)}; run\n"
              f"  python scripts/fetch_validation_fields.py {entry['field']}")
        return 1
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / f"products/{slug}_fgs1r_epoch_astrometry.fits"
    prod = export(entry, cfg, out)
    fit = ex.refit_from_product(ex.read_product(out))
    meta = prod.meta
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB): {meta['n_epochs']} epochs")
    print(f"parallax {meta['plx_check_mas']:.3f} +/- {meta['plx_check_sigma']:.3f} mas "
          f"(refit from the file {fit['parallax_mas']:.3f}); "
          f"Gaia DR4 {entry['gaia_plx_mas']:.3f} +/- {entry['gaia_plx_err_mas']:.3f}; "
          f"chi2red {meta['chi2red_5p']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
