"""Fit and freeze the FGS1r F5ND cross-filter wedge model.

Runs the differential-pair reduction (picklefgs.crossfilter, spec/05 (f)) over
the full fetched calibration tree (scripts/fetch_mast_fgs.py ->
data/cross_filter/raw): proposal 10012 visit 02, the UPGREN69 alternation
epochs (8946/8995 + the LATCOL-series visits 2000.9-2007.4), the LATCOL-REF10
annual series, HD233877 and HD31975(-REF/-XFILTER) -- then fits the low-order
field model w(x, y) and freezes it (with provenance and an intrinsic
per-sample scatter floor) into products/fgs1r_crossfilter_wedge.npz.

Selection for the frozen fit:
* near-solar-color stars only -- LATCOL-A/LATCOL-B are the deliberate
  spectral-color extremes of the lateral-color program and would mix the
  lateral-color term into the wedge model; their samples are printed
  separately (they are the lateral-color measurement, not part of the wedge);
* samples inside the science era (t <= 2007.0). No POS-mode alternation
  exists past 2005.82 anyway: the 2007.4 UPGREN69 visit (f9y504) is TRANSFER
  mode, so the stability adjudication rests on the 8 in-span fiducial epochs
  (2000.89-2005.82, chi2 = 8.2/7 about a constant -- no trend).

The calibration stars have G 8-9.6: through the attenuator they are as faint as G 13-15, where
the brightness term of picklefgs.latcol.StarTerms is a few tenths of a mas.  It is taken out of
every sample, so that the model is the filter's displacement alone and serves targets of any
brightness.  Run scripts/measure_star_terms.py first.

Usage:
    python scripts/build_crossfilter_wedge.py [raw_dir] [out_npz]
"""

import dataclasses
import sys
from pathlib import Path

import numpy as np

from picklefgs import fgs1r_select
from picklefgs.crossfilter import F5ND_MAG, fit_wedge_model, measure_wedge_blocks
from picklefgs.latcol import StarTerms
from picklefgs.science import census_field

#: Gaia DR4 (G, BP-RP) of the calibration stars, by TARGNAME
GAIA = {
    "UPGREN69": (9.482, 0.643), "LATCOL-REF10": (9.111, 0.204), "HD233877": (9.183, 1.418), "SAO185689": (8.930, 1.873),
    "M185": (8.091, 1.562), "XFILTER-1": (8.803, 0.179), "XFILTER-2": (8.595, 0.044),
    "HD31975-XFILTER": (9.554, 0.526), "HD31975-REF": (9.554, 0.526)}

#: spectral-color extremes (lateral-color program) -- never in the wedge fit
COLOR_EXTREMES = {"LATCOL-A", "LATCOL-B"}
#: science-era ceiling for the frozen model [MJD]; ~2007.0
T_MAX_MJD = 54101.0


def _print(samples, title, colors=None):
    colors = colors or {}
    print(f"\n{title}:")
    print(f"{'target':16s} {'orbit':7s} {'mjd':10s} {'jyear':8s} {'roll':7s} "
          f"{'x[as]':>8s} {'y[as]':>8s} {'nW/n5':>5s} "
          f"{'wx[mas]':>8s} {'wy[mas]':>8s} {'sx':>5s} {'sy':>5s} {'BP-RP':>6s}")
    for s in sorted(samples, key=lambda s: (s.targname, s.t_mjd_utc)):
        jy = 2000.0 + (s.t_mjd_utc - 51544.5) / 365.25
        c = colors.get(s.targname, np.nan)
        print(f"{s.targname:16s} {s.orbit_id:7s} {s.t_mjd_utc:10.3f} {jy:8.3f} "
              f"{s.roll_v3_deg:7.2f} {s.x_arcsec:8.2f} {s.y_arcsec:8.2f} "
              f"{s.n_f583w:2d}/{s.n_f5nd:<2d} {s.wx_mas:8.2f} {s.wy_mas:8.2f} "
              f"{s.sx_mas:5.2f} {s.sy_mas:5.2f} {c:6.2f}")


def without_brightness(s):
    """The sample less the shift that comes from the star being fainter through F5ND."""
    g, c = GAIA[s.targname]
    terms = StarTerms.load(fgs1r_select.STAR_TERMS)
    d = terms.coef @ (terms.values(c, g + F5ND_MAG) - terms.values(c, g))[0]
    return dataclasses.replace(s, wx_mas=s.wx_mas - d[0], wy_mas=s.wy_mas - d[1])


def main() -> None:
    raw = Path(sys.argv[1] if len(sys.argv) > 1 else "data/cross_filter/raw/mastDownload/HST")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "products/fgs1r_crossfilter_wedge.npz")
    exposures = census_field(raw, target_names=set())
    print(f"{len(exposures)} usable POSITION exposures under {raw}")
    samples = measure_wedge_blocks(exposures, drift_deg=1)

    color = [s for s in samples if s.targname in COLOR_EXTREMES]
    late = [s for s in samples if s.targname not in COLOR_EXTREMES
            and s.t_mjd_utc > T_MAX_MJD]
    fit_set = [s for s in samples if s.targname not in COLOR_EXTREMES
               and s.t_mjd_utc <= T_MAX_MJD]

    colors = {n: c for n, (_, c) in GAIA.items()}
    fit_set = [without_brightness(s) for s in fit_set]
    _print(fit_set, f"wedge-model fit set ({len(fit_set)} samples)", colors)
    if late:
        _print(late, f"post-era (excluded from freeze, {len(late)})", colors)
    if color:
        _print(color, f"color extremes (lateral color, excluded, {len(color)})",
               colors)

    # form (spec/05 (f)): linear-in-x on BOTH axes --
    # the wy x-slope is a -6.6 sigma detection (floor 0.70 -> 0.31 mas);
    # y-terms and higher correlates (time, roll, BP-RP) all < 1.1 sigma.
    model = fit_wedge_model(fit_set, terms_x=("1", "x"), terms_y=("1", "x"))
    print(f"\nw_x(x) = {model.coef_x[0]:.3f} {model.coef_x[1]:+.5f}*x mas "
          f"(scatter floor {model.scatter_x_mas:.2f}, chi2 {model.chi2_x:.1f}"
          f"/{len(fit_set) - 2} dof)")
    print(f"w_y(x) = {model.coef_y[0]:.3f} {model.coef_y[1]:+.5f}*x mas "
          f"(scatter floor {model.scatter_y_mas:.2f}, chi2 {model.chi2_y:.1f}"
          f"/{len(fit_set) - 2} dof)")
    for x, y, tag in [(-2.0, 727.4, "Cepheid fiducial"), (-2.6, 701.0, "bright-target fiducial")]:
        mu, sig = model.at(x, y)
        print(f"  at ({x:7.1f}, {y:6.1f}) [{tag}]: "
              f"wx = {mu[0]:5.2f} +- {sig[0]:.2f}, wy = {mu[1]:5.2f} +- {sig[1]:.2f}")

    model.save(out)
    print(f"\nfrozen -> {out}")


if __name__ == "__main__":
    main()
