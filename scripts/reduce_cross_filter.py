"""Reduce the cross-filter calibration set: differential wedge per star/block.

Runs the differential-pair reduction (picklefgs.crossfilter, spec/05 (f)) on
the fetched calibration data (scripts/fetch_mast_fgs.py -> data/cross_filter/
raw): proposal 10012 visit 02 (three stars, off-center pickle positions,
2003-12-23, M35 field) plus the 8946/8995 UPGREN69 alternation orbits
(2002.0 / 2002.4).  Prints one wedge sample per star/block at drift degrees
1 and 2 so the drift-order sensitivity is visible.

Usage:
    python scripts/reduce_cross_filter.py [raw_dir]
"""

import sys
from pathlib import Path

from picklefgs.crossfilter import measure_wedge_blocks
from picklefgs.science import census_field

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/cross_filter/raw/mastDownload/HST")


def main() -> None:
    exposures = census_field(RAW, target_names=set())
    print(f"{len(exposures)} usable POSITION exposures under {RAW}")
    for deg in (1, 2):
        print(f"\ndrift degree {deg}:")
        header = (
            f"{'target':10s} {'orbit':7s} {'mjd':10s} {'roll':7s} "
            f"{'x[as]':>8s} {'y[as]':>8s} {'nW/n5':>5s} "
            f"{'wx[mas]':>8s} {'wy[mas]':>8s} {'sx':>5s} {'sy':>5s} {'rmsx':>5s} {'rmsy':>5s}"
        )
        print(header)
        for s in measure_wedge_blocks(exposures, drift_deg=deg):
            print(
                f"{s.targname:10s} {s.orbit_id:7s} {s.t_mjd_utc:10.4f} {s.roll_v3_deg:7.2f} "
                f"{s.x_arcsec:8.2f} {s.y_arcsec:8.2f} {s.n_f583w:2d}/{s.n_f5nd:<2d} "
                f"{s.wx_mas:8.2f} {s.wy_mas:8.2f} {s.sx_mas:5.2f} {s.sy_mas:5.2f} "
                f"{s.rms_x_mas:5.2f} {s.rms_y_mas:5.2f}"
            )


if __name__ == "__main__":
    main()
