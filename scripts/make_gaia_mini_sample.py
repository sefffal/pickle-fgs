"""Build tests/data/gaia_m35_mini.npz from the full Gaia DR4 M35 catalog.

Selects a small, edge-case-rich subset of products/gaia_dr4_m35.fits
(a Gaia DR4 cone-query catalog at epoch 2017.5) so the refframe tests run
from a clean checkout:

* ~32 well-behaved 5/6-parameter stars spanning G magnitude and the field,
* the largest-parallax (foreground) and largest-|pm| stars with finite
  astrometry -- stress cases for propagation and parallactic displacement,
* 4 two-parameter solutions (NaN parallax/pm) -- missing-value handling,
* every star within 60" of the checked-in mini exposure's commanded target
  (f6at0101m, target 8469_35) so the crossmatch mini test can nearest-neighbor
  match against a locally complete catalog.

Run from the repo root: python scripts/make_gaia_mini_sample.py
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

SRC = Path("products/gaia_dr4_m35.fits")
DST = Path("tests/data/gaia_m35_mini.npz")

with fits.open(SRC) as hdul:
    data = hdul[1].data
    names = [c.name for c in hdul[1].columns]

plx = data["parallax"]
pm = np.hypot(data["pmra"], data["pmdec"])
solved5 = np.isfinite(plx) & np.isfinite(pm)

idx = set()
# Magnitude/field spread among 5/6-parameter solutions.
good = np.flatnonzero(solved5)
order = good[np.argsort(data["phot_g_mean_mag"][good])]
idx.update(order[:: max(1, len(order) // 32)][:32])
# Stress cases.
idx.add(good[np.nanargmax(plx[good])])
idx.add(good[np.nanargmax(pm[good])])
# Two-parameter (NaN astrometry) rows.
idx.update(np.flatnonzero(~solved5)[:4])
# Complete 60" cone around the mini layout-A exposure's commanded target
# (f6at0101m RA_TARG/DEC_TARG) for the crossmatch mini test.
RA_TARG, DEC_TARG = 92.24067916667, 24.39599
sep_asec = 3600.0 * np.hypot(
    (data["ra"] - RA_TARG) * np.cos(np.radians(DEC_TARG)), data["dec"] - DEC_TARG
)
idx.update(np.flatnonzero(sep_asec < 60.0))

sel = np.sort(np.fromiter(idx, dtype=np.int64))
out = {name: np.asarray(data[name][sel]) for name in names}
DST.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(DST, **out)

print(f"wrote {DST}: {len(sel)} rows from {SRC} ({len(data)} rows)")
print(
    f"  plx range {np.nanmin(out['parallax']):.3f}..{np.nanmax(out['parallax']):.3f} mas, "
    f"max |pm| {np.nanmax(np.hypot(out['pmra'], out['pmdec'])):.1f} mas/yr, "
    f"{np.sum(~np.isfinite(out['parallax']))} two-param rows"
)
