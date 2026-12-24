"""Census every HST/FGS observation in MAST — the archive census.

Queries the MAST CAOM TAP service (plain urllib, same idiom as
fetch_gaia_field.py) for all obs_collection='HST', instrument_name='FGS'
rows in dbo.ObsPointing, paging on obsid, and writes the full table to
products/mast_fgs_census.fits.gz (~53k rows — committed so the census is
reproducible offline and testable).

Motivation (spec/05 (f)): find the DHB pp.110-111 three-orbit
F583W/F5ND cross-filter calibration test, any FGS1r-era repeat, and the
F5ND-on-Gaia-clean-star witness network that lets us fit a frozen w(x, y)
cross-filter wedge model.

Usage:
    python scripts/census_fgs_mast.py

Notes:
- CAOM has no FGS-unit column (FGS1r vs FGS2/3 lives in the exposure
  headers); era + proposal cross-checks are the census-level proxy, and
  unit confirmation happens when data are fetched.
- `filters` is a semicolon list like 'NOCHANGE;F583W' or 'F583W;F5ND'
  (both filter wheels / changes within the association).
- The service ignores FORMAT=csv and returns VOTable; parse with astropy.
"""

import io as _io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

TAP_SYNC = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"

COLUMNS = [
    "obsid", "obs_id", "target_name", "s_ra", "s_dec",
    "t_min", "t_max", "t_exptime",
    "filters", "wavelength_region",
    "proposal_id", "proposal_pi", "proposal_type", "obs_title",
    "intenttype", "dataproduct_type", "calib_level",
    "target_classification", "provenance_name",
]

PAGE = 20000


def tap_query(query: str, timeout: int = 300) -> Table:
    data = urllib.parse.urlencode(
        dict(REQUEST="doQuery", LANG="ADQL", FORMAT="votable", QUERY=query)
    ).encode()
    with urllib.request.urlopen(urllib.request.Request(TAP_SYNC, data=data), timeout=timeout) as r:
        raw = r.read()
    return Table.read(_io.BytesIO(raw), format="votable")


def fetch_all() -> Table:
    pages = []
    last = -1
    while True:
        q = (
            f"SELECT TOP {PAGE} {', '.join(COLUMNS)} FROM dbo.ObsPointing "
            f"WHERE obs_collection = 'HST' AND instrument_name = 'FGS' "
            f"AND obsid > {last} ORDER BY obsid"
        )
        page = tap_query(q)
        if len(page) == 0:
            break
        pages.append(page)
        last = int(np.max(page["obsid"]))
        print(f"  page {len(pages)}: {len(page)} rows (obsid <= {last})")
        if len(page) < PAGE:
            break
        time.sleep(1.0)
    tab = vstack(pages, metadata_conflicts="silent")
    for name in tab.colnames:  # VOTable strings vstack to object dtype; FITS needs fixed width
        col = tab[name]
        if col.dtype.kind in ("O", "U"):
            filled = ["" if (v is np.ma.masked or v is None) else str(v) for v in col]
            tab[name] = np.asarray(filled, dtype="U")
    return tab


def main() -> None:
    tab = fetch_all()
    assert len(np.unique(tab["obsid"])) == len(tab), "paging produced duplicates"
    out = Path(__file__).resolve().parents[1] / "products" / "mast_fgs_census.fits.gz"
    tab.write(out, overwrite=True)
    n_f5nd = int(np.sum([("F5ND" in str(f)) for f in tab["filters"]]))
    print(f"{out}: {len(tab)} HST/FGS observations, {n_f5nd} with F5ND")


if __name__ == "__main__":
    main()
