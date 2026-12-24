"""Fetch a Gaia DR4 science-field cone catalog for the science reductions.

Reproduces the committed products/gaia_dr4_*.fits format: a 0.3
degree cone at the field center, G < 17.5, the crossmatch GAIA_CORE columns
plus full 5-parameter formal errors and correlations (export inputs).
Synchronous ESA TAP query -- runs in seconds for these densities.

Usage:
    python scripts/fetch_gaia_field.py <name> <ra_deg> <dec_deg> \
        [--radius 0.3] [--gmax 17.5]

writes products/gaia_dr4_<name>.fits.  Field centers come from the exposure
headers (RA_TARG/DEC_TARG of the science target), *not* from an external
resolver -- the catalog must cover what the exposures point at (an incomplete
catalog silently mis-anchors references; see reduce_field's max_match_arcsec
guard).
"""

import argparse
import io as _io
import urllib.parse
import urllib.request
from pathlib import Path

import sys

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from picklefgs import gaia_release as gr  # noqa: E402

COLUMNS = list(gr.COLUMNS)
REL = gr.release()

ADQL = """
SELECT {cols}
FROM {table}
WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius})) = 1
  AND phot_g_mean_mag < {gmax}
"""


def fetch(ra: float, dec: float, radius: float, gmax: float) -> Table:
    """Cone query against the configured release, trying each TAP endpoint
    (picklefgs.gaia_release) until one returns a VOTable (an archive under
    maintenance answers with an HTML page)."""
    cols = ", ".join(COLUMNS)
    query = ADQL.format(cols=cols, table=REL["table"], ra=ra, dec=dec,
                        radius=radius, gmax=gmax)
    errs = []
    for url in gr.tap_endpoints():
        # ESA wants votable_plain; DaCHS mirrors (ARI) only accept "votable"
        fmt = "votable_plain" if "esac.esa.int" in url else "votable"
        data = urllib.parse.urlencode(
            dict(REQUEST="doQuery", LANG="ADQL", FORMAT=fmt, QUERY=query)).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data),
                                        timeout=300) as r:
                raw = r.read()
            if raw.lstrip()[:200].lower().startswith((b"<!doctype html", b"<html")):
                raise ValueError("HTML page, not a VOTable")
            tab = Table.read(_io.BytesIO(raw), format="votable")
            break
        except Exception as exc:  # try the next mirror
            errs.append(f"{url}: {exc}")
    else:
        raise RuntimeError("all TAP endpoints failed:\n  " + "\n  ".join(errs))
    for name in list(tab.colnames):  # the server upper-cases SOURCE_ID
        if name != name.lower():
            tab.rename_column(name, name.lower())
    tab.meta["TAPURL"] = url
    return tab


def tile_centers(ra: float, dec: float, radius: float, tile: float) -> list[tuple[float, float]]:
    """Sub-cone centers on a square grid covering the requested cone.

    Grid spacing ``s = tile * sqrt(2)`` would leave the cell corners exactly on
    the sub-cone edge, so ``s = 1.4 * tile`` is used (half-diagonal 0.99 tile).
    Kept as a plain grid in (RA cos dec, Dec) offsets -- the fields here are a
    fraction of a degree across, where the tangent-plane approximation is exact
    to well under a tile.
    """
    import numpy as np

    s = 1.4 * tile
    n = int(np.ceil((radius + tile) / s)) + 1
    cosd = np.cos(np.radians(dec))
    out = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            dx, dy = i * s, j * s
            if np.hypot(dx, dy) > radius + tile:
                continue
            out.append((ra + dx / cosd, dec + dy))
    return out


def fetch_tiled(ra: float, dec: float, radius: float, gmax: float, tile: float) -> Table:
    """:func:`fetch` over a grid of ``tile``-radius sub-cones, de-duplicated.

    The ESA sync endpoint times out (HTTP 408 at 60 s) on Galactic-plane
    fields: at low Galactic latitude G < 17.5 runs ~4.8e4
    sources/deg^2 and a single 0.2 deg cone never returns.  Tiling into cones
    the server *does* answer (a 0.05 deg cone is ~375 sources in ~9 s) is the
    portable fix -- no async/UWS job polling, whose result endpoint proved
    unreliable for anonymous jobs.
    """
    import numpy as np

    parts, seen = [], set()
    centers = tile_centers(ra, dec, radius, tile)
    for k, (r0, d0) in enumerate(centers, 1):
        t = fetch(r0, d0, tile, gmax)
        new = [i for i, s in enumerate(t["source_id"]) if int(s) not in seen]
        seen.update(int(s) for s in t["source_id"])
        if new:
            parts.append(t[new])
        print(f"  tile {k}/{len(centers)} ({r0:.4f}, {d0:+.4f}): "
              f"{len(t)} rows, {len(new)} new (total {len(seen)})")
    from astropy.table import vstack

    tab = vstack(parts)
    # keep only what the requested cone contains (the tiles overhang its edge)
    cosd = np.cos(np.radians(np.asarray(tab["dec"], float)))
    sep = np.hypot((np.asarray(tab["ra"], float) - ra) * cosd,
                   np.asarray(tab["dec"], float) - dec)
    return tab[sep <= radius]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="field slug, e.g. ru_peg")
    ap.add_argument("ra", type=float, help="cone center RA [deg, ICRS]")
    ap.add_argument("dec", type=float, help="cone center Dec [deg, ICRS]")
    ap.add_argument("--radius", type=float, default=0.3, help="cone radius [deg]")
    ap.add_argument("--gmax", type=float, default=17.5)
    ap.add_argument("--tile", type=float, default=0.0,
                    help="sub-cone radius [deg]; > 0 tiles the query (dense fields)")
    args = ap.parse_args()

    if args.tile > 0:
        tab = fetch_tiled(args.ra, args.dec, args.radius, args.gmax, args.tile)
    else:
        tab = fetch(args.ra, args.dec, args.radius, args.gmax)
    tapurl = tab.meta.get("TAPURL", "")
    tab = tab[COLUMNS]  # enforce column order of the committed catalogs
    for c in tab.colnames:  # string columns arrive as mixed-width objects
        if tab[c].dtype.kind == "O":
            tab[c] = np.asarray([str(v) for v in tab[c]], dtype=str)
    tab["ref_epoch"] = np.full(len(tab), REL["epoch"])
    tab.meta.update(GAIAREL=REL["name"].upper(), GAIATAB=REL["table"],
                    REFEPOCH=REL["epoch"], TAPURL=tapurl[:68])
    out = (Path(__file__).resolve().parents[1] / "products"
           / f"{REL['prefix']}_{args.name}.fits")
    tab.write(out, overwrite=True)
    print(f"{out}: {len(tab)} sources, G < {args.gmax}, r = {args.radius} deg "
          f"at ({args.ra:.5f}, {args.dec:+.5f})")


if __name__ == "__main__":
    main()
