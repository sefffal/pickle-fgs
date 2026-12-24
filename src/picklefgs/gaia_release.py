"""Gaia catalog configuration: table, epoch, columns and TAP endpoints.

Everything that names the Gaia catalog lives here, so the reduction and export
chain can be pointed at another catalog by configuration.  The pipeline is
anchored to **Gaia DR4** (reference epoch J2017.5).

Environment overrides (all optional):

    PICKLEFGS_GAIA_TABLE     TAP table (default "gaiadr4.gaia_source")
    PICKLEFGS_GAIA_EPOCH     reference epoch [Julian yr, TCB treated as TDB]
    PICKLEFGS_GAIA_TAP       comma-separated TAP sync endpoints, tried in order

`scripts/fetch_gaia_field.py` writes the release and epoch into the catalog
FITS header (GAIAREL / REFEPOCH) and a per-row ``ref_epoch`` column;
`crossmatch.load_gaia_catalog` carries ``ref_epoch`` through to the propagation.
"""

from __future__ import annotations

import os

#: TAP sync endpoints, tried in order: the ESA archive, then the ARI mirror.
TAP_ENDPOINTS = (
    "https://gea.esac.esa.int/tap-server/tap/sync",
    "https://gaia.ari.uni-heidelberg.de/tap/sync",
)

#: Columns the field catalogs carry.
COLUMNS = (
    "source_id", "ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity",
    "phot_g_mean_mag", "bp_rp", "ruwe",
    "ra_error", "dec_error", "parallax_error", "pmra_error", "pmdec_error",
    "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
    "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
    "parallax_pmra_corr", "parallax_pmdec_corr", "pmra_pmdec_corr",
    # which solution each source has: the reference-star rule in
    # science.reduce_field accepts only plain single-star solutions
    "astrometry_origin", "unreliable_astrometry", "astrometric_params",
)

RELEASE = dict(name="dr4", table="gaiadr4.gaia_source", epoch=2017.5, prefix="gaia_dr4")


def release() -> dict:
    """Catalog configuration with environment overrides applied."""
    cfg = dict(RELEASE)
    if "PICKLEFGS_GAIA_TABLE" in os.environ:
        cfg["table"] = os.environ["PICKLEFGS_GAIA_TABLE"]
    if "PICKLEFGS_GAIA_EPOCH" in os.environ:
        cfg["epoch"] = float(os.environ["PICKLEFGS_GAIA_EPOCH"])
    return cfg


def tap_endpoints() -> list[str]:
    env = os.environ.get("PICKLEFGS_GAIA_TAP")
    return [u.strip() for u in env.split(",")] if env else list(TAP_ENDPOINTS)
