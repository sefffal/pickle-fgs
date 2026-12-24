"""Census analysis: F5ND witness-network candidates from the MAST FGS census.

Reads products/mast_fgs_census.fits.gz (built by census_fgs_mast.py), selects
FGS1r-era F5ND observations (t_min >= 2000-10-01; the astrometer role moved to
FGS1r after SM3a — unit confirmation happens per-dataset from headers when data
are fetched), groups them into unique targets, crossmatches each against Gaia
DR4 (brightest G < 13 source within 30 arcsec — F5ND targets are V <~ 9 and
some carry ~1 arcsec/yr proper motion, so a generous cone +
brightest-match is the robust rule in these sparse bright regimes), and counts
same-field F583W exposures (within 0.25 deg, any era proposal) as a proxy for
"a reference frame our pipeline can reduce exists".

Writes products/f5nd_witness_candidates.fits — one row per unique FGS1r-era
F5ND target with Gaia (source_id, G, BP-RP, RUWE, parallax) and availability
columns. Each RUWE-clean row is a candidate wedge witness: a star whose true
(Gaia) position is known, observed in F5ND, measurable against an F583W frame
-> one w(x, y) sample at its pickle position (spec/05 (f)).

Usage:
    python scripts/analyze_f5nd_census.py
"""

import io as _io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"

FGS1R_ERA_MJD = 51818.0  # 2000-10-01: post-SM3a, FGS1r is the astrometer
MODEL_SPAN = (2000.9, 2006.7)  # frozen OFAD support


def _s(v):
    if v is np.ma.masked or v is None:
        return ""
    return v.decode() if isinstance(v, bytes) else str(v)


def decimalyear(mjd):
    from astropy.time import Time

    return Time(np.atleast_1d(mjd), format="mjd").decimalyear


def gaia_brightest_in_cone(ra, dec, radius_deg=30 / 3600, gmax=13.0, tries=4):
    """Brightest Gaia DR4 source in the cone, or None (sep computed locally)."""
    q = f"""
    SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, ruwe,
           parallax, parallax_error, pmra, pmdec
    FROM gaiadr4.gaia_source
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) = 1
      AND phot_g_mean_mag < {gmax}
    """
    data = urllib.parse.urlencode(
        dict(REQUEST="doQuery", LANG="ADQL", FORMAT="votable_plain", QUERY=q)
    ).encode()
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(TAP_SYNC, data=data), timeout=120
            ) as r:
                raw = r.read()
            break
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5.0 * (attempt + 1))
    tab = Table.read(_io.BytesIO(raw), format="votable")
    for name in list(tab.colnames):
        tab.rename_column(name, name.lower())
    if not len(tab):
        return None
    row = tab[int(np.argmin(np.asarray(tab["phot_g_mean_mag"], dtype=float)))]
    cosd = np.cos(np.deg2rad(dec))
    sep_deg = float(np.hypot((float(row["ra"]) - ra) * cosd, float(row["dec"]) - dec))
    return row, sep_deg


def main() -> None:
    census = Table.read(ROOT / "products" / "mast_fgs_census.fits.gz")
    filters = np.array([_s(f) for f in census["filters"]])
    is_f5nd = np.char.find(filters, "F5ND") >= 0
    is_f583w = np.char.find(filters, "F583W") >= 0
    era = np.asarray(census["t_min"], dtype=float) >= FGS1R_ERA_MJD

    f5 = census[is_f5nd & era]
    print(f"FGS1r-era F5ND observations: {len(f5)} "
          f"({int(np.sum(is_f5nd))} all-era) across "
          f"{len(set(_s(p) for p in f5['proposal_id']))} proposals")

    # group by (target_name, coarse position): same name at same spot is one target
    keys = {}
    for row in f5:
        key = (_s(row["target_name"]),
               round(float(row["s_ra"]), 3), round(float(row["s_dec"]), 3))
        keys.setdefault(key, []).append(row)

    ref_ra = np.asarray(census["s_ra"], dtype=float)
    ref_dec = np.asarray(census["s_dec"], dtype=float)
    f583w_era = is_f583w & era

    out_rows = []
    for (name, _, _), rows in sorted(keys.items()):
        ra = float(np.mean([float(r["s_ra"]) for r in rows]))
        dec = float(np.mean([float(r["s_dec"]) for r in rows]))
        mjd = np.array([float(r["t_min"]) for r in rows])
        props = sorted(set(_s(r["proposal_id"]) for r in rows))
        # same-field F583W availability (any proposal, FGS1r era)
        cosd = np.cos(np.deg2rad(dec))
        sep = np.hypot((ref_ra - ra) * cosd, ref_dec - dec)
        n_f583w = int(np.sum(f583w_era & (sep < 0.25)))

        hit = gaia_brightest_in_cone(ra, dec)
        time.sleep(0.3)
        g, sep_deg = hit if hit is not None else (None, np.nan)

        def _f(row, col):
            return float(row[col]) if row is not None and row[col] is not np.ma.masked else np.nan

        yr = decimalyear(mjd)
        out_rows.append(dict(
            target_name=name, ra_caom=ra, dec_caom=dec,
            n_f5nd=len(rows), year_min=float(yr.min()), year_max=float(yr.max()),
            proposals=",".join(props), n_f583w_field=n_f583w,
            in_model_span=bool((yr.min() >= MODEL_SPAN[0]) and (yr.max() <= MODEL_SPAN[1])),
            gaia_source_id=int(g["source_id"]) if g is not None else -1,
            gaia_g=_f(g, "phot_g_mean_mag"),
            gaia_bp_rp=_f(g, "bp_rp"),
            gaia_ruwe=_f(g, "ruwe"),
            gaia_parallax=_f(g, "parallax"),
            gaia_sep_arcsec=sep_deg * 3600,
        ))
        print(f"  {name:16s} n={len(rows):3d} {yr.min():.1f}-{yr.max():.1f} "
              f"F583W_field={n_f583w:4d} "
              + (f"G={out_rows[-1]['gaia_g']:5.2f} RUWE={out_rows[-1]['gaia_ruwe']:5.2f} "
                 f"sep={out_rows[-1]['gaia_sep_arcsec']:5.1f}\""
                 if g is not None else "NO GAIA MATCH"))

    tab = Table(rows=out_rows)
    out = ROOT / "products" / "f5nd_witness_candidates.fits"
    tab.write(out, overwrite=True)
    clean = np.asarray((tab["gaia_ruwe"] < 1.4) & (tab["n_f583w_field"] > 0))
    span = np.asarray(tab["in_model_span"])
    print(f"\n{out}: {len(tab)} unique FGS1r-era F5ND targets; "
          f"{int(np.sum(clean))} with RUWE<1.4 + same-field F583W; "
          f"{int(np.sum(clean & span))} of those inside the frozen-model span")


if __name__ == "__main__":
    main()
