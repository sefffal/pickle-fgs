"""Fetch raw HST/FGS astrometry products (_a1f/_a2f/_a3f) from MAST.

Reproduces the standard MAST bulk-download layout that the whole pipeline
already reads (io.read_observation, science.census_field):

    DEST/mastDownload/HST/<obs_id>/<obs_id>_a{1,2,3}f.fits

Observation ids are selected from the committed census
(products/mast_fgs_census.fits.gz, scripts/census_fgs_mast.py) by obs_id
prefix -- a prefix is a proposal visit (e.g. 'f8v902' = proposal 10012
visit 02) or a single exposure ('f8v90201m').  Files are fetched from the
MAST Download/file API (mast:HST/product/<name> URIs); guider files missing
from the archive (404) are tolerated per observation as long as at least
one unit downloads, matching io.read_observation's contract.

Usage:
    python scripts/fetch_mast_fgs.py DEST PREFIX [PREFIX ...]

    # cross-filter calibration set (10012 visit 02 + UPGREN69 orbits):
    python scripts/fetch_mast_fgs.py data/cross_filter/raw \\
        f8v902 f6gv21 f8ai22

Existing files with plausible sizes are skipped, so re-runs are incremental.
Downloads are verified to be FITS (primary-header magic) before being kept.
"""

import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy.table import Table

DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file"
CENSUS = Path(__file__).resolve().parents[1] / "products" / "mast_fgs_census.fits.gz"
UNITS = ("a1f", "a2f", "a3f")
RETRIES = 4


def select_obs_ids(prefixes: list[str]) -> list[str]:
    tab = Table.read(CENSUS)
    obs_ids = np.sort(np.asarray(tab["obs_id"]).astype(str))
    out = []
    for p in prefixes:
        p = p.lower()
        hits = [o for o in obs_ids if o.startswith(p)]
        if not hits:
            raise SystemExit(f"prefix {p!r} matches no obs_id in {CENSUS.name}")
        print(f"{p}: {len(hits)} observations")
        out.extend(hits)
    return sorted(set(out))


def fetch_file(name: str, dest: Path) -> bool:
    """Download one product file; returns False on archive 404."""
    url = DOWNLOAD + "?" + urllib.parse.urlencode({"uri": f"mast:HST/product/{name}"})
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                raw = r.read()
            if not raw.startswith(b"SIMPLE"):
                raise OSError(f"{name}: response is not FITS ({raw[:40]!r})")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.rename(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if attempt == RETRIES - 1:
                raise
        except OSError:
            if attempt == RETRIES - 1:
                raise
        time.sleep(2.0 * (attempt + 1))
    return False


def fetch_observation(obs_id: str, root: Path) -> tuple[int, int]:
    """Fetch all unit files for one rootname; returns (downloaded, present)."""
    d = root / "mastDownload" / "HST" / obs_id
    d.mkdir(parents=True, exist_ok=True)
    downloaded = present = 0
    for unit in UNITS:
        dest = d / f"{obs_id}_{unit}.fits"
        if dest.exists() and dest.stat().st_size > 5760:  # >= 2 FITS blocks
            present += 1
            continue
        if fetch_file(dest.name, dest):
            downloaded += 1
            present += 1
    if present == 0:
        raise SystemExit(f"{obs_id}: no unit files available on MAST")
    return downloaded, present


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    obs_ids = select_obs_ids(sys.argv[2:])
    n_new = 0
    for i, obs_id in enumerate(obs_ids, 1):
        new, present = fetch_observation(obs_id, root)
        n_new += new
        print(f"[{i}/{len(obs_ids)}] {obs_id}: {present} files ({new} new)")
    print(f"done: {len(obs_ids)} observations under {root}, {n_new} files downloaded")


if __name__ == "__main__":
    main()
