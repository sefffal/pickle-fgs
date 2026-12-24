"""Fetch the raw MAST trees for the parallax validation fields.

Selects observations from the committed census (products/mast_fgs_census.fits.gz)
per field in validation/fields.json: the field's proposals, within 0.3 deg of
the field center, first-sample epoch inside the frozen-model calibration span
(tmin/tmax_jyear in the config).  Downloads into the standard layout

    data/raw/<slug>/mastDownload/HST/<obs_id>/<obs_id>_a{1,2,3}f.fits

with a thread pool over files (the MAST Download/file API tolerates modest
concurrency; fetch_mast_fgs.fetch_file does the retries/FITS-magic check).
Existing plausible files are skipped, so re-runs are incremental.

Usage:
    python scripts/fetch_validation_fields.py [slug ...]   (default: all fields)
"""

import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_mast_fgs import fetch_file  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "validation/fields.json"
CENSUS = REPO / "products/mast_fgs_census.fits.gz"
DEST = REPO / "data/raw"
CONE_DEG = 0.3
WORKERS = 8


def field_obs_ids(cfg: dict, field: dict, census: Table) -> list[str]:
    ra = np.asarray(census["s_ra"], float)
    dec = np.asarray(census["s_dec"], float)
    prop = np.asarray(census["proposal_id"]).astype(str)
    jy = 2000.0 + (np.asarray(census["t_min"], float) - 51544.5) / 365.25
    sep = np.hypot((ra - field["ra_center"]) * np.cos(np.radians(field["dec_center"])),
                   dec - field["dec_center"])
    tmin = field.get("tmin_jyear", cfg["tmin_jyear"])
    tmax = field.get("tmax_jyear", cfg["tmax_jyear"])
    sel = ((sep < CONE_DEG) & np.isin(prop, field["proposals"])
           & (jy >= tmin) & (jy <= tmax))
    return sorted(np.asarray(census["obs_id"][sel]).astype(str))


def fetch_field(slug: str, obs_ids: list[str]) -> None:
    jobs = []
    for obs_id in obs_ids:
        d = DEST / slug / "mastDownload" / "HST" / obs_id
        d.mkdir(parents=True, exist_ok=True)
        for unit in ("a1f", "a2f", "a3f"):
            dest = d / f"{obs_id}_{unit}.fits"
            if not (dest.exists() and dest.stat().st_size > 5760):
                jobs.append(dest)
    if not jobs:
        print(f"{slug}: complete ({len(obs_ids)} obs)", flush=True)
        return
    print(f"{slug}: {len(obs_ids)} obs, {len(jobs)} files to fetch", flush=True)
    n_ok = n_404 = 0
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(fetch_file, d.name, d): d for d in jobs}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            n_ok += bool(fut.result())
            n_404 += not fut.result()
            if i % 200 == 0:
                print(f"  {slug}: {i}/{len(jobs)}", flush=True)
    print(f"{slug}: done, {n_ok} downloaded, {n_404} archive-404", flush=True)


def main() -> None:
    cfg = json.loads(CONFIG.read_text())
    want = sys.argv[1:] or [f["slug"] for f in cfg["fields"]]
    for f in cfg["fields"]:
        if f["slug"] in want:
            fetch_field(f["slug"], field_obs_ids(cfg, f, Table.read(CENSUS)))


if __name__ == "__main__":
    main()
