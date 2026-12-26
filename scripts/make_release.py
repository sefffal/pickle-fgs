#!/usr/bin/env python
"""Assemble the data release: one file per star, an index to find them by name, checksums.

    python scripts/make_release.py v1.0      # into release/v1.0/

index.json    for programs: every name a star may be asked for, its Gaia ids, file, SHA-256,
              grade, summary and caveats (from fields/decisions/)
index.csv     the same stars, one line each, for people
<star>_fgs1r.fits
pickle-fgs-<version>.tar.gz   everything above in one file
SHA256SUMS

A star graded X, or whose file does not match its decision file or the current calibration,
stops the script or is left out with a message.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import reduce_field as rf  # noqa: E402
from picklefgs import fgs1r_select, standard  # noqa: E402

COLUMNS = ("name", "file", "grade", "gaia_dr4_source_id", "ra_deg", "dec_deg", "gaia_g", "n_epochs", "first_epoch", "last_epoch",
           "filters", "n_reference_stars", "companion", "parallax_mas", "parallax_error_mas", "summary")


#: an epoch known worse than this, or this far from the epochs before and after it, is not a
#: measurement of the star.  (Its distance from Gaia's straight line is no test: a binary such as
#: GJ 1245 is 2 arcsec from it after 14 years.)
MAX_SIGMA_MAS, MAX_JUMP_MAS = 50.0, 1000.0


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def key(name: str) -> str:
    """How names are compared: lower case, letters and digits only, a sign kept."""
    return re.sub(r"[^a-z0-9+-]", "", name.lower().replace("−", "-"))


def entry(t: dict) -> dict:
    slug, d = t["slug"], t["decision"]
    path = rf.PRODUCTS / f"{slug}_fgs1r.fits"
    res = json.loads((rf.RESULTS / f"{slug}.json").read_text())
    if "error" in res:
        raise ValueError(f"{slug}: not reduced: {res['error']}")
    if res["target_apart"] or res["implausible"]:
        raise ValueError(f"{slug}: suspect: {res['target_apart']} {res['implausible']}")
    with fits.open(path) as h:
        head, ep = h[0].header, h["EPOCHS"].data
        nd = {bool(v) for v in ep["IS_F5ND"]}
        for k, f in (("MODELSHA", fgs1r_select.path()), ("STRMSHA", fgs1r_select.STAR_TERMS), ("SEASSHA", fgs1r_select.SEASON_WIDTHS),
                     ("GAIASHA", rf.gaia_path(t["field"])),
                     *((("WEDGESHA", standard.WEDGE),) if True in nd else ())):
            if head.get(k) != fgs1r_select.sha256(f):
                raise ValueError(f"{slug}: made with another {f.name}; reduce it again")
        if head.get("GRADE") != d["grade"] or head.get("SUMMARY") != d["summary"]:
            raise ValueError(f"{slug}: the file does not carry its current decision; reduce it again")
        if head.get("PIPESHA", "-dirty").endswith("-dirty"):
            raise ValueError(f"{slug}: made with uncommitted code; commit, then reduce it again")
        step = np.r_[np.inf, np.hypot(*(np.diff(ep[c][np.argsort(ep["JYEAR_TDB"])]) for c in ("DX_MAS", "DY_MAS"))), np.inf]
        jump = np.minimum(step[:-1], step[1:]).max() if len(ep) > 1 else 0.0
        worst = max(ep["SIG_X_MAS"].max(), ep["SIG_Y_MAS"].max())
        if worst > MAX_SIGMA_MAS or jump > MAX_JUMP_MAS:
            raise ValueError(f"{slug}: an epoch is {jump:.0f} mas from its neighbours, or known to {worst:.0f} mas only")
        dates = float(ep["JYEAR_TDB"].min()), float(ep["JYEAR_TDB"].max())
        measured = bool(head["PLXOK"]) and not t.get("companion")
        out = dict(
            name=t["name"], file=path.name, sha256=sha256(path), size=path.stat().st_size, grade=d["grade"], summary=d["summary"],
            caveats=d.get("caveats", []), aliases=sorted({t["simbad"], *t["aliases"]} - {t["name"]}),
            gaia_dr4_source_id=str(t["source_id"]), gaia_dr3_source_id=str(t["dr3_source_id"]) if t["dr3_source_id"] else None,
            ra_deg=t["ra_deg"], dec_deg=t["dec_deg"], coordinate_epoch=t["epoch_jyear"], gaia_g=t["gaia_dr4"]["g"], n_epochs=len(ep),
            first_epoch=round(dates[0], 3), last_epoch=round(dates[1], 3),
            filters="+".join(n for f, n in ((False, "F583W"), (True, "F5ND")) if f in nd), n_reference_stars=res["n_ref_stars"],
            companion=t.get("companion_reason") if t.get("companion") else None,
            # of a fit without a companion: given only where that is the right model
            parallax_mas=round(head["PLXCHK"], 3) if measured else None, parallax_error_mas=round(head["PLXCHKS"], 3) if measured else None)
    return out


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    version, targets = sys.argv[1], rf.load_targets()
    dest = REPO / "release" / version
    if dest.exists():
        raise SystemExit(f"{dest.relative_to(REPO)} exists already; choose another version or move it away")
    missing = [s for s, t in targets.items() if not t["decision"]]
    if missing:
        raise SystemExit(f"not reviewed: {', '.join(missing)}")
    stars = [entry(t) for t in targets.values() if t["decision"]["grade"] != "X"]
    stars.sort(key=lambda s: s["name"].lower())
    names = {}
    for s in stars:  # every way to ask for a star leads to one file
        for n in (s["name"], *s["aliases"], f"Gaia DR4 {s['gaia_dr4_source_id']}",
                  *([f"Gaia DR3 {s['gaia_dr3_source_id']}"] if s["gaia_dr3_source_id"] else [])):
            if names.setdefault(key(n), s["file"]) != s["file"]:
                raise ValueError(f"the name {n} belongs to {s['file']} and {names[key(n)]}")
    dest.mkdir(parents=True)
    for s in stars:
        shutil.copy2(rf.PRODUCTS / s["file"], dest / s["file"])
    (dest / "index.json").write_text(json.dumps(dict(
        format="PICKLEFGS-INDEX", format_version=1, release=version, instrument="HST FGS1r",
        product_format="PICKLEFGS-EPOCHASTROM", product_format_version=4, documentation="https://github.com/sefffal/pickle-fgs",
        name_rule="lower case; keep only a-z, 0-9, + and -", names=names, stars=stars), indent=1, ensure_ascii=False) + "\n")
    with open(dest / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows({k: "" if v is None else v for k, v in s.items()} for s in stars)
    shutil.copy2(REPO / "LICENSE", dest / "LICENSE")
    tar = dest / f"pickle-fgs-{version}.tar.gz"
    parts = sorted(p for p in dest.iterdir() if p != tar)
    with tarfile.open(tar, "w:gz") as t:
        for p in parts:
            t.add(p, f"pickle-fgs-{version}/{p.name}")
    (dest / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in [*parts, tar]))
    left = [s for s, t in targets.items() if t["decision"]["grade"] == "X"]
    print(f"{dest.relative_to(REPO)}: {len(stars)} stars, {sum(s['size'] for s in stars) / 1e6:.1f} MB; left out: {', '.join(left) or 'none'}")


if __name__ == "__main__":
    main()
