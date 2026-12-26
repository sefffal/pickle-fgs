"""Every FGS1r field in the archive: which can be reduced, its targets and its data.

    python scripts/fields.py list                 fields and targets, one line each
    python scripts/fields.py fetch hd202206 ...   raw data into data/raw/<field>/
    python scripts/fields.py gaia hd202206 ...    Gaia DR4 catalog into products/
    python scripts/fields.py check hd202206 ...   does every raw file open?
    python scripts/fields.py summarize [field]    orbits, rolls, usable references (needs the data)
    python scripts/fields.py build                rebuild fields/registry.json from the MAST census

``fetch`` and ``gaia`` without a name do every field.

``fields/targets.json`` is written by hand: for each field, its science targets, the
names they were observed under, and what is known about them.  ``fields/registry.json``
is computed from it, from the census (scripts/census_fgs_mast.py) and from the exposure
headers.  It lists the reducible fields under ``fields``, their targets under
``targets``, and every other pointing, with the reason it is left out, under
``excluded``.  ``fields/exposures.csv.gz`` has the observing mode, FGS unit and filter
of each exposure near a reducible field.

The mode, unit and filter are not in the census.  ``build`` reads them from the first
kilobytes of the raw files, one exposure per visit, star, filter and exposure length.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import csv
import gzip
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from fetch_mast_fgs import DOWNLOAD, fetch_file  # noqa: E402

CENSUS = REPO / "products/mast_fgs_census.fits.gz"
TARGETS = REPO / "fields/targets.json"
REGISTRY = REPO / "fields/registry.json"
EXPOSURES = REPO / "fields/exposures.csv.gz"
HEADERS = REPO / "products/cache/fgs_headers.json"
RAW = REPO / "data/raw"
FIRST_JYEAR = 2000.45  # FGS1r's first science visits; its calibration starts at 2000.65
REALIGNED_JYEAR = 2009.0592  # 2009 January 22: FGS1r's articulating mirror was adjusted
LINK_DEG = 0.25  # exposures closer than this belong to one pointing
MIN_REFS = 3  # reference stars per orbit, below which no plate can be solved
MIN_ORBITS = 2
ROLL_GAP_DEG = 3.0
SIGMA_GATE_ARCSEC = 1e-3  # as in picklefgs.standard
CALIBRATION = ("CAL/AST", "CAL/OTA", "CAL/OS")
ENGINEERING = ("ENG/FGS", "ENG/AST", "SM3/FGS", "SM4/FGS")
UNKNOWN = dict(mode="?", unit=0, filter="?", size=0)


# ---------------------------------------------------------------- census and headers

def load_census() -> dict:
    t = Table.read(CENSUS)
    out = {k: np.asarray(t[k]).astype(str) for k in
           ("obs_id", "target_name", "proposal_id", "proposal_type", "obs_title", "filters")}
    out.update(ra=np.asarray(t["s_ra"], float), dec=np.asarray(t["s_dec"], float),
               mjd=np.asarray(t["t_min"], float), exptime=np.asarray(t["t_exptime"], float))
    out["jyear"] = 2000.0 + (out["mjd"] - 51544.5) / 365.25
    return out


def pointings(c: dict) -> list[np.ndarray]:
    """Census rows after FIRST_JYEAR, grouped by position (chains of LINK_DEG)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    idx = np.flatnonzero((c["jyear"] > FIRST_JYEAR) & np.isfinite(c["ra"]))
    r, d = np.radians(c["ra"][idx]), np.radians(c["dec"][idx])
    xyz = np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    p = cKDTree(xyz).query_pairs(np.radians(LINK_DEG), output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(idx.size,) * 2),
                                  directed=False)
    return sorted((idx[lab == k] for k in range(n)), key=lambda v: c["mjd"][v].min())


def group_key(c: dict, i: int) -> tuple:
    """Exposures with the same key share mode, unit and filter."""
    return (c["obs_id"][i][:6], c["target_name"][i], c["filters"][i], round(np.log2(max(c["exptime"][i], 1.0))))


def read_header(name: str) -> dict:
    """Mode, FGS unit, filter and size of one exposure, from the start of its raw file."""
    error = "404"
    for unit in ("a1f", "a2f", "a3f"):
        url = DOWNLOAD + "?" + urllib.parse.urlencode({"uri": f"mast:HST/product/{name}_{unit}.fits"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-34559"}),
                                            timeout=90) as r:
                    raw, size = r.read(), int((r.headers.get("Content-Range") or "/0").split("/")[1])
                if b"END" + b" " * 77 not in raw:
                    raise OSError("header longer than the part read")
                h = fits.Header.fromstring(raw[: len(raw) // 2880 * 2880], sep="")
                return dict(mode=str(h.get("PASTMODE", "?")).strip(), unit=int(h["FGSID"]),
                            filter=str(h.get("CAST_FLT", "?")).strip(), size=size)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                error = str(e)
            except OSError as e:
                error = str(e)
            time.sleep(2.0 * (attempt + 1))
    return dict(error=error)


def read_headers(names: list[str], workers: int = 5) -> dict:
    """:func:`read_header` for many exposures, kept in products/cache."""
    got = json.loads(HEADERS.read_text()) if HEADERS.exists() else {}
    todo = [n for n in dict.fromkeys(names) if "mode" not in got.get(n, {})]
    HEADERS.parent.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(workers) as pool:
        for i, (n, h) in enumerate(zip(todo, pool.map(read_header, todo)), 1):
            got[n] = h
            if i % 500 == 0 or i == len(todo):
                HEADERS.write_text(json.dumps(got))
                print(f"  headers {i}/{len(todo)}", flush=True)
    return got


# ---------------------------------------------------------------- registry

def main_type(c: dict, v: np.ndarray) -> str:
    return collections.Counter(c["proposal_type"][v]).most_common(1)[0][0]


def is_calibration(c: dict, v: np.ndarray) -> bool:
    return main_type(c, v) in CALIBRATION + ENGINEERING


def classify(c: dict, v: np.ndarray, info: dict) -> tuple[str, str]:
    """(class, reason) of a pointing that holds no listed target."""
    types = main_type(c, v)
    stars = {c["target_name"][i] for i in v}
    pos = [i for i in v if info[i]["mode"] == "POSITION" and info[i]["unit"] == 1]
    orbits = {c["obs_id"][i][:6] for i in v}
    if types in ENGINEERING:
        return "engineering", "engineering or alignment programme"
    if types in CALIBRATION:
        return "calibration", "calibration programme"
    if not pos:
        units = sorted({info[i]["unit"] for i in v if info[i]["mode"] == "POSITION"})
        if units:
            return "other_fgs", f"position mode on FGS{units[0]} only"
        if len(stars) > 2 and len(v) <= 1.5 * len(stars) + 6:
            return "binary_survey", f"transfer mode, {len(stars)} stars with about one exposure each"
        return "transfer_only", f"transfer mode only ({len(stars)} star name(s), {len(orbits)} orbit(s))"
    n_star = len({c["target_name"][i] for i in pos})
    n_orbit = len({c["obs_id"][i][:6] for i in pos})
    return "no_frame", f"position mode, {n_star} star name(s) in {n_orbit} orbit(s): no reference frame"


def exposure_info(c: dict, v: np.ndarray, heads: dict) -> dict:
    """{census row: header} of a pointing; exposures not read take their group's header."""
    known = {}
    for i in v:
        h = heads.get(c["obs_id"][i], {})
        if "mode" in h:
            known.setdefault(group_key(c, i), h)
    single = next(iter(known.values()), UNKNOWN) if len(known) == 1 else UNKNOWN
    return {i: heads[c["obs_id"][i]] if "mode" in heads.get(c["obs_id"][i], {})
            else known.get(group_key(c, i), single) for i in v}


def build(args) -> None:
    c = load_census()
    listed = json.loads(TARGETS.read_text())["fields"]
    named = {n for f in listed for t in f["targets"] for n in t["targnames"]}
    groups = pointings(c)
    want = []
    for v in groups:
        if len(set(c["target_name"][v])) >= 3 and (named & set(c["target_name"][v]) or not is_calibration(c, v)):
            want += list({group_key(c, i): c["obs_id"][i] for i in v[::-1]}.values())
        else:  # calibration, or one or two star names: excluded whatever the mode
            want.append(c["obs_id"][v[0]])
    heads = read_headers(want)

    old = load_registry() if REGISTRY.exists() else dict(fields=[], targets=[])
    kept = {(k, x["slug"]): x["summary"] for k in ("fields", "targets") for x in old[k] if "summary" in x}
    fields, targets, excluded, rows, used = [], [], [], [], set()
    for v in groups:
        names, info = set(c["target_name"][v]), exposure_info(c, v, heads)
        ra, dec = float(np.median(c["ra"][v])), float(np.median(c["dec"][v]))
        base = dict(ra=round(ra, 4), dec=round(dec, 4), proposals=sorted(set(c["proposal_id"][v]), key=int),
                    first_jyear=round(float(c["jyear"][v].min()), 3), last_jyear=round(float(c["jyear"][v].max()), 3),
                    n_exposures=len(v), n_orbits=len({c["obs_id"][i][:6] for i in v}))
        f = next((f for f in listed if f["slug"] not in used
                  and names & {n for t in f["targets"] for n in t["targnames"]}
                  and abs(dec - f["targets"][0]["dec_deg"]) < 0.4
                  and abs(ra - f["targets"][0]["ra_deg"]) * np.cos(np.radians(dec)) < 0.4), None)
        if f is None:
            kind, why = classify(c, v, info)
            excluded.append({"class": kind, "reason": why, **base, "n_star_names": len(names), "names": [
                str(n) for n, _ in collections.Counter(c["target_name"][v]).most_common(3)]})
            continue
        used.add(f["slug"])
        own = {n for t in f["targets"] for n in t["targnames"]}
        barred = own | set(f.get("not_references", []))
        ok = [i for i in v if info[i]["mode"] == "POSITION" and info[i]["unit"] == 1]
        orbits = {c["obs_id"][i][:6] for i in ok if c["target_name"][i] in own}
        refs = collections.defaultdict(set)
        for i in ok:
            if c["target_name"][i] not in barred and info[i]["filter"] == "F583W":
                refs[c["obs_id"][i][:6]].add(c["target_name"][i])
        good = {o for o in orbits if len(refs[o]) >= MIN_REFS}
        if len(good) < MIN_ORBITS:
            excluded.append({"class": "too_few_references", "reason":
                             f"{len(good)} orbit(s) with the target and {MIN_REFS} reference stars in position mode "
                             f"on FGS1r, of {len(orbits)} with the target; at most "
                             f"{max([len(refs[o]) for o in orbits] or [0])} references in one orbit",
                             **base, "n_star_names": len(names), "names": [t["name"] for t in f["targets"]]})
            continue
        entry = dict(slug=f["slug"], targets=[t["slug"] for t in f["targets"]], **base,
                     titles=sorted(set(c["obs_title"][v].tolist())),
                     exposures_by_mode=dict(collections.Counter(
                         f"{info[i]['mode'].lower()} FGS{info[i]['unit']}" for i in v)),
                     n_position_orbits=len(orbits), n_orbits_with_3_references=len(good),
                     download_mb=round(sum(3 * info[i]["size"] for i in ok) / 1e6))
        if "star_identities" in f:
            entry["star_identities"] = {k: x for k, x in f["star_identities"].items() if k != "why"}
        if ("fields", f["slug"]) in kept:
            entry["summary"] = kept["fields", f["slug"]]
        fields.append(entry)
        for t in f["targets"]:
            t = dict(slug=t["slug"], field=f["slug"], **{k: x for k, x in t.items() if k != "slug"})
            t["other_targnames"] = sorted(barred - set(t["targnames"]))
            if ("targets", t["slug"]) in kept:
                t["summary"] = kept["targets", t["slug"]]
            targets.append(t)
        rows += [(c["obs_id"][i], f["slug"], c["target_name"][i], info[i]["mode"], info[i]["unit"],
                  info[i]["filter"], f"{c['mjd'][i]:.5f}") for i in v]
    if missing := {f["slug"] for f in listed} - used:
        print("listed fields not found in the census:", sorted(missing))
    counts = collections.Counter(["reduce"] * len(fields) + [e["class"] for e in excluded])
    write_registry(dict(
        census_rows=len(c["obs_id"]), first_jyear=FIRST_JYEAR, realigned_jyear=REALIGNED_JYEAR,
        classes=dict(counts), fields=sorted(fields, key=lambda f: f["slug"]),
        targets=sorted(targets, key=lambda t: t["slug"]),
        excluded=sorted(excluded, key=lambda e: (e["class"], e["ra"]))))
    text = "obs_id,field,target_name,mode,fgs,filter,mjd\n" + "".join(
        ",".join(map(str, r)) + "\n" for r in sorted(rows, key=lambda r: (r[1], r[6], r[0])))
    EXPOSURES.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(f"{len(targets)} targets; pointings: {dict(counts)}")


def write_registry(reg: dict) -> None:
    """One field, target or excluded pointing per line, so that changes read well in a diff."""
    parts = []
    for k, v in reg.items():
        body = ("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in v) + "\n]"
                if isinstance(v, list) else json.dumps(v))
        parts.append(f"{json.dumps(k)}: {body}")
    REGISTRY.write_text("{\n" + ",\n".join(parts) + "\n}\n")


def load_registry() -> dict:
    return json.loads(REGISTRY.read_text())


def chosen(reg: dict, names: list[str]) -> list[dict]:
    """Fields by their own name or by a target's."""
    if not names:
        return reg["fields"]
    of = {t["slug"]: t["field"] for t in reg["targets"]} | {f["slug"]: f["slug"] for f in reg["fields"]}
    if bad := [n for n in names if n not in of]:
        raise SystemExit(f"unknown: {', '.join(bad)}; see `python scripts/fields.py list`")
    want = {of[n] for n in names}
    return [f for f in reg["fields"] if f["slug"] in want]


def position_exposures(field: str) -> list[dict]:
    empty = set(json.loads(TARGETS.read_text())["no_data"])
    with gzip.open(EXPOSURES, "rt") as fh:
        return [r for r in csv.DictReader(fh) if r["field"] == field and r["mode"] == "POSITION"
                and r["fgs"] == "1" and r["obs_id"] not in empty]


# ---------------------------------------------------------------- data

def unlink_field(root: Path) -> None:
    """Turn a field that is a link to another directory into a directory of links, one per
    exposure, so that exposures can be added without writing to the other directory."""
    theirs = root.resolve() / "mastDownload/HST"
    new = root.with_name(f".{root.name}.new")
    (new / "mastDownload/HST").mkdir(parents=True)
    for d in sorted(theirs.iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            (new / "mastDownload/HST" / d.name).symlink_to(d)
    root.unlink()  # the link itself
    new.rename(root)


def fetch(args) -> None:
    for f in chosen(load_registry(), args.names):
        root = RAW / f["slug"]
        jobs = []
        for r in position_exposures(f["slug"]):
            d = root / "mastDownload/HST" / r["obs_id"]
            if root.is_symlink() and d.exists() or d.is_symlink():
                continue  # belongs to another directory: never written to
            for unit in ("a1f", "a2f", "a3f"):
                p = d / f"{r['obs_id']}_{unit}.fits"
                if not (p.exists() and p.stat().st_size > 5760):
                    jobs.append(p)
        if jobs and root.is_symlink():
            unlink_field(root)
        for p in jobs:
            p.parent.mkdir(parents=True, exist_ok=True)
        with cf.ThreadPoolExecutor(args.workers) as pool:
            done = list(pool.map(lambda p: fetch_file(p.name, p), jobs))
        empty = [d for d in {p.parent for p in jobs} if _without_data(d)]
        for d in empty:  # the exposure was planned but never taken; a reader would stop at it
            shutil.rmtree(d)
        print(f"{f['slug']}: {sum(done)} files fetched, {len(done) - sum(done)} not in the archive"
              + (f"; no data in {sorted(d.name for d in empty)}: add to no_data in fields/targets.json" if empty else ""),
              flush=True)


def _without_data(d: Path) -> bool:
    p = d / f"{d.name}_a1f.fits"
    return p.exists() and fits.getheader(p)["NAXIS"] < 2


def _opens(p: Path) -> str | None:
    from picklefgs import io

    try:
        f = io.read_fgs_fits(p)
        return None if f.n_samples else f"{p.name}: no samples"
    except Exception as e:  # noqa: BLE001 -- the point is to list whatever fails
        return f"{p.name}: {type(e).__name__} {e}"


def check(args) -> None:
    with cf.ProcessPoolExecutor() as pool:
        for f in chosen(load_registry(), args.names):
            d = RAW / f["slug"] / "mastDownload/HST"
            want = sorted({r["obs_id"] for r in position_exposures(f["slug"])})
            files = [p for o in want for p in sorted((d / o).glob("*_a?f.fits"))]
            lost = [o for o in want if not (d / o / f"{o}_a1f.fits").exists()]
            bad = [b for b in pool.map(_opens, files, chunksize=50) if b]
            print(f"{f['slug']}: {len(want)} exposures, {len(files)} files, {len(lost)} without the FGS1 file"
                  f"{' [' + ', '.join(lost[:5]) + ']' if lost else ''}, {len(bad)} unreadable"
                  f"{' [' + '; '.join(bad[:5]) + ']' if bad else ''}", flush=True)


def catalog(field: str) -> Path:
    return REPO / f"products/gaia_dr4_{field}.fits"


def gaia(args) -> None:
    for f in chosen(load_registry(), args.names):
        if catalog(f["slug"]).exists() and not args.refresh:
            continue
        cmd = [sys.executable, str(REPO / "scripts/fetch_gaia_field.py"), f["slug"], str(f["ra"]), str(f["dec"])]
        for tile in ([], ["--tile", "0.1"], ["--tile", "0.05"]):
            if subprocess.run(cmd + tile, capture_output=True, text=True).returncode == 0:
                break
        else:
            print(f"{f['slug']}: no catalog; is the Gaia archive up?", flush=True)
            continue
        print(f"{f['slug']}: {len(Table.read(catalog(f['slug'])))} sources", flush=True)


# ---------------------------------------------------------------- summary

def roll_families(roll_deg) -> np.ndarray:
    """Label per roll angle: sorted angles split at gaps over ROLL_GAP_DEG, 0/360 joined."""
    r = np.mod(np.asarray(roll_deg, float), 360.0)
    order = np.argsort(r, kind="stable")
    lab = np.empty(r.size, int)
    lab[order] = np.concatenate([[0], np.cumsum(np.diff(r[order]) > ROLL_GAP_DEG)])
    if lab.max() > 0 and r[order[0]] + 360.0 - r[order[-1]] <= ROLL_GAP_DEG:
        lab[lab == lab.max()] = 0
    return lab


def pointing_errors(records: list) -> np.ndarray:
    """Measured minus predicted position of each exposure [arcsec], smoothed over the field.

    An offset per orbit plus the instrument's scale and rotation, both uncorrected here and
    together several arcsec: without them a star is easily taken for its neighbour."""
    orbit = np.unique([r.median.rootname[:6].lower() for r in records], return_inverse=True)[1]
    xy = np.array([[r.median.x_arcsec, r.median.y_arcsec] for r in records]) / 100.0
    d = np.array([[r.dx_arcsec, r.dy_arcsec] for r in records])
    a = np.column_stack([np.eye(orbit.max() + 1)[orbit], xy - xy.mean(0)])
    use = np.array([r.matched_sep is None or r.matched_sep <= 5.0 for r in records])
    prior = np.zeros((a.shape[1], a.shape[1]))  # weak: an orbit may have one star, a field two
    prior[-2:] = 0.3 * np.eye(a.shape[1])[-2:]
    for _ in range(5):
        fit = np.linalg.lstsq(np.vstack([a[use], prior]), np.vstack([d[use], np.zeros((len(prior), 2))]), rcond=None)[0]
        miss = np.hypot(*(d - a @ fit).T)
        use = miss < max(1.0, 3.0 * np.median(miss[use]))
    return a @ fit


def locked(e) -> bool:
    """Did FGS settle on the star?  The gate of the reduction: standard error of the median."""
    m = e.median
    return 1.4826 * max(m.mad_x_arcsec, m.mad_y_arcsec) / np.sqrt(m.n_finelock) < SIGMA_GATE_ARCSEC


def identify_references(refs: list, cat: dict, given: dict | None = None) -> list[dict]:
    """The Gaia source behind each reference TARGNAME, and what the reduction does with it.

    ``source_id`` is the brightest source within 2.5" of the measured position, which is itself
    good to a few tenths; only exposures in lock count.  A name that stands for another star in
    one programme gets a second entry, with ``programme``: the first four characters of those
    rootnames.  ``given``: {name or name@programme: source_id} settled by hand (targets.json).
    Where the commanded coordinates are nearest to another source, that one is in
    ``commanded_source_id``."""
    from picklefgs import crossmatch as cm

    given = given or {}
    ids = {int(s): i for i, s in enumerate(cat["source_id"])}
    pairs = cm.close_pairs(cat)
    wide = cm.wide_priors(cat)  # DR4 binary orbits, accepted on their mean motion
    good = [e for e in refs if locked(e)]
    exposures = collections.Counter(e.targname for e in refs)
    stars = collections.defaultdict(lambda: collections.defaultdict(list))
    if good:
        pointing = pointing_errors([cm.crossmatch_exposure(e.median, cat) for e in good])
        for e, off in zip(good, pointing):
            stars[e.targname][e.median.rootname[:4].lower()].append((e, cm.crossmatch_exposure(e.median, cat, off)))

    def source(name, programme, rows) -> tuple[int | None, float]:
        """(catalogue row, distance of the measured position from the nearest source)."""
        far = float(np.median([r.nn_sep for _, r in rows]))
        for key in (f"{name}@{programme}", name):
            if key in given:
                return ids[given[key]], far
        if far >= 1.5:
            return None, far
        i = ids[collections.Counter(r.nn_source_id for _, r in rows).most_common(1)[0][0]]
        sep = np.hypot((cat["ra"] - cat["ra"][i]) * np.cos(np.radians(cat["dec"][i])), cat["dec"] - cat["dec"][i])
        near = np.flatnonzero(sep < 2.5 / 3600.0)
        return int(near[np.argmin(cat["phot_g_mean_mag"][near])]), far

    out = []
    for name in sorted(exposures, key=lambda n: -exposures[n]):
        by_star = collections.defaultdict(list)  # one star per programme, programmes merged by star
        for programme, rows in stars[name].items():
            by_star[source(name, programme, rows)[0]].append((programme, rows))
        order = sorted(by_star, key=lambda i: (i is None, -sum(len(r) for _, r in by_star[i])))
        for rank, i in enumerate(order or [None]):
            parts = by_star.get(i, [])
            for k, (programme, rows) in enumerate(parts if rank else [(None, sum((r for _, r in parts), []))]):
                out.append(_reference(name, i, rows, cat, pairs, wide, ids, programme,
                                      exposures[name] if not rank else len(rows)))
    return out


def _reference(name, i, rows, cat, pairs, wide, ids, programme, n_exposures) -> dict:
    kind = str(cat["astrometry_origin"][i]).strip() if i is not None and "astrometry_origin" in cat else ""
    treatment, why = "", ""
    if not rows:
        why = "never in lock"
    elif i is None:
        why = "not in the catalog"
    elif np.isfinite(wide[i]):
        treatment = "wide position prior (Gaia binary orbit, mean motion)"
    elif kind and kind != "all_source_astrometry":
        why = kind
    elif not cat["ruwe"][i] <= 2.5:
        why = f"RUWE {cat['ruwe'][i]:.1f}"
    if i is not None and pairs[i] and not why:
        treatment = "loose position (close pair)"
    values = {k: None if i is None or not np.isfinite(cat[c][i]) else round(float(cat[c][i]), 3)
              for k, c in (("g", "phot_g_mean_mag"), ("bp_rp", "bp_rp"), ("ruwe", "ruwe"))}
    offs = [r.matched_sep for _, r in rows if r.matched_sep is not None]
    asked = collections.Counter(r.matched_source_id for _, r in rows if r.matched_source_id).most_common(1)
    other = i is not None and asked and asked[0][0] != int(cat["source_id"][i])
    return dict(
        name=name, **({"programme": programme} if programme else {}),
        source_id=None if i is None else int(cat["source_id"][i]), **values, solution=kind,
        n_exposures=n_exposures, n_locked=len(rows), n_orbits=len({e.median.rootname[:6].lower() for e, _ in rows}),
        commanded_offset_arcsec=round(float(np.median(offs)), 2) if offs else None,
        measured_offset_arcsec=round(float(np.median([r.nn_sep for _, r in rows])), 2) if rows else None,
        usable=not why, **({"problem": why} if why else {}), **({"treatment": treatment} if treatment else {}),
        **({"commanded_source_id": asked[0][0], "commanded_g": round(float(
            cat["phot_g_mean_mag"][ids[asked[0][0]]]), 2)} if other else {}))


def summarize_field(job) -> tuple[str, dict, dict]:
    """What a reduction has to work with, from the telemetry on disk.

    ``orbits_not_usable``: in the archive, but not on disk or never in fine lock (the header
    keyword ACQRESLT is then not Y)."""
    import warnings

    from picklefgs import science as sc
    from picklefgs.crossmatch import load_gaia_catalog

    warnings.simplefilter("ignore")
    f, targets = job
    want = {r["obs_id"] for r in position_exposures(f["slug"])}
    exps = [e for e in sc.census_field(RAW / f["slug"] / "mastDownload/HST", set())
            if e.median.rootname.lower() in want and e.median.fgs == 1]
    own = {n for t in targets for n in t["targnames"]}
    refs = [e for e in exps if e.targname not in own and e.filter == "F583W"]
    cat = load_gaia_catalog(catalog(f["slug"]))
    table = identify_references(refs, cat, f.get("star_identities"))
    source = {(r["name"], r.get("programme")): r["source_id"] if r["usable"] else None for r in table}
    good, orbits = collections.defaultdict(set), collections.defaultdict(lambda: collections.defaultdict(list))
    for e in filter(locked, refs):
        star = source.get((e.targname, e.median.rootname[:4].lower()), source.get((e.targname, None)))
        if star:
            good[e.median.rootname[:6].lower()].add(star)
    for e in exps:
        orbits[e.targname][e.median.rootname[:6].lower()].append(e)
    out = {}
    for t in targets:
        mine = collections.defaultdict(list)
        for n in t["targnames"]:
            for o, v in orbits[n].items():
                mine[o] += v
        order = sorted(mine, key=lambda o: mine[o][0].median.time.jyear)
        jy = [float(mine[o][0].median.time.jyear) for o in order]
        roll = [float(mine[o][0].median.roll_v3_deg) for o in order]
        row = np.flatnonzero(cat["source_id"] == t["source_id"])
        asked = {r["obs_id"][:6] for r in position_exposures(f["slug"]) if r["target_name"] in t["targnames"]}
        out[t["slug"]] = dict(
            gaia_solution=str(cat["astrometry_origin"][row[0]]).strip() if row.size else "not in the catalog",
            gaia_parallax=bool(row.size and np.isfinite(cat["parallax"][row[0]])),
            orbits_not_usable=sorted(asked - set(order)), n_orbits=len(order), n_orbits_after_realignment=sum(y > REALIGNED_JYEAR for y in jy),
            n_roll_families=len(set(roll_families(roll).tolist())) if order else 0,
            usable_reference_stars=len({s for o in order for s in good[o]}),
            median_references_per_orbit=float(np.median([len(good[o]) for o in order])) if order else 0.0,
            filters=dict(collections.Counter(e.filter for v in mine.values() for e in v)),
            orbits=[dict(id=o, jyear=round(y, 4), roll_deg=round(r, 1), target_exposures=len(mine[o]),
                         references=len(good[o])) for o, y, r in zip(order, jy, roll)])
    return f["slug"], dict(n_exposures=len(exps), references=table), out


def summarize(args) -> None:
    reg = load_registry()
    jobs = [(f, [t for t in reg["targets"] if t["field"] == f["slug"]]) for f in chosen(reg, args.names)
            if (RAW / f["slug"] / "mastDownload/HST").is_dir() and catalog(f["slug"]).exists()]
    with cf.ProcessPoolExecutor(8) as pool:
        futures = {pool.submit(summarize_field, j): j[0]["slug"] for j in jobs}
        for fut in cf.as_completed(futures):
            try:
                slug, s, per_target = fut.result()
            except Exception as e:  # noqa: BLE001 -- name the field and go on
                print(f"{futures[fut]}: {type(e).__name__} {e}", flush=True)
                continue
            next(f for f in reg["fields"] if f["slug"] == slug)["summary"] = s
            for t in reg["targets"]:
                if t["slug"] in per_target:
                    q = t["summary"] = per_target[t["slug"]]
                    print(f"{t['slug']:12s} {q['n_orbits']:3d} orbits, {q['n_roll_families']} rolls, "
                          f"{q['usable_reference_stars']} usable references "
                          f"(median {q['median_references_per_orbit']:.0f} per orbit)", flush=True)
    write_registry(reg)


def show(args) -> None:
    reg = load_registry()
    fields = {f["slug"]: f for f in reg["fields"]}
    for t in reg["targets"]:
        f, s = fields[t["field"]], t.get("summary", {})
        print(f"{t['slug']:12s} {t['name']:24s} field {t['field']:11s} {f['first_jyear']:.1f}-{f['last_jyear']:.1f} "
              f"{s.get('n_orbits', f['n_position_orbits']):3d} orbits"
              + (f" {s['usable_reference_stars']:2d} references" if s else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, func in (("list", show), ("fetch", fetch), ("gaia", gaia), ("check", check),
                       ("summarize", summarize), ("build", build)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        if name not in ("list", "build"):
            p.add_argument("names", nargs="*", help="field or target names")
        if name == "fetch":
            p.add_argument("--workers", type=int, default=5, help="simultaneous downloads")
        if name == "gaia":
            p.add_argument("--refresh", action="store_true", help="fetch again even if the catalog exists")
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
